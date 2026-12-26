"""Phase 7: Supplemental Material Section S3 — Regime dependence on input drive alpha (RK4 h=1, N=50).

Reproduces Figs. S2–S5 (IMDb, sMNIST, MG H=1, MG H=25) at N=50 on the full
21x21 grid:
  lambda     in [-1.0, 1.0] step 0.1  (21 values)
  gamma_real in [-0.2, 0.2] step 0.02 (21 values)
  gamma_imag = 0.0
  alpha      in {0.04, 0.5, 1.0, 5.0} (4 values)
  seeds      in {0, 1, 2}             (3 seeds)

Key engineering optimizations:
  1. Reuses 100% of completed Phase 4 Fig. 4 runs (alpha=0.04, inner 11x11 grid,
     363 runs/task = 1,452 runs total) verbatim without recomputing.
  2. Keeps best model state in RAM (no checkpoint_best.pt written to disk) and
     writes 1 compact atomic JSON per run to avoid BeeGFS quota/IOPS bloat.
  3. Caches datasets (GloVe/IMDb, MNIST, MG) once per worker process.
  4. Deterministically shuffles remaining tasks across (alpha, lam, gr, seed) so
     fast-diverging and slow-converging runs balance evenly across shards/CPUs.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from training.train_mackey_glass import (
    NormalizedErrorLoss,
    build_dataloaders as build_mg_loaders,
    make_scheduler as make_mg_scheduler,
)
from utils.device import resolve_device, seed_all
from utils.model_factory import build_oscillator

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
P4_ROOT = os.path.join(REV_ROOT, "phase4_paper_figures")
P7_ROOT = os.path.join(REV_ROOT, "phase7_sm_s3_alpha_maps")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

OMEGA_IMDB = 2.0 * math.pi / 175.0
OMEGA_SMNIST = 2.0 * math.pi / 28.0
OMEGA_MG = 0.15

GRID_LAM = [round(-1.0 + 0.1 * i, 2) for i in range(21)]        # 21 values
GRID_GREAL = [round(-0.20 + 0.02 * i, 2) for i in range(21)]    # 21 values
GRID_ALPHAS = [0.04, 0.5, 1.0, 5.0]
SEEDS = [0, 1, 2]

PHASE4_MAP_DIRS = {
    "imdb": (os.path.join(P4_ROOT, "fig4a_imdb_map"), "imdb"),
    "smnist": (os.path.join(P4_ROOT, "fig4b_smnist_map"), "smnist"),
    "mg_h1": (os.path.join(P4_ROOT, "fig4c_mg_h1_map"), "mg_h1"),
    "mg_h25": (os.path.join(P4_ROOT, "fig4d_mg_h25_map"), "mg_h25"),
}

# Per-process dataset cache (populated lazily inside each worker process)
_WORKER_CACHE = {}


def _tag(val: float) -> str:
    return f"{val:+.2f}".replace("+", "pos").replace("-", "neg").replace(".", "p")


def _atag(val: float) -> str:
    return f"{val:.2f}".replace(".", "p")


def phase4_summary_path(task: str, alpha: float, lam: float, gr: float, seed: int) -> str | None:
    """Return existing Phase 4 run_summary.json path if this point is covered by Phase 4."""
    if abs(alpha - 0.04) > 1e-9:
        return None
    if lam < -0.5001 or lam > 0.5001 or gr < -0.1001 or gr > 0.1001:
        return None
    base_dir, prefix = PHASE4_MAP_DIRS[task]
    rid = f"{prefix}_lam{_tag(lam)}_gr{_tag(gr)}_s{seed}"
    path = os.path.join(base_dir, rid, "run_summary.json")
    return path if os.path.isfile(path) else None


def p7_summary_path(task: str, alpha: float, lam: float, gr: float, seed: int) -> str:
    rid = f"{task}_a{_atag(alpha)}_lam{_tag(lam)}_gr{_tag(gr)}_s{seed}"
    return os.path.join(P7_ROOT, task, "runs", f"{rid}.json")


def build_all_specs(task: str) -> list[dict]:
    specs = []
    for alpha in GRID_ALPHAS:
        for lam in GRID_LAM:
            for gr in GRID_GREAL:
                for seed in SEEDS:
                    rid = f"{task}_a{_atag(alpha)}_lam{_tag(lam)}_gr{_tag(gr)}_s{seed}"
                    base = dict(
                        run_id=rid,
                        task=task,
                        dynamics="sl",
                        use_tanh=True,
                        num_hidden=50,
                        lam=lam,
                        alpha=alpha,
                        gamma_real=gr,
                        gamma_imag=0.0,
                        batch_size=64,
                        epochs=25,
                        integrator_key="rk4_h1",
                        integrator="rk4",
                        h=1.0,
                        K=1,
                        seed=seed,
                        out_json=p7_summary_path(task, alpha, lam, gr, seed),
                    )
                    if task == "imdb":
                        base.update(
                            max_len=175,
                            embed_dim=100,
                            omega=OMEGA_IMDB,
                            lr=1e-3,
                            weight_decay=0.05,
                            dropout=0.3,
                            patience=10,
                        )
                    elif task == "smnist":
                        base.update(
                            condition="A_orig",
                            omega=OMEGA_SMNIST,
                            lr=1e-2,
                            patience=5,
                        )
                    elif task == "mg_h1":
                        base.update(
                            input_length=50,
                            horizon=1,
                            strict_windows=True,
                            omega=OMEGA_MG,
                            lr=1e-2,
                            patience=10,
                        )
                    elif task == "mg_h25":
                        base.update(
                            input_length=50,
                            horizon=25,
                            strict_windows=True,
                            omega=OMEGA_MG,
                            lr=1e-2,
                            patience=10,
                        )
                    else:
                        raise ValueError(f"Unknown task: {task}")
                    specs.append(base)
    return specs


def _atomic_write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)


def _get_imdb_base(max_len: int, embed_dim: int):
    key = ("imdb", max_len, embed_dim)
    if key not in _WORKER_CACHE:
        from training.train_imdb import DATA_DIR as IMDB_DATA_DIR, load_glove_vectors, load_imdb_data
        cache_dir = os.path.join(IMDB_DATA_DIR, "imdb_cache")
        glove_path = os.path.join(IMDB_DATA_DIR, "glove", "glove.6B.100d.txt")
        vocab, train_data, test_data = load_imdb_data(cache_dir, 2, max_len, force_reprocess=False)
        pad_idx = vocab.word2idx["<pad>"]
        embedding_weights = load_glove_vectors(glove_path, vocab, embed_dim)
        _WORKER_CACHE[key] = (vocab, train_data, test_data, pad_idx, embedding_weights)
    return _WORKER_CACHE[key]


def _get_mnist_base():
    key = ("mnist",)
    if key not in _WORKER_CACHE:
        transform = torchvision.transforms.ToTensor()
        train_set = torchvision.datasets.MNIST(root=DATA_DIR, train=True, transform=transform, download=False)
        test_set = torchvision.datasets.MNIST(root=DATA_DIR, train=False, transform=transform, download=False)
        _WORKER_CACHE[key] = (train_set, test_set)
    return _WORKER_CACHE[key]


def _run_imdb(spec: dict, device: torch.device) -> dict:
    from training.train_imdb import SLONWithEmbedding, collate_batch

    seed_all(spec["seed"], device)
    vocab, train_raw, test_raw, pad_idx, emb_w = _get_imdb_base(spec["max_len"], spec["embed_dim"])

    split_gen = torch.Generator().manual_seed(spec["seed"])
    train_data = [train_raw[i] for i in torch.randperm(len(train_raw), generator=split_gen).tolist()]
    test_data = [test_raw[i] for i in torch.randperm(len(test_raw), generator=split_gen).tolist()]
    valid_data, train_data = train_data[:5000], train_data[5000:]

    train_loader = DataLoader(train_data, batch_size=spec["batch_size"], shuffle=True, collate_fn=collate_batch)
    val_loader = DataLoader(valid_data, batch_size=1000, shuffle=False, collate_fn=collate_batch)
    test_loader = DataLoader(test_data, batch_size=1000, shuffle=False, collate_fn=collate_batch)

    model = SLONWithEmbedding(
        len(vocab), spec["embed_dim"], spec["num_hidden"], 2, spec["h"], spec["alpha"], spec["omega"], 0.01, pad_idx,
        dropout=spec["dropout"], embedding_weights=emb_w.clone(), lambda_param=spec["lam"],
        gamma_real=spec["gamma_real"], gamma_imag=spec["gamma_imag"], dynamics=spec["dynamics"],
        use_tanh=spec["use_tanh"], integrator=spec["integrator"], substeps=spec["K"],
    ).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW([
        {"params": model.embedding.parameters(), "lr": spec["lr"] * 0.5},
        {"params": model.slon.parameters(), "lr": spec["lr"]},
    ], lr=spec["lr"], weight_decay=spec["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6)

    @torch.no_grad()
    def evaluate(loader, record_first=False):
        model.eval()
        correct, n, max_z = 0, 0, 0.0
        for bi, (token_ids, labels) in enumerate(loader):
            rec = record_first and bi == 0
            ret = model(token_ids.to(device), record=rec)
            logits = ret["output"]
            if not torch.isfinite(logits).all():
                return float("nan"), float("inf")
            if rec:
                zr, zi = ret["rec_z_real"], ret["rec_z_imag"]
                max_z = float(torch.sqrt(zr * zr + zi * zi).max().item())
            correct += (logits.argmax(dim=1).cpu() == labels).sum().item()
            n += len(labels)
        return 100.0 * correct / max(n, 1), max_z

    best_val, best_epoch, patience_c, status = -1.0, -1, 0, "ok"
    best_state = None
    t_start = time.perf_counter()

    for ep in range(spec["epochs"]):
        model.train()
        diverged = False
        for token_ids, labels in train_loader:
            optimizer.zero_grad()
            logits = model(token_ids.to(device))["output"]
            loss = loss_fn(logits, labels.to(device))
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if not torch.isfinite(gn):
                diverged = True
                break
            optimizer.step()
        if diverged:
            status = "diverged"
            break
        val_acc, max_z = evaluate(val_loader, record_first=True)
        if not np.isfinite(val_acc) or max_z > 1e3:
            status = "diverged"
            break
        scheduler.step(val_acc)
        if val_acc > best_val:
            best_val, best_epoch, patience_c = val_acc, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_c += 1
        if patience_c >= spec["patience"]:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        best_test, test_max_z = evaluate(test_loader, record_first=True)
    else:
        best_test, test_max_z = float("nan"), float("inf")

    return {
        **spec,
        "status": status,
        "best_epoch": best_epoch,
        "best_val_metric_pct": round(best_val, 4) if np.isfinite(best_val) and best_val >= 0 else None,
        "test_at_best_val_pct": round(best_test, 4) if np.isfinite(best_test) else None,
        "test_max_abs_z": round(test_max_z, 4) if np.isfinite(test_max_z) else None,
        "total_seconds": round(time.perf_counter() - t_start, 2),
        "device": str(device),
    }


def _run_smnist_or_mg(spec: dict, device: torch.device) -> dict:
    seed_all(spec["seed"], device)
    task = spec["task"]
    is_mg = task.startswith("mg_")

    if not is_mg:
        train_base, test_set = _get_mnist_base()
        train_set, valid_set = torch.utils.data.random_split(train_base, [len(train_base) - 1000, 1000])
        train_loader = DataLoader(train_set, batch_size=spec["batch_size"], shuffle=True)
        val_loader = DataLoader(valid_set, batch_size=1000, shuffle=False)
        test_loader = DataLoader(test_set, batch_size=1000, shuffle=False)
        model = build_oscillator(
            spec["dynamics"], 1, spec["num_hidden"], 10, spec["h"], spec["alpha"], spec["omega"], 0.01,
            lambda_param=spec["lam"], gamma_real=spec["gamma_real"], gamma_imag=spec["gamma_imag"],
            use_tanh=spec["use_tanh"], integrator=spec["integrator"], substeps=spec["K"],
        ).to(device)
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=spec["lr"])
        scheduler = None
    else:
        train_loader, val_loader, test_loader, _, _, _ = build_mg_loaders(
            series_length=20000, input_length=spec["input_length"], horizon=spec["horizon"],
            batch_size=spec["batch_size"], val_fraction=0.1, test_fraction=0.1, tau=17.0, delta_t=1.0,
            beta=0.2, gamma_mg=0.1, n=10.0, x0=1.2, seed=spec["seed"], remove_top_n_freqs=0,
            strict_windows=spec.get("strict_windows", True),
        )
        model = build_oscillator(
            spec["dynamics"], 1, spec["num_hidden"], 1, spec["h"], spec["alpha"], spec["omega"], 0.01,
            lambda_param=spec["lam"], gamma_real=spec["gamma_real"], gamma_imag=spec["gamma_imag"],
            use_tanh=spec["use_tanh"], integrator=spec["integrator"], substeps=spec["K"],
        ).to(device)
        loss_fn = NormalizedErrorLoss(epsilon=1e-3, max_ratio=100.0, min_denominator=1e-4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=1e-5)
        ns = argparse.Namespace(epochs=spec["epochs"], lr_decay_power=1.0, min_lr_ratio=0.0)
        scheduler = make_mg_scheduler(optimizer, ns)

    @torch.no_grad()
    def evaluate(loader, record_first=False):
        model.eval()
        preds_all, targets_all = [], []
        max_z = 0.0
        for bi, batch in enumerate(loader):
            rec = record_first and bi == 0
            if not is_mg:
                images, labels = batch
                seq = images.reshape(images.size(0), 784, 1).permute(1, 0, 2).to(device)
                ret = model(seq, record=rec)
                out = ret["output"]
                if not torch.isfinite(out).all():
                    return float("nan"), float("inf")
                if rec:
                    zr, zi = ret["rec_z_real"], ret["rec_z_imag"]
                    max_z = float(torch.sqrt(zr * zr + zi * zi).max().item())
                preds_all.append(out.argmax(dim=1).cpu().numpy())
                targets_all.append(labels.numpy())
            else:
                inputs, targets, _, _ = batch
                ret = model(inputs.to(device).permute(1, 0, 2), record=rec)
                out = ret["output"]
                if not torch.isfinite(out).all():
                    return float("nan"), float("inf")
                if rec:
                    zr, zi = ret["rec_z_real"], ret["rec_z_imag"]
                    max_z = float(torch.sqrt(zr * zr + zi * zi).max().item())
                preds_all.append(out.cpu().numpy().reshape(-1))
                targets_all.append(targets.numpy().reshape(-1))
        yp, yt = np.concatenate(preds_all), np.concatenate(targets_all)
        if is_mg:
            ss_tot = float(np.sum((yt - yt.mean()) ** 2))
            r2 = 0.0 if ss_tot == 0.0 else float(1.0 - np.sum((yt - yp) ** 2) / ss_tot)
            return 100.0 * r2, max_z
        return 100.0 * float(np.mean(yp == yt)), max_z

    best_val, best_epoch, patience_c, status = -float("inf"), -1, 0, "ok"
    best_state = None
    t_start = time.perf_counter()

    for ep in range(spec["epochs"]):
        model.train()
        diverged = False
        for batch in train_loader:
            optimizer.zero_grad()
            if not is_mg:
                images, labels = batch
                seq = images.reshape(images.size(0), 784, 1).permute(1, 0, 2).to(device)
                out = model(seq)["output"]
                loss = loss_fn(out, labels.to(device))
            else:
                inputs, targets, _, prev = batch
                out = model(inputs.to(device).permute(1, 0, 2))["output"]
                loss = loss_fn(out, targets.to(device), prev.to(device))
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            if is_mg:
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if not torch.isfinite(gn):
                    diverged = True
                    break
            optimizer.step()
        if diverged:
            status = "diverged"
            break
        val_m, max_z = evaluate(val_loader, record_first=True)
        if not np.isfinite(val_m) or max_z > 1e3:
            status = "diverged"
            break
        if scheduler is not None:
            scheduler.step()
        if val_m > best_val:
            best_val, best_epoch, patience_c = val_m, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_c += 1
        if patience_c >= spec["patience"]:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        best_test, test_max_z = evaluate(test_loader, record_first=True)
    else:
        best_test, test_max_z = float("nan"), float("inf")

    return {
        **spec,
        "status": status,
        "best_epoch": best_epoch,
        "best_val_metric_pct": round(best_val, 4) if np.isfinite(best_val) else None,
        "test_at_best_val_pct": round(best_test, 4) if np.isfinite(best_test) else None,
        "test_max_abs_z": round(test_max_z, 4) if np.isfinite(test_max_z) else None,
        "total_seconds": round(time.perf_counter() - t_start, 2),
        "device": str(device),
    }


def _worker_init():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["TORCH_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _run_spec_worker(spec: dict) -> tuple[str, str, float, float | None]:
    out_json = spec["out_json"]
    if os.path.isfile(out_json):
        return (spec["run_id"], "skip", 0.0, None)
    dev = resolve_device("cpu")
    if spec["task"] == "imdb":
        summary = _run_imdb(spec, dev)
    else:
        summary = _run_smnist_or_mg(spec, dev)
    _atomic_write_json(out_json, summary)
    return (spec["run_id"], summary["status"], summary["total_seconds"], summary["test_at_best_val_pct"])


def get_shard_specs(task: str, shard_id: int, num_shards: int) -> tuple[list[dict], int, int, int]:
    """Deterministically shard over the FIXED non-Phase-4 list first, then skip done runs.

    This guarantees 100% coverage even when shards start at different times.
    """
    all_specs = build_all_specs(task)
    reused_p4 = 0
    non_p4 = []
    for sp in all_specs:
        if phase4_summary_path(task, sp["alpha"], sp["lam"], sp["gamma_real"], sp["seed"]) is not None:
            reused_p4 += 1
        else:
            non_p4.append(sp)
    # Fixed deterministic shuffle across all 4,929 non-Phase-4 runs
    rng = random.Random(42)
    rng.shuffle(non_p4)

    done_p7_total = sum(1 for sp in non_p4 if os.path.isfile(sp["out_json"]))
    shard_all = [sp for i, sp in enumerate(non_p4) if i % num_shards == shard_id]
    shard_rem = [sp for sp in shard_all if not os.path.isfile(sp["out_json"])]
    return shard_rem, reused_p4, done_p7_total, len(non_p4) - done_p7_total


def cmd_run(args):
    shard, reused_p4, done_p7, total_rem = get_shard_specs(args.task, args.shard_id, args.num_shards)
    total = len(GRID_LAM) * len(GRID_GREAL) * len(GRID_ALPHAS) * len(SEEDS)

    print(
        f"[Phase7 S3 | {args.task}] total={total} | reused_phase4={reused_p4} | "
        f"done_phase7={done_p7} | remaining={total_rem} | "
        f"shard {args.shard_id}/{args.num_shards}: {len(shard)} runs | workers={args.workers}",
        flush=True,
    )
    if args.dry_run or not shard:
        return

    os.makedirs(os.path.join(P7_ROOT, args.task, "runs"), exist_ok=True)
    t0 = time.perf_counter()
    completed = 0
    n_div = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
        futs = [ex.submit(_run_spec_worker, sp) for sp in shard]
        for fut in as_completed(futs):
            rid, status, sec, test_val = fut.result()
            completed += 1
            if status == "diverged":
                n_div += 1
            if completed <= 5 or completed % 25 == 0 or completed == len(shard):
                elapsed = time.perf_counter() - t0
                rate = completed / max(elapsed, 1e-6)
                eta_h = (len(shard) - completed) / max(rate, 1e-9) / 3600.0
                print(
                    f"  [{args.task} s{args.shard_id}] {completed}/{len(shard)} "
                    f"(div={n_div}) last={rid} [{status}, {sec:.1f}s, test={test_val}] | "
                    f"elapsed={elapsed/3600:.2f}h ETA={eta_h:.2f}h",
                    flush=True,
                )


def load_grid_cube(task: str):
    """Load 4D array [n_alpha, n_gr, n_lam, n_seed] of test_at_best_val_pct (NaN if diverged/missing)."""
    n_a, n_g, n_l, n_s = len(GRID_ALPHAS), len(GRID_GREAL), len(GRID_LAM), len(SEEDS)
    cube = np.full((n_a, n_g, n_l, n_s), np.nan, dtype=float)
    status_counts = {"ok": 0, "diverged": 0, "missing": 0, "reused_p4": 0}

    for ia, alpha in enumerate(GRID_ALPHAS):
        for ig, gr in enumerate(GRID_GREAL):
            for il, lam in enumerate(GRID_LAM):
                for iseed, seed in enumerate(SEEDS):
                    p4 = phase4_summary_path(task, alpha, lam, gr, seed)
                    p7 = p7_summary_path(task, alpha, lam, gr, seed)
                    path = p4 if p4 is not None else (p7 if os.path.isfile(p7) else None)
                    if path is None:
                        status_counts["missing"] += 1
                        continue
                    if p4 is not None:
                        status_counts["reused_p4"] += 1
                    with open(path) as f:
                        d = json.load(f)
                    if d.get("status") == "ok" and d.get("test_at_best_val_pct") is not None:
                        val = float(d["test_at_best_val_pct"])
                        if task.startswith("mg_"):
                            val = max(0.0, val)
                        cube[ia, ig, il, iseed] = val
                        status_counts["ok"] += 1
                    else:
                        status_counts["diverged"] += 1
    return cube, status_counts


def cmd_plot(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    from utils.plotting_utils.style import ifisc_green, thesis_blue, thesis_red

    plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Liberation Serif", "Times New Roman"],
        "mathtext.fontset": "stix",
        "font.size": 11,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "axes.grid": False,
        "axes.linewidth": 0.8,
    })

    def _paper_cmap(task_key: str):
        if task_key == "imdb":
            # Matches Fig. S2: 50..100 scale, <50 / diverged = black
            cdict = {
                "red":   [(0.0, 0.0, 0.0), (0.005, thesis_blue[0], thesis_blue[0]), (0.50, ifisc_green[0], ifisc_green[0]), (1.0, thesis_red[0], thesis_red[0])],
                "green": [(0.0, 0.0, 0.0), (0.005, thesis_blue[1], thesis_blue[1]), (0.50, ifisc_green[1], ifisc_green[1]), (1.0, thesis_red[1], thesis_red[1])],
                "blue":  [(0.0, 0.0, 0.0), (0.005, thesis_blue[2], thesis_blue[2]), (0.50, ifisc_green[2], ifisc_green[2]), (1.0, thesis_red[2], thesis_red[2])],
            }
            cmap = mcolors.LinearSegmentedColormap("imdb_paper", cdict, N=256)
            cmap.set_under("black")
            cmap.set_bad("black")
            return cmap, mcolors.Normalize(vmin=50.0, vmax=100.0)
        # sMNIST (threshold 10%) and Mackey-Glass (threshold 90%) — exact lga_heatmaps.make_task_cmap
        t = 10.0 if task_key == "smnist" else 90.0
        vmax = 100.0
        cdict = {
            "red":   [(0.0, 0.0, 0.0), (t / (2.0 * vmax), thesis_blue[0], thesis_blue[0]), (t / vmax, ifisc_green[0], ifisc_green[0]), (1.0, thesis_red[0], thesis_red[0])],
            "green": [(0.0, 0.0, 0.0), (t / (2.0 * vmax), thesis_blue[1], thesis_blue[1]), (t / vmax, ifisc_green[1], ifisc_green[1]), (1.0, thesis_red[1], thesis_red[1])],
            "blue":  [(0.0, 0.0, 0.0), (t / (2.0 * vmax), thesis_blue[2], thesis_blue[2]), (t / vmax, ifisc_green[2], ifisc_green[2]), (1.0, thesis_red[2], thesis_red[2])],
        }
        cmap = mcolors.LinearSegmentedColormap(f"{task_key}_paper", cdict, N=256)
        cmap.set_under("black")
        cmap.set_bad("black")
        return cmap, mcolors.Normalize(vmin=0.0, vmax=100.0)

    plot_dir = os.path.join(P7_ROOT, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    task_meta = {
        "imdb": ("IMDb", "Test Accuracy (%)", "figS2_imdb_alpha_regimes_rk4.png"),
        "smnist": ("sMNIST", "Test Accuracy (%)", "figS3_smnist_alpha_regimes_rk4.png"),
        "mg_h1": (r"Mackey–Glass ($H = 1$)", r"Test $R^2$ (%)", "figS4_mg_h1_alpha_regimes_rk4.png"),
        "mg_h25": (r"Mackey–Glass ($H = 25$)", r"Test $R^2$ (%)", "figS5_mg_h25_alpha_regimes_rk4.png"),
    }

    tasks = [args.task] if args.task else list(task_meta.keys())
    for task in tasks:
        title, cbar_label, fname = task_meta[task]
        cmap, norm = _paper_cmap(task)
        cube, counts = load_grid_cube(task)
        total = len(GRID_ALPHAS) * len(GRID_GREAL) * len(GRID_LAM) * len(SEEDS)
        print(f"[PLOT {task}] ok={counts['ok']} div={counts['diverged']} missing={counts['missing']}/{total} (reused_p4={counts['reused_p4']})", flush=True)

        # Match lga_heatmaps.py: diverged runs count as 0.0 when averaging across seeds / slices
        cube_zero = np.where(np.isfinite(cube), cube, 0.0)
        mean_seeds = np.mean(cube_zero, axis=3)       # [n_alpha, n_gr, n_lam]
        mean_lg = np.mean(mean_seeds, axis=0)         # [n_gr, n_lam]
        mean_la = np.mean(mean_seeds, axis=1)         # [n_alpha, n_lam]

        # Mask cells where all 3 seeds diverged in the individual alpha slices so they stay crisp black
        all_div_slice = np.all(~np.isfinite(cube), axis=3)
        slice_disp = np.where(all_div_slice, -1.0, mean_seeds)
        lg_disp = np.where(np.all(~np.isfinite(cube), axis=(0, 3)), -1.0, mean_lg)
        la_disp = np.where(np.all(~np.isfinite(cube), axis=(1, 3)), -1.0, mean_la)

        fig = plt.figure(figsize=(13.2, 7.8), dpi=300)
        fig.suptitle(title + r" — Regime Dependence on Input Drive $\alpha$ ($N = 50$, RK4 $h = 1$, 3 seeds)",
                     fontsize=14, y=0.985)

        # Outer 2-row layout: top has 2 wide panels + 1 shared colorbar; bottom has 4 square panels + 1 shared colorbar
        gs_top = GridSpec(1, 3, width_ratios=[1.0, 1.0, 0.045], left=0.065, right=0.93, top=0.90, bottom=0.51, wspace=0.22)
        gs_bot = GridSpec(1, 5, width_ratios=[1.0, 1.0, 1.0, 1.0, 0.065], left=0.065, right=0.93, top=0.39, bottom=0.08, wspace=0.18)

        lam_ticks = [-1.0, -0.5, 0.0, 0.5, 1.0]
        lam_labels = [r"$-1.0$", r"$-0.5$", r"$0$", r"$0.5$", r"$1.0$"]
        gr_ticks = [-0.2, -0.1, 0.0, 0.1, 0.2]
        gr_labels = [r"$-0.2$", r"$-0.1$", r"$0$", r"$0.1$", r"$0.2$"]

        # (a) Full (lambda, gamma_real) averaged over alpha
        ax_a = fig.add_subplot(gs_top[0, 0])
        im_a = ax_a.imshow(
            lg_disp, origin="lower", aspect="auto", cmap=cmap, norm=norm,
            extent=[-1.05, 1.05, -0.21, 0.21], interpolation="nearest",
        )
        ax_a.axvline(0.0, color="white", lw=1.2, alpha=0.9)
        ax_a.axhline(0.0, color="white", lw=1.2, alpha=0.9)
        ax_a.set_xticks(lam_ticks); ax_a.set_xticklabels(lam_labels)
        ax_a.set_yticks(gr_ticks); ax_a.set_yticklabels(gr_labels)
        ax_a.set_xlabel(r"$\lambda$")
        ax_a.set_ylabel(r"$\gamma_{\mathrm{real}}$")
        ax_a.set_title(r"(a) $(\lambda, \gamma_{\mathrm{real}})$ plane (mean over $\alpha$)", pad=8)

        # (b) (lambda, alpha) averaged over gamma_real
        ax_b = fig.add_subplot(gs_top[0, 1])
        ax_b.imshow(
            la_disp, origin="lower", aspect="auto", cmap=cmap, norm=norm,
            extent=[-1.05, 1.05, -0.5, len(GRID_ALPHAS) - 0.5], interpolation="nearest",
        )
        ax_b.axvline(0.0, color="white", lw=1.2, alpha=0.9)
        ax_b.set_xticks(lam_ticks); ax_b.set_xticklabels(lam_labels)
        ax_b.set_yticks(range(len(GRID_ALPHAS)))
        ax_b.set_yticklabels([f"{a:g}" for a in GRID_ALPHAS])
        ax_b.set_xlabel(r"$\lambda$")
        ax_b.set_ylabel(r"$\alpha$")
        ax_b.set_title(r"(b) $(\lambda, \alpha)$ plane (mean over $\gamma_{\mathrm{real}}$)", pad=8)

        cax_top = fig.add_subplot(gs_top[0, 2])
        cb_top = fig.colorbar(im_a, cax=cax_top)
        cb_top.set_label(cbar_label, labelpad=8)

        # (c)-(f) Individual alpha slices
        labels = ["(c)", "(d)", "(e)", "(f)"]
        im_bot = None
        for ia, alpha in enumerate(GRID_ALPHAS):
            ax = fig.add_subplot(gs_bot[0, ia])
            im_bot = ax.imshow(
                slice_disp[ia], origin="lower", aspect="auto", cmap=cmap, norm=norm,
                extent=[-1.05, 1.05, -0.21, 0.21], interpolation="nearest",
            )
            ax.axvline(0.0, color="white", lw=1.0, alpha=0.9)
            ax.axhline(0.0, color="white", lw=1.0, alpha=0.9)
            ax.set_xticks([-1.0, 0.0, 1.0])
            ax.set_xticklabels([r"$-1$", r"$0$", r"$1$"])
            ax.set_yticks(gr_ticks)
            if ia == 0:
                ax.set_yticklabels(gr_labels)
                ax.set_ylabel(r"$\gamma_{\mathrm{real}}$")
            else:
                ax.set_yticklabels([])
            ax.set_xlabel(r"$\lambda$")
            ax.set_title(f"{labels[ia]} " + rf"$\alpha = {alpha:g}$", pad=6)

        cax_bot = fig.add_subplot(gs_bot[0, 4])
        cb_bot = fig.colorbar(im_bot, cax=cax_bot)
        cb_bot.set_label(cbar_label, labelpad=8)

        out_png = os.path.join(plot_dir, fname)
        fig.savefig(out_png, dpi=300, bbox_inches="tight", transparent=True)
        plt.close(fig)
        print(f"  -> saved {out_png}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["imdb", "smnist", "mg_h1", "mg_h25"], default=None)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()

    if args.plot:
        cmd_plot(args)
    else:
        if not args.task:
            p.error("--task is required unless --plot is set")
        cmd_run(args)


if __name__ == "__main__":
    main()
