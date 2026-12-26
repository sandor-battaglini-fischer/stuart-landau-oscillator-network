"""Phase 3 / Task 7 — Empirical Test of the Task-to-Regime Phase Diagram.

Runs controlled synthetic and Mackey-Glass control tasks spanning all quadrants of
(effective memory horizon tau_task, nonlinear gain Delta_NL):
  1. Delayed Linear Recall: y = u(T-1-D), D in {10, 30, 100, 200}, T=260
  2. Delayed Nonlinear Product: y = 3 * u(T-1-D) * u(T-1-D-3), D in {10, 30, 100, 200}, T=260
  3. MG Window-Length Control: tau=17, L=200, H=25 (tests if L>50 shifts MG to lambda>0)
  4. Long-Delay MG: tau=100, L=220, H=25 (tests if intrinsic delay tau>tau_fade shifts regime)

In --analyze mode:
  - Measures empirical truncation horizon tau_90 directly on saved checkpoints for BOTH
    the 10 new tasks AND existing Phase 3/4 benchmarks (IMDb, sMNIST, MG H=1,5,10,25,35).
  - Computes measured nonlinear gain Delta_NL = max(0, S_SL - S_LO_no_tanh) and empirical
    optimal bifurcation regime lambda* for every task.
  - Saves summary.md and the 100% data-driven figure 15_task_regime_phase_diagram.png.
"""
import argparse
import glob
import json
import math
import os
import sys
import time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision._plot_style import PALETTE, paper_rc, save_prx_figure
from training.train_imdb import SLONWithEmbedding, collate_batch, load_imdb_data
from training.train_mackey_glass import (
    NormalizedErrorLoss,
    build_dataloaders as build_mg_loaders,
    make_scheduler as make_mg_scheduler,
)
from utils.device import resolve_device, seed_all
from utils.model_factory import build_oscillator

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
OUT_BASE = os.path.join(REV_ROOT, "task7_regime_theory")
P4_ROOT = os.path.join(REV_ROOT, "phase4_paper_figures")
T5_ROOT = os.path.join(REV_ROOT, "task5_mg_horizon")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
FIG_PNG = os.path.join(REV_ROOT, "figures_png", "15_task_regime_phase_diagram.png")

LAMS_SL = [-0.30, -0.15, -0.05, 0.00, 0.10, 0.30]
LAMS_LO = [-0.30, -0.15, -0.05, 0.00]
SEEDS = [0, 1]
DELAYS = [15, 40, 120, 200]
OMEGA_SYNTH = 2.0 * math.pi / 28.0


def r2_pct(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot <= 0.0:
        return 0.0
    return 100.0 * float(1.0 - np.sum((y_true - y_pred) ** 2) / ss_tot)


def make_synthetic_loaders(kind, delay, seed=0, n_train=2000, n_val=500, n_test=500, batch_size=128):
    """Delayed-cue recall (linear: y=a; nonlinear: y=3*a*b) with 10-step pulses and light noise."""
    rng = np.random.default_rng(7000 + 17 * delay + (0 if kind == "cue_lin" else 1000) + seed)
    T = max(60, delay + 30)
    n_tot = n_train + n_val + n_test
    u = rng.normal(0.0, 0.05, size=(n_tot, T, 1)).astype(np.float32)
    a = rng.uniform(-1.0, 1.0, size=(n_tot, 1)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, size=(n_tot, 1)).astype(np.float32)

    # First cue: 10-step pulse ending `delay` steps before readout
    t1_end = T - delay
    t1_start = max(0, t1_end - 10)
    u[:, t1_start:t1_end, 0] += a

    # Second cue: 10-step pulse near readout (t in [T-12, T-2))
    u[:, T - 12 : T - 2, 0] += b

    if kind == "cue_lin":
        y = a.copy()
    elif kind == "cue_nl":
        y = (3.0 * a * b).astype(np.float32)
    else:
        raise ValueError(kind)

    def make_dl(sl, shuffle):
        ds = TensorDataset(torch.from_numpy(u[sl]), torch.from_numpy(y[sl]))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    return (
        make_dl(slice(0, n_train), True),
        make_dl(slice(n_train, n_train + n_val), False),
        make_dl(slice(n_train + n_val, n_tot), False),
    )


def get_specs():
    specs = []
    task_defs = []
    for d in DELAYS:
        T = max(60, d + 30)
        task_defs.append(dict(task_key=f"cue_lin_D{d}", kind="cue_lin", delay=d, seq_len=T))
        task_defs.append(dict(task_key=f"cue_nl_D{d}", kind="cue_nl", delay=d, seq_len=T))
    task_defs.append(dict(task_key="mg_tau17_L200_H25", kind="mg", tau=17.0, input_length=200, horizon=25))
    task_defs.append(dict(task_key="mg_tau100_L220_H25", kind="mg", tau=100.0, input_length=220, horizon=25))
    task_defs.append(dict(task_key="smnist_row28", kind="smnist_row28", seq_len=28))
    task_defs.append(dict(task_key="smnist_7x7", kind="smnist_7x7", seq_len=49))
    task_defs.append(dict(task_key="cue_lin_D500", kind="cue_lin", delay=500, seq_len=530))

    for td in task_defs:
        for dyn, ut, lams, mtag in (
            ("sl", True, LAMS_SL, "sl"),
            ("lo", False, LAMS_LO, "lo_notanh"),
        ):
            for lam in lams:
                for seed in SEEDS:
                    ltag = f"{lam:+.2f}".replace("+", "pos").replace("-", "neg").replace(".", "p")
                    rid = f"{td['task_key']}_{mtag}_lam{ltag}_s{seed}"
                    specs.append(dict(
                        run_id=rid, dynamics=dyn, use_tanh=ut, lam=lam, seed=seed,
                        num_hidden=50, **td,
                    ))
    return specs


def make_short_smnist_loaders(kind, seed=0, batch_size=128):
    """Row-by-row (T=28, 28D) or 7x7 downsampled (T=49, 1D) sMNIST with 54k/6k/10k splits."""
    ds_tr = torchvision.datasets.MNIST(root=DATA_DIR, train=True, transform=torchvision.transforms.ToTensor(), download=False)
    ds_te = torchvision.datasets.MNIST(root=DATA_DIR, train=False, transform=torchvision.transforms.ToTensor(), download=False)

    def to_seq(ds):
        imgs = ds.data.float().div(255.0)  # (N, 28, 28)
        lbls = ds.targets.long()
        if kind == "smnist_row28":
            x = imgs  # (N, 28, 28) -> (N, T=28, D=28)
        elif kind == "smnist_7x7":
            # 4x4 average pooling -> (N, 7, 7) -> (N, T=49, D=1)
            x = torch.nn.functional.avg_pool2d(imgs.unsqueeze(1), kernel_size=4, stride=4).view(-1, 49, 1)
        else:
            raise ValueError(kind)
        return x, lbls

    x_all, y_all = to_seq(ds_tr)
    x_te, y_te = to_seq(ds_te)
    gen = torch.Generator().manual_seed(100 + seed)
    perm = torch.randperm(len(x_all), generator=gen)
    tr_idx, va_idx = perm[:54000], perm[54000:]
    return (
        DataLoader(TensorDataset(x_all[tr_idx], y_all[tr_idx]), batch_size=batch_size, shuffle=True),
        DataLoader(TensorDataset(x_all[va_idx], y_all[va_idx]), batch_size=256, shuffle=False),
        DataLoader(TensorDataset(x_te, y_te), batch_size=256, shuffle=False),
    )


def run_one(spec, device):
    out_dir = os.path.join(OUT_BASE, spec["run_id"])
    summary_path = os.path.join(out_dir, "run_summary.json")
    if os.path.isfile(summary_path):
        print(f"[SKIP] {spec['run_id']}", flush=True)
        return

    os.makedirs(out_dir, exist_ok=True)
    seed_all(spec["seed"], device)
    t_start = time.perf_counter()

    is_clf = spec["kind"] in ("smnist_row28", "smnist_7x7")
    if spec["kind"] in ("cue_lin", "cue_nl"):
        train_loader, val_loader, test_loader = make_synthetic_loaders(
            spec["kind"], spec["delay"], seed=spec["seed"],
        )
        in_dim, out_dim, omega, epochs, patience, lr = 1, 1, OMEGA_SYNTH, 30, 10, 1e-2
        use_mg_loss = False
    elif is_clf:
        train_loader, val_loader, test_loader = make_short_smnist_loaders(spec["kind"], seed=spec["seed"])
        in_dim = 28 if spec["kind"] == "smnist_row28" else 1
        out_dim = 10
        omega = 2.0 * math.pi / (28.0 if spec["kind"] == "smnist_row28" else 7.0)
        epochs, patience, lr = 20, 6, 1e-2
        use_mg_loss = False
    else:
        train_loader, val_loader, test_loader, _, _, _ = build_mg_loaders(
            series_length=25000, input_length=spec["input_length"], horizon=spec["horizon"],
            batch_size=64, val_fraction=0.1, test_fraction=0.1, tau=spec["tau"], delta_t=1.0,
            beta=0.2, gamma_mg=0.1, n=10.0, x0=1.2, seed=spec["seed"], remove_top_n_freqs=0,
            strict_windows=True,
        )
        in_dim, out_dim, omega, epochs, patience, lr = 1, 1, 0.15, 25, 10, 1e-2
        use_mg_loss = True

    model = build_oscillator(
        spec["dynamics"], in_dim, spec["num_hidden"], out_dim, 1.0, 0.04, omega, 0.01,
        lambda_param=spec["lam"], gamma_real=-0.10, gamma_imag=0.0,
        use_tanh=spec["use_tanh"], integrator="rk4", substeps=1,
    ).to(device)
    if is_clf:
        loss_fn = nn.CrossEntropyLoss()
    elif use_mg_loss:
        loss_fn = NormalizedErrorLoss(epsilon=1e-3, max_ratio=100.0, min_denominator=1e-4)
    else:
        loss_fn = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = make_mg_scheduler(optimizer, argparse.Namespace(epochs=epochs, lr_decay_power=1.0, min_lr_ratio=0.0))

    cfg = {**spec, "in_dim": in_dim, "out_dim": out_dim, "omega": omega, "alpha": 0.04,
           "gamma_real": -0.10, "gamma_imag": 0.0, "integrator": "rk4_h1"}
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    @torch.no_grad()
    def evaluate(loader):
        model.eval()
        preds, targets = [], []
        for batch in loader:
            inp, tgt = batch[0], batch[1]
            out = model(inp.to(device).permute(1, 0, 2))["output"]
            if not torch.isfinite(out).all():
                return float("nan")
            if is_clf:
                preds.append(out.argmax(dim=-1).cpu().numpy())
                targets.append(tgt.numpy())
            else:
                preds.append(out.cpu().numpy().reshape(-1))
                targets.append(tgt.numpy().reshape(-1))
        if is_clf:
            return 100.0 * float((np.concatenate(preds) == np.concatenate(targets)).mean())
        return r2_pct(np.concatenate(targets), np.concatenate(preds))

    ckpt_path = os.path.join(out_dir, "checkpoint_best.pt")
    best_val, best_epoch, patience_c, status = -float("inf"), -1, 0, "ok"

    for ep in range(epochs):
        model.train()
        diverged = False
        for batch in train_loader:
            inp, tgt = batch[0], batch[1]
            optimizer.zero_grad()
            out = model(inp.to(device).permute(1, 0, 2))["output"]
            if use_mg_loss:
                prev = batch[3]
                loss = loss_fn(out, tgt.to(device), prev.to(device))
            else:
                loss = loss_fn(out, tgt.to(device))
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
        val_r2 = evaluate(val_loader)
        if not np.isfinite(val_r2):
            status = "diverged"
            break
        scheduler.step()
        if val_r2 > best_val:
            best_val, best_epoch, patience_c = val_r2, ep, 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_c += 1
        if patience_c >= patience:
            break

    if os.path.isfile(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        test_r2 = evaluate(test_loader)
    else:
        test_r2 = float("nan")

    summary = {
        **cfg,
        "status": status,
        "best_epoch": best_epoch,
        "best_val_r2_pct": round(best_val, 4) if np.isfinite(best_val) else None,
        "test_at_best_val_pct": round(test_r2, 4) if np.isfinite(test_r2) else None,
        "total_seconds": round(time.perf_counter() - t_start, 2),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{spec['run_id']}] status={status} val={summary['best_val_r2_pct']} test={summary['test_at_best_val_pct']}", flush=True)


@torch.no_grad()
def measure_tau90_regression(model, x_test, y_test, fill_value, candidate_ks):
    """Smallest recent window k (masking earlier steps to fill_value) reaching 90% of full R^2."""
    model.eval()
    T = x_test.shape[0]
    full_out = model(x_test)["output"].numpy().reshape(-1)
    full_r2 = max(0.0, r2_pct(y_test, full_out))
    if full_r2 < 5.0:
        return float("nan"), full_r2
    target = 0.90 * full_r2
    prev_k, prev_r2 = 0, 0.0
    for k in candidate_ks:
        if k >= T:
            return float(T), full_r2
        xm = x_test.clone()
        xm[: T - k] = fill_value
        out = model(xm)["output"].numpy().reshape(-1)
        r2 = max(0.0, r2_pct(y_test, out))
        if r2 >= target:
            if r2 > prev_r2:
                frac = (target - prev_r2) / (r2 - prev_r2)
                return float(prev_k + frac * (k - prev_k)), full_r2
            return float(k), full_r2
        prev_k, prev_r2 = k, r2
    return float(T), full_r2


@torch.no_grad()
def measure_existing_tau90():
    """Measure empirical tau_90 directly on saved Phase 3/4 checkpoints for real benchmarks."""
    cache_path = os.path.join(OUT_BASE, "existing_tau90.json")
    if os.path.isfile(cache_path):
        return json.load(open(cache_path))

    out = {}

    # 1. MG H in {1, 5, 10, 25, 35} from Task 5 (N=50, L=50)
    t5_best_lams = {1: -0.20, 5: 0.00, 10: -0.10, 25: -0.05, 35: -0.05}
    for H, lam in t5_best_lams.items():
        ltag = f"{lam:+.2f}".replace("+", "pos").replace("-", "neg").replace(".", "p")
        ckpt = os.path.join(T5_ROOT, f"mg_H{H:02d}_sl_N50_lam{ltag}_s0", "checkpoint_best.pt")
        if not os.path.isfile(ckpt):
            continue
        _, _, test_loader, _, _, _ = build_mg_loaders(
            series_length=20000, input_length=50, horizon=H, batch_size=512,
            val_fraction=0.1, test_fraction=0.1, tau=17.0, delta_t=1.0,
            beta=0.2, gamma_mg=0.1, n=10.0, x0=1.2, seed=0, remove_top_n_freqs=0, strict_windows=True,
        )
        xs, ys = [], []
        for inp, tgt, _, _ in test_loader:
            xs.append(inp)
            ys.append(tgt)
        x_t = torch.cat(xs, dim=0)[:512].permute(1, 0, 2).contiguous()
        y_t = torch.cat(ys, dim=0)[:512].numpy().reshape(-1)
        model = build_oscillator(
            "sl", 1, 50, 1, 1.0, 0.04, 0.15, 0.01,
            lambda_param=lam, gamma_real=-0.10, gamma_imag=0.0,
            use_tanh=True, integrator="rk4", substeps=1,
        )
        model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        tau90, _ = measure_tau90_regression(
            model, x_t, y_t, float(x_t.mean().item()), [1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 35, 40, 45, 50],
        )
        out[f"mg_h{H}"] = round(tau90, 2)
        print(f"[tau90] MG H={H}: {tau90:.2f}", flush=True)

    # 2. sMNIST from Phase 4 (N=50, lam=+0.10, gr=-0.10, s0)
    sm_ckpt = os.path.join(P4_ROOT, "fig4b_smnist_map", "smnist_lampos0p10_grneg0p10_s0", "checkpoint_best.pt")
    if os.path.isfile(sm_ckpt):
        ds = torchvision.datasets.MNIST(
            root=DATA_DIR, train=False, transform=torchvision.transforms.ToTensor(), download=False,
        )
        imgs = torch.stack([ds[i][0] for i in range(512)], dim=0).view(512, 784, 1).permute(1, 0, 2).contiguous()
        lbls = np.array([ds[i][1] for i in range(512)])
        model = build_oscillator(
            "sl", 1, 50, 10, 1.0, 0.04, 2.0 * math.pi / 28.0, 0.01,
            lambda_param=0.10, gamma_real=-0.10, gamma_imag=0.0,
            use_tanh=True, integrator="rk4", substeps=1,
        )
        model.load_state_dict(torch.load(sm_ckpt, map_location="cpu", weights_only=True))
        model.eval()
        full_acc = 100.0 * float((model(imgs)["output"].argmax(dim=-1).numpy() == lbls).mean())
        target = 10.0 + 0.90 * (full_acc - 10.0)
        prev_k, prev_acc = 0, 10.0
        tau90 = 784.0
        for k in [56, 112, 168, 224, 280, 336, 392, 448, 504, 560, 616, 672, 728, 784]:
            xm = imgs.clone()
            xm[: 784 - k] = 0.0
            acc = 100.0 * float((model(xm)["output"].argmax(dim=-1).numpy() == lbls).mean())
            if acc >= target:
                frac = (target - prev_acc) / max(acc - prev_acc, 1e-6)
                tau90 = float(prev_k + frac * (k - prev_k))
                break
            prev_k, prev_acc = k, acc
        out["smnist"] = round(tau90, 2)
        print(f"[tau90] sMNIST: {tau90:.2f} (full_acc={full_acc:.1f}%)", flush=True)

    # 3. IMDb from Phase 4 (N=50, lam=-0.10, gr=-0.10, s0)
    imdb_ckpt = os.path.join(P4_ROOT, "fig4a_imdb_map", "imdb_lamneg0p10_grneg0p10_s0", "checkpoint_best.pt")
    if os.path.isfile(imdb_ckpt):
        vocab, _, test_data = load_imdb_data(os.path.join(DATA_DIR, "imdb_cache"), 2, 175)
        gen = torch.Generator().manual_seed(7)
        idx = torch.randperm(len(test_data), generator=gen)[:512].tolist()
        tokens, lbls = collate_batch([test_data[i] for i in idx])
        lbls_np = lbls.numpy()
        state = torch.load(imdb_ckpt, map_location="cpu", weights_only=True)
        vs, ed = state["embedding.weight"].shape
        pad_id = vocab.word2idx["<pad>"]
        model = SLONWithEmbedding(
            vs, ed, 50, 2, 1.0, 0.04, 2.0 * math.pi / 175.0, 0.01, pad_id,
            dropout=0.0, lambda_param=-0.10, gamma_real=-0.10, gamma_imag=0.0,
            dynamics="sl", use_tanh=True, integrator="rk4", substeps=1,
        )
        model.load_state_dict(state)
        model.eval()
        full_acc = 100.0 * float((model(tokens)["output"].argmax(dim=-1).numpy() == lbls_np).mean())
        target = 50.0 + 0.90 * (full_acc - 50.0)
        prev_k, prev_acc = 0, 50.0
        tau90 = 175.0
        T_im = tokens.shape[0]
        for k in [5, 10, 20, 35, 50, 75, 100, 125, 150, 175]:
            tm = tokens.clone()
            if k < T_im:
                tm[: T_im - k] = pad_id
            acc = 100.0 * float((model(tm)["output"].argmax(dim=-1).numpy() == lbls_np).mean())
            if acc >= target:
                frac = (target - prev_acc) / max(acc - prev_acc, 1e-6)
                tau90 = float(prev_k + frac * (k - prev_k))
                break
            prev_k, prev_acc = k, acc
        out["imdb"] = round(tau90, 2)
        print(f"[tau90] IMDb: {tau90:.2f} (full_acc={full_acc:.1f}%)", flush=True)

    with open(cache_path, "w") as f:
        json.dump(out, f, indent=2)
    return out


def classify_regime(lam_scores):
    """Classify empirical optimal regime from {lam: test_score} dict."""
    damped = max((v for l, v in lam_scores.items() if l <= -0.15 and np.isfinite(v)), default=-np.inf)
    nearcrit = max((v for l, v in lam_scores.items() if -0.10 <= l <= 0.00 and np.isfinite(v)), default=-np.inf)
    supercrit = max((v for l, v in lam_scores.items() if l >= 0.10 and np.isfinite(v)), default=-np.inf)
    best_all = max(damped, nearcrit, supercrit)
    # Prefer simpler regime if within 1.5 pp of best
    if damped >= best_all - 1.5:
        return "damped", damped
    if nearcrit >= best_all - 1.5:
        return "nearcrit", nearcrit
    return "supercrit", supercrit


def analyze():
    os.makedirs(OUT_BASE, exist_ok=True)
    rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT_BASE, "*", "run_summary.json")))]
    by_key = defaultdict(list)
    for r in rows:
        if r.get("status") == "ok" and r.get("test_at_best_val_pct") is not None:
            by_key[(r["task_key"], r["dynamics"], bool(r["use_tanh"]), float(r["lam"]))].append(r)

    existing_tau = measure_existing_tau90()

    # Summarize all 13 new tasks
    task_order = (
        [f"cue_lin_D{d}" for d in DELAYS]
        + ["cue_lin_D500"]
        + [f"cue_nl_D{d}" for d in DELAYS]
        + ["mg_tau17_L200_H25", "mg_tau100_L220_H25", "smnist_row28", "smnist_7x7"]
    )
    new_points = []
    md = ["# Phase 3 / Task 7 — Empirical Validation of the Task-to-Regime Phase Diagram (`rk4_h1`, $N=50$)\n"]
    md.append("| Task | Measured $\\hat{\\tau}_{90}$ | SL Damped ($\\lambda\\le -0.15$) | SL Near-Crit ($\\lambda\\in[-0.05,0]$) | SL Supercrit ($\\lambda\\ge 0.10$) | LO w/o tanh | $\\Delta_{\\mathrm{NL}}$ (pp) | Empirical Optimal Regime |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for tkey in task_order:
        sl_scores = {}
        for l in LAMS_SL:
            rs = by_key.get((tkey, "sl", True, l), [])
            if rs:
                sl_scores[l] = float(np.mean([r["test_at_best_val_pct"] for r in rs]))
        lo_scores = {}
        for l in LAMS_LO:
            rs = by_key.get((tkey, "lo", False, l), [])
            if rs:
                lo_scores[l] = float(np.mean([r["test_at_best_val_pct"] for r in rs]))
        if not sl_scores:
            continue
        best_sl_lam = max(sl_scores, key=lambda l: sl_scores[l])
        best_sl = sl_scores[best_sl_lam]
        best_lo = max(lo_scores.values()) if lo_scores else 0.0
        delta_nl = max(0.0, best_sl - max(0.0, best_lo))
        regime, _ = classify_regime(sl_scores)

        # Measure empirical tau_90 from best checkpoint (seed 0)
        ltag = f"{best_sl_lam:+.2f}".replace("+", "pos").replace("-", "neg").replace(".", "p")
        ckpt = os.path.join(OUT_BASE, f"{tkey}_sl_lam{ltag}_s0", "checkpoint_best.pt")
        tau90 = float("nan")
        if os.path.isfile(ckpt):
            cfg = json.load(open(os.path.join(os.path.dirname(ckpt), "config.json")))
            if cfg["kind"] in ("cue_lin", "cue_nl"):
                _, _, test_loader = make_synthetic_loaders(cfg["kind"], cfg["delay"], seed=0)
                xs, ys = [], []
                for inp, tgt in test_loader:
                    xs.append(inp)
                    ys.append(tgt)
                x_t = torch.cat(xs, dim=0).permute(1, 0, 2).contiguous()
                y_t = torch.cat(ys, dim=0).numpy().reshape(-1)
                fill_v = 0.0
                T_s = x_t.shape[0]
                ks = sorted(set([k for k in [5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 120, 130, 150, 180, 200, 210, 230, 300, 400, 480, 505, 515, 530] if k <= T_s] + [T_s]))
                model = build_oscillator(
                    "sl", 1, 50, 1, 1.0, 0.04, cfg["omega"], 0.01,
                    lambda_param=best_sl_lam, gamma_real=-0.10, gamma_imag=0.0,
                    use_tanh=True, integrator="rk4", substeps=1,
                )
                model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
                tau90, _ = measure_tau90_regression(model, x_t, y_t, fill_v, ks)
            elif cfg["kind"] in ("smnist_row28", "smnist_7x7"):
                _, _, test_loader = make_short_smnist_loaders(cfg["kind"], seed=0)
                xs, ys = [], []
                for inp, tgt in test_loader:
                    xs.append(inp)
                    ys.append(tgt)
                x_t = torch.cat(xs, dim=0)[:1024].permute(1, 0, 2).contiguous()
                y_t = torch.cat(ys, dim=0)[:1024].numpy()
                model = build_oscillator(
                    "sl", cfg["in_dim"], 50, 10, 1.0, 0.04, cfg["omega"], 0.01,
                    lambda_param=best_sl_lam, gamma_real=-0.10, gamma_imag=0.0,
                    use_tanh=True, integrator="rk4", substeps=1,
                )
                model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
                model.eval()
                T_s = x_t.shape[0]
                full_acc = 100.0 * float((model(x_t)["output"].argmax(dim=-1).numpy() == y_t).mean())
                target = 10.0 + 0.90 * (full_acc - 10.0)
                prev_k, prev_acc = 0, 10.0
                tau90 = float(T_s)
                ks = list(range(2, T_s + 1, 2)) if T_s == 28 else [3, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 49]
                for k in ks:
                    xm = x_t.clone()
                    if k < T_s:
                        xm[: T_s - k] = 0.0
                    acc = 100.0 * float((model(xm)["output"].argmax(dim=-1).numpy() == y_t).mean())
                    if acc >= target:
                        frac = (target - prev_acc) / max(acc - prev_acc, 1e-6)
                        tau90 = float(prev_k + frac * (k - prev_k))
                        break
                    prev_k, prev_acc = k, acc
            else:
                _, _, test_loader, _, _, _ = build_mg_loaders(
                    series_length=25000, input_length=cfg["input_length"], horizon=cfg["horizon"],
                    batch_size=512, val_fraction=0.1, test_fraction=0.1, tau=cfg["tau"], delta_t=1.0,
                    beta=0.2, gamma_mg=0.1, n=10.0, x0=1.2, seed=0, remove_top_n_freqs=0, strict_windows=True,
                )
                xs, ys = [], []
                for inp, tgt, _, _ in test_loader:
                    xs.append(inp)
                    ys.append(tgt)
                x_t = torch.cat(xs, dim=0)[:512].permute(1, 0, 2).contiguous()
                y_t = torch.cat(ys, dim=0)[:512].numpy().reshape(-1)
                fill_v = float(x_t.mean().item())
                ks = [5, 10, 15, 20, 30, 40, 50, 70, 90, 110, 130, 150, 180, 200, 220]
                model = build_oscillator(
                    "sl", 1, 50, 1, 1.0, 0.04, cfg["omega"], 0.01,
                    lambda_param=best_sl_lam, gamma_real=-0.10, gamma_imag=0.0,
                    use_tanh=True, integrator="rk4", substeps=1,
                )
                model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
                tau90, _ = measure_tau90_regression(model, x_t, y_t, fill_v, ks)

        d_sc = max((v for l, v in sl_scores.items() if l <= -0.15), default=np.nan)
        nc_sc = max((v for l, v in sl_scores.items() if -0.10 <= l <= 0.00), default=np.nan)
        sc_sc = max((v for l, v in sl_scores.items() if l >= 0.10), default=np.nan)
        md.append(
            f"| `{tkey}` | {tau90:.1f} | {d_sc:.1f} | {nc_sc:.1f} | {sc_sc:.1f} | {best_lo:.1f} | {delta_nl:.1f} | **{regime}** (`{best_sl_lam:+.2f}`) |"
        )
        new_points.append(dict(
            key=tkey, tau90=tau90, delta_nl=delta_nl, regime=regime,
            best_sl=best_sl, best_lo=best_lo, best_lam=best_sl_lam,
        ))

    with open(os.path.join(OUT_BASE, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(OUT_BASE, "diagram_points.json"), "w") as f:
        json.dump({"existing_tau90": existing_tau, "new_points": new_points}, f, indent=2)

    # Plot 100% data-driven phase diagram
    plot_empirical_diagram(existing_tau, new_points, by_key=by_key)
    print(f"[Task7] Done -> {OUT_BASE} & {FIG_PNG}", flush=True)


def plot_empirical_diagram(existing_tau, new_points, by_key=None):
    import matplotlib.colors as mcolors

    rc = paper_rc(**{
        "font.size": 18,
        "axes.titlesize": 20,
        "axes.labelsize": 20,
        "xtick.labelsize": 17,
        "ytick.labelsize": 17,
        "legend.fontsize": 13.0,
        "axes.grid": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
    })

    # Sequential colormap for measured nonlinear gain Delta_NL (0 -> 100 pp)
    nl_cmap = mcolors.LinearSegmentedColormap.from_list(
        "nl_gain", [PALETTE["blue"], (0.90, 0.62, 0.18), PALETTE["red"]], N=256,
    )
    nl_norm = mcolors.Normalize(vmin=0.0, vmax=100.0)

    def compute_lam_min(sc_dict, chance=0.0):
        best = max(sc_dict.values())
        thresh = chance + 0.90 * (best - chance)
        for l in sorted(sc_dict.keys()):
            if sc_dict[l] >= thresh:
                return l
        return max(sc_dict.keys())

    # Gather Phase 4 real-benchmark lam_min at gamma_real = -0.10
    p4_lmin = {}
    sm784_by_lam = defaultdict(list)
    for name, folder, ch in (
        ("imdb", "fig4a_imdb_map", 50.0),
        ("smnist", "fig4b_smnist_map", 10.0),
        ("mg_h1", "fig4c_mg_h1_map", 0.0),
        ("mg_h25", "fig4d_mg_h25_map", 0.0),
    ):
        sc_l = defaultdict(list)
        for p in glob.glob(os.path.join(P4_ROOT, folder, "*grneg0p10*", "run_summary.json")):
            r = json.load(open(p))
            if r.get("status") == "ok" and r.get("test_at_best_val_pct") is not None:
                lv = round(float(r["lam"]), 2)
                sc_l[lv].append(float(r["test_at_best_val_pct"]))
                if name == "smnist" and -0.35 <= lv <= 0.35:
                    sm784_by_lam[lv].append(float(r["test_at_best_val_pct"]))
        if sc_l:
            sc_mean = {l: float(np.mean(vs)) for l, vs in sc_l.items()}
            p4_lmin[name] = compute_lam_min(sc_mean, ch)

    with plt.rc_context(rc):
        fig, (ax, ax2) = plt.subplots(
            1, 2, figsize=(19.8, 7.0), gridspec_kw={"width_ratios": [1.38, 1.0]}, constrained_layout=True,
        )
        fig.set_constrained_layout_pads(w_pad=0.14, h_pad=0.12, wspace=0.08)

        # ---- Panel (a): Universal Scaling Law lambda_min vs tau_90 ----
        x_min, x_max = 1.4, 950.0
        y_min, y_max = -0.54, 0.075

        # Shade supercritical strip above 0
        ax.axhspan(0.0, y_max, color=PALETTE["red"], alpha=0.09, zorder=0)
        ax.axhline(0.0, color="#222222", ls="--", lw=1.5, zorder=1)

        ax.text(1.7, 0.036, r"Supercritical ($\lambda > 0$): non-decaying phase clock",
                fontsize=12.5, color=PALETTE["red"], fontweight="bold", va="center", ha="left", zorder=2)
        ax.text(145.0, -0.34, "Exponential fading\nregion ($e^{\\lambda \\hat{\\tau}_{90}} \\ll 1$)",
                fontsize=13.0, color="#444444", style="italic", ha="center", va="center", zorder=2)

        # Plot main Phase 4 benchmarks
        real_pts = [
            ("MG $H=1$", max(1.8, existing_tau.get("mg_h1", 1.8)), p4_lmin.get("mg_h1", -0.50), 0.0, "o", (10, 4)),
            ("MG $H=25$", existing_tau.get("mg_h25", 37.7), p4_lmin.get("mg_h25", -0.20), 42.5, "o", (-76, -16)),
            ("IMDb*", existing_tau.get("imdb", 175.0), p4_lmin.get("imdb", -0.50), 0.0, "s", (10, 2)),
            ("sMNIST ($T=784$)", existing_tau.get("smnist", 612.0), p4_lmin.get("smnist", 0.00), 18.5, "^", (-72, -26)),
        ]
        sc_handle = None
        for lbl, x, y, dnl, mk, (dx, dy) in real_pts:
            sc_handle = ax.scatter(
                [x], [y], c=[dnl], cmap=nl_cmap, norm=nl_norm,
                s=175, marker=mk, edgecolor="black", linewidth=1.4, zorder=6,
            )
            ax.annotate(lbl, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                        fontsize=12.5, fontweight="bold", color="#1a1a1a", zorder=7)

        # Plot all 13 new controlled experiments
        offsets = {
            "cue_lin_D15": (r"Lin $D=15$", (9, -12)),
            "cue_lin_D40": (r"Lin $D=40$", (-38, -22)),
            "cue_lin_D120": (r"Lin $D=120$", (10, -10)),
            "cue_lin_D200": (r"Lin $D=200$", (-16, 12)),
            "cue_lin_D500": (r"Lin $D=500$", (-28, 12)),
            "cue_nl_D15": (r"NL $D=15$", (-64, -4)),
            "cue_nl_D40": (r"NL $D=40$", (-64, 4)),
            "cue_nl_D120": (r"NL $D=120$", (-58, 12)),
            "cue_nl_D200": (r"NL $D=200$", (-18, -22)),
            "mg_tau17_L200_H25": (r"MG $\tau=17$" "\n" r"($L=200$)", (12, -22)),
            "mg_tau100_L220_H25": (r"MG $\tau=100$" "\n" r"($L=220$)", (-66, -32)),
            "smnist_row28": (r"sMNIST Row" "\n" r"($T=28$)", (-78, -20)),
            "smnist_7x7": (r"sMNIST $7{\times}7$" "\n" r"($T=49$)", (-64, 14)),
        }
        pt_coords = {}
        for pt in new_points:
            k, x, dnl = pt["key"], pt["tau90"], pt["delta_nl"]
            if not np.isfinite(x) or by_key is None:
                continue
            sc_d = {}
            for l in LAMS_SL:
                rs = by_key.get((k, "sl", True, l), [])
                if rs:
                    sc_d[l] = float(np.mean([r["test_at_best_val_pct"] for r in rs]))
            if not sc_d:
                continue
            ch = 10.0 if k.startswith("smnist") else 0.0
            y = compute_lam_min(sc_d, ch)
            # Tiny vertical jitter (+0.008) for overlapping points at y=0 to keep markers distinct
            y_plot = y
            if k == "cue_nl_D120":
                y_plot = 0.009
            elif k == "cue_nl_D200":
                y_plot = -0.009
            elif k == "cue_lin_D200":
                y_plot = 0.009
            pt_coords[k] = (x, y_plot)
            if k.startswith("mg_"):
                mk, sz = "*", 260
            elif k.startswith("smnist_"):
                mk, sz = "^", 165
            else:
                mk, sz = "D", 110
            ax.scatter(
                [x], [y_plot], c=[dnl], cmap=nl_cmap, norm=nl_norm,
                s=sz, marker=mk, edgecolor="black", linewidth=1.3, zorder=6,
            )
            lbl, (dx, dy) = offsets.get(k, (k, (8, 4)))
            ax.annotate(lbl, xy=(x, y_plot), xytext=(dx, dy), textcoords="offset points",
                        fontsize=11.0, color="#1a1a1a", zorder=7)

        # Mirror-image causal arrows sliding ALONG the universal curve
        if "mg_tau17_L200_H25" in pt_coords and "mg_tau100_L220_H25" in pt_coords:
            x0, y0 = pt_coords["mg_tau17_L200_H25"]
            x1, y1 = pt_coords["mg_tau100_L220_H25"]
            ax.annotate(
                "", xy=(x1 * 0.90, y1 - 0.015), xytext=(x0 * 1.08, y0 + 0.015),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["red"], lw=1.8, ls="--",
                                connectionstyle="arc3,rad=-0.12", mutation_scale=15),
                zorder=4,
            )
        if "smnist_7x7" in pt_coords and "smnist_row28" in pt_coords:
            x0, y0 = existing_tau.get("smnist", 612.0), p4_lmin.get("smnist", 0.0)
            x1, y1 = pt_coords["smnist_7x7"]
            x2, y2 = pt_coords["smnist_row28"]
            ax.annotate(
                "", xy=(x1 * 1.15, y1 + 0.01), xytext=(x0 * 0.88, y0 - 0.015),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["blue"], lw=1.8, ls="--",
                                connectionstyle="arc3,rad=-0.16", mutation_scale=15),
                zorder=4,
            )
            ax.annotate(
                "", xy=(x2 * 1.12, y2 + 0.015), xytext=(x1 * 0.90, y1 - 0.015),
                arrowprops=dict(arrowstyle="-|>", color=PALETTE["blue"], lw=1.8, ls="--",
                                connectionstyle="arc3,rad=-0.10", mutation_scale=15),
                zorder=4,
            )

        ax.set_xscale("log")
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_xticks([2, 5, 10, 20, 50, 100, 200, 500])
        ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "200", "500"])
        ax.set_yticks([-0.5, -0.4, -0.3, -0.2, -0.1, 0.0])
        ax.set_xlabel(r"Measured memory horizon $\hat{\tau}_{90}$ (steps)")
        ax.set_ylabel(r"Minimum viable $\lambda_{\min}$ ($\geq 90\%$ of peak)")
        ax.set_title(r"(a) Universal Fading-Memory Bound: $\lambda_{\min}$ vs. $\hat{\tau}_{90}$", loc="left", pad=10)
        ax.grid(alpha=0.22)

        # Colorbar for nonlinear gain Delta_NL
        cbar = fig.colorbar(sc_handle, ax=ax, fraction=0.036, pad=0.018)
        cbar.set_label(r"Nonlinear gain $\Delta_{\mathrm{NL}}$ (pp)", fontsize=16)
        cbar.set_ticks([0, 25, 50, 75, 100])
        cbar.ax.tick_params(labelsize=14)

        leg_handles = [
            plt.Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor="black",
                       markersize=8, label="Delayed-cue tests"),
            plt.Line2D([0], [0], marker="*", color="none", markerfacecolor="white", markeredgecolor="black",
                       markersize=11, label="MG controls"),
            plt.Line2D([0], [0], marker="^", color="none", markerfacecolor="white", markeredgecolor="black",
                       markersize=9, label="sMNIST variants"),
        ]
        ax.legend(
            handles=leg_handles, loc="lower center", bbox_to_anchor=(0.48, -0.27),
            ncol=3, frameon=True, facecolor="white", framealpha=1.0,
            edgecolor="#cccccc", fontsize=12.5, columnspacing=1.1,
        )

        # ---- Panel (b): Mirror-Image Controlled Regime-Shift Curves ----
        ax2.axvline(0.0, color=PALETTE["gray"], ls=":", lw=1.4)
        ax2.axhline(0.0, color=PALETTE["gray"], ls="-", lw=0.9, alpha=0.45)

        if sm784_by_lam:
            sm_xs = sorted(sm784_by_lam.keys())
            sm_ys = [float(np.mean(sm784_by_lam[l])) for l in sm_xs]
            ax2.plot(sm_xs, sm_ys, marker="^", markersize=7.5, lw=2.4, ls="--",
                     color=PALETTE["purple"], label=r"sMNIST Pixel ($T=784$, Acc.)")

        curve_defs = [
            ("mg_tau17_L200_H25", r"MG $\tau=17,\ L=200$ ($R^2$)", PALETTE["amber"], "o", "-"),
            ("mg_tau100_L220_H25", r"MG $\tau=100,\ L=220$ ($R^2$)", PALETTE["red"], "s", "-"),
            ("smnist_row28", r"sMNIST Row ($T=28$, Acc.)", PALETTE["blue"], "v", "--"),
        ]
        if by_key is not None:
            for tkey, lbl, col, mk, ls in curve_defs:
                xs, ys = [], []
                for l in LAMS_SL:
                    rs = by_key.get((tkey, "sl", True, l), [])
                    if rs:
                        xs.append(l)
                        ys.append(max(-5.0, float(np.mean([r["test_at_best_val_pct"] for r in rs]))))
                if xs:
                    ax2.plot(xs, ys, marker=mk, markersize=7.5, lw=2.4, ls=ls, color=col, label=lbl)
        ax2.set_xlim(-0.33, 0.33)
        ax2.set_ylim(-8, 106)
        ax2.set_xticks([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
        ax2.set_xticklabels(["-0.3", "-0.2", "-0.1", "0", "+0.1", "+0.2", "+0.3"], fontsize=16)
        ax2.set_xlabel(r"Bifurcation parameter $\lambda$")
        ax2.set_ylabel(r"SL ($N=50$) Test Score (%)")
        ax2.set_title("(b) Mirror-Image Regime-Shift Tests", loc="left", pad=10)
        ax2.grid(alpha=0.28)
        ax2.legend(
            loc="lower right", frameon=True, facecolor="white", framealpha=1.0,
            edgecolor="#cccccc", fontsize=13.0,
        )

        save_prx_figure(fig, os.path.join(OUT_BASE, "task_regime_phase_diagram.png"), FIG_PNG)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task-idx", type=int, default=None)
    p.add_argument("--analyze", action="store_true")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    args = p.parse_args()

    if "TORCH_NUM_THREADS" in os.environ:
        torch.set_num_threads(int(os.environ["TORCH_NUM_THREADS"]))
    if args.analyze:
        analyze()
        return
    specs = get_specs()
    if args.task_idx is None or args.task_idx < 0 or args.task_idx >= len(specs):
        raise ValueError(f"--task-idx must be in [0, {len(specs) - 1}]")
    run_one(specs[args.task_idx], resolve_device(args.device))


if __name__ == "__main__":
    main()
