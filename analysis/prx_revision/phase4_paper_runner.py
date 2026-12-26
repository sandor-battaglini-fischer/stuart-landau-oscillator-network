"""Phase 4 unified training runner for final paper-consistent rk4_h1 reruns.

Reuses phase2_train_runner.run_one so every run writes:
  results/prx_revision/phase4_paper_figures/<exp_dir>/<run_id>/{config.json, metrics.csv, checkpoint_best.pt, run_summary.json}
with automatic blow-up guard (NaN loss or |z|.max() > 1e3 -> status="diverged") and skip-if-complete.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision.phase2_train_runner import run_one
from utils.device import resolve_device

P4_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision", "phase4_paper_figures")
OMEGA_SMNIST = 2.0 * math.pi / 28.0
GRID_LAM = [round(-0.5 + 0.1 * i, 2) for i in range(11)]       # [-0.5, -0.4, ..., +0.5]
GRID_GREAL = [round(-0.10 + 0.02 * i, 2) for i in range(11)]   # [-0.10, -0.08, ..., +0.10]


def _tag(val):
    return f"{val:+.2f}".replace("+", "pos").replace("-", "neg").replace(".", "p")


def get_phase4_specs(exp_name):
    specs = []

    if exp_name == "t1_table1_smnist_n128_lam0":
        out_base = os.path.join(P4_ROOT, "table1_smnist_n128_lam0")
        for seed in (0, 1, 2):
            rid = f"smnist_N128_lampos0p00_rk4_h1_s{seed}"
            specs.append(dict(
                run_id=rid, out_dir=os.path.join(out_base, rid), task="smnist", condition="A_orig",
                dynamics="sl", use_tanh=True, num_hidden=128, lam=0.0, omega=OMEGA_SMNIST,
                alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-2, batch_size=64,
                epochs=40, patience=10, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
            ))
        return specs

    if exp_name == "t1_fig4d_mg_map":
        out_base = os.path.join(P4_ROOT, "fig4d_mg_h25_map")
        for lam in GRID_LAM:
            for gr in GRID_GREAL:
                rid = f"mg_h25_lam{_tag(lam)}_gr{_tag(gr)}_s0"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(out_base, rid), task="mg_h25",
                    dynamics="sl", use_tanh=True, num_hidden=50, input_length=50, horizon=25, strict_windows=True,
                    lam=lam, omega=0.15, alpha=0.04, gamma_real=gr, gamma_imag=0.0, lr=1e-2, batch_size=64,
                    epochs=25, patience=10, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=0,
                ))
        return specs

    if exp_name == "t1_fig4b_smnist_map":
        out_base = os.path.join(P4_ROOT, "fig4b_smnist_map")
        for lam in GRID_LAM:
            for gr in GRID_GREAL:
                rid = f"smnist_lam{_tag(lam)}_gr{_tag(gr)}_s0"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(out_base, rid), task="smnist", condition="A_orig",
                    dynamics="sl", use_tanh=True, num_hidden=50, lam=lam, omega=OMEGA_SMNIST,
                    alpha=0.04, gamma_real=gr, gamma_imag=0.0, lr=1e-2, batch_size=64,
                    epochs=25, patience=5, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=0,
                ))
        return specs

    if exp_name == "t1_fig6d_mg_ablation":
        out_base = os.path.join(P4_ROOT, "fig6d_mg_h25_ablation")
        variants = [
            ("SL", "sl", True), ("SL_no_tanh", "sl", False),
            ("LO", "lo", True), ("LO_no_tanh", "lo", False),
            ("DHO", "dho", True), ("DHO_no_tanh", "dho", False),
        ]
        for vname, dyn, ut in variants:
            for seed in (0, 1, 2, 3, 4):
                rid = f"mg_h25_{vname}_rk4_h1_s{seed}"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(out_base, rid), task="mg_h25",
                    variant=vname, dynamics=dyn, use_tanh=ut, num_hidden=50, input_length=50, horizon=25,
                    strict_windows=True, lam=-0.05, omega=0.15, alpha=0.04, gamma_real=-0.10, gamma_imag=0.0,
                    lr=1e-2, batch_size=64, epochs=50, patience=10,
                    integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
                ))
        return specs

    if exp_name == "t2_fig5d_mg_scaling":
        out_base = os.path.join(P4_ROOT, "fig5d_mg_h25_scaling")
        for N in (1, 2, 4, 9, 50, 128):
            for seed in (0, 1, 2, 3, 4):
                rid = f"mg_h25_N{N:03d}_lamneg0p05_rk4_h1_s{seed}"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(out_base, rid), task="mg_h25",
                    dynamics="sl", use_tanh=True, num_hidden=N, input_length=50, horizon=25, strict_windows=True,
                    lam=-0.05, omega=0.15, alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-2, batch_size=64,
                    epochs=50, patience=10, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
                ))
        return specs

    if exp_name == "t2_fig5b_smnist_scaling":
        out_base = os.path.join(P4_ROOT, "fig5b_smnist_scaling")
        for N in (1, 2, 4, 9, 16, 25, 50, 128):
            ep = 40 if N == 128 else 20
            pat = 10 if N == 128 else 5
            for seed in (0, 1, 2):
                rid = f"smnist_N{N:03d}_lampos0p00_rk4_h1_s{seed}"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(out_base, rid), task="smnist", condition="A_orig",
                    dynamics="sl", use_tanh=True, num_hidden=N, lam=0.0, omega=OMEGA_SMNIST,
                    alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-2, batch_size=64,
                    epochs=ep, patience=pat, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
                ))
        return specs

    if exp_name == "t2_fig7b_smnist_n16_ckpt":
        out_base = os.path.join(P4_ROOT, "fig7b_smnist_n16_ckpt")
        rid = "smnist_N016_lampos0p00_rk4_h1_s0"
        specs.append(dict(
            run_id=rid, out_dir=os.path.join(out_base, rid), task="smnist", condition="A_orig",
            dynamics="sl", use_tanh=True, num_hidden=16, lam=0.0, omega=OMEGA_SMNIST,
            alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-2, batch_size=64,
            epochs=25, patience=8, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=0,
        ))
        return specs

    if exp_name == "t1_fig4d_mg_map_s12":
        out_base = os.path.join(P4_ROOT, "fig4d_mg_h25_map")
        for seed in (1, 2):
            for lam in GRID_LAM:
                for gr in GRID_GREAL:
                    rid = f"mg_h25_lam{_tag(lam)}_gr{_tag(gr)}_s{seed}"
                    specs.append(dict(
                        run_id=rid, out_dir=os.path.join(out_base, rid), task="mg_h25",
                        dynamics="sl", use_tanh=True, num_hidden=50, input_length=50, horizon=25, strict_windows=True,
                        lam=lam, omega=0.15, alpha=0.04, gamma_real=gr, gamma_imag=0.0, lr=1e-2, batch_size=64,
                        epochs=25, patience=10, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
                    ))
        return specs

    if exp_name == "t1_fig4b_smnist_map_s12":
        out_base = os.path.join(P4_ROOT, "fig4b_smnist_map")
        for seed in (1, 2):
            for lam in GRID_LAM:
                for gr in GRID_GREAL:
                    rid = f"smnist_lam{_tag(lam)}_gr{_tag(gr)}_s{seed}"
                    specs.append(dict(
                        run_id=rid, out_dir=os.path.join(out_base, rid), task="smnist", condition="A_orig",
                        dynamics="sl", use_tanh=True, num_hidden=50, lam=lam, omega=OMEGA_SMNIST,
                        alpha=0.04, gamma_real=gr, gamma_imag=0.0, lr=1e-2, batch_size=64,
                        epochs=25, patience=5, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
                    ))
        return specs

    if exp_name == "t1_fig4c_mg_h1_map":
        out_base = os.path.join(P4_ROOT, "fig4c_mg_h1_map")
        for seed in (0, 1, 2):
            for lam in GRID_LAM:
                for gr in GRID_GREAL:
                    rid = f"mg_h1_lam{_tag(lam)}_gr{_tag(gr)}_s{seed}"
                    specs.append(dict(
                        run_id=rid, out_dir=os.path.join(out_base, rid), task="mg_h25",
                        dynamics="sl", use_tanh=True, num_hidden=50, input_length=50, horizon=1, strict_windows=True,
                        lam=lam, omega=0.15, alpha=0.04, gamma_real=gr, gamma_imag=0.0, lr=1e-2, batch_size=64,
                        epochs=25, patience=10, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
                    ))
        return specs

    if exp_name == "t1_fig4a_imdb_map":
        out_base = os.path.join(P4_ROOT, "fig4a_imdb_map")
        om_imdb = 2.0 * math.pi / 175.0
        for seed in (0, 1, 2):
            for lam in GRID_LAM:
                for gr in GRID_GREAL:
                    rid = f"imdb_lam{_tag(lam)}_gr{_tag(gr)}_s{seed}"
                    specs.append(dict(
                        run_id=rid, out_dir=os.path.join(out_base, rid), task="imdb",
                        dynamics="sl", use_tanh=True, num_hidden=50, max_len=175, embed_dim=100,
                        lam=lam, omega=om_imdb, alpha=0.04, gamma_real=gr, gamma_imag=0.0,
                        lr=1e-3, weight_decay=0.05, dropout=0.3, batch_size=64,
                        epochs=25, patience=10, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
                    ))
        return specs

    if exp_name == "t1_fig4a_imdb_n9_map":
        out_base = os.path.join(P4_ROOT, "fig4a_imdb_n9_map")
        om_imdb = 2.0 * math.pi / 175.0
        for seed in (0, 1, 2):
            for lam in GRID_LAM:
                for gr in GRID_GREAL:
                    rid = f"imdb_n9_lam{_tag(lam)}_gr{_tag(gr)}_s{seed}"
                    specs.append(dict(
                        run_id=rid, out_dir=os.path.join(out_base, rid), task="imdb",
                        dynamics="sl", use_tanh=True, num_hidden=9, max_len=175, embed_dim=100,
                        lam=lam, omega=om_imdb, alpha=0.04, gamma_real=gr, gamma_imag=0.0,
                        lr=1e-3, weight_decay=0.05, dropout=0.3, batch_size=64,
                        epochs=25, patience=10, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
                    ))
        return specs

    raise ValueError(f"Unknown Phase 4 experiment: {exp_name}")


def run_imdb_one(spec, device):
    """Unified IMDb runner matching train_imdb.py with blow-up guard & skip-if-complete."""
    from training.train_imdb import DATA_DIR, SLONWithEmbedding, collate_batch, load_glove_vectors, load_imdb_data
    from utils.device import seed_all

    out_dir = spec["out_dir"]
    summary_path = os.path.join(out_dir, "run_summary.json")
    if os.path.isfile(summary_path):
        print(f"[SKIP] {spec['run_id']} already complete", flush=True)
        return

    os.makedirs(out_dir, exist_ok=True)
    seed_all(spec["seed"], device)

    cache_dir = os.path.join(DATA_DIR, "imdb_cache")
    glove_path = os.path.join(DATA_DIR, "glove", "glove.6B.100d.txt")
    vocab, train_data, test_data = load_imdb_data(cache_dir, 2, spec["max_len"], force_reprocess=False)
    pad_idx = vocab.word2idx["<pad>"]
    embedding_weights = load_glove_vectors(glove_path, vocab, spec["embed_dim"])

    split_gen = torch.Generator().manual_seed(spec["seed"])
    train_data = [train_data[i] for i in torch.randperm(len(train_data), generator=split_gen).tolist()]
    test_data = [test_data[i] for i in torch.randperm(len(test_data), generator=split_gen).tolist()]
    valid_data, train_data = train_data[:5000], train_data[5000:]

    pin = device.type == "cuda"
    train_loader = DataLoader(train_data, batch_size=spec["batch_size"], shuffle=True, collate_fn=collate_batch, pin_memory=pin)
    val_loader = DataLoader(valid_data, batch_size=1000, shuffle=False, collate_fn=collate_batch, pin_memory=pin)
    test_loader = DataLoader(test_data, batch_size=1000, shuffle=False, collate_fn=collate_batch, pin_memory=pin)

    model = SLONWithEmbedding(
        len(vocab), spec["embed_dim"], spec["num_hidden"], 2, spec["h"], spec["alpha"], spec["omega"], 0.01, pad_idx,
        dropout=spec["dropout"], embedding_weights=embedding_weights, lambda_param=spec["lam"],
        gamma_real=spec["gamma_real"], gamma_imag=spec["gamma_imag"], dynamics=spec["dynamics"],
        use_tanh=spec["use_tanh"], integrator=spec["integrator"], substeps=spec["K"],
    ).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW([
        {"params": model.embedding.parameters(), "lr": spec["lr"] * 0.5},
        {"params": model.slon.parameters(), "lr": spec["lr"]},
    ], lr=spec["lr"], weight_decay=spec["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6)

    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({**spec, "device": str(device)}, f, indent=2)

    @torch.no_grad()
    def evaluate(loader, record_first=False):
        model.eval()
        correct, n, max_z = 0, 0, 0.0
        for bi, (token_ids, labels) in enumerate(loader):
            rec = record_first and bi == 0
            ret = model(token_ids.to(device, non_blocking=True), record=rec)
            logits = ret["output"]
            if not torch.isfinite(logits).all():
                return float("nan"), float("inf")
            if rec:
                zr, zi = ret["rec_z_real"], ret["rec_z_imag"]
                max_z = float(torch.sqrt(zr * zr + zi * zi).max().item())
            correct += (logits.argmax(dim=1).cpu() == labels).sum().item()
            n += len(labels)
        return 100.0 * correct / max(n, 1), max_z

    ckpt_path = os.path.join(out_dir, "checkpoint_best.pt")
    metrics_path = os.path.join(out_dir, "metrics.csv")
    best_val, best_epoch, patience_c, status = -1.0, -1, 0, "ok"
    t_start = time.perf_counter()

    with open(metrics_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_metric_pct", "test_metric_pct", "max_abs_z", "epoch_seconds", "status"])
        for ep in range(spec["epochs"]):
            t0 = time.perf_counter()
            model.train()
            loss_sum, nb, diverged = 0.0, 0, False
            for token_ids, labels in train_loader:
                optimizer.zero_grad()
                logits = model(token_ids.to(device, non_blocking=True))["output"]
                loss = loss_fn(logits, labels.to(device, non_blocking=True))
                if not torch.isfinite(loss):
                    diverged = True
                    break
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if not torch.isfinite(gn):
                    diverged = True
                    break
                optimizer.step()
                loss_sum += float(loss.item())
                nb += 1
            ep_s = time.perf_counter() - t0
            if diverged:
                status = "diverged"
                writer.writerow([ep, "nan", "nan", "nan", "inf", round(ep_s, 3), status])
                break
            val_acc, max_z = evaluate(val_loader, record_first=True)
            if not np.isfinite(val_acc) or max_z > 1e3:
                status = "diverged"
                writer.writerow([ep, round(loss_sum / max(nb, 1), 6), "nan", "nan",
                                 round(max_z, 3) if np.isfinite(max_z) else "inf", round(ep_s, 3), status])
                break
            scheduler.step(val_acc)
            is_best = val_acc > best_val
            if is_best:
                best_val, best_epoch, patience_c = val_acc, ep, 0
                torch.save(model.state_dict(), ckpt_path)
            else:
                patience_c += 1
            writer.writerow([ep, round(loss_sum / max(nb, 1), 6), round(val_acc, 4), "", round(max_z, 4), round(ep_s, 3), "ok"])
            f.flush()
            if patience_c >= spec["patience"]:
                break

    if os.path.isfile(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        best_test, test_max_z = evaluate(test_loader, record_first=True)
    else:
        best_test, test_max_z = float("nan"), float("inf")

    summary = {
        **spec, "status": status, "best_epoch": best_epoch,
        "best_val_metric_pct": round(best_val, 4) if np.isfinite(best_val) else None,
        "test_at_best_val_pct": round(best_test, 4) if np.isfinite(best_test) else None,
        "test_max_abs_z": round(test_max_z, 4) if np.isfinite(test_max_z) else None,
        "total_seconds": round(time.perf_counter() - t_start, 2),
        "device": str(device),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{spec['run_id']}] DONE status={status} val={summary['best_val_metric_pct']} test={summary['test_at_best_val_pct']}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True, choices=[
        "t1_table1_smnist_n128_lam0",
        "t1_fig4a_imdb_map",
        "t1_fig4a_imdb_n9_map",
        "t1_fig4c_mg_h1_map",
        "t1_fig4d_mg_map",
        "t1_fig4d_mg_map_s12",
        "t1_fig4b_smnist_map",
        "t1_fig4b_smnist_map_s12",
        "t1_fig6d_mg_ablation",
        "t2_fig5d_mg_scaling",
        "t2_fig5b_smnist_scaling",
        "t2_fig7b_smnist_n16_ckpt",
    ])
    p.add_argument("--task-idx", type=int, required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    args = p.parse_args()

    if "TORCH_NUM_THREADS" in os.environ:
        torch.set_num_threads(int(os.environ["TORCH_NUM_THREADS"]))
    specs = get_phase4_specs(args.exp)
    if args.task_idx < 0 or args.task_idx >= len(specs):
        raise ValueError(f"task-idx {args.task_idx} out of range [0, {len(specs) - 1}]")
    spec = specs[args.task_idx]
    dev = resolve_device(args.device)
    if spec["task"] == "imdb":
        run_imdb_one(spec, dev)
    else:
        run_one(spec, dev)


if __name__ == "__main__":
    main()
