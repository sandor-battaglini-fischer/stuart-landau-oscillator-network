"""Phase 5 — Full Paper-Format Vertical Fig. 5 (Scaling) & Fig. 6 (Nonlinearity Ablation) with rk4_h1.

Matches the exact Table V protocol and vertical 4-panel layout of the manuscript:
  - Fig. 5 (Scaling): 10 seeds, 40 epochs, no early stopping, test metric recorded every epoch:
      (a) IMDb:            N in {1, 2, 4, 9, 50, 128},         lam=-0.05, gr=-0.10, gi=0.0
      (b) sMNIST:          N in {1, 2, 4, 9, 16, 25, 50, 128}, lam= 0.00, gr=-0.10, gi=0.0
      (c) Mackey-Glass H=1:  N in {1, 2, 4, 9, 50, 128},       lam=-0.20, gr=-0.10, gi=0.0, strict_windows=True
      (d) Mackey-Glass H=25: N in {1, 2, 4, 9, 50, 128},       lam=-0.05, gr=-0.10, gi=0.0, strict_windows=True
  - Fig. 6 (Nonlinearity Ablation): 10 seeds, 200 epochs, N=50, 6 Table II variants, test metric every epoch:
      (a) IMDb:            lam=-0.05, gr=-0.10, gi=0.0
      (b) sMNIST:          lam=-0.05, gr=-0.10, gi=0.0  (damped so LO w/o cubic saturation is stable)
      (c) Mackey-Glass H=1:  lam=-0.10, gr=-0.10, gi=0.0, strict_windows=True
      (d) Mackey-Glass H=25: lam=-0.05, gr=-0.10, gi=0.0, strict_windows=True

Supports automatic checkpoint-resume (checkpoint_last.pt + metrics.csv) so long runs survive 24h job boundaries.
All outputs saved under results/prx_revision/phase5_full_fig5_fig6/.
"""
import argparse
import csv
import glob
import json
import math
import os
import shutil
import sys
import time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from experiments.sweeps.nonlinearity_ablation_sweep import add_zoom_inset
from experiments.sweeps.sweep_common import plot_epoch_curves_with_stats
from training.train_imdb import (
    DATA_DIR,
    SLONWithEmbedding,
    collate_batch,
    load_glove_vectors,
    load_imdb_data,
)
from training.train_mackey_glass import (
    NormalizedErrorLoss,
    build_dataloaders as build_mg_loaders,
    make_scheduler as make_mg_scheduler,
)
from utils.device import resolve_device, seed_all
from utils.model_factory import build_oscillator
from utils.plotting_utils.style import RC_PARAMS, apply_style, ifisc_green, mycmap, thesis_blue, thesis_red

P5_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision", "phase5_full_fig5_fig6")
PLOTS_DIR = os.path.join(P5_ROOT, "plots")

SEEDS_10 = list(range(10))
NS_STD = [1, 2, 4, 9, 50, 128]
NS_SMNIST = [1, 2, 4, 9, 16, 25, 50, 128]
OMEGA_SMNIST = 2.0 * math.pi / 28.0
OMEGA_IMDB = 2.0 * math.pi / 175.0
OMEGA_MG = 0.15

VARIANTS = [
    ("SL", "sl", True),
    ("SL w/o tanh", "sl", False),
    ("LO", "lo", True),
    ("LO w/o tanh", "lo", False),
    ("DHO", "dho", True),
    ("DHO w/o tanh", "dho", False),
]
ABLATION_COLORS = [
    thesis_red,
    (0.85, 0.45, 0.5),
    thesis_blue,
    (0.45, 0.65, 0.88),
    (0.6, 0.8, 0.55),
    ifisc_green,
]


def _safe_vname(v):
    return v.replace(" ", "_").replace("/", "")


def get_specs(exp_name):
    specs = []
    if exp_name == "fig5_imdb":
        base = os.path.join(P5_ROOT, "fig5_scaling", "imdb")
        for N in NS_STD:
            for seed in SEEDS_10:
                rid = f"imdb_N{N:03d}_s{seed}"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(base, rid), fig="fig5", task="imdb",
                    dynamics="sl", use_tanh=True, num_hidden=N, lam=-0.05, omega=OMEGA_IMDB,
                    alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-3, weight_decay=0.05,
                    dropout=0.3, max_len=175, embed_dim=100, batch_size=64, epochs=40, seed=seed,
                ))
        return specs

    if exp_name == "fig5_smnist":
        base = os.path.join(P5_ROOT, "fig5_scaling", "smnist")
        for N in NS_SMNIST:
            for seed in SEEDS_10:
                rid = f"smnist_N{N:03d}_s{seed}"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(base, rid), fig="fig5", task="smnist",
                    dynamics="sl", use_tanh=True, num_hidden=N, lam=0.0, omega=OMEGA_SMNIST,
                    alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-2, batch_size=64, epochs=40, seed=seed,
                ))
        return specs

    if exp_name in ("fig5_mg_h1", "fig5_mg_h25"):
        H = 1 if exp_name == "fig5_mg_h1" else 25
        lam = -0.20 if H == 1 else -0.05
        base = os.path.join(P5_ROOT, "fig5_scaling", f"mg_h{H}")
        for N in NS_STD:
            for seed in SEEDS_10:
                rid = f"mg_h{H}_N{N:03d}_s{seed}"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(base, rid), fig="fig5", task="mg",
                    horizon=H, input_length=50, strict_windows=True,
                    dynamics="sl", use_tanh=True, num_hidden=N, lam=lam, omega=OMEGA_MG,
                    alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-2, batch_size=64, epochs=40, seed=seed,
                ))
        return specs

    if exp_name == "fig6_imdb":
        base = os.path.join(P5_ROOT, "fig6_ablation", "imdb")
        for vlabel, dyn, ut in VARIANTS:
            for seed in SEEDS_10:
                rid = f"imdb_{_safe_vname(vlabel)}_s{seed}"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(base, rid), fig="fig6", task="imdb",
                    variant=vlabel, dynamics=dyn, use_tanh=ut, num_hidden=50, lam=-0.05, omega=OMEGA_IMDB,
                    alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-3, weight_decay=0.05,
                    dropout=0.3, max_len=175, embed_dim=100, batch_size=64, epochs=200, seed=seed,
                ))
        return specs

    if exp_name == "fig6_smnist":
        base = os.path.join(P5_ROOT, "fig6_ablation", "smnist")
        for vlabel, dyn, ut in VARIANTS:
            for seed in SEEDS_10:
                rid = f"smnist_{_safe_vname(vlabel)}_s{seed}"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(base, rid), fig="fig6", task="smnist",
                    variant=vlabel, dynamics=dyn, use_tanh=ut, num_hidden=50, lam=-0.05, omega=OMEGA_SMNIST,
                    alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-2, batch_size=64, epochs=200, seed=seed,
                ))
        return specs

    if exp_name in ("fig6_mg_h1", "fig6_mg_h25"):
        H = 1 if exp_name == "fig6_mg_h1" else 25
        lam = -0.10 if H == 1 else -0.05
        base = os.path.join(P5_ROOT, "fig6_ablation", f"mg_h{H}")
        for vlabel, dyn, ut in VARIANTS:
            for seed in SEEDS_10:
                rid = f"mg_h{H}_{_safe_vname(vlabel)}_s{seed}"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(base, rid), fig="fig6", task="mg",
                    horizon=H, input_length=50, strict_windows=True,
                    variant=vlabel, dynamics=dyn, use_tanh=ut, num_hidden=50, lam=lam, omega=OMEGA_MG,
                    alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-2, batch_size=64, epochs=200, seed=seed,
                ))
        return specs

    if exp_name == "fig5_mg_h25_gr000":
        base = os.path.join(P5_ROOT, "fig5_scaling", "mg_h25_gr000")
        for N in NS_STD:
            for seed in SEEDS_10:
                rid = f"mg_h25_gr000_N{N:03d}_s{seed}"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(base, rid), fig="fig5", task="mg",
                    horizon=25, input_length=50, strict_windows=True,
                    dynamics="sl", use_tanh=True, num_hidden=N, lam=0.0, omega=OMEGA_MG,
                    alpha=0.04, gamma_real=0.0, gamma_imag=0.0, lr=1e-2, batch_size=64, epochs=40, seed=seed,
                ))
        return specs

    if exp_name == "fig5_mg_h25_gr005":
        base = os.path.join(P5_ROOT, "fig5_scaling", "mg_h25_gr005")
        for N in NS_STD:
            for seed in SEEDS_10:
                rid = f"mg_h25_gr005_N{N:03d}_s{seed}"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(base, rid), fig="fig5", task="mg",
                    horizon=25, input_length=50, strict_windows=True,
                    dynamics="sl", use_tanh=True, num_hidden=N, lam=0.0, omega=OMEGA_MG,
                    alpha=0.04, gamma_real=-0.05, gamma_imag=0.0, lr=1e-2, batch_size=64, epochs=40, seed=seed,
                ))
        return specs

    if exp_name == "fig5_smnist_gr005":
        base = os.path.join(P5_ROOT, "fig5_scaling", "smnist_gr005")
        for N in NS_SMNIST:
            for seed in SEEDS_10:
                rid = f"smnist_gr005_N{N:03d}_s{seed}"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(base, rid), fig="fig5", task="smnist",
                    dynamics="sl", use_tanh=True, num_hidden=N, lam=0.0, omega=OMEGA_SMNIST,
                    alpha=0.04, gamma_real=-0.05, gamma_imag=0.0, lr=1e-2, batch_size=64, epochs=40, seed=seed,
                ))
        return specs

    if exp_name == "fig6_mg_h25_gr005":
        base = os.path.join(P5_ROOT, "fig6_ablation", "mg_h25_gr005")
        for vlabel, dyn, ut in (("SL", "sl", True), ("SL w/o tanh", "sl", False)):
            for seed in SEEDS_10:
                rid = f"mg_h25_gr005_{_safe_vname(vlabel)}_s{seed}"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(base, rid), fig="fig6", task="mg",
                    horizon=25, input_length=50, strict_windows=True,
                    variant=vlabel, dynamics=dyn, use_tanh=ut, num_hidden=50, lam=-0.05, omega=OMEGA_MG,
                    alpha=0.04, gamma_real=-0.05, gamma_imag=0.0, lr=1e-2, batch_size=64, epochs=200, seed=seed,
                ))
        return specs

    if exp_name == "fig6_smnist_gr005":
        base = os.path.join(P5_ROOT, "fig6_ablation", "smnist_gr005")
        for vlabel, dyn, ut in (("SL", "sl", True), ("SL w/o tanh", "sl", False)):
            for seed in SEEDS_10:
                rid = f"smnist_gr005_{_safe_vname(vlabel)}_s{seed}"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(base, rid), fig="fig6", task="smnist",
                    variant=vlabel, dynamics=dyn, use_tanh=ut, num_hidden=50, lam=-0.05, omega=OMEGA_SMNIST,
                    alpha=0.04, gamma_real=-0.05, gamma_imag=0.0, lr=1e-2, batch_size=64, epochs=200, seed=seed,
                ))
        return specs

    raise ValueError(f"Unknown exp: {exp_name}")


def _state_max_abs(ret, dynamics):
    if dynamics == "dho":
        xr, yr = ret["rec_x_t"], ret["rec_y_t"]
        return float(torch.sqrt(xr * xr + yr * yr).max().item())
    zr, zi = ret["rec_z_real"], ret["rec_z_imag"]
    return float(torch.sqrt(zr * zr + zi * zi).max().item())


def run_one(spec, device):
    out_dir = spec["out_dir"]
    summary_path = os.path.join(out_dir, "run_summary.json")
    if os.path.isfile(summary_path):
        print(f"[SKIP] {spec['run_id']} already complete", flush=True)
        return

    os.makedirs(out_dir, exist_ok=True)
    seed_all(spec["seed"], device)
    pin = device.type == "cuda"
    task = spec["task"]

    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump({**spec, "integrator": "rk4", "h": 1.0, "K": 1, "device": str(device)}, f, indent=2)

    if task == "imdb":
        cache_dir = os.path.join(DATA_DIR, "imdb_cache")
        glove_path = os.path.join(DATA_DIR, "glove", "glove.6B.100d.txt")
        vocab, train_data, test_data = load_imdb_data(cache_dir, 2, spec["max_len"], force_reprocess=False)
        pad_idx = vocab.word2idx["<pad>"]
        emb_w = load_glove_vectors(glove_path, vocab, spec["embed_dim"])
        split_gen = torch.Generator().manual_seed(spec["seed"])
        train_data = [train_data[i] for i in torch.randperm(len(train_data), generator=split_gen).tolist()]
        test_data = [test_data[i] for i in torch.randperm(len(test_data), generator=split_gen).tolist()]
        valid_data, train_data = train_data[:5000], train_data[5000:]
        train_loader = DataLoader(train_data, batch_size=spec["batch_size"], shuffle=True, collate_fn=collate_batch, pin_memory=pin)
        val_loader = DataLoader(valid_data, batch_size=1000, shuffle=False, collate_fn=collate_batch, pin_memory=pin)
        test_loader = DataLoader(test_data, batch_size=1000, shuffle=False, collate_fn=collate_batch, pin_memory=pin)
        model = SLONWithEmbedding(
            len(vocab), spec["embed_dim"], spec["num_hidden"], 2, 1.0, spec["alpha"], spec["omega"], 0.01, pad_idx,
            dropout=spec["dropout"], embedding_weights=emb_w, lambda_param=spec["lam"],
            gamma_real=spec["gamma_real"], gamma_imag=spec["gamma_imag"], dynamics=spec["dynamics"],
            use_tanh=spec["use_tanh"], integrator="rk4", substeps=1,
        ).to(device)
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW([
            {"params": model.embedding.parameters(), "lr": spec["lr"] * 0.5},
            {"params": model.slon.parameters(), "lr": spec["lr"]},
        ], lr=spec["lr"], weight_decay=spec["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6)
    elif task == "smnist":
        transform = torchvision.transforms.ToTensor()
        train_set = torchvision.datasets.MNIST(root=DATA_DIR, train=True, transform=transform, download=False)
        test_set = torchvision.datasets.MNIST(root=DATA_DIR, train=False, transform=transform, download=False)
        train_set, valid_set = torch.utils.data.random_split(train_set, [len(train_set) - 1000, 1000])
        train_loader = DataLoader(train_set, batch_size=spec["batch_size"], shuffle=True, pin_memory=pin)
        val_loader = DataLoader(valid_set, batch_size=1000, shuffle=False, pin_memory=pin)
        test_loader = DataLoader(test_set, batch_size=1000, shuffle=False, pin_memory=pin)
        model = build_oscillator(
            spec["dynamics"], 1, spec["num_hidden"], 10, 1.0, spec["alpha"], spec["omega"], 0.01,
            lambda_param=spec["lam"], gamma_real=spec["gamma_real"], gamma_imag=spec["gamma_imag"],
            use_tanh=spec["use_tanh"], integrator="rk4", substeps=1,
        ).to(device)
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=spec["lr"])
        scheduler = None
    elif task == "mg":
        train_loader, val_loader, test_loader, _, _, _ = build_mg_loaders(
            series_length=20000, input_length=spec["input_length"], horizon=spec["horizon"],
            batch_size=spec["batch_size"], val_fraction=0.1, test_fraction=0.1, tau=17.0, delta_t=1.0,
            beta=0.2, gamma_mg=0.1, n=10.0, x0=1.2, seed=spec["seed"], remove_top_n_freqs=0,
            strict_windows=True,
        )
        model = build_oscillator(
            spec["dynamics"], 1, spec["num_hidden"], 1, 1.0, spec["alpha"], spec["omega"], 0.01,
            lambda_param=spec["lam"], gamma_real=spec["gamma_real"], gamma_imag=spec["gamma_imag"],
            use_tanh=spec["use_tanh"], integrator="rk4", substeps=1,
        ).to(device)
        loss_fn = NormalizedErrorLoss(epsilon=1e-3, max_ratio=100.0, min_denominator=1e-4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=1e-5)
        scheduler = make_mg_scheduler(optimizer, argparse.Namespace(epochs=spec["epochs"], lr_decay_power=1.0, min_lr_ratio=0.0))
    else:
        raise ValueError(task)

    @torch.no_grad()
    def evaluate(loader, record_first=False):
        model.eval()
        preds_all, targets_all = [], []
        max_z = 0.0
        for bi, batch in enumerate(loader):
            rec = record_first and bi == 0
            if task == "imdb":
                token_ids, labels = batch
                ret = model(token_ids.to(device, non_blocking=True), record=rec)
                out = ret["output"]
                if not torch.isfinite(out).all():
                    return float("nan"), float("inf")
                if rec:
                    max_z = _state_max_abs(ret, spec["dynamics"])
                preds_all.append(out.argmax(dim=1).cpu().numpy())
                targets_all.append(labels.numpy())
            elif task == "smnist":
                images, labels = batch
                seq = images.reshape(images.size(0), 784, 1).permute(1, 0, 2).to(device, non_blocking=True)
                ret = model(seq, record=rec)
                out = ret["output"]
                if not torch.isfinite(out).all():
                    return float("nan"), float("inf")
                if rec:
                    max_z = _state_max_abs(ret, spec["dynamics"])
                preds_all.append(out.argmax(dim=1).cpu().numpy())
                targets_all.append(labels.numpy())
            else:
                inputs, targets, _, _ = batch
                ret = model(inputs.to(device, non_blocking=True).permute(1, 0, 2), record=rec)
                out = ret["output"]
                if not torch.isfinite(out).all():
                    return float("nan"), float("inf")
                if rec:
                    max_z = _state_max_abs(ret, spec["dynamics"])
                preds_all.append(out.cpu().numpy().reshape(-1))
                targets_all.append(targets.numpy().reshape(-1))
        yp, yt = np.concatenate(preds_all), np.concatenate(targets_all)
        if task == "mg":
            ss_tot = float(np.sum((yt - yt.mean()) ** 2))
            r2 = 0.0 if ss_tot == 0.0 else float(1.0 - np.sum((yt - yp) ** 2) / ss_tot)
            return 100.0 * r2, max_z
        return 100.0 * float(np.mean(yp == yt)), max_z

    ckpt_best = os.path.join(out_dir, "checkpoint_best.pt")
    ckpt_last = os.path.join(out_dir, "checkpoint_last.pt")
    metrics_path = os.path.join(out_dir, "metrics.csv")

    start_ep, best_val, best_test, best_epoch, status = 0, -float("inf"), float("nan"), -1, "ok"
    if os.path.isfile(ckpt_last) and os.path.isfile(metrics_path):
        state = torch.load(ckpt_last, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None and state.get("scheduler") is not None:
            scheduler.load_state_dict(state["scheduler"])
        start_ep = int(state["next_epoch"])
        best_val = float(state["best_val"])
        best_test = float(state["best_test"])
        best_epoch = int(state["best_epoch"])
        print(f"[RESUME] {spec['run_id']} from epoch {start_ep}/{spec['epochs']}", flush=True)

    mode = "a" if start_ep > 0 else "w"
    t_start = time.perf_counter()
    with open(metrics_path, mode, newline="") as f:
        writer = csv.writer(f)
        if start_ep == 0:
            writer.writerow(["epoch", "train_loss", "val_metric_pct", "test_metric_pct", "max_abs_z", "epoch_seconds", "status"])
        for ep in range(start_ep, spec["epochs"]):
            t0 = time.perf_counter()
            model.train()
            loss_sum, nb, diverged = 0.0, 0, False
            for batch in train_loader:
                optimizer.zero_grad()
                if task == "imdb":
                    token_ids, labels = batch
                    out = model(token_ids.to(device, non_blocking=True))["output"]
                    loss = loss_fn(out, labels.to(device, non_blocking=True))
                elif task == "smnist":
                    images, labels = batch
                    seq = images.reshape(images.size(0), 784, 1).permute(1, 0, 2).to(device, non_blocking=True)
                    out = model(seq)["output"]
                    loss = loss_fn(out, labels.to(device, non_blocking=True))
                else:
                    inputs, targets, _, prev = batch
                    out = model(inputs.to(device, non_blocking=True).permute(1, 0, 2))["output"]
                    loss = loss_fn(out, targets.to(device, non_blocking=True), prev.to(device, non_blocking=True))
                if not torch.isfinite(loss):
                    diverged = True
                    break
                loss.backward()
                if task in ("imdb", "mg"):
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
                f.flush()
                break

            val_m, max_z = evaluate(val_loader, record_first=True)
            if not np.isfinite(val_m) or max_z > 1e3:
                status = "diverged"
                writer.writerow([ep, round(loss_sum / max(nb, 1), 6), "nan", "nan",
                                 round(max_z, 3) if np.isfinite(max_z) else "inf", round(ep_s, 3), status])
                f.flush()
                break

            test_m, _ = evaluate(test_loader, record_first=False)
            if task == "imdb":
                scheduler.step(val_m)
            elif scheduler is not None:
                scheduler.step()

            if val_m > best_val:
                best_val, best_test, best_epoch = val_m, test_m, ep
                torch.save(model.state_dict(), ckpt_best)

            writer.writerow([ep, round(loss_sum / max(nb, 1), 6), round(val_m, 4), round(test_m, 4),
                             round(max_z, 4), round(ep_s, 3), "ok"])
            f.flush()

            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict() if scheduler is not None else None,
                "next_epoch": ep + 1,
                "best_val": best_val,
                "best_test": best_test,
                "best_epoch": best_epoch,
            }, ckpt_last)

    if os.path.isfile(ckpt_last):
        os.remove(ckpt_last)

    summary = {
        **spec,
        "status": status,
        "best_epoch": best_epoch,
        "best_val_metric_pct": round(best_val, 4) if np.isfinite(best_val) else None,
        "test_at_best_val_pct": round(best_test, 4) if np.isfinite(best_test) else None,
        "total_seconds": round(time.perf_counter() - t_start, 2),
        "device": str(device),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{spec['run_id']}] DONE status={status} best_val={summary['best_val_metric_pct']} test={summary['test_at_best_val_pct']}", flush=True)


def _safe_rc():
    rc = dict(RC_PARAMS)
    if shutil.which("latex") is None:
        rc.update({
            "text.usetex": False,
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "stix",
        })
        rc.pop("text.latex.preamble", None)
    return rc


def _load_curves_from_dir(task_dir, group_fn, scale=1.0, max_ep=40):
    by_g = defaultdict(list)
    for mpath in sorted(glob.glob(os.path.join(task_dir, "*", "metrics.csv"))):
        rdir = os.path.dirname(mpath)
        cpath = os.path.join(rdir, "config.json")
        if not os.path.isfile(cpath):
            continue
        cfg = json.load(open(cpath))
        vals = []
        with open(mpath) as f:
            for row in csv.DictReader(f):
                if row.get("status") != "ok":
                    break
                v = row.get("test_metric_pct")
                if v not in (None, "", "nan"):
                    vals.append(float(v) * scale)
        if vals:
            by_g[group_fn(cfg)].append(vals[:max_ep])
    out = {}
    for g, clist in by_g.items():
        L = max(len(c) for c in clist)
        arr = np.full((len(clist), L), np.nan, dtype=float)
        for i, c in enumerate(clist):
            arr[i, :len(c)] = c
        mean = np.nanmean(arr, axis=0)
        n_eff = np.sum(np.isfinite(arr), axis=0)
        sd = np.where(n_eff > 1, np.nanstd(arr, axis=0, ddof=1), 0.0)
        ci95 = np.where(n_eff > 1, 1.96 * sd / np.sqrt(np.maximum(n_eff, 1)), 0.0)
        out[g] = {"mean": mean, "ci95": ci95, "epochs": np.arange(L), "n": len(clist)}
    return out


def plot_all():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    apply_style()
    pct = r"$\%$" if shutil.which("latex") is not None else "%"

    panels_meta = [
        ("imdb", "(a) IMDb", f"Test accuracy ({pct})", (50.0, 90.0), 50.0, 1.0),
        ("smnist", "(b) sMNIST", f"Test accuracy ({pct})", (10.0, 100.0), 10.0, 1.0),
        ("mg_h1", r"(c) Mackey-Glass $H = 1$", r"Test $R^2$", (-0.5, 1.02), 0.0, 0.01),
        ("mg_h25", r"(d) Mackey-Glass $H = 25$", r"Test $R^2$", (-0.5, 1.02), 0.0, 0.01),
    ]

    # --- Fig. 5: Vertical 4-panel scaling (exact paper layout) ---
    with plt.rc_context(_safe_rc()):
        fig, axes = plt.subplots(4, 1, figsize=(7.0, 3.2 * 4), sharex=True)
        has_any = False
        for ax, (sub, title, ylabel, ylim, rg, sc) in zip(axes, panels_meta):
            curves = _load_curves_from_dir(os.path.join(P5_ROOT, "fig5_scaling", sub), lambda c: int(c["num_hidden"]), scale=sc, max_ep=40)
            ax.set_title(title, loc="left")
            ax.set_ylabel(ylabel)
            ax.set_ylim(*ylim)
            ax.grid(True, alpha=0.3)
            if not curves:
                continue
            has_any = True
            ns = sorted(curves.keys())
            colors = [mycmap(i / max(1, len(ns) - 1)) for i in range(len(ns))]
            labels = [rf"$N={n}$" for n in ns]
            ordered = {n: curves[n] for n in ns}
            legend_loc = "center right" if sub == "smnist" else "lower right"
            plot_epoch_curves_with_stats(
                ax, ordered, colors, labels=labels, ylabel=ylabel, xlabel=None,
                ylim=ylim, title=title, max_epoch=40, legend_fontsize=10,
                random_guess=rg, legend_loc=legend_loc,
            )
        if has_any:
            axes[-1].set_xlabel("Epoch")
            for ax in axes:
                ax.set_xlim(0, 40)
            fig.tight_layout()
            fig.savefig(os.path.join(PLOTS_DIR, "fig5_scaling_vertical_rk4.png"), dpi=300, bbox_inches="tight", transparent=True)
            print("[PLOT] Saved fig5_scaling_vertical_rk4.png", flush=True)
        plt.close(fig)

    # --- Fig. 5 (gamma_real = -0.05 comparison version for sMNIST & MG H=25) ---
    panels_meta_gr005 = [
        ("imdb", "(a) IMDb", f"Test accuracy ({pct})", (50.0, 90.0), 50.0, 1.0),
        ("smnist_gr005", r"(b) sMNIST ($\gamma_{\mathrm{real}}=-0.05$)", f"Test accuracy ({pct})", (10.0, 100.0), 10.0, 1.0),
        ("mg_h1", r"(c) Mackey-Glass $H = 1$", r"Test $R^2$", (-0.5, 1.02), 0.0, 0.01),
        ("mg_h25_gr005", r"(d) Mackey-Glass $H = 25$ ($\gamma_{\mathrm{real}}=-0.05$)", r"Test $R^2$", (-0.5, 1.02), 0.0, 0.01),
    ]
    if (glob.glob(os.path.join(P5_ROOT, "fig5_scaling", "smnist_gr005", "*", "metrics.csv")) or
            glob.glob(os.path.join(P5_ROOT, "fig5_scaling", "mg_h25_gr005", "*", "metrics.csv"))):
        with plt.rc_context(_safe_rc()):
            fig, axes = plt.subplots(4, 1, figsize=(7.0, 3.2 * 4), sharex=True)
            for ax, (sub, title, ylabel, ylim, rg, sc) in zip(axes, panels_meta_gr005):
                curves = _load_curves_from_dir(os.path.join(P5_ROOT, "fig5_scaling", sub), lambda c: int(c["num_hidden"]), scale=sc, max_ep=40)
                ax.set_title(title, loc="left")
                ax.set_ylabel(ylabel)
                ax.set_ylim(*ylim)
                ax.grid(True, alpha=0.3)
                if not curves:
                    continue
                ns = sorted(curves.keys())
                colors = [mycmap(i / max(1, len(ns) - 1)) for i in range(len(ns))]
                labels = [rf"$N={n}$" for n in ns]
                ordered = {n: curves[n] for n in ns}
                legend_loc = "center right" if "smnist" in sub else "lower right"
                plot_epoch_curves_with_stats(
                    ax, ordered, colors, labels=labels, ylabel=ylabel, xlabel=None,
                    ylim=ylim, title=title, max_epoch=40, legend_fontsize=10,
                    random_guess=rg, legend_loc=legend_loc,
                )
            axes[-1].set_xlabel("Epoch")
            for ax in axes:
                ax.set_xlim(0, 40)
            fig.tight_layout()
            fig.savefig(os.path.join(PLOTS_DIR, "fig5_scaling_vertical_rk4_gr005.png"), dpi=300, bbox_inches="tight", transparent=True)
            print("[PLOT] Saved fig5_scaling_vertical_rk4_gr005.png", flush=True)
            plt.close(fig)

    # Also plot MG H=25 gamma_real=0.00 scaling companion if present
    if glob.glob(os.path.join(P5_ROOT, "fig5_scaling", "mg_h25_gr000", "*", "metrics.csv")):
        panels_meta_gr000 = [
            ("imdb", "(a) IMDb", f"Test accuracy ({pct})", (50.0, 90.0), 50.0, 1.0),
            ("smnist_gr005", r"(b) sMNIST ($\gamma_{\mathrm{real}}=-0.05$)", f"Test accuracy ({pct})", (10.0, 100.0), 10.0, 1.0),
            ("mg_h1", r"(c) Mackey-Glass $H = 1$", r"Test $R^2$", (-0.5, 1.02), 0.0, 0.01),
            ("mg_h25_gr000", r"(d) Mackey-Glass $H = 25$ ($\gamma_{\mathrm{real}}=0.00$)", r"Test $R^2$", (-0.5, 1.02), 0.0, 0.01),
        ]
        with plt.rc_context(_safe_rc()):
            fig, axes = plt.subplots(4, 1, figsize=(7.0, 3.2 * 4), sharex=True)
            for ax, (sub, title, ylabel, ylim, rg, sc) in zip(axes, panels_meta_gr000):
                curves = _load_curves_from_dir(os.path.join(P5_ROOT, "fig5_scaling", sub), lambda c: int(c["num_hidden"]), scale=sc, max_ep=40)
                ax.set_title(title, loc="left")
                ax.set_ylabel(ylabel)
                ax.set_ylim(*ylim)
                ax.grid(True, alpha=0.3)
                if not curves:
                    continue
                ns = sorted(curves.keys())
                colors = [mycmap(i / max(1, len(ns) - 1)) for i in range(len(ns))]
                labels = [rf"$N={n}$" for n in ns]
                ordered = {n: curves[n] for n in ns}
                legend_loc = "center right" if "smnist" in sub else "lower right"
                plot_epoch_curves_with_stats(
                    ax, ordered, colors, labels=labels, ylabel=ylabel, xlabel=None,
                    ylim=ylim, title=title, max_epoch=40, legend_fontsize=10,
                    random_guess=rg, legend_loc=legend_loc,
                )
            axes[-1].set_xlabel("Epoch")
            for ax in axes:
                ax.set_xlim(0, 40)
            fig.tight_layout()
            fig.savefig(os.path.join(PLOTS_DIR, "fig5_scaling_vertical_rk4_gr000.png"), dpi=300, bbox_inches="tight", transparent=True)
            print("[PLOT] Saved fig5_scaling_vertical_rk4_gr000.png", flush=True)
            plt.close(fig)

    # --- Fig. 6: Vertical 4-panel nonlinearity ablation (exact paper layout) ---
    panels_meta_6 = [
        ("imdb", "(a) IMDb", f"Test accuracy ({pct})", (50.0, 90.0), 50.0, 1.0),
        ("smnist", "(b) sMNIST", f"Test accuracy ({pct})", (10.0, 100.0), 10.0, 1.0),
        ("mg_h1", r"(c) Mackey-Glass $H = 1$", r"Test $R^2$", (0.0, 1.02), 0.0, 0.01),
        ("mg_h25", r"(d) Mackey-Glass $H = 25$", r"Test $R^2$", (0.0, 1.02), 0.0, 0.01),
    ]
    vorder = [v[0] for v in VARIANTS]
    with plt.rc_context(_safe_rc()):
        fig, axes = plt.subplots(4, 1, figsize=(7.0, 3.2 * 4), sharex=True)
        has_any = False
        for ax, (sub, title, ylabel, ylim, rg, sc) in zip(axes, panels_meta_6):
            curves = _load_curves_from_dir(os.path.join(P5_ROOT, "fig6_ablation", sub), lambda c: c["variant"], scale=sc, max_ep=200)
            ax.set_title(title, loc="left")
            ax.set_ylabel(ylabel)
            ax.set_ylim(*ylim)
            ax.grid(True, alpha=0.3)
            if not curves:
                continue
            has_any = True
            present = [v for v in vorder if v in curves]
            ordered = {v: curves[v] for v in present}
            colors = [ABLATION_COLORS[vorder.index(v)] for v in present]
            # Pad curves to common length for zoom inset safety
            gl = max(len(c["mean"]) for c in ordered.values())
            for c in ordered.values():
                if len(c["mean"]) < gl:
                    pn = gl - len(c["mean"])
                    c["mean"] = np.concatenate([c["mean"], np.full(pn, c["mean"][-1])])
                    c["ci95"] = np.concatenate([c["ci95"], np.full(pn, c["ci95"][-1])])
                    c["epochs"] = np.arange(gl)
            plot_epoch_curves_with_stats(
                ax, ordered, colors, labels=present, ylabel=ylabel, xlabel=None,
                ylim=ylim, title=title, max_epoch=200, legend_fontsize=10,
                random_guess=rg, legend_loc="lower right",
            )
            # Additionally overlay gamma_real = -0.05 SL variants (dashed) if present
            if sub in ("smnist", "mg_h25"):
                extra = _load_curves_from_dir(os.path.join(P5_ROOT, "fig6_ablation", f"{sub}_gr005"), lambda c: c["variant"], scale=sc, max_ep=200)
                for vkey, col in (("SL", thesis_red), ("SL w/o tanh", (0.85, 0.45, 0.5))):
                    if vkey in extra:
                        m = np.concatenate([[rg], extra[vkey]["mean"]])
                        c = np.concatenate([[0.0], extra[vkey]["ci95"]])
                        ep_x = np.arange(len(m))
                        ax.fill_between(ep_x, m - c, m + c, color=col, alpha=0.12, linewidth=0)
                        ax.plot(ep_x, m, linestyle="--", linewidth=2.0, color=col, label=rf"{vkey} ($\gamma_r=-0.05$)")
                if extra:
                    ax.legend(loc="lower right", fontsize=8.5, ncol=2)
            if sub == "imdb" and gl >= 10:
                inset = ax.inset_axes([0.66, 0.56, 0.31, 0.36], zorder=5)
                inset.set_facecolor("white")
                start = int(gl * 0.8)
                lo, hi = np.inf, -np.inf
                for (lbl, st), col in zip(ordered.items(), colors):
                    ep_s, m_s, c_s = st["epochs"][start:], st["mean"][start:], st["ci95"][start:]
                    inset.plot(ep_s, m_s, color=col, linewidth=1.2)
                    inset.fill_between(ep_s, m_s - c_s, m_s + c_s, color=col, alpha=0.2, linewidth=0)
                    lo, hi = min(lo, np.nanmin(m_s - c_s)), max(hi, np.nanmax(m_s + c_s))
                if np.isfinite(lo) and np.isfinite(hi):
                    pad = 0.1 * max(hi - lo, 1e-3)
                    inset.set_ylim(lo - pad, hi + pad)
                inset.set_xlim(start, gl - 1)
                inset.tick_params(labelsize=8)
                inset.grid(True, alpha=0.3)
        if has_any:
            axes[-1].set_xlabel("Epoch")
            for ax in axes:
                ax.set_xlim(0, 200)
            fig.tight_layout()
            fig.savefig(os.path.join(PLOTS_DIR, "fig6_ablation_vertical_rk4.png"), dpi=300, bbox_inches="tight", transparent=True)
            print("[PLOT] Saved fig6_ablation_vertical_rk4.png", flush=True)
        plt.close(fig)

    # --- Fig. 6 (Publication-ready: clean 6 solid lines, sMNIST SL/SL w/o tanh at gamma_real=-0.05, no dashed overlays) ---
    with plt.rc_context(_safe_rc()):
        fig, axes = plt.subplots(4, 1, figsize=(7.0, 3.2 * 4), sharex=True)
        has_any = False
        for ax, (sub, title, ylabel, ylim, rg, sc) in zip(axes, panels_meta_6):
            curves = _load_curves_from_dir(os.path.join(P5_ROOT, "fig6_ablation", sub), lambda c: c["variant"], scale=sc, max_ep=200)
            if sub == "smnist":
                extra = _load_curves_from_dir(os.path.join(P5_ROOT, "fig6_ablation", "smnist_gr005"), lambda c: c["variant"], scale=sc, max_ep=200)
                for vkey in ("SL", "SL w/o tanh"):
                    if vkey in extra:
                        curves[vkey] = extra[vkey]
            ax.set_title(title, loc="left")
            ax.set_ylabel(ylabel)
            ax.set_ylim(*ylim)
            ax.grid(True, alpha=0.3)
            if not curves:
                continue
            has_any = True
            present = [v for v in vorder if v in curves]
            ordered = {v: curves[v] for v in present}
            colors = [ABLATION_COLORS[vorder.index(v)] for v in present]
            gl = max(len(c["mean"]) for c in ordered.values())
            for c in ordered.values():
                if len(c["mean"]) < gl:
                    pn = gl - len(c["mean"])
                    c["mean"] = np.concatenate([c["mean"], np.full(pn, c["mean"][-1])])
                    c["ci95"] = np.concatenate([c["ci95"], np.full(pn, c["ci95"][-1])])
                    c["epochs"] = np.arange(gl)
            plot_epoch_curves_with_stats(
                ax, ordered, colors, labels=present, ylabel=ylabel, xlabel=None,
                ylim=ylim, title=title, max_epoch=200, legend_fontsize=10.5,
                random_guess=rg, legend_loc="lower right",
            )
            if sub == "imdb" and gl >= 10:
                inset = ax.inset_axes([0.66, 0.56, 0.31, 0.36], zorder=5)
                inset.set_facecolor("white")
                start = int(gl * 0.8)
                lo, hi = np.inf, -np.inf
                for (lbl, st), col in zip(ordered.items(), colors):
                    ep_s, m_s, c_s = st["epochs"][start:], st["mean"][start:], st["ci95"][start:]
                    inset.plot(ep_s, m_s, color=col, linewidth=1.2)
                    inset.fill_between(ep_s, m_s - c_s, m_s + c_s, color=col, alpha=0.2, linewidth=0)
                    lo, hi = min(lo, np.nanmin(m_s - c_s)), max(hi, np.nanmax(m_s + c_s))
                if np.isfinite(lo) and np.isfinite(hi):
                    pad = 0.1 * max(hi - lo, 1e-3)
                    inset.set_ylim(lo - pad, hi + pad)
                inset.set_xlim(start, gl - 1)
                inset.tick_params(labelsize=8)
                inset.grid(True, alpha=0.3)
        if has_any:
            axes[-1].set_xlabel("Epoch")
            for ax in axes:
                ax.set_xlim(0, 200)
            fig.tight_layout()
            pub_path = os.path.join(PLOTS_DIR, "fig6_ablation_vertical_rk4_pub.png")
            fig.savefig(pub_path, dpi=300, bbox_inches="tight", transparent=True)
            print("[PLOT] Saved fig6_ablation_vertical_rk4_pub.png", flush=True)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", choices=[
        "fig5_imdb", "fig5_smnist", "fig5_mg_h1", "fig5_mg_h25",
        "fig5_mg_h25_gr000", "fig5_mg_h25_gr005", "fig5_smnist_gr005",
        "fig6_imdb", "fig6_smnist", "fig6_mg_h1", "fig6_mg_h25",
        "fig6_mg_h25_gr005", "fig6_smnist_gr005",
    ])
    p.add_argument("--task-idx", type=int, default=None)
    p.add_argument("--plot", action="store_true")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    args = p.parse_args()

    if "TORCH_NUM_THREADS" in os.environ:
        torch.set_num_threads(int(os.environ["TORCH_NUM_THREADS"]))
    if args.plot:
        plot_all()
        return
    specs = get_specs(args.exp)
    if args.task_idx is None or args.task_idx < 0 or args.task_idx >= len(specs):
        raise ValueError(f"--task-idx must be in [0, {len(specs) - 1}]")
    run_one(specs[args.task_idx], resolve_device(args.device))


if __name__ == "__main__":
    main()
