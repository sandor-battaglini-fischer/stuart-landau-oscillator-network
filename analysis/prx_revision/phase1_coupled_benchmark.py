"""Phase 1.2: Task-level compute cost (CPU vs GPU) and coupled ODE fidelity benchmark.

Modes:
  --mode cost     : 1-epoch timing + peak RAM/VRAM across IMDb, MG H=25, sMNIST x 3 integrators.
  --mode fidelity : Train one of the 18 coupled runs (--task-idx 0..17), save best-val checkpoint,
                    and evaluate frozen weights under trained integrator vs RK4 h=0.25 (K=4).
"""
import argparse
import csv
import json
import math
import os
import resource
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from training.train_imdb import SLONWithEmbedding, collate_batch, load_glove_vectors, load_imdb_data
from training.train_mackey_glass import NormalizedErrorLoss, build_dataloaders as build_mg_loaders, make_scheduler as make_mg_scheduler
from utils.device import resolve_device, seed_all
from utils.model_factory import build_oscillator

OUT_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision", "phase1_integrator_benchmark")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

INTEGRATORS = {
    "euler_h1": ("euler", 1.0, 1),
    "euler_h025": ("euler", 0.25, 4),
    "rk4_h1": ("rk4", 1.0, 1),
}

# 18 coupled fidelity runs specified in SIMULATION_RUNBOOK.md Section 1.2
FIDELITY_SPECS = []
for _integ in ("euler_h1", "euler_h025", "rk4_h1"):
    FIDELITY_SPECS.append({"task": "imdb", "lam": -0.08, "integrator_key": _integ})
for _lam in (-0.05, 0.0):
    for _integ in ("euler_h1", "euler_h025", "rk4_h1"):
        FIDELITY_SPECS.append({"task": "mg_h25", "lam": _lam, "integrator_key": _integ})
for _lam in (-0.05, 0.0, 0.10):
    for _integ in ("euler_h1", "euler_h025", "rk4_h1"):
        FIDELITY_SPECS.append({"task": "smnist", "lam": _lam, "integrator_key": _integ})


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def peak_mem_mb(device):
    ram_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if device.type == "cuda" else 0.0
    return ram_mb, vram_mb


def build_task(task, lam, integrator_key, device, seed=1, epochs_override=None):
    integ, h, K = INTEGRATORS[integrator_key]
    seed_all(seed, device)
    pin = device.type == "cuda"

    if task == "imdb":
        max_len, embed_dim, num_hidden, batch_size = 175, 100, 9, 64
        omega = 2.0 * math.pi / max_len
        alpha, gamma_real, gamma_imag = 0.04, -0.1, 0.0
        epochs = epochs_override or 20
        patience = 10
        vocab, train_data, test_data = load_imdb_data(os.path.join(DATA_DIR, "imdb_cache"), 2, max_len)
        pad_idx = vocab.word2idx["<pad>"]
        glove_path = os.path.join(DATA_DIR, "glove", "glove.6B.100d.txt")
        emb_w = load_glove_vectors(glove_path, vocab, embed_dim)
        gen = torch.Generator().manual_seed(seed)
        train_data = [train_data[i] for i in torch.randperm(len(train_data), generator=gen).tolist()]
        test_data = [test_data[i] for i in torch.randperm(len(test_data), generator=gen).tolist()]
        valid_data, train_data = train_data[:5000], train_data[5000:]
        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, collate_fn=collate_batch, pin_memory=pin)
        val_loader = DataLoader(valid_data, batch_size=1000, shuffle=False, collate_fn=collate_batch, pin_memory=pin)
        test_loader = DataLoader(test_data, batch_size=1000, shuffle=False, collate_fn=collate_batch, pin_memory=pin)
        model = SLONWithEmbedding(
            len(vocab), embed_dim, num_hidden, 2, h, alpha, omega, 0.01, pad_idx,
            dropout=0.3, embedding_weights=emb_w, lambda_param=lam, gamma_real=gamma_real,
            gamma_imag=gamma_imag, dynamics="sl", use_tanh=True, integrator=integ, substeps=K,
        ).to(device)
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW([
            {"params": model.embedding.parameters(), "lr": 5e-4},
            {"params": model.slon.parameters(), "lr": 1e-3},
        ], lr=1e-3, weight_decay=0.05)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6)
        cfg = dict(task=task, num_hidden=num_hidden, seq_len=max_len, lam=lam, omega=omega, alpha=alpha,
                   gamma_real=gamma_real, gamma_imag=gamma_imag, epochs=epochs, patience=patience,
                   batch_size=batch_size, lr=1e-3, integrator_key=integrator_key, integrator=integ, h=h, K=K,
                   seed=seed, device=str(device), git_hash=git_hash())
        return model, model.slon, train_loader, val_loader, test_loader, loss_fn, optimizer, scheduler, cfg

    if task == "mg_h25":
        num_hidden, input_length, horizon, batch_size = 50, 50, 25, 64
        omega, alpha, gamma_real, gamma_imag = 0.15, 0.04, -0.1, 0.0
        epochs = epochs_override or 50
        patience = 10
        train_loader, val_loader, test_loader, _, _, _ = build_mg_loaders(
            series_length=20000, input_length=input_length, horizon=horizon, batch_size=batch_size,
            val_fraction=0.1, test_fraction=0.1, tau=17.0, delta_t=1.0, beta=0.2, gamma_mg=0.1,
            n=10.0, x0=1.2, seed=seed, remove_top_n_freqs=0, strict_windows=True,
        )
        model = build_oscillator(
            "sl", 1, num_hidden, 1, h, alpha, omega, 0.01,
            lambda_param=lam, gamma_real=gamma_real, gamma_imag=gamma_imag,
            use_tanh=True, integrator=integ, substeps=K,
        ).to(device)
        loss_fn = NormalizedErrorLoss(epsilon=1e-3, max_ratio=100.0, min_denominator=1e-4)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-5)
        ns = argparse.Namespace(epochs=epochs, lr_decay_power=1.0, min_lr_ratio=0.0)
        scheduler = make_mg_scheduler(optimizer, ns)
        cfg = dict(task=task, num_hidden=num_hidden, seq_len=input_length, horizon=horizon, strict_windows=True,
                   lam=lam, omega=omega, alpha=alpha, gamma_real=gamma_real, gamma_imag=gamma_imag,
                   epochs=epochs, patience=patience, batch_size=batch_size, lr=1e-2,
                   integrator_key=integrator_key, integrator=integ, h=h, K=K,
                   seed=seed, device=str(device), git_hash=git_hash())
        return model, model, train_loader, val_loader, test_loader, loss_fn, optimizer, scheduler, cfg

    if task == "smnist":
        num_hidden, batch_size = 50, 64
        omega = 2.0 * math.pi / 28.0
        alpha, gamma_real, gamma_imag = 0.04, -0.1, 0.0
        epochs = epochs_override or 20
        patience = 5
        transform = torchvision.transforms.ToTensor()
        train_set = torchvision.datasets.MNIST(root=DATA_DIR, train=True, transform=transform, download=False)
        test_set = torchvision.datasets.MNIST(root=DATA_DIR, train=False, transform=transform, download=False)
        train_set, valid_set = torch.utils.data.random_split(train_set, [len(train_set) - 1000, 1000])
        train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, pin_memory=pin)
        val_loader = DataLoader(valid_set, batch_size=1000, shuffle=False, pin_memory=pin)
        test_loader = DataLoader(test_set, batch_size=1000, shuffle=False, pin_memory=pin)
        model = build_oscillator(
            "sl", 1, num_hidden, 10, h, alpha, omega, 0.01,
            lambda_param=lam, gamma_real=gamma_real, gamma_imag=gamma_imag,
            use_tanh=True, integrator=integ, substeps=K,
        ).to(device)
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        scheduler = None
        cfg = dict(task=task, num_hidden=num_hidden, seq_len=784, lam=lam, omega=omega, alpha=alpha,
                   gamma_real=gamma_real, gamma_imag=gamma_imag, epochs=epochs, patience=patience,
                   batch_size=batch_size, lr=1e-2, integrator_key=integrator_key, integrator=integ, h=h, K=K,
                   seed=seed, device=str(device), git_hash=git_hash())
        return model, model, train_loader, val_loader, test_loader, loss_fn, optimizer, scheduler, cfg

    raise ValueError(f"Unknown task: {task}")


def forward_batch(task, model, batch, device, record=False):
    if task == "imdb":
        token_ids, labels = batch
        token_ids = token_ids.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        ret = model(token_ids, record=record)
        return ret, labels, None
    if task == "mg_h25":
        inputs, targets, _, prev = batch
        inputs = inputs.to(device, non_blocking=True).permute(1, 0, 2)
        targets = targets.to(device, non_blocking=True)
        prev = prev.to(device, non_blocking=True)
        ret = model(inputs, record=record)
        return ret, targets, prev
    if task == "smnist":
        images, labels = batch
        seq = images.reshape(-1, 1, 784).permute(2, 0, 1).to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        ret = model(seq, record=record)
        return ret, labels, None
    raise ValueError(task)


def train_one_epoch(task, model, train_loader, loss_fn, optimizer, device):
    model.train()
    loss_sum, n_batches = 0.0, 0
    diverged = False
    for batch in train_loader:
        optimizer.zero_grad()
        ret, targets, prev = forward_batch(task, model, batch, device, record=False)
        out = ret["output"]
        loss = loss_fn(out, targets, prev) if task == "mg_h25" else loss_fn(out, targets)
        if not torch.isfinite(loss):
            diverged = True
            break
        loss.backward()
        if task in ("imdb", "mg_h25"):
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if not torch.isfinite(grad_norm):
                diverged = True
                break
        optimizer.step()
        loss_sum += float(loss.item())
        n_batches += 1
    return loss_sum / max(n_batches, 1), diverged


@torch.no_grad()
def evaluate_task(task, model, loader, device, record_first_batch=False):
    model.eval()
    preds_all, targets_all = [], []
    first_states = None
    max_abs_z = 0.0
    for bidx, batch in enumerate(loader):
        rec = record_first_batch and bidx == 0
        ret, targets, _ = forward_batch(task, model, batch, device, record=rec)
        out = ret["output"]
        if not torch.isfinite(out).all():
            return float("nan"), float("inf"), None
        if rec:
            zr, zi = ret["rec_z_real"], ret["rec_z_imag"]
            z_abs = torch.sqrt(zr * zr + zi * zi)
            max_abs_z = float(z_abs.max().item())
            first_states = (zr.cpu().numpy(), zi.cpu().numpy())
        if task == "mg_h25":
            preds_all.append(out.cpu().numpy().reshape(-1))
            targets_all.append(targets.cpu().numpy().reshape(-1))
        else:
            preds_all.append(out.argmax(dim=1).cpu().numpy())
            targets_all.append(targets.cpu().numpy())

    y_pred = np.concatenate(preds_all)
    y_true = np.concatenate(targets_all)
    if task == "mg_h25":
        ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
        metric = 0.0 if ss_tot == 0.0 else float(1.0 - np.sum((y_true - y_pred) ** 2) / ss_tot)
        metric_pct = 100.0 * metric  # R^2 as % for unified comparison
    else:
        metric_pct = 100.0 * float(np.mean(y_pred == y_true))
    return metric_pct, max_abs_z, first_states


def run_cost_benchmark(device):
    cost_tasks = [
        ("imdb", -0.08),
        ("mg_h25", -0.05),
        ("smnist", -0.05),
    ]
    rows = []
    for task, lam in cost_tasks:
        for integ_key in ("euler_h1", "euler_h025", "rk4_h1"):
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            model, _, train_loader, val_loader, _, loss_fn, optimizer, _, cfg = build_task(
                task, lam, integ_key, device, seed=1, epochs_override=1,
            )
            # Warmup 3 batches
            model.train()
            for bi, batch in enumerate(train_loader):
                if bi >= 3:
                    break
                optimizer.zero_grad()
                ret, targets, prev = forward_batch(task, model, batch, device)
                loss = loss_fn(ret["output"], targets, prev) if task == "mg_h25" else loss_fn(ret["output"], targets)
                loss.backward()
                optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

            t0 = time.perf_counter()
            tr_loss, diverged = train_one_epoch(task, model, train_loader, loss_fn, optimizer, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            epoch_s = time.perf_counter() - t0
            val_metric, max_abs_z, _ = evaluate_task(task, model, val_loader, device, record_first_batch=True)
            ram_mb, vram_mb = peak_mem_mb(device)

            row = {
                "task": task,
                "integrator_key": integ_key,
                "device": device.type,
                "epoch_seconds": round(epoch_s, 3),
                "train_loss": round(tr_loss, 5) if np.isfinite(tr_loss) else None,
                "val_metric_pct": round(val_metric, 3) if np.isfinite(val_metric) else None,
                "max_abs_z": round(max_abs_z, 4) if np.isfinite(max_abs_z) else None,
                "diverged": diverged,
                "peak_ram_mb": round(ram_mb, 1),
                "peak_vram_mb": round(vram_mb, 1),
            }
            rows.append(row)
            print(f"[COST {device.type:4s}] {task:7s} {integ_key:10s}: {epoch_s:7.2f}s/ep | "
                  f"loss={tr_loss:.4f} | val={val_metric:.2f}% | RAM={ram_mb:.0f}MB VRAM={vram_mb:.0f}MB", flush=True)

    os.makedirs(OUT_ROOT, exist_ok=True)
    out_path = os.path.join(OUT_ROOT, f"cost_{device.type}.json")
    with open(out_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"Saved {out_path}")


def run_fidelity_task(task_idx, device):
    spec = FIDELITY_SPECS[task_idx]
    task, lam, integ_key = spec["task"], spec["lam"], spec["integrator_key"]
    run_id = f"{task}_lam{lam:+.2f}_{integ_key}".replace("+", "pos").replace("-", "neg").replace(".", "p")
    run_dir = os.path.join(OUT_ROOT, "coupled", run_id)
    os.makedirs(run_dir, exist_ok=True)

    model, slon_core, train_loader, val_loader, test_loader, loss_fn, optimizer, scheduler, cfg = build_task(
        task, lam, integ_key, device, seed=1,
    )
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    best_val = -float("inf")
    best_epoch = -1
    patience_counter = 0
    ckpt_path = os.path.join(run_dir, "checkpoint_best.pt")
    metrics_path = os.path.join(run_dir, "metrics.csv")
    status = "ok"
    epoch_times = []

    with open(metrics_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_metric_pct", "max_abs_z", "epoch_seconds", "status"])
        for ep in range(cfg["epochs"]):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            tr_loss, diverged = train_one_epoch(task, model, train_loader, loss_fn, optimizer, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            ep_s = time.perf_counter() - t0
            epoch_times.append(ep_s)

            if diverged:
                status = "diverged"
                writer.writerow([ep, "nan", "nan", "inf", round(ep_s, 3), status])
                f.flush()
                print(f"[{run_id}] ep {ep}: DIVERGED (NaN/Inf loss)", flush=True)
                break

            val_metric, max_abs_z, _ = evaluate_task(task, model, val_loader, device, record_first_batch=True)
            if not np.isfinite(val_metric) or max_abs_z > 1e3:
                status = "diverged"
                writer.writerow([ep, round(tr_loss, 6), "nan", round(max_abs_z, 3) if np.isfinite(max_abs_z) else "inf", round(ep_s, 3), status])
                f.flush()
                print(f"[{run_id}] ep {ep}: DIVERGED (|z|_max={max_abs_z})", flush=True)
                break

            if scheduler is not None:
                if task == "imdb":
                    scheduler.step(val_metric)
                else:
                    scheduler.step()

            is_best = val_metric > best_val
            if is_best:
                best_val = val_metric
                best_epoch = ep
                patience_counter = 0
                torch.save(model.state_dict(), ckpt_path)
            else:
                patience_counter += 1

            writer.writerow([ep, round(tr_loss, 6), round(val_metric, 4), round(max_abs_z, 4), round(ep_s, 3), "ok"])
            f.flush()
            print(f"[{run_id}] ep {ep:02d}/{cfg['epochs']} ({ep_s:.1f}s): loss={tr_loss:.4f} val={val_metric:.2f}% |z|max={max_abs_z:.3f}"
                  + (" [BEST]" if is_best else ""), flush=True)

            if patience_counter >= cfg["patience"]:
                print(f"[{run_id}] early stop at ep {ep} (best_epoch={best_epoch}, best_val={best_val:.2f}%)", flush=True)
                break

    summary = {
        "run_id": run_id,
        "task": task,
        "lam": lam,
        "integrator_key": integ_key,
        "status": status,
        "best_epoch": best_epoch,
        "best_val_metric_pct": round(best_val, 4) if np.isfinite(best_val) else None,
        "mean_epoch_seconds": round(float(np.mean(epoch_times)), 3) if epoch_times else None,
        "device": device.type,
    }

    if os.path.isfile(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        # (a) Evaluate with trained integrator
        trained_test, trained_max_z, trained_states = evaluate_task(task, model, test_loader, device, record_first_batch=True)

        # (b) Freeze weights and evaluate with continuous-time reference: RK4 at h=0.25 (K=4)
        orig_integ, orig_h, orig_K = slon_core.integrator, slon_core.h, slon_core.substeps
        slon_core.integrator, slon_core.h, slon_core.substeps = "rk4", 0.25, 4
        ref_test, ref_max_z, ref_states = evaluate_task(task, model, test_loader, device, record_first_batch=True)
        slon_core.integrator, slon_core.h, slon_core.substeps = orig_integ, orig_h, orig_K

        drop = abs(trained_test - ref_test) if (np.isfinite(trained_test) and np.isfinite(ref_test)) else float("inf")
        rel_state_err = float("inf")
        if trained_states is not None and ref_states is not None:
            tr_r, tr_i = trained_states
            rf_r, rf_i = ref_states
            diff = np.sqrt((tr_r - rf_r) ** 2 + (tr_i - rf_i) ** 2)
            norm = np.sqrt(rf_r ** 2 + rf_i ** 2)
            # Max over time & batch of L2 state error relative to L2 state norm
            diff_l2 = np.linalg.norm(diff, axis=-1)
            norm_l2 = np.linalg.norm(norm, axis=-1)
            rel_state_err = float(np.max(diff_l2 / np.maximum(norm_l2, 1e-8)))

        summary.update({
            "trained_test_metric_pct": round(trained_test, 4) if np.isfinite(trained_test) else None,
            "rk4_h025_test_metric_pct": round(ref_test, 4) if np.isfinite(ref_test) else None,
            "metric_drop_pct": round(drop, 4) if np.isfinite(drop) else None,
            "fidelity_pass": bool(np.isfinite(drop) and drop < 1.0),
            "max_rel_state_err": round(rel_state_err, 6) if np.isfinite(rel_state_err) else None,
            "trained_test_max_z": round(trained_max_z, 4) if np.isfinite(trained_max_z) else None,
            "rk4_h025_test_max_z": round(ref_max_z, 4) if np.isfinite(ref_max_z) else None,
        })
        print(f"[{run_id}] FROZEN CHECK: trained={trained_test:.2f}% vs RK4-h0.25={ref_test:.2f}% | "
              f"drop={drop:.3f}% ({'PASS' if summary['fidelity_pass'] else 'FAIL'}) | "
              f"max_rel_state_err={rel_state_err:.4e}", flush=True)
    else:
        summary.update({
            "trained_test_metric_pct": None,
            "rk4_h025_test_metric_pct": None,
            "metric_drop_pct": None,
            "fidelity_pass": False,
            "max_rel_state_err": None,
        })

    with open(os.path.join(run_dir, "fidelity_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


def run_eval_only(task_idx, device):
    spec = FIDELITY_SPECS[task_idx]
    task, lam, integ_key = spec["task"], spec["lam"], spec["integrator_key"]
    run_id = f"{task}_lam{lam:+.2f}_{integ_key}".replace("+", "pos").replace("-", "neg").replace(".", "p")
    run_dir = os.path.join(OUT_ROOT, "coupled", run_id)
    ckpt_path = os.path.join(run_dir, "checkpoint_best.pt")
    metrics_path = os.path.join(run_dir, "metrics.csv")
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    best_val, best_epoch, ep_times = -float("inf"), -1, []
    if os.path.isfile(metrics_path):
        with open(metrics_path) as f:
            for row in csv.DictReader(f):
                try:
                    v = float(row["val_metric_pct"])
                    ep = int(row["epoch"])
                    ep_times.append(float(row["epoch_seconds"]))
                    if np.isfinite(v) and v > best_val:
                        best_val, best_epoch = v, ep
                except Exception:
                    pass

    model, slon_core, _, _, test_loader, _, _, _, _ = build_task(task, lam, integ_key, device, seed=1)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    trained_test, trained_max_z, trained_states = evaluate_task(task, model, test_loader, device, record_first_batch=True)
    orig_integ, orig_h, orig_K = slon_core.integrator, slon_core.h, slon_core.substeps
    slon_core.integrator, slon_core.h, slon_core.substeps = "rk4", 0.25, 4
    ref_test, ref_max_z, ref_states = evaluate_task(task, model, test_loader, device, record_first_batch=True)
    slon_core.integrator, slon_core.h, slon_core.substeps = orig_integ, orig_h, orig_K

    drop = abs(trained_test - ref_test) if (np.isfinite(trained_test) and np.isfinite(ref_test)) else float("inf")
    rel_state_err = float("inf")
    if trained_states is not None and ref_states is not None:
        tr_r, tr_i = trained_states
        rf_r, rf_i = ref_states
        diff = np.sqrt((tr_r - rf_r) ** 2 + (tr_i - rf_i) ** 2)
        norm = np.sqrt(rf_r ** 2 + rf_i ** 2)
        rel_state_err = float(np.max(np.linalg.norm(diff, axis=-1) / np.maximum(np.linalg.norm(norm, axis=-1), 1e-8)))

    summary = {
        "run_id": run_id,
        "task": task,
        "lam": lam,
        "integrator_key": integ_key,
        "status": f"ok (ep0..{len(ep_times)-1}, walltime)",
        "best_epoch": best_epoch,
        "best_val_metric_pct": round(best_val, 4) if np.isfinite(best_val) else None,
        "mean_epoch_seconds": round(float(np.mean(ep_times)), 3) if ep_times else None,
        "device": device.type,
        "trained_test_metric_pct": round(trained_test, 4) if np.isfinite(trained_test) else None,
        "rk4_h025_test_metric_pct": round(ref_test, 4) if np.isfinite(ref_test) else None,
        "metric_drop_pct": round(drop, 4) if np.isfinite(drop) else None,
        "fidelity_pass": bool(np.isfinite(drop) and drop < 1.0),
        "max_rel_state_err": round(rel_state_err, 6) if np.isfinite(rel_state_err) else None,
        "trained_test_max_z": round(trained_max_z, 4) if np.isfinite(trained_max_z) else None,
        "rk4_h025_test_max_z": round(ref_max_z, 4) if np.isfinite(ref_max_z) else None,
    }
    print(f"[{run_id}] FROZEN CHECK (eval-only): trained={trained_test:.2f}% vs RK4-h0.25={ref_test:.2f}% | "
          f"drop={drop:.3f}% ({'PASS' if summary['fidelity_pass'] else 'FAIL'}) | "
          f"max_rel_state_err={rel_state_err:.4e}", flush=True)
    with open(os.path.join(run_dir, "fidelity_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["cost", "fidelity", "eval-only"], required=True)
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    p.add_argument("--task-idx", type=int, default=0)
    args = p.parse_args()

    if "TORCH_NUM_THREADS" in os.environ:
        torch.set_num_threads(int(os.environ["TORCH_NUM_THREADS"]))
    device = resolve_device(args.device)
    print(f"Device: {device}, torch threads: {torch.get_num_threads()}", flush=True)

    if args.mode == "cost":
        run_cost_benchmark(device)
    elif args.mode == "eval-only":
        run_eval_only(args.task_idx, device)
    else:
        run_fidelity_task(args.task_idx, device)


if __name__ == "__main__":
    main()
