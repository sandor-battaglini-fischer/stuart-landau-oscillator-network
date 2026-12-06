"""Phase 2 unified training runner for Priorities 1B, 1C (ablation, MG H=25, N=128), and 1D (periodicity).

Every run writes under results/prx_revision/<exp_dir>/<run_id>/:
  config.json, metrics.csv, checkpoint_best.pt, run_summary.json
Enforces blow-up guard (NaN loss or |z|.max() > 1e3 -> status="diverged") and skips completed runs.
"""
import argparse
import csv
import json
import math
import os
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

from training.train_mackey_glass import NormalizedErrorLoss, build_dataloaders as build_mg_loaders, make_scheduler as make_mg_scheduler
from utils.device import resolve_device, seed_all
from utils.model_factory import build_oscillator

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

SEEDS = [0, 1, 2]
OMEGA_SMNIST = 2.0 * math.pi / 28.0
PERIODICITY_OMEGAS = [0.05, 0.075, 0.10, 0.125, 0.150, 0.175, 0.20, 0.2244, 0.25, 0.275, 0.30, 0.325, 0.35]


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def get_specs(exp_name):
    specs = []
    if exp_name == "p1b_smnist_step":
        out_base = os.path.join(REV_ROOT, "task3_smnist_step_size")
        for integ_key, integ, h, K in (("euler_h1", "euler", 1.0, 1), ("rk4_h1", "rk4", 1.0, 1)):
            for lam in (-0.10, -0.05, 0.0, 0.05, 0.10):
                for seed in SEEDS:
                    rid = f"smnist_{integ_key}_lam{lam:+.2f}_s{seed}".replace("+", "pos").replace("-", "neg").replace(".", "p")
                    specs.append(dict(
                        run_id=rid, out_dir=os.path.join(out_base, rid), task="smnist", condition="A_orig",
                        dynamics="sl", use_tanh=True, num_hidden=50, lam=lam, omega=OMEGA_SMNIST,
                        alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-2, batch_size=64,
                        epochs=20, patience=5, integrator_key=integ_key, integrator=integ, h=h, K=K, seed=seed,
                    ))
        return specs

    if exp_name == "p1c_smnist_ablation":
        out_base = os.path.join(REV_ROOT, "task_1c_smnist_ablation")
        variants = [
            ("SL", "sl", True), ("SL_no_tanh", "sl", False),
            ("LO", "lo", True), ("LO_no_tanh", "lo", False),
            ("DHO", "dho", True), ("DHO_no_tanh", "dho", False),
        ]
        for vname, dyn, ut in variants:
            for seed in SEEDS:
                rid = f"smnist_{vname}_rk4_h1_s{seed}"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(out_base, rid), task="smnist", condition="A_orig",
                    variant=vname, dynamics=dyn, use_tanh=ut, num_hidden=50, lam=-0.05, omega=OMEGA_SMNIST,
                    alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-2, batch_size=64,
                    epochs=20, patience=5, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
                ))
        return specs

    if exp_name == "p1c_mg_lambda":
        out_base = os.path.join(REV_ROOT, "task_1c_mg_h25_lambda")
        for lam in (-0.20, -0.10, -0.05, 0.0, 0.10):
            for seed in SEEDS:
                rid = f"mg_h25_rk4_h1_lam{lam:+.2f}_s{seed}".replace("+", "pos").replace("-", "neg").replace(".", "p")
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(out_base, rid), task="mg_h25",
                    dynamics="sl", use_tanh=True, num_hidden=50, input_length=50, horizon=25, strict_windows=True,
                    lam=lam, omega=0.15, alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-2, batch_size=64,
                    epochs=50, patience=10, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
                ))
        return specs

    if exp_name == "p1c_smnist_n128":
        out_base = os.path.join(REV_ROOT, "task_1c_smnist_n128")
        for seed in SEEDS:
            rid = f"smnist_N128_lampos0p10_rk4_h1_s{seed}"
            specs.append(dict(
                run_id=rid, out_dir=os.path.join(out_base, rid), task="smnist", condition="A_orig",
                dynamics="sl", use_tanh=True, num_hidden=128, lam=0.10, omega=OMEGA_SMNIST,
                alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-2, batch_size=64,
                epochs=40, patience=10, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
            ))
        return specs

    if exp_name == "p1d_smnist_periodicity":
        out_base = os.path.join(REV_ROOT, "task2_smnist_periodicity")
        for cond in ("A_orig", "B_perm", "C_pad14"):
            for lam in (-0.10, 0.10):
                for om in PERIODICITY_OMEGAS:
                    for seed in SEEDS:
                        rid = f"smnist_{cond}_lam{lam:+.2f}_om{om:.4f}_s{seed}".replace("+", "pos").replace("-", "neg").replace(".", "p")
                        specs.append(dict(
                            run_id=rid, out_dir=os.path.join(out_base, rid), task="smnist", condition=cond,
                            dynamics="sl", use_tanh=True, num_hidden=50, lam=lam, omega=om,
                            alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-2, batch_size=64,
                            epochs=20, patience=5, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
                        ))
        return specs

    if exp_name == "p1d_smnist_periodicity_d":
        out_base = os.path.join(REV_ROOT, "task2_smnist_periodicity")
        for lam in (-0.10, 0.10):
            for om in PERIODICITY_OMEGAS:
                for seed in SEEDS:
                    rid = f"smnist_D_irreg_lam{lam:+.2f}_om{om:.4f}_s{seed}".replace("+", "pos").replace("-", "neg").replace(".", "p")
                    specs.append(dict(
                        run_id=rid, out_dir=os.path.join(out_base, rid), task="smnist", condition="D_irreg",
                        dynamics="sl", use_tanh=True, num_hidden=50, lam=lam, omega=om,
                        alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-2, batch_size=64,
                        epochs=20, patience=5, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
                    ))
        return specs

    raise ValueError(f"Unknown experiment: {exp_name}")


def transform_smnist_batch(images, condition, perm_idx, device):
    # images: (B, 1, 28, 28)
    B = images.size(0)
    if condition == "A_orig":
        return images.reshape(B, 784, 1).permute(1, 0, 2).to(device, non_blocking=True)
    if condition == "B_perm":
        seq = images.reshape(B, 784, 1).permute(1, 0, 2)
        return seq[perm_idx].to(device, non_blocking=True)
    if condition == "C_pad14":
        # Insert 14 zeros after each of the 28 rows (including final row) -> 28 * 42 = 1176
        rows = images.reshape(B, 28, 28)
        zeros = torch.zeros(B, 28, 14, dtype=rows.dtype)
        padded = torch.cat([rows, zeros], dim=2).reshape(B, 1176, 1)
        return padded.permute(1, 0, 2).to(device, non_blocking=True)
    if condition == "D_irreg":
        # Length-matched control (T=1176): insert 392 zeros irregularly with fixed pattern, preserving pixel order
        seq = images.reshape(B, 784, 1)
        padded = torch.zeros(B, 1176, 1, dtype=seq.dtype)
        padded[:, perm_idx, :] = seq
        return padded.permute(1, 0, 2).to(device, non_blocking=True)
    raise ValueError(f"Unknown condition: {condition}")


def state_max_abs(ret, dynamics):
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

    cfg = {**spec, "device": str(device), "git_hash": git_hash()}
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    perm_idx = None
    if task == "smnist":
        if spec.get("condition") == "B_perm":
            g = torch.Generator().manual_seed(12345)
            perm_idx = torch.randperm(784, generator=g)
        elif spec.get("condition") == "D_irreg":
            g = torch.Generator().manual_seed(54321)
            perm_idx = torch.sort(torch.randperm(1176, generator=g)[:784]).values
        transform = torchvision.transforms.ToTensor()
        train_set = torchvision.datasets.MNIST(root=DATA_DIR, train=True, transform=transform, download=False)
        test_set = torchvision.datasets.MNIST(root=DATA_DIR, train=False, transform=transform, download=False)
        train_set, valid_set = torch.utils.data.random_split(train_set, [len(train_set) - 1000, 1000])
        train_loader = DataLoader(train_set, batch_size=spec["batch_size"], shuffle=True, pin_memory=pin)
        val_loader = DataLoader(valid_set, batch_size=1000, shuffle=False, pin_memory=pin)
        test_loader = DataLoader(test_set, batch_size=1000, shuffle=False, pin_memory=pin)
        model = build_oscillator(
            spec["dynamics"], 1, spec["num_hidden"], 10, spec["h"], spec["alpha"], spec["omega"], 0.01,
            lambda_param=spec["lam"], gamma_real=spec["gamma_real"], gamma_imag=spec["gamma_imag"],
            use_tanh=spec["use_tanh"], integrator=spec["integrator"], substeps=spec["K"],
        ).to(device)
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=spec["lr"])
        scheduler = None
    elif task == "mg_h25":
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
    else:
        raise ValueError(task)

    @torch.no_grad()
    def evaluate(loader, record_first=False):
        model.eval()
        preds_all, targets_all = [], []
        max_z = 0.0
        for bi, batch in enumerate(loader):
            rec = record_first and bi == 0
            if task == "smnist":
                images, labels = batch
                seq = transform_smnist_batch(images, spec["condition"], perm_idx, device)
                ret = model(seq, record=rec)
                out = ret["output"]
                if not torch.isfinite(out).all():
                    return float("nan"), float("inf")
                if rec:
                    max_z = state_max_abs(ret, spec["dynamics"])
                preds_all.append(out.argmax(dim=1).cpu().numpy())
                targets_all.append(labels.numpy())
            else:
                inputs, targets, _, _ = batch
                ret = model(inputs.to(device, non_blocking=True).permute(1, 0, 2), record=rec)
                out = ret["output"]
                if not torch.isfinite(out).all():
                    return float("nan"), float("inf")
                if rec:
                    max_z = state_max_abs(ret, spec["dynamics"])
                preds_all.append(out.cpu().numpy().reshape(-1))
                targets_all.append(targets.numpy().reshape(-1))
        yp, yt = np.concatenate(preds_all), np.concatenate(targets_all)
        if task == "mg_h25":
            ss_tot = float(np.sum((yt - yt.mean()) ** 2))
            r2 = 0.0 if ss_tot == 0.0 else float(1.0 - np.sum((yt - yp) ** 2) / ss_tot)
            return 100.0 * r2, max_z
        return 100.0 * float(np.mean(yp == yt)), max_z

    ckpt_path = os.path.join(out_dir, "checkpoint_best.pt")
    metrics_path = os.path.join(out_dir, "metrics.csv")
    best_val, best_test, best_epoch, patience_counter = -float("inf"), float("nan"), -1, 0
    status = "ok"
    t_start = time.perf_counter()

    with open(metrics_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_metric_pct", "test_metric_pct", "max_abs_z", "epoch_seconds", "status"])
        for ep in range(spec["epochs"]):
            t0 = time.perf_counter()
            model.train()
            loss_sum, n_batches, diverged = 0.0, 0, False
            for batch in train_loader:
                optimizer.zero_grad()
                if task == "smnist":
                    images, labels = batch
                    seq = transform_smnist_batch(images, spec["condition"], perm_idx, device)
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
                if task == "mg_h25":
                    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    if not torch.isfinite(gn):
                        diverged = True
                        break
                optimizer.step()
                loss_sum += float(loss.item())
                n_batches += 1

            ep_s = time.perf_counter() - t0
            if diverged:
                status = "diverged"
                writer.writerow([ep, "nan", "nan", "nan", "inf", round(ep_s, 3), status])
                f.flush()
                print(f"[{spec['run_id']}] ep {ep}: DIVERGED (NaN/Inf loss)", flush=True)
                break

            val_m, max_z = evaluate(val_loader, record_first=True)
            if not np.isfinite(val_m) or max_z > 1e3:
                status = "diverged"
                writer.writerow([ep, round(loss_sum / max(n_batches, 1), 6), "nan", "nan",
                                 round(max_z, 3) if np.isfinite(max_z) else "inf", round(ep_s, 3), status])
                f.flush()
                print(f"[{spec['run_id']}] ep {ep}: DIVERGED (|z|max={max_z})", flush=True)
                break

            if scheduler is not None:
                scheduler.step()

            is_best = val_m > best_val
            test_m = float("nan")
            if is_best:
                best_val = val_m
                best_epoch = ep
                patience_counter = 0
                torch.save(model.state_dict(), ckpt_path)
            else:
                patience_counter += 1

            writer.writerow([ep, round(loss_sum / max(n_batches, 1), 6), round(val_m, 4), "",
                             round(max_z, 4), round(ep_s, 3), "ok"])
            f.flush()
            print(f"[{spec['run_id']}] ep {ep:02d}/{spec['epochs']} ({ep_s:.1f}s): "
                  f"loss={loss_sum/max(n_batches,1):.4f} val={val_m:.2f}% |z|max={max_z:.3f}"
                  + (" [BEST]" if is_best else ""), flush=True)

            if patience_counter >= spec["patience"]:
                print(f"[{spec['run_id']}] early stop at ep {ep} (best_val={best_val:.2f}% @ ep {best_epoch})", flush=True)
                break

    if os.path.isfile(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        best_test, test_max_z = evaluate(test_loader, record_first=True)
    else:
        best_test, test_max_z = float("nan"), float("inf")

    summary = {
        **spec,
        "status": status,
        "best_epoch": best_epoch,
        "best_val_metric_pct": round(best_val, 4) if np.isfinite(best_val) else None,
        "test_at_best_val_pct": round(best_test, 4) if np.isfinite(best_test) else None,
        "test_max_abs_z": round(test_max_z, 4) if np.isfinite(test_max_z) else None,
        "total_seconds": round(time.perf_counter() - t_start, 2),
        "device": str(device),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{spec['run_id']}] DONE status={status} best_val={summary['best_val_metric_pct']} "
          f"test={summary['test_at_best_val_pct']} ({summary['total_seconds']:.1f}s)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True, choices=[
        "p1b_smnist_step", "p1c_smnist_ablation", "p1c_mg_lambda", "p1c_smnist_n128",
        "p1d_smnist_periodicity", "p1d_smnist_periodicity_d"
    ])
    p.add_argument("--task-idx", type=int, required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    args = p.parse_args()

    if "TORCH_NUM_THREADS" in os.environ:
        torch.set_num_threads(int(os.environ["TORCH_NUM_THREADS"]))
    device = resolve_device(args.device)
    specs = get_specs(args.exp)
    if args.task_idx < 0 or args.task_idx >= len(specs):
        raise ValueError(f"task-idx {args.task_idx} out of range [0, {len(specs)-1}]")
    run_one(specs[args.task_idx], device)


if __name__ == "__main__":
    main()
