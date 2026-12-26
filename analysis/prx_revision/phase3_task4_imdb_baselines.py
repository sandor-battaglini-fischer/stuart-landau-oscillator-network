"""Phase 3 / Task 4 — IMDb Linear & Minimal Oscillator Baselines.

Compares (5 seeds each, same IMDb split/GloVe/AdamW/ReduceLROnPlateau pipeline as train_imdb.py):
  1. mean_pool: Mean pooling of valid (non-pad) embeddings + linear classifier
  2. leaky_2d: 2D non-oscillatory continuous-time leaky integrator (RK4 h=1, leak tuned on val)
  3. lo_no_tanh_n1: Linear damped oscillator w/o tanh (N=1, RK4 h=1, lam=-0.08)
  4. sl_n1: Full Stuart-Landau oscillator (N=1, RK4 h=1, lam=-0.08, gamma_real=-0.1, gamma_imag=0.1)

Outputs under results/prx_revision/task4_imdb_baselines/:
  <run_id>/{config.json, metrics.csv, checkpoint_best.pt, run_summary.json}
  summary.md, imdb_linear_baselines.pdf
"""
import argparse
import csv
import glob
import json
import math
import os
import sys
import time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["text.usetex"] = False
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from training.train_imdb import (
    DATA_DIR,
    SLONWithEmbedding,
    collate_batch,
    load_glove_vectors,
    load_imdb_data,
)
from utils.device import resolve_device, seed_all

OUT_BASE = os.path.join(PROJECT_ROOT, "results", "prx_revision", "task4_imdb_baselines")
SEEDS = [0, 1, 2, 3, 4]
LEAK_GRID = [-0.01, -0.02, -0.05, -0.08, -0.15]


class MeanPoolLinear(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_output, pad_idx, dropout=0.3, embedding_weights=None):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        if embedding_weights is not None:
            self.embedding.weight.data.copy_(embedding_weights)
        else:
            nn.init.normal_(self.embedding.weight, mean=0.0, std=0.1)
            self.embedding.weight.data[pad_idx].fill_(0)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.head = nn.Linear(embed_dim, num_output)

    def forward(self, token_ids):
        mask = (token_ids != self.pad_idx).unsqueeze(-1).float()  # (B, T, 1)
        emb = self.dropout(self.embedding(token_ids) / math.sqrt(self.embedding.embedding_dim) * 3.0)
        denom = mask.sum(dim=1).clamp(min=1.0)
        pooled = (emb * mask).sum(dim=1) / denom
        return {"output": self.head(pooled)}


class LeakyIntegrator2D(nn.Module):
    """2D non-oscillatory continuous-time leaky integrator integrated with RK4 (h=1.0).

    dh/dt = lam * h + alpha * (W_in x_t + (1/sqrt(2)) W_rec h + b),  h in R^2.
    """
    def __init__(self, vocab_size, embed_dim, num_output, pad_idx, lam=-0.05, alpha=0.5,
                 dropout=0.3, embedding_weights=None):
        super().__init__()
        self.pad_idx = pad_idx
        self.lam = float(lam)
        self.alpha = float(alpha)
        self.gain_rec = 1.0 / math.sqrt(2.0)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        if embedding_weights is not None:
            self.embedding.weight.data.copy_(embedding_weights)
        else:
            nn.init.normal_(self.embedding.weight, mean=0.0, std=0.1)
            self.embedding.weight.data[pad_idx].fill_(0)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.i2h = nn.Linear(embed_dim, 2)
        self.h2h = nn.Linear(2, 2, bias=False)
        self.h2o = nn.Linear(2, num_output)

    def _rhs(self, h, u_proj):
        return self.lam * h + self.alpha * (u_proj + self.gain_rec * self.h2h(h))

    def forward(self, token_ids):
        emb = self.dropout(self.embedding(token_ids) / math.sqrt(self.embedding.embedding_dim) * 3.0)
        # emb: (B, T, D) -> project all steps at once for speed
        u_all = self.i2h(emb)  # (B, T, 2)
        B, T, _ = u_all.shape
        h = torch.zeros(B, 2, device=emb.device, dtype=emb.dtype)
        for t in range(T):
            u_t = u_all[:, t, :]
            k1 = self._rhs(h, u_t)
            k2 = self._rhs(h + 0.5 * k1, u_t)
            k3 = self._rhs(h + 0.5 * k2, u_t)
            k4 = self._rhs(h + k3, u_t)
            h = h + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        return {"output": self.h2o(h)}


def get_specs():
    specs = []
    for seed in SEEDS:
        specs.append(dict(run_id=f"mean_pool_s{seed}", model_type="mean_pool", lam=None, seed=seed))
    for lam in LEAK_GRID:
        for seed in SEEDS:
            ltag = f"{lam:+.2f}".replace("+", "pos").replace("-", "neg").replace(".", "p")
            specs.append(dict(run_id=f"leaky_2d_lam{ltag}_s{seed}", model_type="leaky_2d", lam=lam, seed=seed))
    for seed in SEEDS:
        specs.append(dict(run_id=f"lo_no_tanh_n1_s{seed}", model_type="lo_no_tanh_n1", lam=-0.08, seed=seed))
    for seed in SEEDS:
        specs.append(dict(run_id=f"sl_n1_s{seed}", model_type="sl_n1", lam=-0.08, seed=seed))
    return specs


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    emb = sum(p.numel() for p in model.embedding.parameters())
    return total, total - emb


def run_one(spec, device):
    out_dir = os.path.join(OUT_BASE, spec["run_id"])
    summary_path = os.path.join(out_dir, "run_summary.json")
    if os.path.isfile(summary_path):
        print(f"[SKIP] {spec['run_id']} already complete", flush=True)
        return

    os.makedirs(out_dir, exist_ok=True)
    seed_all(spec["seed"], device)

    cache_dir = os.path.join(DATA_DIR, "imdb_cache")
    glove_path = os.path.join(DATA_DIR, "glove", "glove.6B.100d.txt")
    max_len, embed_dim, min_freq = 175, 100, 2
    omega = 2.0 * math.pi / max_len
    epochs, batch_size, lr, weight_decay, dropout = 20, 64, 1e-3, 0.05, 0.3

    vocab, train_data, test_data = load_imdb_data(cache_dir, min_freq, max_len, force_reprocess=False)
    pad_idx = vocab.word2idx["<pad>"]
    embedding_weights = load_glove_vectors(glove_path, vocab, embed_dim)

    split_gen = torch.Generator().manual_seed(spec["seed"])
    train_data = [train_data[i] for i in torch.randperm(len(train_data), generator=split_gen).tolist()]
    test_data = [test_data[i] for i in torch.randperm(len(test_data), generator=split_gen).tolist()]
    valid_data, train_data = train_data[:5000], train_data[5000:]

    pin = device.type == "cuda"
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, collate_fn=collate_batch, pin_memory=pin)
    val_loader = DataLoader(valid_data, batch_size=1000, shuffle=False, collate_fn=collate_batch, pin_memory=pin)
    test_loader = DataLoader(test_data, batch_size=1000, shuffle=False, collate_fn=collate_batch, pin_memory=pin)

    mtype = spec["model_type"]
    if mtype == "mean_pool":
        model = MeanPoolLinear(len(vocab), embed_dim, 2, pad_idx, dropout=dropout, embedding_weights=embedding_weights)
        pad_handling = "Explicit non-pad mask: averages only tokens with id != pad_idx"
        non_emb_params = list(model.head.parameters())
    elif mtype == "leaky_2d":
        model = LeakyIntegrator2D(len(vocab), embed_dim, 2, pad_idx, lam=spec["lam"], alpha=0.5,
                                  dropout=dropout, embedding_weights=embedding_weights)
        pad_handling = "Zero embedding for pad_idx (padding_idx=0); state decays autonomously over pad steps"
        non_emb_params = list(model.i2h.parameters()) + list(model.h2h.parameters()) + list(model.h2o.parameters())
    elif mtype == "lo_no_tanh_n1":
        model = SLONWithEmbedding(
            len(vocab), embed_dim, 1, 2, 1.0, 0.5, omega, 0.01, pad_idx,
            dropout=dropout, embedding_weights=embedding_weights, lambda_param=spec["lam"],
            gamma_real=-0.1, gamma_imag=0.0, dynamics="lo", use_tanh=False, integrator="rk4", substeps=1,
        )
        pad_handling = "Zero embedding for pad_idx (padding_idx=0); oscillator evolves autonomously over pad steps"
        non_emb_params = list(model.slon.parameters())
    elif mtype == "sl_n1":
        model = SLONWithEmbedding(
            len(vocab), embed_dim, 1, 2, 1.0, 0.5, omega, 0.01, pad_idx,
            dropout=dropout, embedding_weights=embedding_weights, lambda_param=spec["lam"],
            gamma_real=-0.1, gamma_imag=0.1, dynamics="sl", use_tanh=True, integrator="rk4", substeps=1,
        )
        pad_handling = "Zero embedding for pad_idx (padding_idx=0); oscillator evolves autonomously over pad steps"
        non_emb_params = list(model.slon.parameters())
    else:
        raise ValueError(mtype)

    model = model.to(device)
    total_params, non_emb_count = count_params(model)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW([
        {"params": model.embedding.parameters(), "lr": lr * 0.5},
        {"params": non_emb_params, "lr": lr},
    ], lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6)

    cfg = {
        **spec, "vocab_size": len(vocab), "embed_dim": embed_dim, "max_len": max_len,
        "omega": omega, "epochs": epochs, "batch_size": batch_size, "lr": lr,
        "weight_decay": weight_decay, "dropout": dropout, "integrator": "rk4_h1",
        "total_params": total_params, "non_emb_params": non_emb_count, "pad_handling": pad_handling,
    }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    @torch.no_grad()
    def evaluate(loader):
        model.eval()
        correct, n = 0, 0
        for token_ids, labels in loader:
            logits = model(token_ids.to(device, non_blocking=True))["output"]
            if not torch.isfinite(logits).all():
                return float("nan")
            correct += (logits.argmax(dim=1).cpu() == labels).sum().item()
            n += len(labels)
        return 100.0 * correct / max(n, 1)

    ckpt_path = os.path.join(out_dir, "checkpoint_best.pt")
    metrics_path = os.path.join(out_dir, "metrics.csv")
    best_val, best_epoch, status = -1.0, -1, "ok"
    t_start = time.perf_counter()

    with open(metrics_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_acc_pct", "epoch_seconds", "status"])
        for ep in range(epochs):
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                loss_sum += float(loss.item())
                nb += 1
            ep_s = time.perf_counter() - t0
            if diverged:
                status = "diverged"
                writer.writerow([ep, "nan", "nan", round(ep_s, 2), status])
                break
            val_acc = evaluate(val_loader)
            if not np.isfinite(val_acc):
                status = "diverged"
                writer.writerow([ep, round(loss_sum / max(nb, 1), 5), "nan", round(ep_s, 2), status])
                break
            scheduler.step(val_acc)
            is_best = val_acc > best_val
            if is_best:
                best_val, best_epoch = val_acc, ep
                torch.save(model.state_dict(), ckpt_path)
            writer.writerow([ep, round(loss_sum / max(nb, 1), 5), round(val_acc, 4), round(ep_s, 2), "ok"])
            f.flush()
            print(f"[{spec['run_id']}] ep {ep:02d}/{epochs} ({ep_s:.1f}s) val={val_acc:.2f}%"
                  + (" [BEST]" if is_best else ""), flush=True)

    if os.path.isfile(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        test_acc = evaluate(test_loader)
    else:
        test_acc = float("nan")

    summary = {
        **cfg,
        "status": status,
        "best_epoch": best_epoch,
        "best_val_acc_pct": round(best_val, 4) if np.isfinite(best_val) else None,
        "test_at_best_val_pct": round(test_acc, 4) if np.isfinite(test_acc) else None,
        "total_seconds": round(time.perf_counter() - t_start, 2),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{spec['run_id']}] DONE val={summary['best_val_acc_pct']} test={summary['test_at_best_val_pct']}", flush=True)


def analyze():
    rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT_BASE, "*", "run_summary.json")))]
    if not rows:
        print("[Task4] No completed runs found.")
        return

    def ms(vals):
        v = [x for x in vals if x is not None and np.isfinite(x)]
        if not v:
            return np.nan, np.nan, 0
        return float(np.mean(v)), float(np.std(v, ddof=1) if len(v) > 1 else 0.0), len(v)

    # Pick val-best leak for leaky_2d
    leaky_by_lam = defaultdict(list)
    for r in rows:
        if r["model_type"] == "leaky_2d" and r["status"] == "ok":
            leaky_by_lam[float(r["lam"])].append(r)
    best_leak = max(leaky_by_lam.keys(), key=lambda l: ms([r["best_val_acc_pct"] for r in leaky_by_lam[l]])[0]) if leaky_by_lam else None

    groups = [
        ("Mean Pool + Linear", [r for r in rows if r["model_type"] == "mean_pool"]),
        (f"2D Leaky Integrator (val-best $\\lambda={best_leak:+.2f}$)" if best_leak is not None else "2D Leaky Integrator",
         leaky_by_lam.get(best_leak, []) if best_leak is not None else []),
        ("LO w/o tanh ($N=1, \\lambda=-0.08$)", [r for r in rows if r["model_type"] == "lo_no_tanh_n1"]),
        ("Full SL ($N=1, \\lambda=-0.08$)", [r for r in rows if r["model_type"] == "sl_n1"]),
    ]

    md = ["# Phase 3 / Task 4 — IMDb Linear & Minimal Oscillator Baselines (`rk4_h1`)\n"]
    md.append("| Model | Seeds | Val Acc (%) | Test Acc (%) | Params (w/ Emb) | Params (w/o Emb) | Padding Handling |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :--- |")

    labels, means, stds = [], [], []
    for name, rs in groups:
        ok = [r for r in rs if r["status"] == "ok"]
        vm, vs, _ = ms([r["best_val_acc_pct"] for r in ok])
        tm, ts, _ = ms([r["test_at_best_val_pct"] for r in ok])
        tot_p = ok[0]["total_params"] if ok else "-"
        ne_p = ok[0]["non_emb_params"] if ok else "-"
        pad_h = ok[0]["pad_handling"] if ok else "-"
        md.append(f"| {name} | {len(ok)}/{len(rs)} | {vm:.2f} ± {vs:.2f} | **{tm:.2f} ± {ts:.2f}** | {tot_p:,} | {ne_p:,} | {pad_h} |")
        labels.append(name.replace("$\\lambda=", "lam=").replace("$", ""))
        means.append(tm if np.isfinite(tm) else 0.0)
        stds.append(ts if np.isfinite(ts) else 0.0)

    if leaky_by_lam:
        md.append("\n## 2D Leaky Integrator Validation Tuning Grid\n")
        md.append("| $\\lambda$ | Seeds | Val Acc (%) | Test Acc (%) |")
        md.append("| :---: | :---: | :---: | :---: |")
        for l in sorted(leaky_by_lam.keys()):
            rs = leaky_by_lam[l]
            vm, vs, _ = ms([r["best_val_acc_pct"] for r in rs])
            tm, ts, _ = ms([r["test_at_best_val_pct"] for r in rs])
            mark = " *(val-best)*" if l == best_leak else ""
            md.append(f"| `{l:+.2f}`{mark} | {len(rs)} | {vm:.2f} ± {vs:.2f} | {tm:.2f} ± {ts:.2f} |")

    with open(os.path.join(OUT_BASE, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    from analysis.prx_revision._plot_style import PALETTE, paper_rc, pct_str, save_prx_figure

    pct = pct_str()
    rc = paper_rc(**{
        "font.size": 23,
        "axes.titlesize": 24,
        "axes.labelsize": 25,
        "xtick.labelsize": 19,
        "ytick.labelsize": 21,
    })
    fig_png = os.path.join(PROJECT_ROOT, "results", "prx_revision", "figures_png", "08_imdb_linear_baselines.png")
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(8.8, 5.8), constrained_layout=True)
        x = np.arange(len(labels))
        colors = [PALETTE["purple"], PALETTE["amber"], PALETTE["blue"], PALETTE["red"]]
        ax.bar(x, means, yerr=stds, capsize=6, color=colors, edgecolor="black", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([
            "Mean Pool\n+ Linear",
            rf"2D Leaky" + "\n" + rf"($\lambda={best_leak:+.2f}$)" if best_leak is not None else "2D Leaky",
            "LO w/o tanh\n($N=1$)",
            "Full SL\n($N=1$)",
        ])
        ax.set_ylabel(f"Test accuracy ({pct})")
        ax.set_ylim(75, 90)
        ax.set_title("IMDb: Linear vs Minimal Baselines", loc="left", pad=10)
        ax.grid(axis="y", alpha=0.3)
        for i, (m, s) in enumerate(zip(means, stds)):
            ax.text(i, m + s + 0.35, f"{m:.2f}{pct}", ha="center", va="bottom", fontsize=19)
        save_prx_figure(fig, os.path.join(OUT_BASE, "imdb_linear_baselines.png"), fig_png)
    print(f"[Task4] Analyzed {len(rows)} runs -> {OUT_BASE}")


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
        raise ValueError(f"--task-idx must be in [0, {len(specs)-1}]")
    run_one(specs[args.task_idx], resolve_device(args.device))


if __name__ == "__main__":
    main()
