"""Expanded Phase 3 / Task 4 — Fair IMDb Linear & Oscillator Baseline Comparison.

Addresses state-dimension matching (N=1 [2D] vs N=50 [100D, matched to Mean Pool]),
padding-handling symmetry (last-valid-token readout for all recurrent models),
matched alpha=0.04 & gamma_imag=0.0, and both jointly trained & frozen GloVe embeddings.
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
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision._plot_style import PALETTE, paper_rc, pct_str, save_prx_figure
from training.train_imdb import (
    DATA_DIR,
    SLONWithEmbedding,
    collate_batch,
    load_glove_vectors,
    load_imdb_data,
)
from utils.device import resolve_device, seed_all

OUT_BASE = os.path.join(PROJECT_ROOT, "results", "prx_revision", "task4_imdb_baselines_full")
FIG_PNG = os.path.join(PROJECT_ROOT, "results", "prx_revision", "figures_png", "08_imdb_linear_baselines.png")
SEEDS = [0, 1, 2]
LEAK_GRID = [-0.02, -0.08, -0.15]


class MeanPoolLinear(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_output, pad_idx, dropout=0.3,
                 embedding_weights=None, freeze_emb=False):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        if embedding_weights is not None:
            self.embedding.weight.data.copy_(embedding_weights)
        else:
            nn.init.normal_(self.embedding.weight, mean=0.0, std=0.1)
            self.embedding.weight.data[pad_idx].fill_(0)
        if freeze_emb:
            self.embedding.weight.requires_grad = False
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.head = nn.Linear(embed_dim, num_output)

    def forward(self, token_ids):
        mask = (token_ids != self.pad_idx).unsqueeze(-1).float()
        emb = self.dropout(self.embedding(token_ids) / math.sqrt(self.embedding.embedding_dim) * 3.0)
        pooled = (emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return {"output": self.head(pooled)}


class LeakyIntegratorMasked(nn.Module):
    """Non-oscillatory continuous-time leaky integrator in R^{2N} (RK4 h=1) with last-valid-token readout."""

    def __init__(self, vocab_size, embed_dim, num_hidden, num_output, pad_idx,
                 lam=-0.08, alpha=0.04, dropout=0.3, embedding_weights=None, freeze_emb=False):
        super().__init__()
        self.pad_idx = pad_idx
        self.state_dim = 2 * num_hidden
        self.lam = float(lam)
        self.alpha = float(alpha)
        self.gain_rec = 1.0 / math.sqrt(self.state_dim)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        if embedding_weights is not None:
            self.embedding.weight.data.copy_(embedding_weights)
        else:
            nn.init.normal_(self.embedding.weight, mean=0.0, std=0.1)
            self.embedding.weight.data[pad_idx].fill_(0)
        if freeze_emb:
            self.embedding.weight.requires_grad = False
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.i2h = nn.Linear(embed_dim, self.state_dim)
        self.h2h = nn.Linear(self.state_dim, self.state_dim, bias=False)
        self.h2o = nn.Linear(self.state_dim, num_output)

    def _rhs(self, h, u_proj):
        return self.lam * h + self.alpha * (u_proj + self.gain_rec * self.h2h(h))

    def forward(self, token_ids):
        B, T = token_ids.shape
        last_idx = (token_ids != self.pad_idx).long().sum(dim=1).clamp(min=1) - 1
        emb = self.dropout(self.embedding(token_ids) / math.sqrt(self.embedding.embedding_dim) * 3.0)
        u_all = self.i2h(emb)
        h = torch.zeros(B, self.state_dim, device=emb.device, dtype=emb.dtype)
        hs = []
        for t in range(T):
            u_t = u_all[:, t, :]
            k1 = self._rhs(h, u_t)
            k2 = self._rhs(h + 0.5 * k1, u_t)
            k3 = self._rhs(h + 0.5 * k2, u_t)
            k4 = self._rhs(h + k3, u_t)
            h = h + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
            hs.append(h)
        h_stack = torch.stack(hs, dim=1)  # (B, T, 2N)
        h_last = h_stack[torch.arange(B, device=emb.device), last_idx]
        return {"output": self.h2o(h_last)}


class MaskedSLONWithEmbedding(SLONWithEmbedding):
    """SLONWithEmbedding with last-valid-token readout (eliminates trailing-pad decay)."""

    def __init__(self, *args, freeze_emb=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.pad_idx = self.embedding.padding_idx
        if freeze_emb:
            self.embedding.weight.requires_grad = False

    def forward(self, token_ids):
        B, _ = token_ids.shape
        last_idx = (token_ids != self.pad_idx).long().sum(dim=1).clamp(min=1) - 1
        ret = super().forward(token_ids, record=True)
        b_idx = torch.arange(B, device=token_ids.device)
        zr_last = ret["rec_z_real"][b_idx, last_idx]
        zi_last = ret["rec_z_imag"][b_idx, last_idx]
        logits = self.slon.h2o(torch.cat([zr_last, zi_last], dim=-1))
        return {"output": logits}


def get_specs():
    specs = []
    for emb_mode in ("joint", "frozen"):
        for seed in SEEDS:
            specs.append(dict(
                run_id=f"{emb_mode}_mean_pool_s{seed}",
                emb_mode=emb_mode, model_type="mean_pool", num_hidden=50, lam=None, seed=seed,
            ))
        for N in (1, 50):
            for lam in LEAK_GRID:
                ltag = f"{lam:+.2f}".replace("+", "pos").replace("-", "neg").replace(".", "p")
                for seed in SEEDS:
                    specs.append(dict(
                        run_id=f"{emb_mode}_leaky_N{N}_lam{ltag}_s{seed}",
                        emb_mode=emb_mode, model_type="leaky", num_hidden=N, lam=lam, seed=seed,
                    ))
            for mtype in ("lo_no_tanh", "sl"):
                for seed in SEEDS:
                    specs.append(dict(
                        run_id=f"{emb_mode}_{mtype}_N{N}_s{seed}",
                        emb_mode=emb_mode, model_type=mtype, num_hidden=N, lam=-0.08, seed=seed,
                    ))
    return specs


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    emb = sum(p.numel() for p in model.embedding.parameters())
    return total, trainable, total - emb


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
    freeze_emb = spec["emb_mode"] == "frozen"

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

    mtype, N = spec["model_type"], int(spec["num_hidden"])
    if mtype == "mean_pool":
        model = MeanPoolLinear(len(vocab), embed_dim, 2, pad_idx, dropout=dropout,
                               embedding_weights=embedding_weights, freeze_emb=freeze_emb)
        pad_handling = "Masked mean over non-pad tokens"
        non_emb_params = list(model.head.parameters())
    elif mtype == "leaky":
        model = LeakyIntegratorMasked(len(vocab), embed_dim, N, 2, pad_idx, lam=spec["lam"], alpha=0.04,
                                      dropout=dropout, embedding_weights=embedding_weights, freeze_emb=freeze_emb)
        pad_handling = "Last valid (non-pad) token readout"
        non_emb_params = list(model.i2h.parameters()) + list(model.h2h.parameters()) + list(model.h2o.parameters())
    elif mtype == "lo_no_tanh":
        model = MaskedSLONWithEmbedding(
            len(vocab), embed_dim, N, 2, 1.0, 0.04, omega, 0.01, pad_idx,
            dropout=dropout, embedding_weights=embedding_weights, lambda_param=spec["lam"],
            gamma_real=-0.1, gamma_imag=0.0, dynamics="lo", use_tanh=False, integrator="rk4", substeps=1,
            freeze_emb=freeze_emb,
        )
        pad_handling = "Last valid (non-pad) token readout"
        non_emb_params = list(model.slon.parameters())
    elif mtype == "sl":
        model = MaskedSLONWithEmbedding(
            len(vocab), embed_dim, N, 2, 1.0, 0.04, omega, 0.01, pad_idx,
            dropout=dropout, embedding_weights=embedding_weights, lambda_param=spec["lam"],
            gamma_real=-0.1, gamma_imag=0.0, dynamics="sl", use_tanh=True, integrator="rk4", substeps=1,
            freeze_emb=freeze_emb,
        )
        pad_handling = "Last valid (non-pad) token readout"
        non_emb_params = list(model.slon.parameters())
    else:
        raise ValueError(mtype)

    model = model.to(device)
    total_params, trainable_params, non_emb_count = count_params(model)
    loss_fn = nn.CrossEntropyLoss()
    param_groups = [{"params": non_emb_params, "lr": lr}]
    if not freeze_emb:
        param_groups.insert(0, {"params": model.embedding.parameters(), "lr": lr * 0.5})
    optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-6)

    cfg = {
        **spec, "vocab_size": len(vocab), "embed_dim": embed_dim, "max_len": max_len,
        "omega": omega, "alpha": 0.04, "epochs": epochs, "batch_size": batch_size, "lr": lr,
        "weight_decay": weight_decay, "dropout": dropout, "integrator": "rk4_h1",
        "total_params": total_params, "trainable_params": trainable_params,
        "non_emb_params": non_emb_count, "pad_handling": pad_handling,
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
            if val_acc > best_val:
                best_val, best_epoch = val_acc, ep
                torch.save(model.state_dict(), ckpt_path)
            writer.writerow([ep, round(loss_sum / max(nb, 1), 5), round(val_acc, 4), round(ep_s, 2), "ok"])
            f.flush()

    test_acc = None
    if os.path.isfile(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        test_acc = evaluate(test_loader)

    summary = {
        **cfg,
        "status": status,
        "best_epoch": best_epoch,
        "best_val_acc_pct": round(best_val, 4) if best_val >= 0 else None,
        "test_at_best_val_pct": round(test_acc, 4) if (test_acc is not None and np.isfinite(test_acc)) else None,
        "total_seconds": round(time.perf_counter() - t_start, 2),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] {spec['run_id']}: val={summary['best_val_acc_pct']} test={summary['test_at_best_val_pct']}", flush=True)


def analyze():
    paths = sorted(glob.glob(os.path.join(OUT_BASE, "*", "run_summary.json")))
    rows = [json.load(open(p)) for p in paths]
    if not rows:
        print("No Task 4 full results found yet.")
        return

    def ms(vals):
        v = [x for x in vals if x is not None and np.isfinite(x)]
        if not v:
            return np.nan, np.nan, 0
        return float(np.mean(v)), float(np.std(v, ddof=1) if len(v) > 1 else 0.0), len(v)

    by_key = defaultdict(list)
    for r in rows:
        if r["status"] == "ok":
            by_key[(r["emb_mode"], r["model_type"], int(r["num_hidden"]), r["lam"])].append(r)

    def pick_best_leaky(emb_mode, N):
        best_l, best_vm = None, -float("inf")
        for l in LEAK_GRID:
            rs = by_key.get((emb_mode, "leaky", N, l), [])
            vm, _, n = ms([r["best_val_acc_pct"] for r in rs])
            if n > 0 and vm > best_vm:
                best_vm, best_l = vm, l
        return best_l, by_key.get((emb_mode, "leaky", N, best_l), [])

    md = ["# Phase 3 / Task 4 (Expanded) — Fair IMDb Baselines (`rk4_h1`, Masked Padding)\n"]
    md.append("All recurrent models read out at the **last valid (non-pad) token** (matching Mean Pool's non-pad mask), with matched $\\alpha=0.04, \\gamma_{\\mathrm{real}}=-0.1, \\gamma_{\\mathrm{imag}}=0.0$.\n")
    md.append("| Embedding | Model | State Dim | Val Acc (%) | Test Acc (%) | Trainable Params | Non-Emb Params |")
    md.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")

    plot_stats = {}
    for emb_mode, emb_lbl in (("joint", "Joint"), ("frozen", "Frozen GloVe")):
        mp_rs = by_key.get((emb_mode, "mean_pool", 50, None), [])
        vm, vs, _ = ms([r["best_val_acc_pct"] for r in mp_rs])
        tm, ts, _ = ms([r["test_at_best_val_pct"] for r in mp_rs])
        tp = mp_rs[0]["trainable_params"] if mp_rs else 0
        nep = mp_rs[0]["non_emb_params"] if mp_rs else 0
        md.append(f"| {emb_lbl} | Mean Pool + Linear | 100D | {vm:.2f} ± {vs:.2f} | **{tm:.2f} ± {ts:.2f}** | {tp:,} | {nep:,} |")
        plot_stats[(emb_mode, "mean_pool", 50)] = (tm, ts)

        for N in (1, 50):
            bl, l_rs = pick_best_leaky(emb_mode, N)
            for mkey, mlbl, rs in (
                ("leaky", f"Leaky Integrator ($\\lambda={bl:+.2f}$)" if bl is not None else "Leaky Integrator", l_rs),
                ("lo_no_tanh", "LO w/o tanh ($\\lambda=-0.08$)", by_key.get((emb_mode, "lo_no_tanh", N, -0.08), [])),
                ("sl", "Full SL ($\\lambda=-0.08$)", by_key.get((emb_mode, "sl", N, -0.08), [])),
            ):
                vm, vs, _ = ms([r["best_val_acc_pct"] for r in rs])
                tm, ts, _ = ms([r["test_at_best_val_pct"] for r in rs])
                tp = rs[0]["trainable_params"] if rs else 0
                nep = rs[0]["non_emb_params"] if rs else 0
                md.append(f"| {emb_lbl} | {mlbl} ($N={N}$) | {2*N}D | {vm:.2f} ± {vs:.2f} | **{tm:.2f} ± {ts:.2f}** | {tp:,} | {nep:,} |")
                plot_stats[(emb_mode, mkey, N)] = (tm, ts)

    with open(os.path.join(OUT_BASE, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    # 2-panel comparison figure in paper style (large crisp fonts, transparent PNG)
    import matplotlib.patches as mpatches
    from matplotlib.lines import Line2D

    pct = pct_str()
    rc = paper_rc(**{
        "font.size": 22,
        "axes.titlesize": 24,
        "axes.labelsize": 24,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
        "legend.fontsize": 18,
    })
    models = [("leaky", "Leaky\nIntegrator"), ("lo_no_tanh", "LO w/o\ntanh"), ("sl", "Full SL")]
    col_n1 = [PALETTE["amber"], PALETTE["blue"], PALETTE["red"]]

    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(16.8, 7.0), constrained_layout=True)
        for ax, (emb_mode, title, ylim) in zip(
            axes,
            [
                ("joint", "(a) Jointly Trained Embeddings", (78, 90.5)),
                ("frozen", "(b) Frozen GloVe Embeddings", (70, 82.5)),
            ],
        ):
            mp_m, mp_s = plot_stats.get((emb_mode, "mean_pool", 50), (np.nan, np.nan))
            if np.isfinite(mp_m):
                ax.axhline(mp_m, color=PALETTE["purple"], linestyle="--", linewidth=2.4)
                if np.isfinite(mp_s) and mp_s > 0:
                    ax.axhspan(mp_m - mp_s, mp_m + mp_s, color=PALETTE["purple"], alpha=0.14)

            x = np.arange(len(models))
            bw = 0.34
            m_n1 = [plot_stats.get((emb_mode, k, 1), (np.nan, 0.0))[0] for k, _ in models]
            s_n1 = [plot_stats.get((emb_mode, k, 1), (np.nan, 0.0))[1] for k, _ in models]
            m_n50 = [plot_stats.get((emb_mode, k, 50), (np.nan, 0.0))[0] for k, _ in models]
            s_n50 = [plot_stats.get((emb_mode, k, 50), (np.nan, 0.0))[1] for k, _ in models]

            b1 = ax.bar(x - bw / 2, m_n1, yerr=s_n1, width=bw, capsize=5,
                        color=col_n1, alpha=0.45, hatch="//", edgecolor="black", linewidth=0.9)
            b2 = ax.bar(x + bw / 2, m_n50, yerr=s_n50, width=bw, capsize=5,
                        color=col_n1, alpha=0.95, edgecolor="black", linewidth=0.9)

            for bars, ms_v, ss_v in ((b1, m_n1, s_n1), (b2, m_n50, s_n50)):
                for bar, m, s in zip(bars, ms_v, ss_v):
                    if np.isfinite(m):
                        ax.text(bar.get_x() + bar.get_width() / 2, m + s + 0.25, f"{m:.1f}",
                                ha="center", va="bottom", fontsize=17)

            ax.set_xticks(x)
            ax.set_xticklabels([lbl for _, lbl in models])
            ax.set_ylabel(f"Test accuracy ({pct})")
            ax.set_ylim(*ylim)
            ax.set_title(title, loc="left", pad=10)
            ax.grid(axis="y", alpha=0.3)

            handles = [
                Line2D([0], [0], color=PALETTE["purple"], linestyle="--", lw=2.4,
                       label=f"Mean Pool (100D): {mp_m:.1f}{pct}" if np.isfinite(mp_m) else "Mean Pool (100D)"),
                mpatches.Patch(facecolor="0.65", alpha=0.55, hatch="//", edgecolor="black", label=r"$N=1$ (2D state)"),
                mpatches.Patch(facecolor="0.45", edgecolor="black", label=r"$N=50$ (100D state)"),
            ]
            ax.legend(handles=handles, loc="upper right", fontsize=16.5, frameon=True, framealpha=0.92)

        save_prx_figure(fig, os.path.join(OUT_BASE, "imdb_linear_baselines.png"), FIG_PNG)
    print(f"[Task4 Full] Analyzed {len(rows)} runs -> {OUT_BASE} & {FIG_PNG}")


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
