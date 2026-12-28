from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.patches import FancyBboxPatch, Polygon

from train_head_v3 import CachedQ3Dataset, HybridQ3Head


def find_segments(states: np.ndarray) -> list[tuple[int, int, int]]:
    segs: list[tuple[int, int, int]] = []
    start = 0
    cur = int(states[0])
    for i in range(1, len(states)):
        s = int(states[i])
        if s != cur:
            segs.append((start, i - 1, cur))
            start = i
            cur = s
    segs.append((start, len(states) - 1, cur))
    return segs


def _shade_hex(hex_color: str, factor: float) -> str:
    hex_color = hex_color.lstrip("#")
    rgb = np.array([int(hex_color[i : i + 2], 16) for i in (0, 2, 4)], dtype=float)
    rgb = np.clip(rgb * factor, 0, 255).astype(int)
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def draw_helix(ax, x0: float, x1: float, y_mid: float = 0.5, color: str = "#18c4d8") -> None:
    span = max(x1 - x0, 1.0)
    cycles = max(1.5, span / 3.2)
    t = np.linspace(0.0, 1.0, max(40, int(span * 12)))
    xs = x0 + t * (x1 - x0)
    phase = t * cycles * 2.0 * np.pi
    ys_front = y_mid + 0.31 * np.sin(phase)
    ys_back = y_mid - 0.22 * np.sin(phase)

    ax.plot(xs, ys_back, color="#0b5b69", lw=5.4, solid_capstyle="round", zorder=2, alpha=0.88)
    ax.plot(xs, ys_front, color=color, lw=8.8, solid_capstyle="round", zorder=4)
    crest = np.sin(phase) > 0.38
    if np.any(crest):
        ax.scatter(xs[crest], ys_front[crest] + 0.04, s=10, color="#c9f9ff", zorder=5, linewidths=0)


def draw_strand_fold(ax, x0: float, x1: float, y_mid: float = 0.5, color: str = "#f5b800") -> None:
    """Draw E segments as a folded accordion zigzag (no arrowhead)."""
    width = max(x1 - x0, 0.8)
    crest = _shade_hex(color, 1.15)
    trough = _shade_hex(color, 0.68)
    edge = "#fff3c4"

    steps = max(3, min(14, int(round(width / 1.35)) * 2 + 1))
    xs = np.linspace(x0, x1, steps + 1)
    amp = 0.42
    ys = np.array([y_mid + (amp if i % 2 == 0 else -amp) for i in range(steps + 1)])

    ax.plot(xs + 0.12, ys - 0.08, color="#3b2600", lw=5.5, solid_joinstyle="miter", zorder=2, alpha=0.75)

    for i in range(steps):
        seg_x = xs[i : i + 2]
        seg_y = ys[i : i + 2]
        seg_color = crest if i % 2 == 0 else trough
        ax.plot(seg_x, seg_y, color=edge, lw=6.4, solid_capstyle="butt", solid_joinstyle="miter", zorder=3)
        ax.plot(seg_x, seg_y, color=seg_color, lw=4.4, solid_capstyle="butt", solid_joinstyle="miter", zorder=4)

    cap = Polygon(
        [
            (x1 - 0.35, y_mid + 0.35),
            (x1 + 0.25, y_mid + 0.35),
            (x1 - 0.15, y_mid - 0.35),
        ],
        closed=True,
        facecolor=trough,
        edgecolor=edge,
        lw=1.0,
        zorder=5,
    )
    ax.add_patch(cap)


def draw_coil(ax, x0: float, x1: float, y_mid: float = 0.5, color: str = "#cbd5e1") -> None:
    span = max(x1 - x0, 0.8)
    n = max(24, int(span * 7))
    t = np.linspace(0.0, 1.0, n)
    xs = x0 + t * (x1 - x0)
    env = np.sin(np.pi * t) ** 0.65
    waves = max(1.0, span / 6.0)
    ys = y_mid + 0.22 * env * np.sin(t * waves * 2.0 * np.pi)

    ax.plot(xs, ys, color="#09101a", lw=6.2, solid_capstyle="round", zorder=2, alpha=0.9)
    ax.plot(xs, ys, color=color, lw=3.6, solid_capstyle="round", zorder=3)


def draw_strand_bridges(ax, segs: list[tuple[int, int, int]], y_mid: float = 0.5) -> None:
    strand_segs = [(s, e) for s, e, st in segs if st == 1]
    for (s1, e1), (s2, e2) in zip(strand_segs[:-1], strand_segs[1:]):
        gap = s2 - e1 - 1
        if 1 <= gap <= 12:
            xa, xb = e1 + 0.5, s2 + 0.5
            xm = 0.5 * (xa + xb)
            ax.plot(
                [xa, xm, xb],
                [y_mid + 0.54, y_mid + 0.90, y_mid + 0.54],
                color="#f5b800",
                lw=1.0,
                ls=":",
                alpha=0.45,
                zorder=1,
            )


def draw_structure_track(ax, states: np.ndarray, label: str, colors: dict[int, str]) -> None:
    L = len(states)
    ax.set_facecolor("#101a29")
    ax.set_ylim(-0.78, 1.72)
    ax.set_xlim(0.5, L + 0.5)
    ax.set_yticks([])
    ax.set_ylabel(label, color="#e6edf5", fontsize=11, fontweight="bold", rotation=0, labelpad=68, va="center")
    ax.tick_params(axis="x", colors="#cbd5e1", labelsize=9.5)
    ax.grid(axis="x", color="#22344d", linestyle="--", linewidth=0.6, alpha=0.7)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.axhline(0.5, color="#263954", lw=1.2, zorder=1)
    segs = find_segments(states)
    draw_strand_bridges(ax, segs, y_mid=0.5)

    for start, end, state in segs:
        x0, x1 = start + 0.5, end + 0.5
        if state == 0:
            draw_helix(ax, x0, x1, y_mid=0.5, color=colors[0])
        elif state == 1:
            draw_strand_fold(ax, x0, x1, y_mid=0.5, color=colors[1])
        else:
            draw_coil(ax, x0, x1, y_mid=0.5, color=colors[2])


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = Path("cache/esm2_35m_last2")
    test_ds = CachedQ3Dataset(cache_dir / "test.pt")

    ckpt_dir = Path("checkpoints/q3_head_v3")
    in_dim = test_ds[0][0].shape[1]
    models = []
    for s in (42, 1337, 2026):
        p = ckpt_dir / f"seed_{s}.pt"
        if p.exists():
            m = HybridQ3Head(in_dim=in_dim).to(device)
            m.load_state_dict(torch.load(p, map_location=device))
            m.eval()
            models.append(m)
    if not models:
        m = HybridQ3Head(in_dim=in_dim).to(device)
        m.load_state_dict(torch.load(ckpt_dir / "best_head_v3.pt", map_location=device))
        m.eval()
        models.append(m)

    target_idx = 0
    for idx in range(len(test_ds)):
        _, t = test_ds[idx]
        t_valid = t[t != -100].numpy()
        if 60 < len(t_valid) < 150 and np.sum(t_valid == 0) > 15 and np.sum(t_valid == 1) > 15:
            target_idx = idx
            break

    feats, targets = test_ds[target_idx]
    valid_mask = targets != -100
    t_seq = targets[valid_mask].numpy()
    L = len(t_seq)

    with torch.no_grad():
        x = feats.unsqueeze(0).to(device)
        probs = sum(F.softmax(m(x), dim=-1) for m in models) / len(models)
        probs = probs[0, valid_mask].cpu().numpy()
        preds = probs.argmax(axis=-1)

    acc = float(np.mean(preds == t_seq) * 100.0)
    res_idx = np.arange(1, L + 1)
    colors = {0: "#18c4d8", 1: "#f5b800", 2: "#cbd5e1"}

    plt.rcParams["figure.facecolor"] = "#0b121d"
    fig = plt.figure(figsize=(15.5, 9.4), dpi=220)
    gs = fig.add_gridspec(5, 1, height_ratios=[1.2, 1.2, 0.42, 1.55, 0.42], hspace=0.35)

    ax_gt = fig.add_subplot(gs[0])
    ax_pr = fig.add_subplot(gs[1], sharex=ax_gt)
    ax_mm = fig.add_subplot(gs[2], sharex=ax_gt)
    ax_pb = fig.add_subplot(gs[3], sharex=ax_gt)
    ax_ft = fig.add_subplot(gs[4])

    draw_structure_track(ax_gt, t_seq, "Ground Truth\n(DSSP)", colors)
    draw_structure_track(ax_pr, preds, "Prediction\n(v3 Ensemble)", colors)

    ax_mm.set_facecolor("#101a29")
    ax_mm.set_ylim(0, 1)
    ax_mm.set_yticks([])
    ax_mm.set_ylabel("Errors", color="#e6edf5", fontsize=10.5, fontweight="bold", rotation=0, labelpad=68, va="center")
    for spine in ax_mm.spines.values():
        spine.set_visible(False)
    mismatches = np.where(preds != t_seq)[0] + 1
    if len(mismatches):
        ax_mm.vlines(mismatches, 0.12, 0.88, color="#ff4d5a", lw=2.2)

    ax_pb.set_facecolor("#101a29")
    ax_pb.stackplot(
        res_idx,
        probs[:, 0],
        probs[:, 1],
        probs[:, 2],
        labels=["Helix (H) — Ribbons", "Strand / Fold (E) — Accordion Folds", "Coil (C) — Loops"],
        colors=[colors[0], colors[1], colors[2]],
        alpha=0.82,
    )
    ax_pb.set_ylim(0, 1.0)
    ax_pb.set_ylabel("Ensemble Prob.", color="#e6edf5", fontsize=10.5, fontweight="bold")
    ax_pb.set_xlabel("Residue Position", color="#e6edf5", fontsize=11, fontweight="bold")
    ax_pb.tick_params(colors="#cbd5e1")
    ax_pb.grid(axis="x", color="#22344d", linestyle="--", linewidth=0.6, alpha=0.7)
    for spine in ("top", "right"):
        ax_pb.spines[spine].set_visible(False)
    ax_pb.spines["left"].set_color("#334a6b")
    ax_pb.spines["bottom"].set_color("#334a6b")
    leg = ax_pb.legend(loc="upper right", ncol=3, frameon=True, facecolor="#0b121d", edgecolor="#334a6b", fontsize=9.5)
    for text in leg.get_texts():
        text.set_color("#e6edf5")

    ax_ft.axis("off")
    badge = FancyBboxPatch(
        (0.20, 0.08), 0.60, 0.82,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="#132033", edgecolor="#2d4466", lw=1.0, transform=ax_ft.transAxes,
    )
    ax_ft.add_patch(badge)
    ax_ft.text(
        0.50, 0.49,
        f"Sample #{target_idx} Acc: {acc:.1f}%   |   v3 Ensemble Test Benchmark: 0.8698 Acc · 0.8570 Macro F1",
        color="#e6edf5", fontsize=10.5, fontweight="bold", ha="center", va="center", transform=ax_ft.transAxes,
    )

    fig.suptitle(
        "Q3 Secondary Structure Prediction — Helices, Folded Strands & Coils",
        color="#f8fafc", fontsize=15, fontweight="bold", y=0.965,
    )

    out_png = Path("prediction_sample.png")
    plt.savefig(out_png, dpi=220, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved {out_png} (length={L}, sample={target_idx}, acc={acc:.1f}%)")


if __name__ == "__main__":
    main()
