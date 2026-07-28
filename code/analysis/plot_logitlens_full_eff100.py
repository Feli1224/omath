"""
Replot the full-category Logit Lens figures using only the first 100
efficiency samples, while keeping the other categories unchanged.

This reads cached top-1/entropy matrices from logit_lens_raw/*.npz, so it
does not require reloading the model.
"""

import os
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["font.family"] = "DejaVu Sans"

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "results" / "logit_lens_raw"
OUT_DIR = ROOT / "results" / "logit_lens_full_eff100"
os.makedirs(OUT_DIR, exist_ok=True)

CATEGORIES = [
    ("efficiency", "efficiency", 100),
    ("set_overlap", "set_overlap", None),
    ("linear_equations", "linear_equations", None),
    ("meeting_problem", "meeting_problem", None),
    ("cow_grass", "cow_grass", None),
    ("train_meeting", "train_meeting", None),
]


def load_category(name, n_keep=None):
    data = np.load(os.path.join(RAW_DIR, f"{name}.npz"))
    top1 = data["top1"]
    entropy = data["entropy"]
    if n_keep is not None:
        top1 = top1[:n_keep]
        entropy = entropy[:n_keep]
    return top1, entropy


cat_top1 = {}
cat_ent = {}
for display_name, raw_name, n_keep in CATEGORIES:
    top1, entropy = load_category(raw_name, n_keep)
    cat_top1[display_name] = top1
    cat_ent[display_name] = entropy


def plot_grid(matrices, ylabel, title, filename, color, ylim=None):
    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    axes = axes.flatten()

    for ax, (name, mat) in zip(axes, matrices.items()):
        n = mat.shape[0]
        mean = mat.mean(axis=0)
        sem = mat.std(axis=0, ddof=1) / np.sqrt(n)
        ci95 = 1.96 * sem
        layers = np.arange(mat.shape[1])

        ax.plot(layers, mean, color=color, linewidth=2)
        ax.fill_between(layers, mean - ci95, mean + ci95, color=color, alpha=0.25)
        ax.set_title(f"{name} (n={n})", fontsize=10, fontweight="bold")
        ax.set_xlabel("Layer", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(alpha=0.3)

    fig.suptitle(title, fontsize=13, y=1.02)
    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, filename)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Saved:", out_path)


plot_grid(
    cat_top1,
    "Top-1 prob.",
    "Logit Lens (full category; efficiency uses first 100 samples):\n"
    "Mean Top-1 Next-Token Probability +/- 95% CI across Layers",
    "top1_full_category_eff100.png",
    "steelblue",
    (0, 1.05),
)

plot_grid(
    cat_ent,
    "Entropy (nats)",
    "Logit Lens (full category; efficiency uses first 100 samples):\n"
    "Mean Prediction Entropy +/- 95% CI across Layers",
    "entropy_full_category_eff100.png",
    "darkorange",
)

fig, ax = plt.subplots(figsize=(11, 5))
cmap = plt.cm.tab10
for i, (name, mat) in enumerate(cat_top1.items()):
    n = mat.shape[0]
    mean = mat.mean(axis=0)
    sem = mat.std(axis=0, ddof=1) / np.sqrt(n)
    layers = np.arange(mat.shape[1])
    color = cmap(i / len(cat_top1))
    ax.plot(layers, mean, linewidth=2, color=color, label=f"{name} (n={n})")
    ax.fill_between(layers, mean - sem, mean + sem, color=color, alpha=0.15)

ax.set_xlabel("Layer", fontsize=11)
ax.set_ylabel("Mean Top-1 probability", fontsize=11)
ax.set_title("Overlay: Mean Top-1 Next-Token Probability by Category (+/- SEM)", fontsize=12)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
out_path = os.path.join(OUT_DIR, "top1_overlay_eff100.png")
fig.savefig(out_path, dpi=150)
plt.close(fig)
print("Saved:", out_path)
