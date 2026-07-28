"""
Task 3 (v2): Embedding similarity check for dataset expansion quality,
using an independent sentence-transformer model (all-MiniLM-L6-v2, loaded
from a local folder to avoid huggingface_hub's network issues) instead of
the LLaMA hidden states themselves -- this avoids circularity with the
other experiments in this study, which all probe LLaMA's own geometry.

Treats each of the 33 problem categories as one "seed" structural type that
has been expanded into many surface variants, and compares:
  - within-seed similarity   : pairs of questions from the SAME category
  - across-seed similarity   : pairs of questions from DIFFERENT categories
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import json
import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from scipy import stats
from sentence_transformers import SentenceTransformer

matplotlib.rcParams['font.family'] = 'DejaVu Sans'

# ── Config ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "checked_output" / "clean_dataset_final.json"
MODEL_PATH = os.environ.get(
    "OMATH_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
OUTPUT_DIR = ROOT / "results" / "embedding_similarity"
os.makedirs(OUTPUT_DIR, exist_ok=True)

CATEGORIES = [
    (0,    120,  "efficiency"), (120,  209,  "ribbon_wrapping"),
    (209,  310,  "boat_seating"), (310,  409,  "cyclic_sequence"),
    (409,  509,  "climb_slip"), (509,  608,  "large_number_digits"),
    (608,  736,  "set_overlap"), (736,  795,  "ball_ratio"),
    (795,  876,  "cutting_time"), (876,  992,  "linear_equations"),
    (992,  1091, "vessel_balance"), (1091, 1190, "meeting_problem"),
    (1190, 1276, "cow_grass"), (1276, 1338, "half_weight"),
    (1338, 1439, "activity_overlap"), (1439, 1522, "quiz_scoring"),
    (1522, 1632, "area_change"), (1632, 1711, "equal_distribution"),
    (1711, 1785, "exponential_growth"), (1785, 1870, "train_bridge"),
    (1870, 1930, "work_cooperation"), (1930, 2030, "catch_up"),
    (2030, 2114, "sound_distance"), (2114, 2214, "train_meeting"),
    (2214, 2314, "bike_meeting"), (2314, 2394, "ratio_departure"),
    (2394, 2514, "remainder_distribution"), (2514, 2633, "candy_ratio"),
    (2633, 2715, "fence_interval"), (2715, 2795, "digit_error"),
    (2795, 2855, "button_logic"), (2855, 2908, "queue_position"),
    (2908, 3208, "weight_mixed"),
]

RNG = np.random.default_rng(42)
N_SAMPLE_PAIRS = 50000

print("Loading dataset...")
with open(DATASET_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

questions = [item["question"] for item in data]
labels = np.empty(len(questions), dtype=object)
for start, end, name in CATEGORIES:
    labels[start:end] = name
print(f"Total questions: {len(questions)}  |  categories (seeds): {len(CATEGORIES)}")

print("\nLoading sentence-transformer from local path (no network)...")
model = SentenceTransformer(MODEL_PATH, device="cpu")

print("Encoding all questions...")
embeddings = model.encode(questions, batch_size=64, show_progress_bar=True,
                           normalize_embeddings=True)
print(f"Embeddings shape: {embeddings.shape}")

N = embeddings.shape[0]

print("\nSampling random pairs and computing cosine similarity...")
i_idx = RNG.integers(0, N, size=N_SAMPLE_PAIRS * 3)
j_idx = RNG.integers(0, N, size=N_SAMPLE_PAIRS * 3)
valid = i_idx != j_idx
i_idx, j_idx = i_idx[valid], j_idx[valid]

sims = np.sum(embeddings[i_idx] * embeddings[j_idx], axis=1)
same_seed = labels[i_idx] == labels[j_idx]

within_sims = sims[same_seed]
across_sims = sims[~same_seed]
if len(within_sims) > N_SAMPLE_PAIRS:
    within_sims = RNG.choice(within_sims, N_SAMPLE_PAIRS, replace=False)
if len(across_sims) > N_SAMPLE_PAIRS:
    across_sims = RNG.choice(across_sims, N_SAMPLE_PAIRS, replace=False)

print(f"within-seed pairs sampled : {len(within_sims)}")
print(f"across-seed pairs sampled: {len(across_sims)}")

t_stat, p_val_t = stats.ttest_ind(within_sims, across_sims, equal_var=False)
u_stat, p_val_u = stats.mannwhitneyu(within_sims, across_sims, alternative="greater")

print(f"\nwithin-seed  mean={within_sims.mean():.4f}  median={np.median(within_sims):.4f}  "
      f"std={within_sims.std():.4f}")
print(f"across-seed  mean={across_sims.mean():.4f}  median={np.median(across_sims):.4f}  "
      f"std={across_sims.std():.4f}")
print(f"Welch t-test: t={t_stat:.2f}, p={p_val_t:.3e}")
print(f"Mann-Whitney U (within > across): U={u_stat:.3e}, p={p_val_u:.3e}")

# ── Figure 1: overall boxplot ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
bp = ax.boxplot([within_sims, across_sims],
                 tick_labels=[f"Within-seed\n(same category)\nn={len(within_sims)}",
                              f"Across-seed\n(different category)\nn={len(across_sims)}"],
                 showmeans=True, patch_artist=True, widths=0.5)
for patch, c in zip(bp['boxes'], ["steelblue", "tomato"]):
    patch.set_facecolor(c)
    patch.set_alpha(0.4)
ax.set_ylabel("Cosine similarity (sentence-transformer, all-MiniLM-L6-v2)", fontsize=11)
ax.set_title("Semantic Embedding Similarity: Within-seed vs. Across-seed Question Pairs\n"
             f"(Welch t-test: p={p_val_t:.2e})", fontsize=12)
ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
out1 = os.path.join(OUTPUT_DIR, "within_vs_across_boxplot.png")
plt.savefig(out1, dpi=150)
plt.close()
print("\nSaved:", out1)

# ── Figure 2: per-category within-seed similarity ────────────────────────────
print("Computing per-category within-seed similarity distributions...")
per_cat_sims = {}
for start, end, name in CATEGORIES:
    idx = np.arange(start, end)
    emb_c = embeddings[idx]
    sim_mat = emb_c @ emb_c.T
    iu = np.triu_indices(len(idx), k=1)
    per_cat_sims[name] = sim_mat[iu]

fig, ax = plt.subplots(figsize=(16, 6))
names = list(per_cat_sims.keys())
data_box = [per_cat_sims[n] for n in names]
bp = ax.boxplot(data_box, tick_labels=names, showmeans=True, patch_artist=True, widths=0.6)
for patch in bp['boxes']:
    patch.set_facecolor("steelblue")
    patch.set_alpha(0.4)
ax.axhline(across_sims.mean(), color="tomato", linestyle="--", linewidth=1.5,
           label=f"Across-seed mean ({across_sims.mean():.3f})")
ax.set_ylabel("Within-category cosine similarity", fontsize=11)
ax.set_title("Within-seed Semantic Similarity by Category (sentence-transformer, all 33 seeds)\n"
             "Red dashed line = overall across-seed mean (baseline for 'distinct seeds')", fontsize=12)
ax.legend(fontsize=9)
plt.xticks(rotation=60, ha="right", fontsize=8)
ax.grid(alpha=0.3, axis="y")
plt.tight_layout()
out2 = os.path.join(OUTPUT_DIR, "per_category_within_similarity.png")
plt.savefig(out2, dpi=150, bbox_inches="tight")
plt.close()
print("Saved:", out2)

# ── Figure 3: histogram overlay ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(across_sims, bins=60, alpha=0.5, density=True, color="tomato", label="Across-seed")
ax.hist(within_sims, bins=60, alpha=0.5, density=True, color="steelblue", label="Within-seed")
ax.axvline(within_sims.mean(), color="steelblue", linestyle="--", linewidth=1.5)
ax.axvline(across_sims.mean(), color="tomato", linestyle="--", linewidth=1.5)
ax.set_xlabel("Cosine similarity", fontsize=11)
ax.set_ylabel("Density", fontsize=11)
ax.set_title("Distribution of Pairwise Cosine Similarity:\nWithin-seed vs. Across-seed "
             "(sentence-transformer)", fontsize=12)
ax.legend(fontsize=10)
ax.grid(alpha=0.3)
plt.tight_layout()
out3 = os.path.join(OUTPUT_DIR, "similarity_histogram.png")
plt.savefig(out3, dpi=150)
plt.close()
print("Saved:", out3)

print("\nAll done ->", OUTPUT_DIR)
