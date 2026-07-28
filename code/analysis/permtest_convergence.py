"""
Convergence check for the QAP-style permutation test used in
embedding_permtest.py. Runs the same permutation procedure with an
increasing number of permutations and tracks whether the null distribution's
mean/std and the resulting p-value estimate stabilize.

Since the observed effect (D_obs=0.2541) is far outside the permutation null
range (std~0.002), plain permutation counting hits a resolution floor of
1/(N+1). To check convergence beyond that floor, we additionally fit a
Gaussian to the null distribution and report an extrapolated tail
probability, and verify that this extrapolated estimate stabilizes as N grows.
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

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "checked_output" / "clean_dataset_final.json"
MODEL_PATH = os.environ.get(
    "OMATH_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
OUT_DIR = ROOT / "results" / "embedding_similarity"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CATEGORIES = [
    (0, 120, "efficiency"), (120, 209, "ribbon_wrapping"), (209, 310, "boat_seating"),
    (310, 409, "cyclic_sequence"), (409, 509, "climb_slip"), (509, 608, "large_number_digits"),
    (608, 736, "set_overlap"), (736, 795, "ball_ratio"), (795, 876, "cutting_time"),
    (876, 992, "linear_equations"), (992, 1091, "vessel_balance"), (1091, 1190, "meeting_problem"),
    (1190, 1276, "cow_grass"), (1276, 1338, "half_weight"), (1338, 1439, "activity_overlap"),
    (1439, 1522, "quiz_scoring"), (1522, 1632, "area_change"), (1632, 1711, "equal_distribution"),
    (1711, 1785, "exponential_growth"), (1785, 1870, "train_bridge"), (1870, 1930, "work_cooperation"),
    (1930, 2030, "catch_up"), (2030, 2114, "sound_distance"), (2114, 2214, "train_meeting"),
    (2214, 2314, "bike_meeting"), (2314, 2394, "ratio_departure"), (2394, 2514, "remainder_distribution"),
    (2514, 2633, "candy_ratio"), (2633, 2715, "fence_interval"), (2715, 2795, "digit_error"),
    (2795, 2855, "button_logic"), (2855, 2908, "queue_position"), (2908, 3208, "weight_mixed"),
]

RNG_BASE = 42
N_SAMPLE_PAIRS = 50000
N_PERM_MAX = 20000
CHECKPOINTS = [200, 500, 1000, 2000, 5000, 10000, 20000]

print("Loading dataset and model...")
with open(DATASET_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)
questions = [item["question"] for item in data]
labels = np.empty(len(questions), dtype=object)
for start, end, name in CATEGORIES:
    labels[start:end] = name

model = SentenceTransformer(MODEL_PATH, device="cpu")
print("Encoding...")
embeddings = model.encode(questions, batch_size=64, show_progress_bar=False,
                           normalize_embeddings=True)
N = embeddings.shape[0]

RNG = np.random.default_rng(RNG_BASE)
i_idx = RNG.integers(0, N, size=N_SAMPLE_PAIRS * 3)
j_idx = RNG.integers(0, N, size=N_SAMPLE_PAIRS * 3)
valid = i_idx != j_idx
i_idx, j_idx = i_idx[valid], j_idx[valid]
sims = np.sum(embeddings[i_idx] * embeddings[j_idx], axis=1)

def within_across_gap(lab):
    same = lab[i_idx] == lab[j_idx]
    return sims[same].mean() - sims[~same].mean()

D_obs = within_across_gap(labels)
print(f"D_obs = {D_obs:.4f}\n")

print(f"Running {N_PERM_MAX} permutations once, recording running statistics at checkpoints...")
perm_rng = np.random.default_rng(123)
all_perm_gaps = np.empty(N_PERM_MAX)
for p in range(N_PERM_MAX):
    perm_labels = perm_rng.permutation(labels)
    all_perm_gaps[p] = within_across_gap(perm_labels)
    if (p + 1) % 2000 == 0:
        print(f"  {p+1}/{N_PERM_MAX}")

print("\n" + "=" * 70)
print("Convergence diagnostics at increasing N_PERM")
print("=" * 70)
print(f"{'N_perm':>8s} {'null_mean':>12s} {'null_std':>10s} {'count>=Dobs':>12s} "
      f"{'p_empirical':>12s} {'p_gaussian_extrap':>18s}")

records = []
for n_perm in CHECKPOINTS:
    sub = all_perm_gaps[:n_perm]
    mu, sigma = sub.mean(), sub.std(ddof=1)
    count_ge = int(np.sum(sub >= D_obs))
    p_emp = (count_ge + 1) / (n_perm + 1)
    z = (D_obs - mu) / sigma
    p_gauss = stats.norm.sf(z)  # one-tailed Gaussian tail extrapolation
    records.append((n_perm, mu, sigma, count_ge, p_emp, p_gauss))
    print(f"{n_perm:8d} {mu:12.6f} {sigma:10.6f} {count_ge:12d} {p_emp:12.5f} {p_gauss:18.3e}")

# ── Convergence plot ──────────────────────────────────────────────────────────
ns      = [r[0] for r in records]
mus     = [r[1] for r in records]
sigmas  = [r[2] for r in records]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

axes[0].plot(ns, mus, marker="o", color="steelblue")
axes[0].axhline(0, color="gray", linestyle="--", linewidth=1)
axes[0].set_xscale("log")
axes[0].set_xlabel("Number of permutations")
axes[0].set_ylabel("Null distribution mean")
axes[0].set_title("Convergence of null mean")
axes[0].grid(alpha=0.3)

axes[1].plot(ns, sigmas, marker="o", color="darkorange")
axes[1].set_xscale("log")
axes[1].set_xlabel("Number of permutations")
axes[1].set_ylabel("Null distribution std")
axes[1].set_title("Convergence of null std")
axes[1].grid(alpha=0.3)

plt.suptitle(f"Permutation Test Convergence Check (D_obs={D_obs:.4f})", fontsize=13)
plt.tight_layout()
out = OUT_DIR / "permtest_convergence.png"
plt.savefig(out, dpi=150)
plt.close()
print("\nSaved:", out)

# ── Repeat with different RNG seeds to check seed-to-seed stability ─────────
print("\n" + "=" * 70)
print("Seed-to-seed stability check (N_PERM=5000, 5 different RNG seeds)")
print("=" * 70)
for seed in [1, 2, 3, 4, 5]:
    rng_s = np.random.default_rng(seed)
    sub_gaps = np.empty(5000)
    for p in range(5000):
        perm_labels = rng_s.permutation(labels)
        sub_gaps[p] = within_across_gap(perm_labels)
    mu, sigma = sub_gaps.mean(), sub_gaps.std(ddof=1)
    z = (D_obs - mu) / sigma
    p_gauss = stats.norm.sf(z)
    count_ge = int(np.sum(sub_gaps >= D_obs))
    print(f"  seed={seed}: null_mean={mu:.6f}  null_std={sigma:.6f}  "
          f"count>=Dobs={count_ge}  p_gaussian_extrap={p_gauss:.3e}")

print("\nDone.")
