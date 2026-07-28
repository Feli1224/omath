"""
Permutation (QAP-style) significance test for the within-seed vs across-seed
embedding similarity gap, correcting the independence-violation problem in
the naive Welch t-test / Mann-Whitney U used in embedding_similarity_st.py.

The naive test treats each sampled PAIR as an independent observation, but
pairs sharing a question are not independent (the same embedding appears in
many pairs). Here we keep the similarity matrix fixed and permute only the
CATEGORY LABELS, recomputing the within/across mean gap under the null
"labels are randomly assigned" -- this is the standard fix for non-independent
dyadic/pairwise data (quadratic assignment procedure).
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import json
import os
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = ROOT / "checked_output" / "clean_dataset_final.json"
MODEL_PATH = os.environ.get(
    "OMATH_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)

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

RNG = np.random.default_rng(42)
N_SAMPLE_PAIRS = 50000
N_PERM = 5000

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

# Fixed random sample of pairs (i, j) -- reused for observed stat AND all permutations
i_idx = RNG.integers(0, N, size=N_SAMPLE_PAIRS * 3)
j_idx = RNG.integers(0, N, size=N_SAMPLE_PAIRS * 3)
valid = i_idx != j_idx
i_idx, j_idx = i_idx[valid], j_idx[valid]
sims = np.sum(embeddings[i_idx] * embeddings[j_idx], axis=1)  # fixed, never recomputed

def within_across_gap(lab):
    same = lab[i_idx] == lab[j_idx]
    return sims[same].mean() - sims[~same].mean(), same.sum(), (~same).sum()

D_obs, n_within, n_across = within_across_gap(labels)
print(f"Observed gap (within-mean - across-mean) = {D_obs:.4f}  "
      f"(n_within={n_within}, n_across={n_across})")

print(f"\nRunning {N_PERM} label permutations (QAP test)...")
perm_gaps = np.empty(N_PERM)
for p in range(N_PERM):
    perm_labels = RNG.permutation(labels)
    d, _, _ = within_across_gap(perm_labels)
    perm_gaps[p] = d
    if (p + 1) % 1000 == 0:
        print(f"  {p+1}/{N_PERM}")

p_value = (np.sum(perm_gaps >= D_obs) + 1) / (N_PERM + 1)
print(f"\nPermutation null: mean={perm_gaps.mean():.5f}  std={perm_gaps.std():.5f}  "
      f"max={perm_gaps.max():.5f}")
print(f"Observed D_obs = {D_obs:.4f}")
print(f"Permutation p-value (one-tailed, D_obs >= null) = {p_value:.5f}")
print(f"(z-score equivalent: {(D_obs - perm_gaps.mean()) / perm_gaps.std():.2f} SD above permutation null)")
