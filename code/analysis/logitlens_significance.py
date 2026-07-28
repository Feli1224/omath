"""
Adds formal significance testing to the full-category Logit Lens experiment
(previously only descriptive mean +/- 95% CI, no hypothesis test).

Test 1 (within-category): for each category, paired t-test comparing each
question's mean top-1 probability in an EARLY layer window (L2-10, the
"noise" phase) vs a LATE layer window (L20-26, the "concept emergence"
phase). Paired by question -- n = category sample size (86-128).

Test 2 (between-category, pre-specified contrasts): Welch t-tests on the
LATE-window mean top-1 probability, comparing specific category pairs
motivated by the earlier qualitative finding (train_meeting was highly
confident, cow_grass was not). Holm-Bonferroni correction applied across
all tests run (6 within-category + N between-category).

Also saves the raw per-sample (n, n_layers+1) top1/entropy matrices to .npz
so future analyses don't require reloading the model.
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import json
import torch
import numpy as np
import os
from pathlib import Path
from scipy import stats
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = os.environ.get("OMATH_MODEL_PATH", "meta-llama/Llama-3.2-3B-Instruct")
DATASET_PATH = ROOT / "checked_output" / "clean_dataset_final.json"
OUT_DIR = ROOT / "results" / "logit_lens_full"
RAW_DIR = ROOT / "results" / "logit_lens_raw"
DEVICE       = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(RAW_DIR, exist_ok=True)

CATEGORY_RANGES = {
    "efficiency":       (0,    120),
    "set_overlap":      (608,  736),
    "linear_equations": (876,  992),
    "meeting_problem":  (1091, 1190),
    "cow_grass":        (1190, 1276),
    "train_meeting":    (2114, 2214),
}

EARLY_LAYERS = list(range(2, 11))   # L2-10
LATE_LAYERS  = list(range(20, 27))  # L20-26

print("Loading model (4-bit)...")
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, quantization_config=bnb_config, device_map="auto",
)
model.eval()
print("Loaded.\n")

with open(DATASET_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)


def top1_and_entropy_per_layer(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(DEVICE)
    last = inputs.input_ids.shape[1] - 1
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    top1s, ents = [], []
    for hs in out.hidden_states:
        h = hs[0, last, :]
        h_norm = model.model.norm(h.unsqueeze(0))
        logits = model.lm_head(h_norm)[0]
        probs  = torch.softmax(logits.float(), dim=-1)
        top1s.append(float(probs.max().item()))
        ents.append(float(-(probs * torch.log(probs + 1e-12)).sum().item()))
    return top1s, ents


cat_top1, cat_ent = {}, {}
for name, (start, end) in CATEGORY_RANGES.items():
    subset = data[start:end]
    print(f"[{name}] n={len(subset)}")
    t1m, enm = [], []
    for i, item in enumerate(subset):
        t1, en = top1_and_entropy_per_layer(item["question"])
        t1m.append(t1); enm.append(en)
        if (i + 1) % 40 == 0:
            print(f"  {i+1}/{len(subset)}", flush=True)
    cat_top1[name] = np.array(t1m)
    cat_ent[name]  = np.array(enm)
    np.savez_compressed(os.path.join(RAW_DIR, f"{name}.npz"),
                         top1=cat_top1[name], entropy=cat_ent[name])
    print(f"  saved raw matrices, shape={cat_top1[name].shape}")

print("\n" + "=" * 70)
print("TEST 1: within-category paired t-test (EARLY window vs LATE window)")
print("=" * 70)

within_results = {}
for name, mat in cat_top1.items():
    early = mat[:, EARLY_LAYERS].mean(axis=1)   # (n,)
    late  = mat[:, LATE_LAYERS].mean(axis=1)    # (n,)
    t_stat, p_val = stats.ttest_rel(late, early)
    diff = late - early
    print(f"{name:18s}  n={len(mat):3d}  early_mean={early.mean():.4f}  "
          f"late_mean={late.mean():.4f}  diff_mean={diff.mean():+.4f}  "
          f"t={t_stat:8.3f}  p={p_val:.3e}")
    within_results[name] = (t_stat, p_val)

print("\n" + "=" * 70)
print("TEST 2: pre-specified between-category contrasts (LATE window)")
print("=" * 70)

# pre-specified, motivated by earlier single-sample finding (train_meeting high
# confidence "speed" vs cow_grass low confidence) -- NOT all pairwise to limit
# multiple-comparison burden
CONTRASTS = [
    ("train_meeting", "cow_grass"),
    ("set_overlap", "linear_equations"),
    ("efficiency", "cow_grass"),
    ("meeting_problem", "cow_grass"),
]

between_results = {}
for a, b in CONTRASTS:
    late_a = cat_top1[a][:, LATE_LAYERS].mean(axis=1)
    late_b = cat_top1[b][:, LATE_LAYERS].mean(axis=1)
    t_stat, p_val = stats.ttest_ind(late_a, late_b, equal_var=False)
    print(f"{a} vs {b}:  mean_a={late_a.mean():.4f}  mean_b={late_b.mean():.4f}  "
          f"t={t_stat:8.3f}  p={p_val:.3e}")
    between_results[(a, b)] = (t_stat, p_val)

print("\n" + "=" * 70)
print("Holm-Bonferroni correction across ALL 10 tests (6 within + 4 between)")
print("=" * 70)

all_labels = [f"within:{k}" for k in within_results] + [f"between:{a}_vs_{b}" for a, b in between_results]
all_pvals  = [v[1] for v in within_results.values()] + [v[1] for v in between_results.values()]
all_pvals  = np.array(all_pvals)
order = np.argsort(all_pvals)
m = len(all_pvals)
alpha = 0.05
for rank, idx in enumerate(order):
    thresh = alpha / (m - rank)
    verdict = "reject H0 (significant)" if all_pvals[idx] < thresh else "fail to reject"
    print(f"  {all_labels[idx]:35s} p={all_pvals[idx]:.3e}  threshold={thresh:.4f}  -> {verdict}")

print("\nRaw matrices saved to:", RAW_DIR)
print("Done.")
