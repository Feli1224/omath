"""
Run the minimal-pair structural sensitivity experiment with 30 seeds per group.

This is a focused replacement for the Part 2 block in deep_experiments.py:
  - expands each contrast from 8 to 30 parameterized seeds,
  - computes late-layer gap = mean(sim(A,C) - sim(A,B)) over layers 20..last,
  - applies one-sample t-tests against zero per contrast,
  - applies Holm correction across the four simultaneous tests,
  - saves plots plus JSON/CSV result files.
"""

import argparse
import csv
import json
import os
import sys
import io
from typing import Callable

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
matplotlib.rcParams["font.family"] = "DejaVu Sans"


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_MODEL_PATH = os.environ.get(
    "OMATH_MODEL_PATH", "meta-llama/Llama-3.2-3B-Instruct"
)
DEFAULT_OUTDIR = os.path.join(ROOT, "results", "minimal_pairs")
ALPHA = 0.05


def holm_bonferroni(p_values: list[float], alpha: float = ALPHA) -> tuple[list[float], list[bool]]:
    """Return Holm-adjusted p-values and reject decisions."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0

    for rank, idx in enumerate(order):
        raw_adj = (m - rank) * p_values[idx]
        running_max = max(running_max, raw_adj)
        adjusted[idx] = min(running_max, 1.0)

    reject_sorted = []
    stopped = False
    for rank, idx in enumerate(order):
        threshold = alpha / (m - rank)
        reject = (not stopped) and p_values[idx] <= threshold
        if not reject:
            stopped = True
        reject_sorted.append((idx, reject))

    reject = [False] * m
    for idx, decision in reject_sorted:
        reject[idx] = decision

    return adjusted.tolist(), reject


def cosine_per_layer(sa: np.ndarray, sb: np.ndarray) -> np.ndarray:
    numerator = np.sum(sa * sb, axis=1)
    denominator = np.linalg.norm(sa, axis=1) * np.linalg.norm(sb, axis=1) + 1e-8
    return numerator / denominator


def last_token_layer_states(model, tokenizer, text: str, device: str) -> np.ndarray:
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(device)
    last = inputs.input_ids.shape[1] - 1
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    return np.stack([hs[0, last, :].detach().cpu().float().numpy() for hs in out.hidden_states], axis=0)


def g1_A(va, vb, d, na, nb):
    return (
        f"{na} walks at {va} km/h. {nb} walks at {vb} km/h. {nb} starts from a point "
        f"{d} km behind {na} and walks in the same direction. How many hours will it "
        f"take {nb} to catch up with {na}?"
    )


def g1_B(va, vb, d, na, nb):
    return (
        f"{na} walks at {va} km/h. {nb} walks at {vb} km/h. {na} and {nb} start {d} km "
        f"apart and walk toward each other. How many hours will it take them to meet?"
    )


def g2_A(total, na, nb, both, sa, sb):
    return (
        f"In a class of {total} students, {na} students like {sa} and {nb} students like "
        f"{sb}. {both} students like both subjects. How many students like at least one subject?"
    )


def g2_B(total, na, nb, both, sa, sb):
    nb2 = nb - both
    return (
        f"In a class of {total} students, {na} students like {sa} and {nb2} students like "
        f"{sb}. No student likes both subjects. How many students like at least one subject?"
    )


def g3_A(dist, t, veh):
    return f"A {veh} travels {dist} km in {t} hours. What is the speed of the {veh} in km/h?"


def g3_B(dist, t, veh):
    speed = dist // t
    return f"A {veh} travels at a speed of {speed} km/h for {t} hours. How many km does the {veh} travel?"


def g4_A(total, diff, item, l1, l2):
    return (
        f"There are {total} {item} in total, {l1} and {l2}. The number of {l1} is {diff} "
        f"more than the number of {l2}. How many {l1} are there?"
    )


def g4_B(total, diff, item, l1, l2):
    other_count = (total - diff) // 2
    return (
        f"There are {total} {item} in total, {l1} and {l2}. There are {other_count} {l2}. "
        f"How many {l1} are there?"
    )


G1_SEEDS = [
    (4, 6, 10, "Alice", "Bob"),
    (3, 5, 12, "Tom", "Jerry"),
    (5, 8, 15, "Anna", "Mike"),
    (6, 9, 8, "Liu", "Wang"),
    (4, 7, 20, "Sara", "John"),
    (5, 9, 14, "Ben", "Eva"),
    (3, 6, 9, "Max", "Lily"),
    (7, 10, 18, "Sam", "Kate"),
    (2, 5, 21, "Nora", "Owen"),
    (6, 11, 25, "Ivy", "Leo"),
    (8, 13, 30, "Mia", "Noah"),
    (9, 12, 24, "Ruby", "Ethan"),
    (5, 7, 16, "Grace", "Henry"),
    (10, 14, 28, "Clara", "David"),
    (7, 12, 35, "Helen", "Peter"),
    (4, 9, 22, "Diana", "Victor"),
    (6, 8, 11, "Emma", "Ryan"),
    (3, 7, 18, "Chloe", "Aaron"),
    (11, 15, 32, "Laura", "Oscar"),
    (8, 10, 12, "Paula", "Felix"),
    (5, 11, 27, "Tina", "Mark"),
    (9, 16, 42, "Amy", "Jack"),
    (12, 17, 45, "Ella", "Chris"),
    (6, 13, 49, "Sophie", "Adam"),
    (7, 9, 19, "Julia", "Brian"),
    (10, 18, 40, "Rose", "Kevin"),
    (4, 8, 26, "Linda", "Eric"),
    (13, 19, 36, "Rachel", "Simon"),
    (8, 15, 31, "Nancy", "George"),
    (11, 20, 54, "Olivia", "Nathan"),
]

G2_SEEDS = [
    (100, 50, 60, 20, "math", "Chinese"),
    (150, 80, 90, 30, "biology", "physics"),
    (200, 120, 140, 80, "art", "music"),
    (120, 70, 60, 25, "history", "geography"),
    (180, 100, 110, 50, "basketball", "soccer"),
    (90, 40, 50, 15, "painting", "dance"),
    (250, 150, 140, 70, "chess", "debate"),
    (160, 90, 95, 40, "coding", "robotics"),
    (140, 75, 85, 35, "tennis", "swimming"),
    (210, 130, 125, 60, "drama", "choir"),
    (300, 180, 170, 90, "English", "science"),
    (110, 65, 55, 20, "gardening", "cooking"),
    (240, 160, 150, 75, "reading", "writing"),
    (130, 72, 68, 28, "violin", "piano"),
    (170, 95, 88, 38, "running", "cycling"),
    (220, 140, 130, 65, "chemistry", "algebra"),
    (260, 155, 165, 85, "poetry", "theater"),
    (190, 105, 115, 45, "volleyball", "badminton"),
    (280, 175, 160, 80, "French", "Spanish"),
    (125, 66, 74, 31, "calligraphy", "origami"),
    (230, 135, 145, 70, "astronomy", "geology"),
    (175, 92, 100, 44, "hiking", "camping"),
    (155, 83, 79, 33, "journalism", "photography"),
    (270, 165, 150, 72, "logic", "statistics"),
    (205, 118, 127, 58, "economics", "finance"),
    (145, 78, 86, 39, "skating", "skiing"),
    (195, 112, 107, 47, "robotics", "design"),
    (285, 170, 180, 95, "opera", "ballet"),
    (115, 61, 69, 26, "drawing", "sculpture"),
    (245, 152, 138, 64, "debate", "mock trial"),
]

G3_SEEDS = [
    (180, 3, "train"),
    (240, 4, "car"),
    (150, 5, "bus"),
    (300, 6, "bicycle"),
    (90, 3, "truck"),
    (210, 7, "ship"),
    (160, 4, "motorbike"),
    (270, 9, "tram"),
    (120, 2, "van"),
    (350, 5, "plane"),
    (420, 7, "coach"),
    (144, 6, "scooter"),
    (288, 8, "subway"),
    (330, 11, "taxi"),
    (96, 4, "cart"),
    (225, 9, "ferry"),
    (360, 12, "lorry"),
    (198, 3, "jeep"),
    (275, 5, "minibus"),
    (312, 6, "express train"),
    (168, 7, "tractor"),
    (400, 8, "helicopter"),
    (132, 3, "delivery van"),
    (252, 9, "riverboat"),
    (480, 10, "bullet train"),
    (216, 6, "pickup truck"),
    (540, 12, "airliner"),
    (224, 8, "metro train"),
    (390, 13, "tour bus"),
    (510, 15, "cargo ship"),
]

G4_SEEDS = [
    (53, 5, "marbles", "red", "blue"),
    (80, 10, "fruits", "apples", "oranges"),
    (64, 8, "books", "fiction", "non-fiction"),
    (96, 12, "coins", "gold", "silver"),
    (70, 6, "shells", "pink", "white"),
    (88, 14, "buttons", "square", "round"),
    (56, 4, "cards", "red", "black"),
    (100, 20, "balloons", "blue", "yellow"),
    (72, 16, "stickers", "star", "circle"),
    (91, 9, "pencils", "long", "short"),
    (110, 18, "tickets", "adult", "child"),
    (67, 7, "beads", "green", "purple"),
    (124, 22, "tiles", "white", "gray"),
    (85, 15, "flowers", "roses", "tulips"),
    (132, 30, "candies", "mint", "lemon"),
    (78, 12, "blocks", "wooden", "plastic"),
    (105, 25, "notebooks", "lined", "blank"),
    (94, 18, "cups", "large", "small"),
    (116, 24, "stones", "smooth", "rough"),
    (69, 11, "ribbons", "striped", "plain"),
    (140, 36, "markers", "black", "colored"),
    (83, 17, "erasers", "soft", "hard"),
    (112, 28, "magnets", "round", "flat"),
    (97, 13, "badges", "silver", "bronze"),
    (128, 32, "crayons", "thick", "thin"),
    (76, 10, "caps", "new", "old"),
    (154, 42, "tokens", "metal", "wooden"),
    (89, 21, "pins", "sharp", "dull"),
    (120, 34, "cards", "picture", "word"),
    (101, 19, "pebbles", "dark", "light"),
]

GROUPS: list[tuple[str, list[tuple], Callable, Callable]] = [
    ("Catch-up vs Meeting", G1_SEEDS, g1_A, g1_B),
    ("Set Overlap vs Direct Addition", G2_SEEDS, g2_A, g2_B),
    ("Solve for Speed vs Solve for Distance", G3_SEEDS, g3_A, g3_B),
    ("Equation Setup vs Direct Computation", G4_SEEDS, g4_A, g4_B),
]


def run_group(model, tokenizer, device: str, group_name: str, seeds: list[tuple], fn_a, fn_b):
    n_seeds = len(seeds)
    print(f"\n-- {group_name} ({n_seeds} seeds)")

    states_a = []
    states_b = []
    for idx, seed in enumerate(seeds, start=1):
        states_a.append(last_token_layer_states(model, tokenizer, fn_a(*seed), device))
        states_b.append(last_token_layer_states(model, tokenizer, fn_b(*seed), device))
        if idx % 10 == 0:
            print(f"  encoded {idx}/{n_seeds} seeds")

    states_c = [states_a[(i + 1) % n_seeds] for i in range(n_seeds)]
    gaps_per_seed = []
    sim_ab_all = []
    sim_ac_all = []

    for i in range(n_seeds):
        sim_ab = cosine_per_layer(states_a[i], states_b[i])
        sim_ac = cosine_per_layer(states_a[i], states_c[i])
        gaps_per_seed.append(sim_ac - sim_ab)
        sim_ab_all.append(sim_ab)
        sim_ac_all.append(sim_ac)

    gaps_per_seed = np.array(gaps_per_seed)
    late_layer_gap = gaps_per_seed[:, 20:].mean(axis=1)
    t_stat, p_val = stats.ttest_1samp(late_layer_gap, 0.0)
    ci = stats.t.interval(
        confidence=0.95,
        df=n_seeds - 1,
        loc=late_layer_gap.mean(),
        scale=stats.sem(late_layer_gap),
    )

    print(f"  late gaps: {np.round(late_layer_gap, 4).tolist()}")
    print(
        f"  mean={late_layer_gap.mean():.6f} std={late_layer_gap.std(ddof=1):.6f} "
        f"t({n_seeds - 1})={t_stat:.6f} raw_p={p_val:.6g}"
    )

    return {
        "group": group_name,
        "n_seeds": n_seeds,
        "gaps_per_seed": gaps_per_seed,
        "sim_ab_all": np.array(sim_ab_all),
        "sim_ac_all": np.array(sim_ac_all),
        "late_layer_gap": late_layer_gap,
        "mean_gap": float(late_layer_gap.mean()),
        "std_gap": float(late_layer_gap.std(ddof=1)),
        "ci95_low": float(ci[0]),
        "ci95_high": float(ci[1]),
        "t_stat": float(t_stat),
        "p_raw": float(p_val),
    }


def save_results(results: list[dict], outdir: str):
    raw_p = [r["p_raw"] for r in results]
    p_holm, reject = holm_bonferroni(raw_p)
    for r, adj, decision in zip(results, p_holm, reject):
        r["p_holm"] = float(adj)
        r["significant_holm_0.05"] = bool(decision)

    json_ready = []
    for r in results:
        json_ready.append(
            {
                "group": r["group"],
                "n_seeds": r["n_seeds"],
                "late_layers": "20:last",
                "late_layer_gap": [float(x) for x in r["late_layer_gap"]],
                "mean_gap": r["mean_gap"],
                "std_gap": r["std_gap"],
                "ci95_low": r["ci95_low"],
                "ci95_high": r["ci95_high"],
                "t_stat": r["t_stat"],
                "df": r["n_seeds"] - 1,
                "p_raw": r["p_raw"],
                "p_holm": r["p_holm"],
                "significant_holm_0.05": r["significant_holm_0.05"],
            }
        )

    json_path = os.path.join(outdir, "multiseed_30_results.json")
    csv_path = os.path.join(outdir, "multiseed_30_summary.csv")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_ready, f, indent=2, ensure_ascii=False)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "group",
                "n_seeds",
                "mean_gap",
                "std_gap",
                "ci95_low",
                "ci95_high",
                "t_stat",
                "df",
                "p_raw",
                "p_holm",
                "significant_holm_0.05",
            ],
        )
        writer.writeheader()
        for row in json_ready:
            writer.writerow({k: row[k] for k in writer.fieldnames})

    return json_path, csv_path


def plot_results(results: list[dict], outdir: str):
    cmap = plt.cm.tab10

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, r in enumerate(results):
        gaps = r["gaps_per_seed"]
        n = r["n_seeds"]
        mean = gaps.mean(axis=0)
        sem = gaps.std(axis=0, ddof=1) / np.sqrt(n)
        layers = np.arange(gaps.shape[1])
        label = f"{r['group']} (n={n}, Holm p={r['p_holm']:.3g})"
        ax.plot(layers, mean, linewidth=2, color=cmap(i / len(results)), label=label)
        ax.fill_between(layers, mean - 1.96 * sem, mean + 1.96 * sem, color=cmap(i / len(results)), alpha=0.15)

    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.axvspan(15, 20, alpha=0.06, color="gold")
    ax.set_xlabel("Layer", fontsize=11)
    ax.set_ylabel("Mean gap = sim(A,C) - sim(A,B), 95% CI", fontsize=11)
    ax.set_title(
        "30-seed Minimal Pairs: Structural Sensitivity Gap\n"
        "One-sample t-test on late-layer mean gap; Holm-corrected across 4 groups",
        fontsize=12,
    )
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    curve_path = os.path.join(outdir, "gap_curve_multiseed_30seed.png")
    plt.savefig(curve_path, dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 5.8))
    box_data = [r["late_layer_gap"] for r in results]
    labels = [f"{r['group']}\nHolm p={r['p_holm']:.3g}" for r in results]
    bp = ax.boxplot(box_data, tick_labels=labels, showmeans=True, patch_artist=True)
    for patch, color in zip(bp["boxes"], cmap(np.linspace(0, 1, len(box_data)))):
        patch.set_facecolor(color)
        patch.set_alpha(0.4)

    rng = np.random.default_rng(20260702)
    for i, d in enumerate(box_data):
        x = rng.normal(i + 1, 0.05, size=len(d))
        ax.scatter(x, d, color="black", s=12, zorder=3, alpha=0.7)

    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_ylabel("Late-layer mean gap per seed", fontsize=11)
    ax.set_title("30-seed Late-Layer Structural-Sensitivity Gap Distribution", fontsize=11)
    plt.xticks(fontsize=8, rotation=15, ha="right")
    plt.tight_layout()
    box_path = os.path.join(outdir, "gap_boxplot_multiseed_30seed.png")
    plt.savefig(box_path, dpi=150)
    plt.close()

    return curve_path, box_path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR)
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    for group_name, seeds, _, _ in GROUPS:
        if len(seeds) != 30:
            raise ValueError(f"{group_name} has {len(seeds)} seeds; expected 30.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Loading model (4-bit)...")
    print("Model path:", args.model_path)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model.eval()
    print(f"Loaded. Layers: {model.config.num_hidden_layers}. Device: {device}")

    results = []
    for group_name, seeds, fn_a, fn_b in GROUPS:
        results.append(run_group(model, tokenizer, device, group_name, seeds, fn_a, fn_b))

    json_path, csv_path = save_results(results, args.outdir)
    curve_path, box_path = plot_results(results, args.outdir)

    print("\nHolm-corrected summary:")
    for r in results:
        decision = "Yes" if r["significant_holm_0.05"] else "No"
        print(
            f"  {r['group']}: mean={r['mean_gap']:.6f}, t({r['n_seeds'] - 1})={r['t_stat']:.6f}, "
            f"raw_p={r['p_raw']:.6g}, holm_p={r['p_holm']:.6g}, significant={decision}"
        )

    print("\nSaved:")
    print(" ", json_path)
    print(" ", csv_path)
    print(" ", curve_path)
    print(" ", box_path)


if __name__ == "__main__":
    main()
