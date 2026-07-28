"""Score model outputs using normalized final-answer matching."""

from __future__ import annotations

import argparse
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path


NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)")


def final_candidate(text: str) -> str:
    matches = re.findall(
        r"(?:final\s+answer|answer)\s*[:=]\s*([^\n]+)", text, flags=re.IGNORECASE
    )
    return matches[-1].strip() if matches else text.strip().splitlines()[-1].strip()


def normalized_numbers(text: str) -> list[Decimal]:
    values = []
    for token in NUMBER.findall(text.replace(",", "")):
        try:
            values.append(Decimal(token))
        except InvalidOperation:
            pass
    return values


def is_correct(expected: str, prediction: str) -> bool:
    candidate = final_candidate(prediction)
    expected_numbers = normalized_numbers(expected)
    candidate_numbers = normalized_numbers(candidate)
    if expected_numbers and candidate_numbers:
        return candidate_numbers[-1] == expected_numbers[-1]
    normalize = lambda value: re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()
    return normalize(candidate) == normalize(expected)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    with args.predictions.open(encoding="utf-8") as handle:
        records = json.load(handle)
    for item in records:
        item["is_correct"] = is_correct(
            str(item.get("expected_answer", "")),
            str(item.get("predicted_text", item.get("predicted_answer", ""))),
        )

    correct = sum(item["is_correct"] for item in records)
    total = len(records)
    print(json.dumps({"correct": correct, "total": total, "accuracy": correct / total if total else 0}, indent=2))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as handle:
            json.dump(records, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
