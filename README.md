# OMath

OMath is a curated mathematical reasoning dataset for evaluating and developing step-by-step problem solving systems. The repository currently contains a cleaned JSON dataset with arithmetic word problems, explicit reasoning processes, and final answers.

## Repository Structure

```text
.
+-- checked_output/
|   +-- clean_dataset_final.json
+-- DATASET_CARD.md
+-- LICENSE
+-- README.md
```

## Dataset

The main dataset is available at:

```text
checked_output/clean_dataset_final.json
```

Current dataset summary:

| Item | Value |
| --- | --- |
| Format | JSON array |
| Records | 3,210 |
| Fields | `question`, `process`, `answer` |
| Primary language | English |
| Task type | Mathematical reasoning / arithmetic word problems |

Each record follows this schema:

```json
{
  "question": "Problem statement",
  "process": "Step-by-step reasoning trace",
  "answer": "Final answer"
}
```

## Example

```json
{
  "question": "Three cats eat three mice in three days. How many mice will nine cats eat in nine days?",
  "process": "Step 1: Each cat eats 3/3 = 1 mouse in 3 days.\nStep 2: Each cat eats 1/3 = 1/3 mouse per day.\nStep 3: Nine cats eat 9 * 1/3 = 3 mice per day.\nStep 4: In 9 days, they eat 3 * 9 = 27 mice.",
  "answer": "27"
}
```

## Loading the Dataset

Python example:

```python
import json
from pathlib import Path

path = Path("checked_output/clean_dataset_final.json")

with path.open("r", encoding="utf-8") as f:
    data = json.load(f)

print(len(data))
print(data[0]["question"])
```

## Intended Use

This dataset is suitable for:

- Evaluating arithmetic word-problem solving.
- Studying chain-of-thought style reasoning traces.
- Building small-scale supervised fine-tuning or validation workflows.
- Testing answer extraction and reasoning consistency pipelines.

For more detailed documentation, see [DATASET_CARD.md](DATASET_CARD.md).

## Notes

- The dataset contains generated or curated reasoning traces and should be validated before use in high-stakes evaluation.
- The `process` field is intended as a reasoning trace, not a formal proof.
- Answers are stored as strings to preserve formatting across numeric and textual outputs.

## License

No open-source license has been granted yet. See [LICENSE](LICENSE) for the current terms.
