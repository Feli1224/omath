# Dataset Card: OMath

## Overview

OMath is a mathematical reasoning dataset composed of word problems, step-by-step solution processes, and final answers. It is intended for research and development workflows involving arithmetic reasoning, answer verification, and reasoning-trace evaluation.

## Files

| Path | Description |
| --- | --- |
| `checked_output/clean_dataset_final.json` | Cleaned dataset in JSON-array format. |

## Dataset Size

| Metric | Value |
| --- | --- |
| Number of records | 3,208 |
| Retained seed problems | 34 |
| File size | Approximately 1.2 MB |
| Record format | JSON object |

## Schema

Each item in `clean_dataset_final.json` contains the following fields:

| Field | Type | Description |
| --- | --- | --- |
| `question` | string | The mathematical word problem. |
| `process` | string | A step-by-step solution trace. |
| `answer` | string | The final answer. |

## Example Record

```json
{
  "question": "Three cats eat three mice in three days. How many mice will nine cats eat in nine days?",
  "process": "Step 1: Each cat eats 3/3 = 1 mouse in 3 days.\nStep 2: Each cat eats 1/3 = 1/3 mouse per day.\nStep 3: Nine cats eat 9 * 1/3 = 3 mice per day.\nStep 4: In 9 days, they eat 3 * 9 = 27 mice.",
  "answer": "27"
}
```

## Recommended Evaluation Use

The dataset can support:

- Exact-match answer evaluation.
- Reasoning-step inspection.
- Model comparison on arithmetic word problems.
- Regression tests for data processing and answer extraction pipelines.

When using exact-match scoring, normalize whitespace and numeric formatting where appropriate.

## Data Quality Notes

- Reasoning traces should be treated as dataset annotations and may require manual or automated validation depending on the use case.
- Some records may contain approximate decimal values or alternate formatting in the reasoning process.
- The final answer is stored as text, so downstream systems should apply task-appropriate normalization before scoring.
- The author manually reviewed generated records and checked their answers before inclusion.
- Available web provenance for the seed problems is provided in
  `supplement/Supplemental_Table_S1_Data_Provenance.pdf`.

## Limitations

- The dataset is focused on arithmetic-style word problems and does not represent the full range of mathematical reasoning tasks.
- The repository does not currently include train/validation/test splits.
- The final expanded records do not contain one-to-one source URLs because most
  are GPT-4o-assisted variants rather than verbatim copies of seed problems.

## Suggested Citation

If you use this dataset, cite the repository URL:

```text
Feli1224. OMath: A mathematical reasoning dataset.
https://github.com/Feli1224/omath
```

## Maintainer

Repository owner: `Feli1224`
