# OMath

OMath is a benchmark for evaluating semantic mathematical reasoning in large
language models. The publication package contains the final dataset, model-evaluation
and analysis code, compact result summaries, and provenance information for the seed
problems.

## Dataset summary

| Property | Value |
| --- | --- |
| Records | 3,208 |
| Language | English |
| Format | JSON array |
| Fields | `question`, `process`, `answer` |
| Seed problems | 34 |
| Primary task | Natural-language mathematical reasoning |

Each record has the form:

```json
{
  "question": "Problem statement",
  "process": "Step-by-step natural-language solution",
  "answer": "Final answer"
}
```

## Repository structure

```text
.
|-- checked_output/
|   `-- clean_dataset_final.json
|-- code/
|   |-- evaluate_model.py
|   |-- score_predictions.py
|   `-- analysis/
|       |-- logitlens_significance.py
|       |-- plot_logitlens_full_eff100.py
|       |-- multiseed_minimal_pairs_30.py
|       |-- embedding_similarity.py
|       |-- embedding_permtest.py
|       `-- permtest_convergence.py
|-- supplement/
|   `-- Supplemental_Table_S1_Data_Provenance.pdf
|-- DATASET_CARD.md
|-- LICENSE
|-- requirements.txt
`-- UPLOAD_MANIFEST.md
```

## Dataset construction

An initial pool of 47 candidate elementary Olympiad-style word problems was
collected manually from publicly accessible educational websites and document
platforms approximately between June and August 2025. Candidates were excluded
when:

1. their logical relationships and solution strategies were highly similar to
   another candidate;
2. their numerical values were unnecessarily complicated for the intended
   elementary-level benchmark; or
3. they depended primarily on advanced combinatorics or probability.

After screening and removal of a duplicate entry, 34 seed problems remained.
Available source URLs and notes on adapted source versions are provided in
`supplement/Supplemental_Table_S1_Data_Provenance.pdf`.

OpenAI's ChatGPT with the GPT-4o model (<https://chatgpt.com/>) was used
approximately in July 2025 for controlled expansion. It was instructed to
replace scenarios and objects with reasonable alternatives while preserving
the logical relationships and solution strategy of each seed problem.

## Preprocessing and quality control

1. Chinese source problems were translated into English.
2. Formatting artifacts were removed and records were converted to JSON.
3. GPT-4o generated scenario and object variants under the structure-preserving
   instruction described above.
4. The author manually reviewed generated questions and checked their answers.
5. Duplicated, ambiguous, inconsistent, numerically unreasonable, structurally
   altered, or incorrectly answered records were excluded or corrected.
6. The final file was checked for the required `question`, `process`, and
   `answer` fields.

## Requirements

- Python 3.10 or later
- A CUDA-capable GPU for model evaluation and Logit Lens experiments
- Sufficient GPU memory for the selected language model
- A local model directory or Hugging Face model identifier

Install dependencies in a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Load the dataset

```python
import json
from pathlib import Path

path = Path("checked_output/clean_dataset_final.json")
with path.open(encoding="utf-8") as handle:
    records = json.load(handle)

print(len(records))          # 3208
print(records[0]["question"])
```

## Run zero-shot evaluation

The common prompt is:

```text
Solve the question step by step as short as possible and give a final answer.
Question: {question}
Answer:
```

Example using a local or Hugging Face model:

```bash
python code/evaluate_model.py \
  --model MODEL_ID_OR_PATH \
  --data checked_output/clean_dataset_final.json \
  --output results/predictions.json \
  --max-new-tokens 256 \
  --load-in-4bit
```

Evaluation is deterministic (`do_sample=False`). Omit `--load-in-4bit` when
quantization is not supported or not desired.

Score the generated outputs:

```bash
python code/score_predictions.py \
  --predictions results/predictions.json \
  --output results/predictions_scored.json
```

The scorer first looks for a final `Answer:` or `Final answer:` expression. For
numeric answers it compares the final normalized number; otherwise it applies
case- and punctuation-normalized exact matching.

## Reproduce the analysis

The analysis scripts correspond to the manuscript as follows:

| Manuscript analysis | Script |
| --- | --- |
| Full-category Logit Lens and significance tests | `code/analysis/logitlens_significance.py` |
| Logit Lens plotting from cached arrays | `code/analysis/plot_logitlens_full_eff100.py` |
| 30-seed minimal-pair replication | `code/analysis/multiseed_minimal_pairs_30.py` |
| Within/across category embedding plots | `code/analysis/embedding_similarity.py` |
| QAP-style embedding permutation test | `code/analysis/embedding_permtest.py` |
| Permutation convergence diagnostics | `code/analysis/permtest_convergence.py` |

The analysis scripts preserve the configurations used in the study, including
category index ranges and random seeds. Dataset and output paths are resolved
relative to the repository. Set `OMATH_MODEL_PATH` to a local LLaMA checkpoint
or compatible Hugging Face identifier. Set `OMATH_EMBEDDING_MODEL` if a local
or alternative `all-MiniLM-L6-v2` identifier is required. For example:

```bash
export OMATH_MODEL_PATH=/path/to/Llama-3.2-3B-Instruct
export OMATH_EMBEDDING_MODEL=/path/to/all-MiniLM-L6-v2
```

The minimal-pair replication also accepts explicit command-line paths:

```bash
python code/analysis/multiseed_minimal_pairs_30.py \
  --model-path MODEL_ID_OR_PATH \
  --outdir results/minimal_pairs
```

Logit Lens scripts use the LLaMA 3.2 3B Instruct architecture and project
last-token hidden states through the model's final normalization and language
model head. The embedding analysis uses `all-MiniLM-L6-v2` independently of
the probed LLaMA model. Permutation scripts use the random seeds and category
boundaries recorded in their source code.

## Reproducibility notes

- Model repositories can change; record the exact model revision or local
  snapshot hash used in a reproduction.
- GPU type, PyTorch version, Transformers version, precision, and quantization
  can affect generated text and low-level probabilities.
- The dataset ordering is meaningful because category ranges used by the
  analysis scripts refer to fixed record indices. Do not reorder the JSON file.
- Large hidden-state caches and full raw model generations are omitted from the
  publication package because they can be regenerated and are substantially
  larger than the code and dataset.

## Citation

Until the article DOI is assigned, cite:

```text
Chen, S. OMath: A Benchmark for Evaluating Semantic Mathematical Reasoning
in Large Language Models. Dataset and code repository.
```

## License and contributions

See `LICENSE` for the current release terms. Third-party source problems remain
subject to their original websites' terms and are not relicensed by this
repository. Issues and reproducibility reports are welcome through the project
repository.
