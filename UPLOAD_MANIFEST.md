# OMath publication package manifest

## Include

- `checked_output/clean_dataset_final.json`: final 3,208-record dataset.
- `code/evaluate_model.py`: portable deterministic Hugging Face evaluation entry point.
- `code/score_predictions.py`: normalized final-answer scoring.
- `code/analysis/`: scripts used for Logit Lens, minimal-pair, embedding-similarity,
  and permutation analyses.
- `supplement/Supplemental_Table_S1_Data_Provenance.pdf`: source information for
  the 34 retained seed problems.
- `README.md`, `DATASET_CARD.md`, `requirements.txt`, and `LICENSE`.

## Do not include

- Model weights or downloaded Hugging Face caches.
- `hidden_states/` (about 650 MB) unless a reviewer specifically requests the cache.
- Full `output_results/` and `results/` directories from the working project; these
  contain large intermediate or legacy model outputs.
- `error_anlysis/`, `data/wrong*`, and exploratory debugging artifacts.
- `test_scripts/shutdown.py` or legacy model scripts containing automatic shutdown.
- `scripts/trace_filtering/`, which concerns local Codex logs and is unrelated to the study.
- `__pycache__/`, LaTeX auxiliary files, temporary files, API keys, or local model paths.
