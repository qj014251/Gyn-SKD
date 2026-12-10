# Software validation

## Test environment

Local tests used Windows, Python 3.11 and PyTorch 2.3.1 CPU. GitHub Actions runs the test suite and synthetic-data example on Ubuntu with Python 3.10.

## Completed checks

- Eleven CPU tests passed, covering encoder dimensions, cross-attention padding and gradients, gate weighting, patient split validation, Grad-CAM and integrated gradients.
- A one-epoch synthetic image experiment completed training, checkpoint saving and test prediction.
- The data-preparation example validated 80 synthetic image–text pairs and generated patient-level split assignments.
- All 50 prediction files in the study results archive were recomputed. AUC, accuracy, precision, recall and F1 means and sample standard deviations matched `results/reported_metrics.csv` within 1e-9.
- Evaluation outputs were compared using identical parameter dictionaries before and after code cleanup. Logits matched exactly for four image encoders and three fusion strategies.

## Running the checks

```bash
python -m pytest -q
python scripts/make_synthetic_demo.py
python run_paper.py --input data/synthetic/cases.csv --stage data --output outputs/synthetic
python scripts/verify_archive.py /path/to/results.zip
```

The result-verification command reads the study prediction archive supplied as its argument. Generated data and outputs are stored locally.
