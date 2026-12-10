# Input schema

Use a UTF-8 CSV with one patient per row:

| Column | Meaning |
|---|---|
| `sample_id` | Unique pseudonymous patient identifier |
| `image_path` | Image path relative to the CSV directory, or an absolute path |
| `text` | Deidentified clinical input, with syndrome labels, diagnostic conclusions, prescriptions and treatment advice excluded |
| `label` | 1: target syndrome; 0: non-target syndrome |
| `source` | Center code used for joint stratification |
| `pregnancy` | 0 or 1 |

`scripts/make_synthetic_demo.py` generates artificial records and random images for the data-preparation example.

## Split assignments

The split CSV contains `sample_id,split,fold`. Test rows use `split=test,fold=0`; development rows use `split=trainval,fold=1..5`. Each patient appears once, and patient identifiers match those in the input CSV.

Use the original split assignments to reproduce the study experiments. When a split file is omitted, the program generates a joint-stratified 80/20 split and five development folds with seed 42.

## Input checks

The program checks required fields, missing values, duplicate patient identifiers, label values, empty text, image readability, duplicate image paths and split assignments. It also checks text for the target syndrome phrase. Before training, review the clinical text fields for identifying information, diagnostic conclusions and treatment records.

Manifests, predictions and attribution files are written to the selected output directory.
