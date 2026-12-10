# Input schema

Use UTF-8 CSV with one patient per row:

| Column | Meaning |
|---|---|
| `sample_id` | Unique pseudonymous string; never a patient name or hospital registration number |
| `image_path` | Image path relative to the CSV directory, or an absolute path |
| `text` | Deidentified clinical input, excluding syndrome labels, diagnostic conclusions, prescriptions and treatment advice |
| `label` | 1: target syndrome; 0: non-target syndrome |
| `source` | Center code used for joint stratification |
| `pregnancy` | 0 or 1 |

No real patient rows are supplied. `scripts/make_synthetic_demo.py` creates artificial examples.

An existing split file needs `sample_id,split,fold`: test rows have `split=test,fold=0`; development rows have `split=trainval,fold=1..5`. Each patient appears exactly once. Input and split patient IDs must match. For historical replay use the original assignments, not a regenerated random split. Without a supplied file, the runner generates a joint-stratified 80/20 split and five development folds with seed 42; equivalence to a historical split is not assumed.

The direct diagnostic phrase check is only a basic guard. Field-level leakage, identification risk, acquisition timing, label quality and clinical relevance require study-specific review. Locally generated manifests, attribution HTML and prediction files remain private.
