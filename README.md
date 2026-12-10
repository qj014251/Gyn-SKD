# Gyn-SKD

Code for the study **融合舌象与病历文本的妇科患者脾肾两虚证辨识研究** (Tongue image and clinical text fusion for spleen–kidney deficiency syndrome differentiation in gynecological patients).

This repository provides training, evaluation and attribution analysis for paired tongue images and clinical records. The study compares image and text classifiers with concatenation, gated fusion and bidirectional cross-attention to evaluate the contribution of joint modelling to syndrome differentiation.

## Repository structure

| Path | Description |
|---|---|
| `gynmm/` | Encoders, fusion modules, training, evaluation and attribution methods |
| `run_paper.py` | Command-line interface for the experiments reported in the manuscript |
| `profiles/` | Candidate-specific hyperparameter configurations |
| `results/reported_metrics.csv` | Aggregate performance of the ten evaluated models |
| `scripts/` | Synthetic-data generation and result-verification utilities |
| `tests/` | Automated tests for model operations, attribution and data validation |
| `docs/` | Data specifications, implementation details and validation records |

## Installation

Python 3.10 or 3.11 is required. GPU acceleration is recommended for model training. Automated tests and the data-preparation example run on a CPU.

```bash
git clone https://github.com/qj014251/Gyn-SKD.git
cd Gyn-SKD
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

For CPU execution, install the corresponding PyTorch wheels before the remaining dependencies:

```bash
python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

The study used Linux, an NVIDIA A800 80GB GPU, Python 3.10.12, PyTorch `2.3.0a0+40ec155e58.nv24.3` with CUDA 12.4, Transformers 4.40.2, scikit-learn 1.7.2, pandas 2.2.2 and NumPy 1.26.4. The public environment uses PyTorch 2.3.1 and torchvision 0.18.1. Environment differences and the scope of numerical verification are documented in [implementation details](docs/implementation_notes.md).

## Example data

The following commands generate 80 synthetic image–text pairs and run data validation and patient-level splitting:

```bash
python scripts/make_synthetic_demo.py
python run_paper.py --input data/synthetic/cases.csv --stage data --output outputs/synthetic
```

The output directory contains the validated manifest and joint-stratified train/validation/test assignments. Synthetic images consist of random pixel values, and the text contains artificial records. This example demonstrates data preparation; evaluation of syndrome differentiation requires the clinical cohort.

## Training and evaluation

Prepare the input CSV and patient-level split file according to the [data specification](docs/data_schema.md). Place the text model configurations, tokenizer files and weights in the following directories:

```text
pretrained_models/
  bert-base-chinese/
  tcm-bert/
  ZY-BERT/
```

Image encoders use torchvision pretrained weights. Run each stage with the same input and split files:

```bash
python run_paper.py --input data/cases.csv --splits data/split_assignments.csv --models pretrained_models --output outputs/paper --stage image
python run_paper.py --input data/cases.csv --splits data/split_assignments.csv --models pretrained_models --output outputs/paper --stage text
python run_paper.py --input data/cases.csv --splits data/split_assignments.csv --models pretrained_models --output outputs/paper --stage fusion
python run_paper.py --input data/cases.csv --splits data/split_assignments.csv --models pretrained_models --output outputs/paper --stage explain
```

The software includes the four image encoders, three text encoders, three fusion strategies and focal-loss objective evaluated in the manuscript. The image and text stages evaluate candidate encoders. The fusion stage uses the selected encoder pair to compare three integration strategies. The explanation stage generates Grad-CAM overlays and token-level integrated-gradients outputs from trained checkpoints. Candidate-specific settings are stored in `profiles/`; single-modality and fusion projections have 512 and 256 dimensions, respectively. Use a separate output directory for each experiment.

The study included 355 patients, with 284 in the development cohort and 71 in a fixed test cohort. Five development folds produced five models, each evaluated on the same test patients. Performance is reported as the mean and sample standard deviation across these models. Details of candidate selection and effective configuration fields are provided in [implementation details](docs/implementation_notes.md).

## Results and verification

| Model | AUC, mean ± SD |
|---|---:|
| VGG11 | 0.660 ± 0.011 |
| BERT-Base-Chinese | 0.708 ± 0.015 |
| Concatenation | 0.721 ± 0.010 |
| Gated fusion | 0.706 ± 0.015 |
| Bidirectional cross-attention | 0.740 ± 0.014 |

Aggregate results for all ten candidates are available in `results/reported_metrics.csv`. Users with access to the study results archive can recompute the reported metrics:

```bash
python scripts/verify_archive.py /path/to/results.zip
python -m pytest -q
```

The verification script checks 50 prediction files against the reported means and sample standard deviations of AUC, accuracy, precision, recall and F1. Validation records and the scope of the tests are described in [software validation](docs/validation.md).

## Data and code availability

Source code, experiment configurations and aggregate performance metrics are available in this repository. Clinical images, medical records, patient identifiers, individual predictions and model weights are subject to institutional and ethical access requirements and are excluded from the public distribution. Visualization outputs, including Grad-CAM figures, integrated-gradients HTML files and patient-level examples, are retained locally. The repository includes the code required to generate these outputs. Generated manifests, predictions and attribution files should be retained in an appropriate controlled environment.

## Citation and license

Please cite the [repository](https://github.com/qj014251/Gyn-SKD) and the commit identifier used in your analysis. Software metadata are provided in `CITATION.cff`.

The code is distributed under the [MIT license](LICENSE). Third-party models and dependencies remain subject to their respective licenses.
