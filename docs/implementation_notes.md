# Implementation details

## Configuration provenance

The software is based on the authors’ modular research implementation. File checksums for the retained files of the base implementation are recorded in `base_source_sha256.json`. Candidate-specific hyperparameters were extracted from the corresponding `run_identity.json` records in the study results archive. Separate profiles preserve the differences in projection dimensions, dropout and learning rates across the image, text and fusion experiments.

## Software preparation

The public distribution includes a VGG11 encoder, a CSV-based experiment interface, patient-level split validation, synthetic examples and automated tests. VGG11 produces a 7 × 7 feature map with 512 channels for a 224 × 224 input. During fusion initialization, encoder parameters are transferred from the corresponding development fold when tensor names and shapes match; incompatible projection tensors are excluded. For Grad-CAM, ReLU operations are evaluated without in-place updates to support backward hooks while preserving activation values.

The experiment interface covers image classification, text classification, fusion comparison and attribution analysis. Only the model families and focal-loss objective used in the manuscript are included.

## Effective configuration fields

The following distinctions apply to the base implementation distributed here:

| Configuration field | Implemented behavior |
|---|---|
| `FOCAL_GAMMA` | Sets the focal-loss focusing parameter |
| `FOCAL_ALPHA` | Retained in the archived configuration; not applied by the focal-loss implementation |
| `USE_LAYERWISE_LR`, `LAYERWISE_LR_DECAY` | Retained as metadata; the optimizer groups parameters by module rather than encoder layer |
| `TEXT_WEIGHT_DECAY` | Retained as metadata; the optimizer uses the common `WEIGHT_DECAY` value |
| `FREEZE_ENCODER_LAYERS` | Sets the number of initial encoder layers to freeze |
| `ZY_FREEZE_ENCODER_LAYERS` | Retained as metadata; the freezing routine uses `FREEZE_ENCODER_LAYERS` |
| `MIN_EPOCHS_BEFORE_STOP` | Retained as metadata; stopping is governed by validation loss and the patience setting |
| `CROSS_ATTENTION_LAYERS` | Retained as metadata; the implemented fusion contains two parallel directional blocks, each with one cross-attention operation |

These distinctions should be considered when specifying the effective training protocol or comparing the distribution with server-side training records.

## Model selection and evaluation

The archived experiments selected candidates using mean fixed-test AUC rounded to three decimal places, followed by AUC standard deviation and PR-AUC as tie-breakers. The default `--selection-split test` retains this procedure. Because the test cohort informed selection, it does not constitute an independent final validation cohort. The `--selection-split val` option defines a validation-based selection protocol and requires separate reporting.

Five development folds were evaluated on the same 71 test patients. The reported standard deviation describes variation across trained models rather than a patient-level confidence interval.

## Reproducibility scope

The reported aggregate metrics were verified directly from the archived patient predictions. Full clinical retraining and checkpoint equivalence were not assessed for the public software distribution. The installable environment uses PyTorch 2.3.1 and torchvision 0.18.1 in place of the original NVIDIA PyTorch build. Exact training replay additionally depends on the original inputs, split assignments, pretrained checkpoints, effective server implementation and execution environment.

Grad-CAM and integrated gradients describe associations between model outputs and inputs. Mean gate weights describe feature weighting and are not estimates of causal or clinical modality contribution.

## Manuscript scope

The distribution includes four image encoders, three text encoders, three fusion strategies and the focal-loss objective. Candidate configuration files contain the manuscript-related fields extracted from the archived runs. The selection utility ranks this fixed candidate set; it does not generate or evaluate hyperparameter combinations. Removed extensions are outside the supported API. Model parameters and predictions from retained checkpoints are evaluated without full retraining of this distribution.
