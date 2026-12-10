# Implementation details

## Configuration

Candidate-specific settings are stored in `profiles/`. Each file contains the training and model parameters read by the experiment code. Image and text classifiers use 512-dimensional projections; fusion models use 256-dimensional projections. File checksums for the retained base implementation are recorded in `base_source_sha256.json`.

## Model implementation

VGG11 produces a 7 × 7 feature map with 512 channels for a 224 × 224 input. During fusion initialization, encoder parameters are transferred from the corresponding development fold when tensor names and shapes match. Grad-CAM evaluates ReLU operations without in-place updates to support backward hooks.

The experiment interface covers image classification, text classification, fusion comparison and attribution analysis. All classifiers use focal loss. The optimizer groups parameters by module and applies the common weight-decay setting. The text encoder freezes its embeddings and initial encoder layers according to `FREEZE_EMBEDDINGS` and `FREEZE_ENCODER_LAYERS`. Early stopping monitors validation cross-entropy with the specified patience.

Bidirectional cross-attention contains two parallel directional blocks. Text tokens query image regions, and image regions query text tokens. Each block applies one cross-attention operation, a residual connection and layer normalization.

## Model selection and evaluation

Candidates are ranked by mean fixed-test AUC rounded to three decimal places, followed by AUC standard deviation and PR-AUC as tie-breakers. The default `--selection-split test` uses this procedure; `--selection-split val` ranks candidates by validation performance. The selection utility ranks the fixed model candidates listed in `run_paper.py`.

Five development folds produce five models evaluated on the same 71 test patients. Performance is summarized as the mean and sample standard deviation across models.

## Reproducing results

Training requires the input CSV, original patient-level split assignments, pretrained image and text weights, and the software environment specified in the README. Candidate profiles provide the model and training settings. The image, text, fusion and explanation stages are executed in sequence.

The public environment uses PyTorch 2.3.1 and torchvision 0.18.1. Aggregate metrics can be recomputed from the study prediction archive using `scripts/verify_archive.py`.

## Attribution outputs

Grad-CAM provides spatial response maps for the image branch. Integrated gradients provide token-level attribution scores for clinical text. Mean gate weights summarize feature weighting for each patient. Outputs are saved under the selected experiment directory.
