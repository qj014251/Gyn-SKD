# Release validation

Validated locally on Windows with Python 3.11 and PyTorch 2.3.1 CPU; this is distinct from the original Linux/A800 training environment.

- Source compilation completed.
- CPU tests cover VGG11 dimensions, cross-attention padding invariance and gradients, gate semantics, patient split mismatches, Grad-CAM hooks and real VGG11 backward compatibility, and an analytical integrated-gradients check.
- The artificial-data demonstration validated 80 synthetic records and generated patient-level joint-stratified assignments.
- All 50 prediction files in the private latest result archive were recomputed. AUC, accuracy, precision, recall and F1 means and sample standard deviations match the public aggregate CSV within 1e-9.
- Only source, documentation, profiles and aggregate metrics are included in the public release. No patient records or model weights are included.

These checks establish the tested software behaviors and arithmetic agreement of archived results. They do not establish a full retraining replay, checkpoint equivalence, external clinical validity or effectiveness as a physician-assistance system.

For v0.1.2, 11 CPU tests passed, including focal-loss value and gradient checks and one-epoch synthetic image training with checkpoint saving and test prediction. A separate evaluation regression check transferred identical state dictionaries between the preceding and cleaned implementations: output logits agreed exactly for all four image encoders and all three fusion strategies under evaluation mode. Hyperparameter search modules, extension objectives and their configuration grids are excluded from the current distribution.
