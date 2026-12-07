# CNN Architectures, Training & Ablation Studies (Deep Learning, Assignment 02)

AlexNet, VGG16, Inception-v1 and ResNet-18 implemented manually in Keras, plus a controlled A0-A4 ablation on CIFAR-10.
Platform: Google Colab (NVIDIA T4), TensorFlow/Keras only.

## Repository layout
```
cnn_assignment.ipynb            Single notebook: Part II (four architectures, 96x96), Part III (A0-A4 ablation),
                                Part IV (results table, winner pre-registration, one-time test evaluation)
src/models.py                   AlexNet, VGG16, Inception-v1, ResNet-18 (+ plain/residual basic block)
src/ablation_models.py          A0-A3 family and the ResNet50 transfer model
src/train_utils.py              fixed split, tf.data pipeline, common training harness, results logging
src/final_eval.py               winner selection (guarded) and one-shot test evaluation
results.csv                     one row per run (including failed/OOM runs)
split_indices.npz               exact train/val indices of the fixed stratified split
winner.json, test_result.json   pre-registered winner and its one-time test result
environment.txt                 TF/Keras versions, nvidia-smi, commit hash
report.pdf                      research-style report
```

## Reproduce (Colab)
1. Open `cnn_assignment.ipynb` in Colab and set `Runtime -> Change runtime type -> T4 GPU`.
2. The first cell clones this repository (no Google Drive paths are used). Run the notebook top to bottom **in one session** (model weights are written to `runs/`; if the runtime resets, rerun from the top).
3. Part IV records `winner.json` first and only then evaluates the test split once.

## Protocol (summary)
- CIFAR-10; one fixed stratified 12,000-image train subset and disjoint 3,000-image validation subset from the original training partition (`split_indices.npz`, seed 42). The 10,000-image test split is used once, for the pre-registered winner.
- Architecture benchmark: 96x96, Adam 3e-4, sparse CE (`from_logits=True`), batch 32 (16 on OOM, attempts logged), 5 epochs, seed 42, `mixed_float16` with float32 logits.
- Ablation: 64x64, A0->A1->A2 additive; A3-P vs A3-R matched except shortcuts; A4 (ImageNet ResNet50, 96x96) is a separate transfer experiment.
- Checkpoint rule (all runs): keep the epoch with the highest validation accuracy.
- Single-seed results are provisional. Unsuccessful runs are kept in `results.csv`. No numbers are copied from papers.

## Implementation notes / deviations
See the deviation table in `cnn_part2_architectures.ipynb` and the report (LRN and grouped convolutions omitted in AlexNet, auxiliary classifiers not trained in Inception-v1, 96x96 inputs, 10-class heads).

## Environment
`pip install -r requirements.txt` (Colab already provides TensorFlow). Exact versions: `environment.txt`.
Code commit hash for the submitted results: `<fill in>`.
