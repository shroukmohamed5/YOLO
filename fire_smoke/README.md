# Subtask 1: Fire and Smoke Detection (YOLO11n)

Notebook: `shrouk_mohamed_fire_smoke_detection.ipynb` (run on Google Colab, T4 GPU).

- Dataset: Roboflow `gfo-fc1de / fire-and-smoke-detector-yykya`, version 14, YOLO format (3,940 train / 1,017 valid / 639 test images, classes: fire, smoke).
- Model: `yolo11n.pt`, 50 epochs, image size 640.
- Weights: `fire_smoke_best.pt` (best checkpoint, 2 classes).
- Output video: `fire_smoke_prediction.mp4` (test video built from the dataset's test images, then run through the trained model).
- Plots: `images/` (training curves, confusion matrices, validation predictions, dataset samples).

| Evaluation | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| `best.pt` on validation | 0.672 | 0.534 | 0.575 | 0.277 |
| `best.pt` on test | 0.691 | 0.555 | 0.618 | 0.286 |

Fire (test mAP@0.5 0.715) is detected better than smoke (0.522).
