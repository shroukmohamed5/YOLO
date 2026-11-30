# Neural Ocean — Custom Object Detection with YOLO11

A computer-vision project that fine-tunes a pretrained **Ultralytics YOLO11 small (`yolo11s.pt`)** detector on a custom Roboflow dataset, evaluates the trained model, and runs predictions on unseen images.

The workflow is implemented in the Jupyter notebook [`shrouk_mohamed_neural_ocean_detection.ipynb`](./shrouk_mohamed_neural_ocean_detection.ipynb) and is designed to run in **Google Colab with a GPU runtime**.

## Project goals

- Download a versioned object-detection dataset from Roboflow in YOLO format.
- Inspect the dataset structure, class names, and sample bounding-box annotations.
- Fine-tune a pretrained YOLO11 model on the custom data.
- Evaluate the trained checkpoint using object-detection metrics.
- Run inference on test images and save annotated predictions.
- Export the trained weights and experiment results for reuse.

## Dataset

The notebook is configured to retrieve the following dataset version from Roboflow:

| Field | Value |
|---|---|
| Platform | Roboflow |
| Workspace | `neural-ocean` |
| Project | `neural_ocean` |
| Version | `3` |
| Export format | YOLO11-compatible format (`yolov11`) |
| Dataset splits | Training, validation, and test (when included in the export) |

Class names are read directly from the downloaded `data.yaml` file. The notebook does not hard-code the class list, so the classes used by the detector correspond to the selected dataset version.

The downloaded dataset is expected to contain image and label folders for the available splits, together with `data.yaml`. Labels use the standard YOLO bounding-box representation:

```text
class_id x_center y_center width height
```

The coordinates are normalized relative to the image dimensions.

> **Access requirement:** You must have permission to access the Roboflow workspace/project. The notebook uses a Roboflow API key to download the dataset. Never publish your private API key.

## Model and training configuration

The notebook starts from the pretrained `yolo11s.pt` checkpoint and fine-tunes it for object detection.

| Parameter | Configuration |
|---|---:|
| Model | YOLO11 small (`yolo11s.pt`) |
| Task | Object detection |
| Maximum epochs | `60` |
| Image size | `832 × 832` |
| Batch size | `16` |
| Optimizer | `SGD` |
| Initial learning rate (`lr0`) | `0.005` |
| Early-stopping patience | `10` |
| Random seed | `0` |
| Training output name | `runs_neural_ocean/yolo11s_neural_ocean` |

Early stopping may end training before all 60 epochs if the validation fitness does not improve within the configured patience period. The actual number of completed epochs is recorded in `results.csv`.

If GPU memory is insufficient, the training section of the notebook lists smaller settings that can be used, such as a smaller model (`yolo11n.pt`) or image size (`640`). Changing these settings creates a different experiment and should be documented when reporting results.

## Environment and requirements

**Recommended environment:** Google Colab with a GPU runtime (T4 is the notebook's suggested option).

The notebook installs the main Python packages when it runs:

- `ultralytics`
- `roboflow`
- `gdown`
- `opencv-python` (imported as `cv2`)
- `numpy`
- `pandas`
- `matplotlib`
- `PyYAML`
- `torch`

### Run in Google Colab

1. Open the notebook in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU** (or another available GPU).
3. Provide a valid Roboflow private API key. Prefer storing it in Colab Secrets under the name `ROBOFLOW_API_KEY`.
4. Run the notebook from top to bottom.
5. Review the printed dataset summary, training log, validation metrics, prediction images, and final output files.

The notebook may also be adapted to Kaggle or a local Python environment, but paths, authentication, and GPU configuration may need adjustment.

## Workflow

### 1. Download and inspect the dataset

The notebook downloads Roboflow workspace `neural-ocean`, project `neural_ocean`, version `3`. It reads `data.yaml`, updates the dataset paths for the runtime, prints the class names, counts images and labelled boxes in each available split, and displays sample annotated training images.

### 2. Train the detector

Ultralytics loads `yolo11s.pt` and fine-tunes it using the training and validation paths in `data.yaml`. Training plots and logs are enabled.

### 3. Evaluate the trained model

The notebook loads the best checkpoint and runs validation. It reports:

- **Precision** — the proportion of predicted detections that are correct.
- **Recall** — the proportion of ground-truth objects that are detected.
- **mAP@0.5** — mean average precision at an IoU threshold of 0.50.
- **mAP@0.5:0.95** — mean average precision averaged over IoU thresholds from 0.50 to 0.95.

The measured values are produced by the actual run; they are not fixed project constants. Use the generated `results.csv` and notebook output when documenting performance. Do not insert estimated or illustrative scores as experimental results.

### 4. Test on unseen images

The notebook attempts to download supplementary test images from the Google Drive folder configured in the notebook. If those images are unavailable, it falls back to images from the dataset's test split, or validation split when a test split is not present.

Predictions are generated with a confidence threshold of `0.25` and image size `832`. The notebook displays annotated images, lists detected classes and confidence scores, and saves the annotated outputs in the `predictions/` directory.

Review every test image before completing the **Comments on each test image** table in the notebook. A detection should only be marked correct after comparing the predicted class and bounding box with the image content and expected object.

### 5. Export the model

The notebook creates a `final_weights/` directory containing the best checkpoint, last checkpoint, and training results CSV. It also creates a ZIP archive named `neural_ocean_weights.zip`.

## Generated artifacts

| Artifact | Description |
|---|---|
| `runs_neural_ocean/yolo11s_neural_ocean/results.csv` | Per-epoch training and validation metrics |
| `runs_neural_ocean/yolo11s_neural_ocean/weights/best.pt` | Checkpoint with the best validation fitness; preferred for inference |
| `runs_neural_ocean/yolo11s_neural_ocean/weights/last.pt` | Checkpoint from the final completed epoch |
| `results.png` | Training metrics and loss plots, when generated |
| `confusion_matrix_normalized.png` | Normalized confusion matrix, when generated |
| `PR_curve.png` | Precision-recall curve, when generated |
| `predictions/` | Annotated test-image predictions |
| `final_weights/` | Exported checkpoints and `results.csv` |
| `neural_ocean_weights.zip` | Compressed archive of the exported weights and results CSV |

**Which checkpoint should be used?** Use `best.pt` for inference and deployment. Keep `last.pt` as an experiment/recovery artifact; it may be useful when resuming training.

## Run inference with the trained model

After downloading or copying `best.pt` into your working directory, install Ultralytics and load the checkpoint:

```python
from ultralytics import YOLO

model = YOLO("best.pt")
results = model.predict(
    source="path/to/image.jpg",
    conf=0.25,
    imgsz=832,
    save=True,
)
```

The model's class names are stored with the checkpoint and can be inspected with:

```python
print(model.names)
```

## Results of the submitted run

Values taken from `results.csv` (60 epochs completed, early stopping did not trigger):

| Epoch | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|---|---:|---:|---:|---:|
| 60 (last) | 0.858 | 0.772 | 0.809 | 0.518 |

The best mAP@0.5 in the run was 0.813 (epoch 55). The dataset has 15 classes: Mask, can, cellphone, electronics, gbottle, glove, metal, misc, net, pbag, pbottle, plastic, rod, sunglasses, tire.

Qualitative check on six test images (`images/test_predictions.png`): clear masks and gloves are detected with confidence 0.8-0.9; in cluttered underwater scenes some objects are missed and plastic bags or cups are sometimes labelled as masks. The per-image comments are in the notebook.

## Results reporting

When publishing results for this experiment, report the values from the completed run rather than expected values. At minimum, include:

- Number of epochs actually completed.
- Precision and recall.
- mAP@0.5 and mAP@0.5:0.95.
- The dataset version and training configuration used.
- A short review of the predictions on the unseen test images, including false positives and missed detections where observed.

No numerical performance claim is hard-coded in this README because the values must come from the saved training/validation output for the run being shared.

## Limitations

- The detector is limited to the classes available in the selected Roboflow dataset version. It is not a general-purpose detector for every underwater or ocean-related object.
- Performance depends on dataset size, annotation quality, class balance, and similarity between training and inference images.
- Different lighting, backgrounds, viewpoints, occlusion, image quality, and object scale can reduce detection quality (domain shift).
- A confidence threshold of `0.25` is the notebook's inference setting; it may need to be adjusted for a particular evaluation scenario.
- Training at image size `832` requires more GPU memory and time than smaller image sizes.
- Supplementary image predictions are qualitative checks. They should not be presented as quantitative test-set metrics unless they are evaluated against ground-truth annotations.

## Reproducibility and security

- Keep the Roboflow private API key in Colab Secrets or another secure secret manager.
- Do not commit API keys, access tokens, or other credentials to GitHub.
- Record any changes to the dataset version, model, image size, batch size, optimizer, learning rate, or epoch settings.
- Keep the notebook, `results.csv`, and relevant plots together so that the reported metrics can be traced to the experiment.
- The full dataset is not stored in this repository (download it with the Roboflow API key). The checkpoints are small enough to be committed directly.

## Repository contents

```text
neural_ocean/
├── README.md
├── shrouk_mohamed_neural_ocean_detection.ipynb
├── neural_ocean_best.pt        # best checkpoint (use for inference)
├── neural_ocean_last.pt        # last-epoch checkpoint
├── results.csv                 # per-epoch metrics
└── images/
    ├── dataset_samples.png     # labelled training samples
    └── test_predictions.png    # annotated predictions on test images
```

Model checkpoints are about 19 MB each, so they can be stored directly in the repository.

---

**Author:** Shrouk Mohamed  
**Project:** Custom Object Detection on the Neural Ocean Dataset  
**Framework:** Ultralytics YOLO11
