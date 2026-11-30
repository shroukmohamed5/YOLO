# YOLO Assignment: Four Practical Computer Vision Tasks

**Author:** Shrouk Mohamed (group МИВТ-261, BSTU named after V.G. Shukhov)
**Tools:** Python, Ultralytics YOLO11, OpenCV, Roboflow, Matplotlib, Pandas - run on Google Colab (T4 GPU).

| # | Task | Folder | Notebook |
|---|---|---|---|
| 1 | Fire and smoke detection (custom training) | [`fire_smoke/`](./fire_smoke) | `shrouk_mohamed_fire_smoke_detection.ipynb` |
| 2 | Object counting in video | [`object_counting/`](./object_counting) | `shrouk_mohamed_object_counting.ipynb` |
| 3 | VisionEye object mapping | [`visioneye/`](./visioneye) | `shrouk_mohamed_visioneye_mapping.ipynb` |
| 4 | Custom detection on the Neural Ocean dataset | [`neural_ocean/`](./neural_ocean) | `shrouk_mohamed_neural_ocean_detection.ipynb` |

Each notebook contains a title, objective, dataset/input description, environment setup, model loading or training, prediction or video processing, saved outputs, markdown explanations, answers to the required questions, and final observations and limitations.

## Results summary

| Task | Key result |
|---|---|
| Fire and smoke | YOLO11n, 50 epochs, 640 px. Test: P 0.691, R 0.555, mAP@0.5 0.618, mAP@0.5:0.95 0.286 |
| Object counting | 12 s highway clip, line at y = 223: IN 9, OUT 12 (21 vehicles) |
| VisionEye | person and car mapped to a bottom-centre vision point, output video saved |
| Neural Ocean | YOLO11s, 60 epochs, 832 px, 15 classes. Last epoch: P 0.858, R 0.772, mAP@0.5 0.809, mAP@0.5:0.95 0.518 |

## How to run

1. Open a notebook in Google Colab and select **Runtime -> Change runtime type -> T4 GPU**.
2. For the two Roboflow tasks (1 and 4), store your Roboflow API key in Colab **Secrets** as `ROBOFLOW_API_KEY` (or paste it when asked). Never commit an API key to GitHub.
3. Run all cells from top to bottom. Tasks 2 and 3 download their input video automatically.

## Repository layout

```text
.
├── README.md
├── requirements.txt
├── fire_smoke/        notebook, weights, output video, plots
├── object_counting/   notebook, input video, output video
├── visioneye/         notebook, input video, output video
└── neural_ocean/      notebook, weights, results.csv, images, README
```

## Credits and notes

- Datasets: Roboflow Universe - `gfo-fc1de/fire-and-smoke-detector-yykya` (v14) and `neural-ocean/neural_ocean` (v3).
- Traffic video for tasks 2 and 3: first 12 s of `input.mp4` from the GitHub repository `green-mint/traffic-counter-using-YOLO`; check its licence before redistributing.
- The fire/smoke test video was built from the dataset's test images, so it shows model behaviour on still frames and not on real continuous footage.
- These are learning prototypes and must not replace certified fire-detection or traffic-counting systems.
