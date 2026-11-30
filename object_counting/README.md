# Subtask 2: Object Counting in Video (YOLO11n + ObjectCounter)

Notebook: `shrouk_mohamed_object_counting.ipynb`.

- Input: `input_video.mp4` - first 12 s (resized to 640 px wide) of a highway traffic video from the open GitHub repository `green-mint/traffic-counter-using-YOLO`. Check that repository's licence before redistributing the video.
- Model: pretrained `yolo11n.pt` (COCO), classes person, bicycle, car, motorcycle, bus, truck.
- Counting line: horizontal, `(0, 223)` to `(640, 223)` on a 640x360 frame.
- Output: `object_counting_output.mp4`.
- Result: IN = 9, OUT = 12, total 21 (car: 8 IN / 11 OUT, bus: 1 IN, truck: 1 OUT).
