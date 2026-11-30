# Subtask 3: VisionEye Object Mapping (YOLO11n)

Notebook: `shrouk_mohamed_visioneye_mapping.ipynb`.

- Input: `input_video.mp4` (same 12 s highway traffic clip as the counting task).
- Model: pretrained `yolo11n.pt`, classes person (0) and car (2), vision point at the bottom centre of the frame.
- Output: `visioneye_output.mp4` - each tracked object is connected to the vision point.
