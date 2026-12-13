# Fence Jumping Detection Demos

These scripts demonstrate fence-jumping detection with Ultralytics YOLO. Run a
script from this directory so its relative input and output paths resolve
correctly.

## Install

```bash
python -m pip install -r requirements.txt
```

## Configuration

Copy `.env.example` to `.env`, replace the example values locally, then load
them into the shell before running a script:

```bash
cp .env.example .env
set -a
. ./.env
set +a
python start_fence_detect_stream.py
```

`.env` is ignored by Git and must not be committed. Stream scripts require
`FENCE_RTSP_URL`; scripts that upload detections also require
`FENCE_UPLOAD_URL` and `FENCE_API_TOKEN`. `ip_get_stream.py` uses
`FENCE_CAMERA_URL`. Single-image and video demos use `FENCE_IMAGE_PATH` and
`FENCE_VIDEO_PATH`.

For training and validation, copy `data.example.yaml` to `data.yaml`, update
its dataset root, and set `FENCE_DATA_YAML` to that file. Validation also
requires `FENCE_MODEL_PATH` to point to a local checkpoint.

The debug scripts are retained as separate historical variants. Run the
specific script you intend to use; their features and runtime requirements
differ. The GUI entry point and sample media are not included in the initial
publish set.
