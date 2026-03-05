# Real-time Driver Drowsiness Detection

Live webcam prototype for drowsiness detection using:

- Face landmark detection (MediaPipe Face Mesh)
- Eye Aspect Ratio (EAR) calculation
- PyTorch scoring model
- ONNX export for mobile deployment

## Features

- Real-time webcam inference with OpenCV
- EAR computed from face landmarks for both eyes
- Drowsiness score computed with a PyTorch model
- Alert when eyes stay closed beyond a configured window
- ONNX export script and mobile integration notes

## Project Structure

```
real-time-driver-drowsiness-detection/
  app/
    main.py
    detector.py
    model.py
    ear.py
    config.py
    utils.py
  scripts/
    export_onnx.py
  mobile/
    README.md
  models/
    drowsiness_net.pt
    drowsiness_net.onnx
  requirements.txt
  README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run Webcam App

```bash
python -m app.main
```

Press `q` to quit.

## Export ONNX

```bash
python scripts/export_onnx.py
```

## Notes

- `models/drowsiness_net.pt` is auto-created on first run if missing.
- The baseline model is intentionally lightweight for real-time CPU inference.
- For production, retrain the model on labeled EAR sequences and replace checkpoint.
