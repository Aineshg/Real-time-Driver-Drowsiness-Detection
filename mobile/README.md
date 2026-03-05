# Mobile Deployment (ONNX)

Use `models/drowsiness_net.onnx` with ONNX Runtime Mobile for Android or iOS.

## 1) Export ONNX model

```bash
python scripts/export_onnx.py
```

## 2) Android (Kotlin) outline

- Add ONNX Runtime Mobile dependency.
- Copy `drowsiness_net.onnx` to `app/src/main/assets/`.
- In camera pipeline, compute EAR features per frame:
  - current EAR
  - rolling mean EAR
  - rolling min EAR
  - closed-frame ratio
- Run ONNX session with input tensor shape `[1,4]`.
- Trigger UI/audio alert when score exceeds threshold.

## 3) iOS (Swift) outline

- Add ONNX Runtime CocoaPod.
- Bundle `drowsiness_net.onnx`.
- Prepare same 4-feature vector from FaceMesh landmarks.
- Run inference and show alert state in real time.

## 4) Landmark options on mobile

- MediaPipe Tasks Vision (Face Landmarker)
- ML Kit Face Detection + custom eye landmarks if available

Keep EAR formula consistent with the Python prototype to preserve threshold behavior.
