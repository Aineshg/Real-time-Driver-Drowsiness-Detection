from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    camera_index: int = 0
    frame_width: int = 1280
    frame_height: int = 720
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    closed_eye_ear_threshold: float = 0.21
    drowsy_score_threshold: float = 0.6
    consecutive_closed_frames_alert: int = 18
    model_path: str = "models/drowsiness_net.pt"
    onnx_path: str = "models/drowsiness_net.onnx"


CONFIG = AppConfig()
