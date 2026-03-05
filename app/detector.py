from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
import torch

from .config import AppConfig
from .ear import eye_aspect_ratio
from .model import load_or_create_model
from .utils import RollingStats, to_feature_array

Point = Tuple[float, float]


@dataclass
class DetectionResult:
    ear: float
    drowsy_score: float
    closed_frames: int
    alert: bool
    face_found: bool


class DrowsinessDetector:
    # MediaPipe Face Mesh landmark indexes approximating 6-point EAR eye contour.
    LEFT_EYE_IDXS = [33, 160, 158, 133, 153, 144]
    RIGHT_EYE_IDXS = [362, 385, 387, 263, 373, 380]

    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=cfg.min_detection_confidence,
            min_tracking_confidence=cfg.min_tracking_confidence,
        )
        self.device = torch.device("cpu")
        self.model = load_or_create_model(cfg.model_path, self.device)
        self.onnx_session = self._maybe_create_onnx_session(cfg.onnx_path)
        self.stats = RollingStats(maxlen=30)
        self.closed_frames = 0
        self.total_frames = 0

    def _maybe_create_onnx_session(self, onnx_path: str) -> Optional[ort.InferenceSession]:
        try:
            return ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        except Exception:
            return None

    def _extract_points(self, face_landmarks, frame_shape: Tuple[int, int, int], indices: List[int]) -> List[Point]:
        h, w = frame_shape[:2]
        pts: List[Point] = []
        for idx in indices:
            lm = face_landmarks.landmark[idx]
            pts.append((lm.x * w, lm.y * h))
        return pts

    def _compute_ear(self, face_landmarks, frame_shape: Tuple[int, int, int]) -> float:
        left_eye = self._extract_points(face_landmarks, frame_shape, self.LEFT_EYE_IDXS)
        right_eye = self._extract_points(face_landmarks, frame_shape, self.RIGHT_EYE_IDXS)
        left_ear = eye_aspect_ratio(left_eye)
        right_ear = eye_aspect_ratio(right_eye)
        return float((left_ear + right_ear) / 2.0)

    def _score_with_torch(self, features_np: np.ndarray) -> float:
        x = torch.from_numpy(features_np).to(self.device)
        with torch.no_grad():
            score = self.model(x).item()
        return float(score)

    def _score_with_onnx(self, features_np: np.ndarray) -> float:
        if not self.onnx_session:
            return self._score_with_torch(features_np)
        input_name = self.onnx_session.get_inputs()[0].name
        out = self.onnx_session.run(None, {input_name: features_np})[0]
        return float(out[0][0])

    def process_frame(self, frame_bgr: np.ndarray) -> DetectionResult:
        self.total_frames += 1
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(frame_rgb)

        if not result.multi_face_landmarks:
            return DetectionResult(
                ear=0.0,
                drowsy_score=0.0,
                closed_frames=self.closed_frames,
                alert=False,
                face_found=False,
            )

        face_landmarks = result.multi_face_landmarks[0]
        ear = self._compute_ear(face_landmarks, frame_bgr.shape)

        if ear < self.cfg.closed_eye_ear_threshold:
            self.closed_frames += 1
        else:
            self.closed_frames = max(0, self.closed_frames - 1)

        self.stats.add(ear)
        features = self.stats.features(closed_frames=self.closed_frames, total_frames=self.total_frames)
        features_np = to_feature_array(features)
        drowsy_score = self._score_with_onnx(features_np)
        alert = (
            drowsy_score >= self.cfg.drowsy_score_threshold
            or self.closed_frames >= self.cfg.consecutive_closed_frames_alert
        )

        return DetectionResult(
            ear=ear,
            drowsy_score=drowsy_score,
            closed_frames=self.closed_frames,
            alert=alert,
            face_found=True,
        )
