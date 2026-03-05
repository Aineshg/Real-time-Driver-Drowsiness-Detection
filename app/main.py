from __future__ import annotations

import cv2

from .config import CONFIG
from .detector import DrowsinessDetector


def _draw_status(frame, text: str, y: int, color) -> None:
    cv2.putText(
        frame,
        text,
        (20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
        cv2.LINE_AA,
    )


def run() -> None:
    detector = DrowsinessDetector(CONFIG)
    cap = cv2.VideoCapture(CONFIG.camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG.frame_height)

    if not cap.isOpened():
        raise RuntimeError("Unable to open webcam. Check camera permissions and index.")

    print("Press 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        result = detector.process_frame(frame)

        if not result.face_found:
            _draw_status(frame, "Face: Not detected", 35, (0, 165, 255))
        else:
            _draw_status(frame, f"EAR: {result.ear:.3f}", 35, (255, 255, 255))
            _draw_status(frame, f"Drowsy score: {result.drowsy_score:.3f}", 70, (255, 255, 255))
            _draw_status(frame, f"Closed frames: {result.closed_frames}", 105, (255, 255, 255))

            if result.alert:
                _draw_status(frame, "ALERT: DROWSINESS DETECTED", 150, (0, 0, 255))

        cv2.imshow("Driver Drowsiness Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
