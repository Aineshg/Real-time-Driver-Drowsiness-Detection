from __future__ import annotations

import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app.config import CONFIG
from app.model import load_or_create_model


def main() -> None:
    os.makedirs(os.path.dirname(CONFIG.onnx_path), exist_ok=True)
    device = torch.device("cpu")
    model = load_or_create_model(CONFIG.model_path, device).to(device).eval()
    sample = torch.randn(1, 4, device=device)

    torch.onnx.export(
        model,
        sample,
        CONFIG.onnx_path,
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["features"],
        output_names=["drowsy_score"],
        dynamic_axes={"features": {0: "batch_size"}, "drowsy_score": {0: "batch_size"}},
    )
    print(f"ONNX model exported to {CONFIG.onnx_path}")


if __name__ == "__main__":
    main()
