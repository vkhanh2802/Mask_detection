"""Gradio demo: upload an image, see who is wearing a mask."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # run as: python app/app.py

import gradio as gr

from src.predict import DEFAULT_WEIGHTS, load_model, predict_image


def build_app(model) -> gr.Interface:
    def detect(image, conf):
        if image is None:
            return None, "Hãy tải lên một ảnh trước."
        annotated, detections = predict_image(model, image, conf)
        masked = sum(d["class"] == "with_mask" for d in detections)
        lines = [f"Đeo khẩu trang: {masked} | Không đeo: {len(detections) - masked}"]
        lines += [f"{i}. {d['class']} ({d['conf']:.0%})" for i, d in enumerate(detections, 1)]
        return annotated, "\n".join(lines)

    return gr.Interface(
        fn=detect,
        inputs=[
            gr.Image(type="pil", label="Ảnh đầu vào"),
            gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Ngưỡng tin cậy"),
        ],
        outputs=[gr.Image(label="Kết quả"), gr.Textbox(label="Phát hiện", lines=8)],
        title="Phát hiện đeo khẩu trang (YOLO26)",
        flagging_mode="never",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_app(load_model(args.weights)).launch(server_port=args.port)


if __name__ == "__main__":
    main()
