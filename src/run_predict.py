from ultralytics import YOLO
from pathlib import Path
import logging
logging.basicConfig(level=logging.INFO)
from logger import logger
from typing import Iterable, Generator
from ultralytics.engine.results import Results
import os
from argparse import ArgumentParser
import glob
import torch
from ultralytics import YOLO
import json
from utils import get_current_time
import numpy as np


IMAGE_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.bmp")


def load_model(model_path: str, device: str = None):
    """Load a YOLO model."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = YOLO(model_path)
    model.to(device)
    return model


def get_image_paths(source_dir: str):
    """
    Return list of image file paths from a directory.
    """
    files = []
    for ext in IMAGE_EXTENSIONS:
        files.extend(glob.glob(os.path.join(source_dir, ext)))
    return sorted(files)


def run_inference(
    model, image_paths: list[Path], batch_size=16
) -> list[Results] | Generator[Results, None, None]:
    """
    Run inference in batches.
    """
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i : i + batch_size]
        logger.info(
            f"Streaming batch {i // batch_size + 1}/{(len(image_paths) - 1) // batch_size + 1}"
        )

        # Force materialization of YOLO's own internal generator
        batch_results = list(model(batch_paths, stream=True))

        for res in batch_results:
            yield res


def save_results(results: Iterable[Results], output_path: str | Path):
    """
    Save YOLO prediction results to a JSON file (class names saved once).

    Structure::

        {
            "names": {
                "0": "background",
                "1": "choral",
                "2": "mensural",
                "3": "modern"
            },
            "results": [
                {
                "path": "datasets/mcm_2025-11-06_12-48-16/test/choral/2f17e681-b25b-4478-bb0d-df601d4c2024_49e9ba1d-05a1-43da-9356-980970457e7b.png",
                "probs": [
                    0.9990710020065308,
                    0.0009032071102410555,
                    1.212667120853439e-05,
                    1.3623115592054091e-05
                ],
                "predicted": "background"
                },
            ...
            ]
        }
    """
    if isinstance(output_path, str):
        output_path = Path(output_path)

    serialized_results = []
    class_names = None
    count = 0

    for res in results:
        count += 1
        # store class names only once (from the first result)
        if class_names is None and hasattr(res, "names"):
            class_names = res.names

        probs = getattr(res, "probs", None)
        probs_list = None
        if probs is not None:
            if hasattr(probs, "data") and hasattr(probs.data, "tolist"):
                probs_list = probs.data.tolist()
            elif hasattr(probs, "tolist"):
                probs_list = probs.tolist()

        serialized_results.append(
            {
                "path": getattr(res, "path", None),
                "probs": probs_list,
                "predicted": class_names[np.argmax(probs_list)],  # type: ignore
            }
        )

    output = {"names": class_names, "results": serialized_results}

    output_path.parent.mkdir(exist_ok=True, parents=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    logger.info(f"Saved {count} results to {output_path}")


def main():
    parser = ArgumentParser(description="Batch YOLO11 Prediction Script")
    parser.add_argument("model", type=str, help="Path to YOLO model (e.g., yolo11n.pt)")
    parser.add_argument(
        "source", type=str, help="Directory containing images for inference"
    )
    parser.add_argument(
        "-b", "--batch-size", type=int, default=16, help="Batch size for inference"
    )
    parser.add_argument(
        "-o", "--output", type=str, default=None, help="Path to save output file (JSON)"
    )

    args = parser.parse_args()

    model = load_model(args.model)
    image_paths = get_image_paths(args.source)
    if args.output is None:
        args.output = (
            Path(__file__).parent.parent / "predictions" / f"{get_current_time()}.json"
        )

    if not image_paths:
        print("No images found in the source directory.")
        return

    logger.info(
        f"Running inference on {len(image_paths)} images with batch size {args.batch_size}..."
    )
    results = run_inference(model, image_paths, args.batch_size)
    save_results(results, args.output)


if __name__ == "__main__":
    main()
