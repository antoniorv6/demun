from ultralytics import YOLO
from argparse import ArgumentParser, Namespace
from pathlib import Path
import torchvision.transforms as T
import torchvision.transforms.functional as F
import numpy as np
import logging
logging.basicConfig(level=logging.INFO)

from logger import logger
from dataset_loader import SquarePadTrainer, SquarePadValidator
from constants import DATASETS_DIR
from utils import get_latest_dataset_by_name, get_latest_model_by_name, get_run_name
from background_dataset_generator import BACKGROUND_DATASET_PREFIX


def validate_arguments(args: Namespace) -> None:
    model = args.model is not None
    name = args.name is not None
    dataset = args.dataset is not None
    background = args.background

    combination = (model, name, dataset, background)

    valid_combs = {
        (False, True,  False, False),  # name
        (False, True,  False, True),   # name + background
        (True,  False, True,  False),  # model + dataset
        (True, True,  False,  False),  # name + model
        (True, True,  False,  False),  # name + model + background
        (False, True,  True,  False),  # name + dataset
    }

    if combination not in valid_combs:
        parser.error('\n'.join([
            "Invalid argument combination.",
            "Allowed patterns are:",
            "  --name",
            "                        Automatically find latest model and dataset by name",
            "  --name --background",
            "                        Automatically find latest model and dataset by name, dataset is 'background'",
            "  --name --dataset",
            "                        Automatically find latest model by name, manually specify dataset path",
            "  --name --model",
            "                        Automatically find latest dataset by name, manually specify model path",
            "  --name --model",
            "                        Automatically find latest dataset by name, dataset is 'background', manually specify model path",
            "  --model --dataset", 
            "                        Manually specify both model and dataset paths",
        ]))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-m", "--model", required=False, type=Path, default=None, help="Path to a model")
    parser.add_argument("-n", "--name", required=False, type=str, default=None, help="Model name for automatic retrieval")
    parser.add_argument("-d", "--dataset", required=False, type=Path, default=None, help="Val dataset path")
    parser.add_argument("-b", "--background", required=False, action="store_true", help="Dataset name for automatic retrieval")

    args = parser.parse_args()
    validate_arguments(args)
    
    if args.dataset is None:
        dat_name = args.name if not args.background else BACKGROUND_DATASET_PREFIX + args.name
        args.dataset = get_latest_dataset_by_name(dat_name)
    
    if args.model is None:
        args.model = get_latest_model_by_name(args.name)
    
    logger.info("Running validation:")
    logger.info(f">>> Model: {args.model}")
    logger.info(f">>> Dataset: {args.dataset}")

    model = YOLO(args.model)
    metrics = model.val(
        data=args.dataset,
        validator=SquarePadValidator,
        split="test",
        name=get_run_name("val", args.name)
    )

    logger.info(metrics)
