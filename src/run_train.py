from ultralytics import YOLO
from argparse import ArgumentParser
from pathlib import Path
import logging
logging.basicConfig(level=logging.INFO)

from dataset_loader import SquarePadTrainer, SquarePadValidator
from utils import get_latest_dataset_by_name, get_run_name


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("-d", "--dataset", required=False, type=Path, default=None, help="Path to dataset")
    parser.add_argument("-n", "--name", required=False, type=str, default="demun", help="Dataset name for automatic retrieval")
    parser.add_argument("--imgsz", required=False, type=int, default=512)


    args = parser.parse_args()

    if args.dataset is None:
        args.dataset = get_latest_dataset_by_name(args.name) 
    else:
        args.dataset = Path(args.dataset)

    assert args.dataset is not None

    model = YOLO("yolo11n-cls.pt")
    model.train(
        data=args.dataset,
        trainer=SquarePadTrainer,
        epochs=500,
        imgsz=args.imgsz,
        name=get_run_name("train", args.name)
    )
