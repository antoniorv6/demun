import torch
import torchvision.transforms as T
from ultralytics import YOLO
from ultralytics.data.dataset import ClassificationDataset
from ultralytics.models.yolo.classify import ClassificationTrainer, ClassificationValidator

from square_pad import PadAndResizeToSquare


class CustomizedDataset(ClassificationDataset):
    """A customized dataset class for image classification with enhanced data augmentation transforms."""

    def __init__(self, root: str, args, augment: bool = False, prefix: str = ""):
        """Initialize a customized classification dataset with enhanced data augmentation transforms."""
        super().__init__(root, args, augment, prefix)
        
        # Add your custom training transforms here
        train_transforms = T.Compose(
            [
                PadAndResizeToSquare((args.imgsz, args.imgsz)),
                T.RandomHorizontalFlip(p=args.fliplr),
                T.RandomVerticalFlip(p=args.flipud),
                T.RandAugment(interpolation=T.InterpolationMode.BILINEAR),
                T.ColorJitter(brightness=args.hsv_v, contrast=args.hsv_v, saturation=args.hsv_s, hue=args.hsv_h),
                T.ToTensor(),
                T.Normalize(mean=torch.tensor(0), std=torch.tensor(1)),
                T.RandomErasing(p=args.erasing, inplace=True),
            ]
        )

        # Add your custom validation transforms here
        val_transforms = T.Compose(
            [
                PadAndResizeToSquare((args.imgsz, args.imgsz)),
                T.ToTensor(),
                T.Normalize(mean=torch.tensor(0), std=torch.tensor(1)),
            ]
        )
        # self.torch_transforms = val_transforms
        self.torch_transforms = train_transforms if augment else val_transforms


class SquarePadTrainer(ClassificationTrainer):
    """A customized trainer class for YOLO classification models with enhanced dataset handling."""

    def build_dataset(self, img_path: str, mode: str = "train", batch=None):
        """Build a customized dataset for classification training and the validation during training."""
        return CustomizedDataset(root=img_path, args=self.args, augment=mode == "train", prefix=mode)


class SquarePadValidator(ClassificationValidator):
    """A customized validator class for YOLO classification models with enhanced dataset handling."""

    def build_dataset(self, img_path: str, mode: str = "val"):
        """Build a customized dataset for classification standalone validation."""
        return CustomizedDataset(root=img_path, args=self.args, augment=mode == "train", prefix=mode)

if __name__ == "__main__":

    model = YOLO("yolo11n-cls.pt")
    # from pathlib import Path
    # print(Path("/home/dvorak/personal_work_ms/demun/datasets/2025-09-01_21-01-59_80-10-9_tf10/data.yaml").exists())
    # model.train(data="/home/dvorak/personal_work_ms/demun/datasets/demun_2025-10-27_14-10-01_0.9", trainer=CustomizedTrainer, epochs=500, imgsz=224)
    model.train(data="/home/dvorak/personal_work_ms/demun/datasets/mcm_2025-10-18_14-33-33_0.9", trainer=SquarePadTrainer, epochs=500, imgsz=512)
    exit()

    # validation snippet

    model = YOLO("/home/dvorak/personal_work_ms/demun/runs/classify/train31/weights/best.pt")
    metrics = model.val(data="/home/dvorak/personal_work_ms/demun/datasets/2025-10-17_13-30-43_0.9", validator=SquarePadValidator, split="test")
    print(metrics)



    # annotation testing


    # print("Model classes:", model.nc)

    # print("Model class names:", model.names)
    # exit()
    from pathlib import Path
    # results = model([str(x) for x in Path("/home/dvorak/personal_work_ms/demun/datasets/demun_2025-10-21_12-27-06_0.9/train/yes/").iterdir()])
    from ultralytics import YOLO
    from pathlib import Path

    def batch(iterable, batch_size):
        """Yield successive batches from iterable."""
        l = len(iterable)
        for ndx in range(0, l, batch_size):
            yield iterable[ndx:min(ndx + batch_size, l)]

    # Load model
    model = YOLO("/home/dvorak/personal_work_ms/demun/runs/classify/train31/weights/best.pt")

    # Collect image paths
    image_dir = Path("/home/dvorak/personal_work_ms/demun/datasets/demun_2025-10-21_12-27-06_0.9/train/yes/")
    all_files = [str(x) for x in image_dir.iterdir() if x.is_file()]

    # Define batch size (adjust based on your RAM/CPU)
    BATCH_SIZE = 64  

    results = []

    # Process in batches
    for i, files in enumerate(batch(all_files, BATCH_SIZE), start=1):
        print(f"Processing batch {i} ({len(files)} images)")
        batch_results = model(files, verbose=False)
        for result in batch_results:
        #     # print(result.probs.top1)
            if result.probs.top1 != 1:
                print(result.path)
        # results.extend(batch_results)

    print("✅ Done — processed", len(all_files), "files in", i, "batches.")

        