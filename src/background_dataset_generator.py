from tqdm import tqdm
from pathlib import Path
import yaml
import logging
logging.basicConfig(level=logging.INFO)


from utils import get_latest_dataset_by_name, get_dataset_name, write_data_yaml
from slurm_script_generator import create_validation_job_file
from dataset_generator import create_symlink
from logger import logger
from constants import (
    DATASETS_DIR,
    SOURCE_DIR_CHORAL_NEGATIVE,
    SOURCE_DIR_MENSURAL_NEGATIVE,
    SOURCE_DIR_MODERN_NEGATIVE
)


def process_single_dataset(
    negative_samples: Path, train_samples: set[str], output: Path
) -> None:
    for sample in tqdm(negative_samples.iterdir(), desc=f"Processing negative samples from {negative_samples}"):
        if sample.is_file() and sample.name not in train_samples:
            create_symlink(sample, output)


def get_data_from_yaml_file(data_yaml: Path) -> list[str]:
    with open(data_yaml, "r") as f:
        data = yaml.safe_load(f)

    names = data.get("names")
    nc = data.get("nc")

    if nc is None or names is None:
        raise ValueError(f"Unabel to load dataset data from {data_yaml}")

    names: dict[int, str]
    name_strs = [
        x[1] for x in sorted(
            [(key, value) for key, value in names.items()],
            key=lambda t: t[0]
        )
    ]

    if len(name_strs) != nc:
        raise ValueError(f"Unmatched number of classes: class names={name_strs}, {nc=}")

    logger.info(f"Found class names in {data_yaml}: {name_strs}")

    return name_strs


NEGATIVE_SOURCES = [
    SOURCE_DIR_MODERN_NEGATIVE,
    SOURCE_DIR_CHORAL_NEGATIVE,
    SOURCE_DIR_MENSURAL_NEGATIVE
]

BACKGROUND_DATASET_PREFIX = "back"


def setup_background_dataset(name: str) -> None:
    dataset = get_latest_dataset_by_name(name)
    train_data = dataset / "train"
    data_yaml: Path = [x for x in dataset.iterdir() if x.name.endswith(".yaml")][0]

    class_names = get_data_from_yaml_file(data_yaml)
    
    if "no" in class_names:
        negative_class_name = "no"
    elif "background" in class_names:
        negative_class_name = "background"
    else:
        raise ValueError(
            "'no' or 'background' negative class names"
            f"not in class names {class_names} of dataset {train_data}"
        )
    output_dir = DATASETS_DIR / get_dataset_name(BACKGROUND_DATASET_PREFIX + name)
    
    for cn in class_names:
        for subset_name in ["train", "test"]:
            (output_dir / subset_name / cn).mkdir(exist_ok=True, parents=True)
            # copy dummy image for every class name and subset, except test negative class
            if not (cn == negative_class_name and subset_name == "test"):
                create_symlink(next((dataset / subset_name / cn).iterdir()), output_dir / subset_name / cn)

    negative_images_dir = train_data / negative_class_name
    negative_images = {x.name for x in negative_images_dir.iterdir() if x.is_file()}

    for d in NEGATIVE_SOURCES:
        process_single_dataset(
            d,
            negative_images,
            output_dir / "test" / negative_class_name
        )
    
    write_data_yaml(class_names, output_dir)
    create_validation_job_file(name, background=True)
