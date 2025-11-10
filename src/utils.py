from pathlib import Path
from typing import Optional, Literal
import yaml
import time

from logger import logger
from constants import DATASETS_DIR, RUNS_DIR


def write_data_yaml(class_names: list[str], output_dir: Path, file_name: Optional[str] = None):
    yaml_path = output_dir / (f"{file_name}.yaml" if file_name is not None else "data.yaml")
    data = {
        "path": str(output_dir.resolve()),
        "train": str((output_dir / "train").resolve()),
        "test": str((output_dir / "test").resolve()),
        "names": {i: cls for i, cls in enumerate(class_names)},
        "nc": len(class_names),
    }
    with yaml_path.open('w') as f:
        yaml.safe_dump(data, f, sort_keys=False)
    logger.info(f"Wrote dataset config YAML to {yaml_path.resolve()}")


def get_current_time() -> str:
    return time.strftime("%Y-%m-%d_%H-%M-%S", time.localtime())


def get_dataset_name(name: str, ratio: Optional[float] = None) -> Path:
    if ratio is not None:
        return Path("_".join([
            name,
            get_current_time(),
            f"{ratio:.2}"
        ]))
    else:
        return Path("_".join([
            name,
            get_current_time()    
        ]))


def get_run_name(run_type: Literal["train", "test", "val"], name: str, additional_info: Optional[list[str]] = None) -> str:
    if additional_info is not None:
        return "_".join([
            run_type,
            name,
            get_current_time(),
            *additional_info
        ])
    else:
        return "_".join([
            run_type,
            name,
            get_current_time()    
        ])


def get_training_command(name: str) -> str:
    import run_train
    return f"python {run_train.__file__} -n {name}"


def get_validation_command(name: str, background: bool = False) -> str:
    import run_val
    if not background:
        return f"python {run_val.__file__} -n {name}"
    return f"python {run_val.__file__} -n {name} -b"


def get_latest_dataset_by_name(name: str) -> Path:
    logger.info(f"Searching for dataset name '{name}' in {DATASETS_DIR}")
    newest_dataset = None
    for dataset in DATASETS_DIR.iterdir():
        if dataset.is_dir():
            if dataset.name.split("_")[0] == name:
                if (newest_dataset is None or newest_dataset.name < dataset.name):
                    newest_dataset = dataset
    
    if newest_dataset is None:
        raise ValueError(f"Could not find dataset by name '{name}'")
    newest_dataset: Path

    logger.info(f"Found {newest_dataset}")
    return newest_dataset


def get_latest_model_by_name(name: str) -> Path:
    logger.info(f"Searching for dataset name '{name}' in {DATASETS_DIR}")
    newest_model_dir = None
    for dataset in (RUNS_DIR / "classify").iterdir():
        if dataset.is_dir():
            ns = dataset.name.split("_")
            if len(ns) > 1 and ns[0] == "train" and ns[1] == name:
                if (newest_model_dir is None or newest_model_dir.name < dataset.name):
                    newest_model_dir = dataset
    
    if newest_model_dir is None:
        raise ValueError(f"Could not find model dir by name '{name}'")
    newest_model_dir: Path

    newest_model = newest_model_dir / "weights" / "best.pt"
    if not newest_model.exists():
        raise ValueError(f"Mode file {newest_model} does not exist")

    logger.info(f"Found {newest_model}")
    return newest_model
