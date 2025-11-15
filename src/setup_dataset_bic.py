from constants import (
    DATASETS_DIR,
    SOURCE_DIR_MODERN,
    SOURCE_DIR_CHORAL,
    SOURCE_DIR_MENSURAL,
    SEED
)
from dataset_generator import split_and_symlink_files
from utils import write_data_yaml, get_dataset_name
from slurm_script_generator import create_training_job_file
from logger import logger

if __name__ == "__main__":
    _EXPERIMENT_NAME = "bic"
    OUTPUT_DIR = DATASETS_DIR / get_dataset_name(_EXPERIMENT_NAME)

    COUNT = 1_000
    data = [
        # mcm
        ("yes", SOURCE_DIR_CHORAL / "yes", COUNT),
        ("yes", SOURCE_DIR_MENSURAL / "yes", COUNT),
        ("yes", SOURCE_DIR_MODERN / "yes", COUNT),
        # background
        ("no", SOURCE_DIR_CHORAL / "no", COUNT * 2),
        ("no", SOURCE_DIR_MENSURAL / "no", COUNT * 2),
        ("no", SOURCE_DIR_MODERN / "no", COUNT * 2),
    ]

    logger.info(f"Outputting to: {OUTPUT_DIR.resolve().absolute()}")

    for class_name, source, count in data:
        split_and_symlink_files(
            source,
            OUTPUT_DIR / "train" / class_name,
            OUTPUT_DIR / "test" / class_name,
            seed=SEED,
            count=count,
            document_aware=True,
            ratio=0.9
        )

    class_names = []
    for cn, _, _ in data:
        if cn not in class_names:
            class_names.append(cn)

    write_data_yaml(class_names, OUTPUT_DIR)
    create_training_job_file(_EXPERIMENT_NAME)
