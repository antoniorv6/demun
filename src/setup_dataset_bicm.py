from dataset_generator import split_and_symlink_files
from utils import write_data_yaml, get_dataset_name
from slurm_script_generator import create_training_job_file
from constants import SOURCE_DIR_MODERN_POSITIVE, SOURCE_DIR_MODERN_NEGATIVE, DATASETS_DIR, SEED
from logger import logger


if __name__ == "__main__":
    _EXPERIMENT_NAME = "bicm" 
    OUTPUT_DIR = DATASETS_DIR / get_dataset_name(_EXPERIMENT_NAME)

    logger.info(f"Outputting to: {OUTPUT_DIR.resolve().absolute()}")

    for tag, count in [("yes", -1), ("no", 2 * sum(1 for _ in (SOURCE_DIR_MODERN_POSITIVE).iterdir()))]:
        split_and_symlink_files(
            SOURCE_DIR_MODERN_NEGATIVE / tag,
            OUTPUT_DIR / "train" / tag,
            OUTPUT_DIR / "test" / tag,
            seed=SEED,
            count=count,
            document_aware=True,
            ratio=0.9
        )

    write_data_yaml(["yes", "no"], OUTPUT_DIR)
    create_training_job_file(_EXPERIMENT_NAME)
