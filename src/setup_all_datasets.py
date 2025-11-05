import logging
logging.basicConfig(level=logging.INFO)
import runpy
from logger import logger
from pathlib import Path

if __name__ == "__main__":
    logger.warning("Running all setup files inside project")
    FILE_NAME = Path(__file__).name
    SRC = Path(__file__).parent
    KEYWORD = "setup_dataset_"

    for current_file in SRC.iterdir():
        if (current_file.is_file()
            and current_file.name.endswith(".py")
            and current_file.name.startswith(KEYWORD)
            and current_file.name != FILE_NAME
        ):
            logger.info(f"Running file {current_file} ...")
            runpy.run_path(str(current_file), run_name="__main__")
