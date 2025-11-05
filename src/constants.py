from pathlib import Path
from ultralytics.utils import SETTINGS


SEED = 42

_PROJECT_CWD = (Path(__file__).parent / "..").resolve()

# output dir
DATASETS_DIR = _PROJECT_CWD / "datasets"

# source dirs
MCM_SOURCE_DIR = Path("/lnet/ms/projects/OmniOMR/demun-data/mcm/data")
SOURCE_DIR_CHORAL = MCM_SOURCE_DIR / "choral"
SOURCE_DIR_MENSURAL = MCM_SOURCE_DIR / "mensural"
SOURCE_DIR_MODERN = Path("/lnet/ms/projects/OmniOMR/demun-data/images_new")

# training runs output
RUNS_DIR = Path(SETTINGS["runs_dir"])

# slurm job constants
PYTHON_VENV_DIR = _PROJECT_CWD / ".venv/bin/activate"
LOGS_DIR = _PROJECT_CWD / "logs"
JOBS_DIR = _PROJECT_CWD / "jobs"
