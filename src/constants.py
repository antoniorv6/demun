from pathlib import Path
from dotenv import load_dotenv
import os
from ultralytics.utils import SETTINGS


def require_env(name: str) -> str:
    value = os.getenv(name)
    if value is None or len(value) == 0:
        raise EnvironmentError(f"Missing required environment variable: {name}")
    return value

# Load .env file
PROJECT_WD = (Path(__file__).parent.parent).resolve()
load_dotenv(PROJECT_WD / ".env")

# General settings
SEED = int(os.getenv("SEED", 42))
PYTHON_VENV_DIR = PROJECT_WD / require_env("PYTHON_VENV_DIR")


# Source dirs
SOURCE_DIR_CHORAL_POSITIVE = Path(require_env("SOURCE_DIR_CHORAL_POSITIVE"))
SOURCE_DIR_CHORAL_NEGATIVE = Path(require_env("SOURCE_DIR_CHORAL_NEGATIVE"))
SOURCE_DIR_MENSURAL_POSITIVE = Path(require_env("SOURCE_DIR_MENSURAL_POSITIVE"))
SOURCE_DIR_MENSURAL_NEGATIVE = Path(require_env("SOURCE_DIR_MENSURAL_NEGATIVE"))
SOURCE_DIR_MODERN_POSITIVE = Path(require_env("SOURCE_DIR_MODERN_POSITIVE"))
SOURCE_DIR_MODERN_NEGATIVE = Path(require_env("SOURCE_DIR_MODERN_NEGATIVE"))

# Source dirs
# MCM_SOURCE_DIR = Path(require_env("MCM_SOURCE_DIR"))
# SOURCE_DIR_CHORAL = MCM_SOURCE_DIR / "choral"
# SOURCE_DIR_MENSURAL = MCM_SOURCE_DIR / "mensural"
# SOURCE_DIR_MODERN = Path(os.getenv("SOURCE_DIR_MODERN"))

RUNS_DIR = Path(SETTINGS["runs_dir"])

DATASETS_DIR = PROJECT_WD / os.getenv("DATASETS_DIR", "datasets")
LOGS_DIR = PROJECT_WD / os.getenv("LOGS_DIR", "logs")
JOBS_DIR = PROJECT_WD / os.getenv("JOBS_DIR", "jobs")

print(os.environ)