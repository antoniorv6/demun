from pathlib import Path
from typing import Optional

from constants import PYTHON_VENV_DIR, LOGS_DIR, JOBS_DIR
from utils import get_training_command, get_validation_command
from logger import logger


text = """#!/bin/bash
#SBATCH -p {partition}
#SBATCH --gres=gpu:1
#SBATCH --mem={memory}G
#SBATCH --constraint={constraints}
#SBATCH -t {time_days}-0
#SBATCH -J {job_name}
#SBATCH -o {logs_dir}/{log_name}.out
#SBATCH -e {logs_dir}/{log_name}.err

nvidia-smi
lscpu

source {python_venv}

{code}

"""

def create_job_file(
    job_name: str,
    code: str,
    partition: str = "gpu-ms",
    memory: int = 32,
    constraints: str = "gpu_cc8.0|gpu_cc8.6",
    time_days: int = 10,
    python_venv: Optional[Path | str] = None,
    file_name: Optional[str] = None,
    log_name: Optional[str] = None,
):
    if python_venv is None:
        python_venv = PYTHON_VENV_DIR
    
    if file_name is None:
        file_name = job_name
    
    if log_name is None:
        log_name = job_name
    
    job = text.format(
        job_name=job_name,
        memory=memory,
        time_days=time_days,
        partition=partition,
        constraints=constraints,
        python_venv=python_venv,
        logs_dir=LOGS_DIR,
        code=code,
        log_name=log_name,
    )

    JOBS_DIR.mkdir(exist_ok=True, parents=True)

    with open(JOBS_DIR / f"{file_name}.sh", "w", encoding="utf8") as f:
        f.write(job)

    logger.info(f"Created job file: {JOBS_DIR / file_name}.sh")


def create_training_job_file(
    name: str,
    partition: str = "gpu-ms",
    memory: int = 32,
    constraints: str = "gpu_cc8.0|gpu_cc8.6",
    time_days: int = 10,
    python_venv: Optional[Path | str] = None,
):
    create_job_file(
        file_name=f"train_{name}",
        job_name=name,
        code=get_training_command(name),
        partition=partition,
        memory=memory,
        constraints=constraints,
        time_days=time_days,
        python_venv=python_venv,
        log_name=f"train_{name}"
    )


def create_validation_job_file(
    name: str,
    background: bool,
    partition: str = "gpu-ms",
    memory: int = 32,
    constraints: str = "gpu_cc8.0|gpu_cc8.6",
    time_days: int = 10,
    python_venv: Optional[Path | str] = None,
):
    create_job_file(
        file_name=f"val_{name}" if not background else f"val_{name}_b",
        job_name=name,
        code=get_validation_command(name, background=background),
        partition=partition,
        memory=memory,
        constraints=constraints,
        time_days=time_days,
        python_venv=python_venv,
        log_name=f"val_{name}" if not background else f"val_{name}_b"
    )