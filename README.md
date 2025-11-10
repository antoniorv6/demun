# DeMuN (Detector of Musical Notation)

Working directory of the Demun binary classifier.


## Complete data counts

Class name | Music | Background
:-|-:|-:
Choral | 3 766 | 1 215
Mensural | 1 035 | 2 033
Modern | 1 507 | 96 882

## Training datasets

### Type detector of Mensural, Choral, Modern (MCM)

- **Output:** Music notation type, mensural / choral / modern / background.

Class name | Music | Background
:-|-:|-:
Choral | 1 000 | 333
Mensural | 1 000 | 333
Modern | 1 000 | 333

---

### Binary classifier of modern notation (BiCM)

- Balanced set 1/3 of music and 2/3 background.
- **Output:** Is modern notation, yes / no.

Class name | Music | Background
:-|-:|-:
Modern | 1 507 | 3 014

---

### Binary classifier (BiC)

- Balanced set 1/3 of music and 2/3 background, with all available data. Mixed, without recognition of individual notation types.
- **Output:** Is music notation, yes / no.

Class name | Music | Background
:-|-:|-:
Choral | 1 000 | 1 215 <sup>1</sup>
Mensural | 1 000 | 2 000
Modern | 1 000 | 2 000

<sup>1</sup> We use all data available.

---

### Single Pass (SiPa)

- Attempt to build balanced dataset of all the classes.
- **Output:** Music notation type, mensural / choral / modern / background.

Class name | Music | Background
:-|-:|-:
Choral | 1 000 | 1 215 <sup>1</sup>
Mensural | 1 000 | 2 000
Modern | 1 000 | 2 000

<sup>1</sup> We use all data available.

---

### Testing datasets

- Every training dataset defines its own testing dataset - 10% of the raw data.
- Additionally, we are interested in evaluating the models extensively on negative data (backgrounds). Unbalanced training - more than one 96 negatives samples for one positive - did not perform well. That's why we introduce special background datasets for every training scenario by taking all background images that were not used during the balanced training.

## How to train and validate models

1) Fill in constants in [`constants.py`](src/constants.py), sources for annotated data etc.
2) Run `make install`, creates a virtual environment in the project folder.
3) Run `make datasets`, creates train and test datasets for each one of the experiments along with training slurm script for each scenario.
4) Run `make background_datasets`, creates test datasets from background images for each one of the experiments along with validation slurm script for each scenario.
5) Launch any created job with `sbatch <script.sh>`.

Every parameter can be adjusted in the scripts, defaults are: 
- `model=YOLO11n` (model size and pretrained weights)
- `imgsz=512` (model image input size `imgsz x imgsz`)

Train custom models using [`src/run_train.py`](src/run_train.py).
Validate models against created datasets using [`src/run_val.py`](src/run_val.py).

## Goals

- **(Q1)** Music notation detection: false positive rate less than 1%, false negative less than 5%.
- **(Q2)** Accuracy of classification into basic types of notation: 96%.

## General notes

The classifier training, as it is implemented right now, won't run on GTX 1080 Ti etc., as these GPUs require `sm_61` (not supported by latest `pytorch` `2.8.0`). Ask the slurm cluster (nicely) for Nvidia A40, A4000, etc. This is done automatically by the slurm script generators, specifying `"gpu_cc8.0|gpu_cc8.6"` constraints.

## ⚠️ Warning

Do not move or rename the implementation of `PadAndResizeToSquare` without careful consideration.
PyTorch stores the full import path of this class when saving a model checkpoint. During model loading, it attempts to locate the class in the exact same module path as when the model was originally created.

Relocating or renaming this class may therefore cause model loading to fail. This also has an effect on models that already finished training.
