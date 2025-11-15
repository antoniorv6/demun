# DeMuN (Detector of Musical Notation)

Demun, an image classification model based on the YOLO11N architecture, detects the presence of musical notation in an image, and classifies the type of notation (mensural, choral, modern).

<img src="docs/images/notation-type-examples.png"><br/>

The intended user is an OMR system developer, or a digital library developer who wants to integrate music notation discovery into their system.

Our current best notation-type classifier achieves FPR: **0.57%**, FNR: **2.12%**, and type-detection accuracy: **96.8%**.

## Getting started

- [User documentation](docs/user-doc.md)
- [Technical documentation](docs/technical-doc.md)

## Complete data counts

Class name | Music | Background
:-|-:|-:
Choral | 3 766 | 1 215
Mensural | 1 035 | 2 033
Modern | 1 507 | 96 882

For data distribution over each experiment see [Experiment design](docs/experiment-design.md).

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

Trained models are available in [models](models/).

## Goals

- **(Q1)** Music notation detection: false positive rate less than 1%, false negative less than 5%.
- **(Q2)** Accuracy of classification into basic types of notation: 96%.

## Other notes

### GPU compatibility

The classifier training, as it is implemented right now, won't run on GTX 1080 Ti etc., as these GPUs require `sm_61` (not supported by latest `pytorch` `2.8.0`). Ask the slurm cluster (nicely) for Nvidia A40, A4000, etc. This is done automatically by the slurm script generators, specifying `"gpu_cc8.0|gpu_cc8.6"` constraints.

### Padding implementation

Do not move or rename the implementation of `PadAndResizeToSquare` without careful consideration.
PyTorch stores the full import path of this class when saving a model checkpoint. During model loading, it attempts to locate the class in the exact same module path as when the model was originally created.

Relocating or renaming this class may therefore cause model loading to fail. This also has an effect on models that already finished training.

## Financing

This work has been done by the OmniOMR project within the 2023-2030 NAKI III programme, supported by the Ministry of Culture of the Czech Republic (DH23P03OVV008).

## Contact

<img src="https://ufal.mff.cuni.cz/~hajicj/2024/images/logo-large.png" width="600px">

Developed and maintained by [Vojtěch Dvořák](https://ufal.mff.cuni.cz/vojtech-dvorak) ([dvorak@ufal.mff.cuni.cz](mailto:mayer@ufal.mff.cuni.cz)) as part of the [Prague Music Computing Group](https://ufal.mff.cuni.cz/pmcg) lead by [Jan Hajič jr.](https://ufal.mff.cuni.cz/jan-hajic-jr) ([hajicj@ufal.mff.cuni.cz](mailto:hajicj@ufal.mff.cuni.cz)).