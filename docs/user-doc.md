# User Documentation of DeMuN

## Goal

DeMuN stands for "Detector of Musical Notation".
The software will detect the presence of musical notation in an image, and classify the type of notation (choral, mensural, modern). This will enable the retrieval of musical documents from mixed documents. Detection speed is an essential criterion, as the software will also be used to filter large collections.

The goals in numbers:

- **(Q1)** Music notation detection: false positive rate less than 1%, false negative less than 5%.
- **(Q2)** Accuracy of classification into basic types of notation: 96%.

The intended user is an OMR system developer, or a digital library developer who wants to integrate music notation discovery into their system.

## Achieved Results

> For a detailed overview of all experiments and their outcomes, see [Experiment Design](experiment-design.md) and [Experiment Results](results/README.md).

The **BiC** binary classifier achieves:

- False Positive Rate (FPR): **0.61%**
- False Negative Rate (FNR): **1.76%**

The **MCM** notation-type classifier achieves:

- FNR: **1.1%**
- Type-detection accuracy: **96.6%**

The **SiPa** notation-type classifier achieves:

- FPR: **0.57%**
- FNR: **2.12%**
- Type-detection accuracy: **96.8%**

Although the BiC to MCM two-stage pipeline is functionally valid, combining these models leads to more overall errors than using the SiPa classifier alone. The single-stage SiPa approach therefore provides improvements across all major quantitative metrics while also simplifying the architecture. Additionally, the one-step solution is roughly twice as fast as the two-step pipeline.

## Architecture of the Software Solution and Its Usage

The applications is designed to work on a Linux machine, with a command line interface (CLI) for operating on a server. For large-scale operations, the software provides parallelization capability on a SLURM cluster via Makefile targets.

The user has pretrained models for music detection available, which they can use via the provided `src/run_predict.py` script, or via their own script using the `run_inference` function.

### Predicting

Using our script, the user specifies path to the model, directory with images they want to process and optionally a batch size and output directory (by default, the data are saved into the projects working directory inside a subfolder `predictions`).
The script can be run as such:

```bash
python src/run_predict my_model.pt my_image_folder
```

The input images can be of any format supported by YOLO.
The data are automatically saved into a JSON, providing image path, probabilities and predicted value for each of them as a list under the key `results`. The names of classes are saved only once, under the key `names`:

```json
{
    "names": {
        "0": "background",
        "1": "choral",
        "2": "mensural",
        "3": "modern"
    },
    "results": [
        {
        "path": "image.png",
        "probs": [
            0.9990710020065308,
            0.0009032071102410555,
            1.212667120853439e-05,
            1.3623115592054091e-05
        ],
        "predicted": "background"
        },
    ...
    ]
}
```

### Using Pretrained Models Outside the Provided Ecosystem

YOLO11 models can be exported to multiple other formats like ONNX, OpenVINO etc. For further info follow the [YOLO export docs](https://docs.ultralytics.com/modes/export/).

When working outside this project, the input images have to be padded into a square with black background adn resized to `512 x 512` pixels. Otherwise, clipping of important parts of the image might occur.

![](images/padding.jpg)

### Example Usage: Entire Pipeline

```bash
# Setup dependencies
make install

# Create datasets
make datasets

# Train model on the "MCM" dataset on a SLURM cluster
sbatch jobs/train_mcm.sh

# Validate the MCM model on a heavily negative dataset
sbatch jobs/val_mcm_b.sh

# Activate Python venv
source .venv/bin/activate

# Use the trained and validated MCM model to predict for data
python src/run_predict.py path_to_model.pt path_to_data.pt -b batch_size -o my_output_path.json
```

## Inference Speed

Inference speed was measured on 100k images with different resolutions, measures with the `SiPa` with input size of `512 x 512` pixels. The prediction was run on GPU.

- Test hardware specification:
    - **CPU**: Intel(R) Xeon(R) CPU E5-2620 v4 @ 2.10GHz
    - **GPU**: NVIDIA RTX A4000
    - **RAM**: 32 GB

Preprocessing takes on average 0.5 ms per image, inference 2.8. With all other processes, the average speed is around 4 ms. (When run for individual images without optimized preprocessing, the predictions take around 300 ms per image, where the largest amount of time is taken up by image loading.)
