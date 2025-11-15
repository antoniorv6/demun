# Technical Documentation

## YOLO11 Classifier Overview

YOLO11 is the latest generation in the "You Only Look Once" series developed by Ultralytics. Although YOLO is best-known as an object detection architecture, it also supports image classification

Pretrained models come in different sizes (nano "N", small "S", medium "M", large "L", extra-large "X") allowing trade-offs between speed and accuracy. We chose to use the N size as it is the fastest and the final results meet our requirements.
The training process allows adjustment of hyperparameters (such as learning rate, batch size, number of epochs) and supports GPU-based training. Also, multiple augmentations are provided - our models were trained with default parameters, changing only the input image size.

For deployment, YOLO11 classifiers can be exported to formats like ONNX, TensorRT or OpenVINO for integration into different systems or runtime environments.

Using an NVIDIA A40 (A4000) GPU and a dataset of approximately 5,000 images, training typically runs for about 250 epochs (with patience set to 100) and completes in roughly 50 hours.

### Dataset Structure

From the [YOLO Docs](https://docs.ultralytics.com/datasets/classify/#how-do-i-structure-my-dataset-for-yolo-classification-tasks):

```
cifar-10-/
|
|-- train/
|   |-- airplane/
|   |   |-- 10008_airplane.png
|   |   |-- 10009_airplane.png
|   |   |-- ...
|   |
|   |-- automobile/
|   |   |-- 1000_automobile.png
|   |   |-- 1001_automobile.png
|   |   |-- ...
|   |
|   |-- bird/
|   |   |-- 10014_bird.png
|   |   |-- 10015_bird.png
|   |   |-- ...
|   |
|   |-- ...
|
|-- test/
|   |-- airplane/
|   |   |-- 10_airplane.png
|   |   |-- 11_airplane.png
|   |   |-- ...
|   |
|   |-- automobile/
|   |   |-- 100_automobile.png
|   |   |-- 101_automobile.png
|   |   |-- ...
|   |
|   |-- bird/
|   |   |-- 1000_bird.png
|   |   |-- 1001_bird.png
|   |   |-- ...
|   |
|   |-- ...
|
|-- val/ (optional)
|   |-- airplane/
|   |   |-- 105_airplane.png
|   |   |-- 106_airplane.png
|   |   |-- ...
|   |
|   |-- automobile/
|   |   |-- 102_automobile.png
|   |   |-- 103_automobile.png
|   |   |-- ...
|   |
|   |-- bird/
|   |   |-- 1045_bird.png
|   |   |-- 1046_bird.png
|   |   |-- ...
|   |
|   |-- ...
```

## Codebase Overview

- **`constants.py`** - Defines all global constants required by the scripts. Paths to data sources must be supplied manually by the user.
- **`setup_all_datasets.py`** - Executes all `setup_dataset_<name>.py` scripts, generates the corresponding datasets and SLURM job scripts.
- **`setup_all_background_dataset.py`** - For every dataset created above, collects all available negative (background) samples and builds a dedicated background-only dataset (using `background_dataset_generator.py`).
- **`run_train.py`** - Custom training pipeline that integrates the project’s padding preprocessor. Allows selecting datasets by name.
- **`run_val.py`** - Custom validation script supporting searching for models and datasets by name.
- **`run_predict.py`** - Runs inference on all images in a specified directory using a given trained model, and saves the results to a JSON file.
- **`square_pad.py`, `dataset_loader.py`** - Implementations of the square-padding preprocessor and dataset loading logic.
- **`logger.py`** - Implementation of the project’s command-line logging utilities.

## Training and Testing

### Creating Datasets

The user fills in constants (such as data sources), then they can setup the training datasets with `make datasets`. Datasets for the heavily negative (background) data are created with `make background_datasets`. For each of the datasets a SLURM job for training and validation on this dataset is created inside the `jobs` directory.

### Training

Models can be trained by running the above-mentioned SLURM jobs.

Any modification to training can be made inside `run_train.py`, which the SLURM job calls. Custom script is needed, because of the before mentioned padding, the training cannot be run using the YOLO CLI tools, as there is no way to use the custom data loaders.

### Testing

Models can be validated by running the automatically created jobs, or using the `run_val.py`.

## How to train your own detector

Lets say, the user wants to detect maps inside printed documents. First, they collect data:

```
my_dataset/
|
|-- map/
|   |-- 0_map.png
|   |-- 1_map.png
|   |-- 2_map.png
|   |-- ...
|   |
|-- background/
|   |-- 0_background.png
|   |-- 1_background.png
|   |-- 2_background.png
|   |-- ...
```

Now, use the provided method `split_and_symlink_files` that automatically splits the data to train and test subsets and fill the with symlinks to the original images inside you dataset (to save memory on copying):

```python
for class_name, source in [("map", "my_dataset/map"), ("background", "my_dataset/background")]
split_and_symlink_files(
    source,
    my_output_dir / "train" / class_name,
    my_output_dir / "test" / class_name,
    ratio=0.9
)
```

This will a create YOLO classifier dataset:

```
my_output_dir/
|
|-- train/
|   |-- map/
|   |   |-- 1_map.png
|   |   |-- 2_map.png
|   |   |-- ...
|   |
|   |-- background/
|   |   |-- 0_background.png
|   |   |-- 1_background.png
|   |   |-- ...
|   |
|-- test/
|   |-- map/
|   |   |-- 0_map.png
|   |   |-- ...
|   |
|   |-- background/
|   |   |-- 2_background.png
|   |-- ...
```

And now, you can train model on these data with:

```bash
python src/run_train.py -d my_output_dir
```