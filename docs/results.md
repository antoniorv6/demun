# Experiment results

**Note:** *Standard test* is a 10% subset of the original experiment dataset. *Negative test* are all available background images that have **not** been used during the training of the model. For negative tests, you should pay attention to the first column only, as all data in other columns is just a filler to make the YOLO validation run.

## Binary classifier

### Standard test

<p align="middle">
  <img src="bic_confusion_matrix_normalized.png" width="250"/><img src="bic_confusion_matrix.png" width="250"/>
</p>

### Negative test

<p align="middle">
  <img src="backbic_confusion_matrix_normalized.png" width="250"/><img src="backbic_confusion_matrix.png" width="250"/>
</p>

## Mensural-Choral-Modern classifier

### Standard test

<p align="middle">
  <img src="mcm_confusion_matrix_normalized.png" width="250"/><img src="mcm_confusion_matrix.png" width="250"/>
</p>

## Negative test

<p align="middle">
  <img src="backmcm_confusion_matrix_normalized.png" width="250"/><img src="backmcm_confusion_matrix.png" width="250"/>
</p>

## Single pass (MCM with more background)

### Standard test

<p align="middle">
  <img src="sipa_confusion_matrix_normalized.png" width="250"/><img src="sipa_confusion_matrix.png" width="250"/>
</p>

### Negative test

<p align="middle">
  <img src="backsipa_confusion_matrix_normalized.png" width="250"/><img src="backsipa_confusion_matrix.png" width="250"/>
</p>