# Experiment design

## Type detector of Mensural, Choral, Modern (MCM)

- Perfectly balanced set of four classes.
- **Output:** Music notation type, mensural / choral / modern / background.

Class name | Music | Background
:-|-:|-:
Choral | 1 000 | 333
Mensural | 1 000 | 333
Modern | 1 000 | 333

---

## Binary classifier of modern notation (BiCM)

- Balanced set 1/3 of music and 2/3 background.
- **Output:** Is modern notation, yes / no.

Class name | Music | Background
:-|-:|-:
Modern | 1 507 | 3 014

---

## Binary classifier (BiC)

- Balanced set 1/3 of music and 2/3 background, with all available data. Mixed, without recognition of individual notation types.
- **Output:** Is music notation, yes / no.

Class name | Music | Background
:-|-:|-:
Choral | 1 000 | 1 215 <sup>1</sup>
Mensural | 1 000 | 2 000
Modern | 1 000 | 2 000

<sup>1</sup> We use all data available.

---

## Single Pass (SiPa)

- Attempt to build balanced dataset of all the classes.
- **Output:** Music notation type, mensural / choral / modern / background.

Class name | Music | Background
:-|-:|-:
Choral | 1 000 | 1 215 <sup>1</sup>
Mensural | 1 000 | 2 000
Modern | 1 000 | 2 000

<sup>1</sup> We use all data available.

---

## Testing datasets

- Every training dataset defines its own testing dataset - 10% of the raw data.
- Additionally, we are interested in evaluating the models extensively on negative data (backgrounds). Unbalanced training - more than one 96 negatives samples for one positive - did not perform well. That's why we introduce special background datasets for every training scenario by taking all background images that were not used during the balanced training.
