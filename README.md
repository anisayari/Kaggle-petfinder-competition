# PetFinder Adoption Prediction

The training entry point uses a cached, **semicolon-separated** feature table
named `global.csv`. Supply `PetID`, `AdoptionSpeed` (0–4 for training pets,
empty for test pets) and the same feature columns for both sets. The cache
and original Kaggle data are external to this repository.

```sh
python -m pip install numpy pandas scipy scikit-learn 'lightgbm>=4,<5'
python -m unittest -v
python petfinder.py --features global.csv --output submission.csv
```

The five stratified folds produce one continuous prediction per held-out
row. RMSE uses those predictions directly. Validation quadratic weighted
kappa uses fixed half-integer thresholds. The optimizer learns submission
thresholds from pooled out-of-fold predictions after scoring. It applies
them to the averaged test estimates and preserves test ID order.

The original optional feature extraction functions use further competition
assets and dependencies (image metadata, breed details, TensorFlow, OpenCV,
Pillow, tqdm and langid). They are separate from the cached training path.
