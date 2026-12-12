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

The cache reader preserves literal IDs, including leading zeroes, and rejects
duplicate IDs, fractional classes and invalid labels. Only empty
`AdoptionSpeed` fields designate test rows. A failed export keeps the
previous submission intact.

If the cache includes `RescuerID`, the script excludes that column from the
features and keeps each rescuer in a single validation fold. Rescuer IDs
must then be present for every training pet. It uses up to
five grouped folds with stratification when class sizes allow. Without
`RescuerID`, it reports the fallback to stratified rows. Build the cache
without using validation targets to construct feature values. Each training
fold determines its own categorical vocabulary. Unknown categories become
missing values in validation and test inputs.

LightGBM retains the original minimum of 100 observations per leaf for
caches with at least 2,000 training rows. Below this size it uses 5% of
the labelled data, rounded down with a minimum of two, so that small
folds can still split.

RMSE uses continuous predictions. Validation quadratic weighted kappa
uses fixed half-integer thresholds and pools the held-out predictions so
that a single-class fold cannot make the combined score undefined. These
folds are also used for early stopping. An independent holdout is needed
for an unbiased assessment of the complete tuning process.

After scoring, the calibrator searches cuts between distinct sorted
out-of-fold estimates. Equal estimates stay together. The objective uses
the ratio of observed to expected squared disagreement underlying quadratic
kappa. The optimized cuts are used only for the averaged test predictions,
which are exported in test ID order.

The original optional feature extraction functions use further competition
assets and dependencies (image metadata, breed details, TensorFlow, OpenCV,
Pillow, tqdm and langid). They are separate from the cached training path.
