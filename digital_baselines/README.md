# Digital baselines

`digital_baselines.py` binarizes MNIST pixels at an intensity above 127 and divides each row into seven nonoverlapping blocks of four pixels.

- `decimate_first` keeps the first bit of each block.
- `mean_pool` averages all four bits.

Both methods produce a 28 × 7 map. LR uses 8,000 development images. LW-CNN uses 6,000 for training and 2,000 for validation. Both use the same 2,000 test images (seed 42).

From the repository root, with the uncompressed MNIST test files and a new output directory:

```sh
python digital_baselines/digital_baselines.py mnist_download/MNIST/raw model_exports/digital_inputs --csv
```

`inputs.npz` stores both feature arrays, labels, and split indices. The optional CSVs use the existing `final_voltage_mv` column for dimensionless features.

Use each method's CSV folder as `base_dir` for the existing readouts:

- [LR](../models/train_classical_readouts.py) — `mnist_rc_adaptive_classification` with `model_type="logistic"`, `remove_invalid=False`, and `cv_folds=0`. The three-fold parameter search still runs.
- [LW-CNN](../models/train_cnn_readouts.py) — `train_cnn` with `arch="light"` and a separate `save_dir` for each method.
