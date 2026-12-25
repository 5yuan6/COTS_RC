# COTS-RC minimal code release

This repository provides the implementation of a physical reservoir computing system built from commercial off-the-shelf (COTS) discrete components. It supports MNIST image encoding, continuous reservoir-state acquisition, host-side readout training, and embedded inference with logistic regression (LR) and a lightweight convolutional neural network (LW-CNN) on STM32.

## Contents

| Path | Purpose |
| --- | --- |
| `host/encode_mnist.py` | Download and encode the 10,000 MNIST test-partition images |
| `host/acquire_reservoir_states.py` | Acquire 196 physical voltage states per image, with checkpoint recovery |
| `host/run_embedded_inference.py` | Evaluate the deployed LR or 28x7 LW-CNN using a fixed held-out split |
| [`digital_baselines/`](digital_baselines/README.md) | Direct decimation and average pooling for offline LR and LW-CNN comparisons |
| `models/train_classical_readouts.py` | LR, decision-tree, and random-forest training and parameter export |
| `models/train_cnn_readouts.py` | Light, multiscale, and deep CNNs with a 28x7 state layout |
| `models/export_stm32.py` | Convert a trained LR or 28x7 LW-CNN readout and its scaler to STM32 C arrays |
| `models/train_cnn_14x14.py` | The corresponding 14x14 layout comparison |
| `models/train_1d_cnn.py` | 1D CNN comparison |
| `models/train_mlp.py` | MLP comparison |
| `embedded/acquisition/` | Continuous acquisition application |
| `embedded/lr/` | LR application, inference, scaler, and trained coefficients |
| `embedded/lwcnn/` | 28x7 LW-CNN application, inference, scaler, and trained weights |

## Inputs and evaluation

The encoder downloads the 10,000 images in the MNIST test partition. LR and LW-CNN use the same 2,000 images for internal testing.

- **Physical reservoir.** Training uses 196 measured voltages per image. The measurement CSV is not included. Accuracy can vary across acquisitions.
- **Digital baselines.** Direct decimation and average pooling each produce 196 features from the same binary images. Both run offline without reservoir hardware. See the [baseline notes](digital_baselines/README.md).

## STM32 deployment

The host sends encoded images. The STM32 measures the reservoir response and returns predictions. The [firmware](embedded/README.md) requires board-specific drivers, startup files, and a build configuration. Third-party libraries retain their respective licenses.

`host/run_embedded_inference.py` resumes existing results in `deploy_results/`. The `--fresh` option clears the selected result file. The `--all` option evaluates all 10,000 images, including training images.
