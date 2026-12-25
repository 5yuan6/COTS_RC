# STM32 firmware

The STM32F103ZET6 drives the reservoir with timed pulses and samples 196 voltages per image.

- `acquisition/` sends the measured voltages to the host for training.
- `lr/` classifies each image using logistic regression.
- `lwcnn/` applies a lightweight convolutional neural network to the 28 x 7 voltage map.

All three applications require the external reservoir circuit and board-specific STM32 drivers.
