#ifndef CNN_LIGHT_MODEL_H
#define CNN_LIGHT_MODEL_H

#include <stdint.h>

#define CNN_INPUT_DIM 196
#define CNN_NUM_CLASSES 10

uint8_t cnn_light_predict(const float voltage_mv[CNN_INPUT_DIM],
                          float logits[CNN_NUM_CLASSES]);

#endif
