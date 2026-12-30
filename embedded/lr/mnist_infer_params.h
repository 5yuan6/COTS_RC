#ifndef MNIST_INFER_PARAMS_H
#define MNIST_INFER_PARAMS_H

#include "mnist_infer_config.h"

extern const float scaler_mean[FEATURE_DIM_RAW];
extern const float scaler_scale[FEATURE_DIM_RAW];
extern const float logistic_coef[N_CLASSES][FEATURE_DIM_RAW];
extern const float logistic_intercept[N_CLASSES];

#endif
