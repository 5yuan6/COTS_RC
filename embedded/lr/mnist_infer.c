#include "mnist_infer.h"
#include "mnist_infer_config.h"
#include "mnist_infer_params.h"

uint8_t mnist_full_infer(const float *raw_voltages)
{
    uint16_t feature;
    uint8_t class_id;
    uint8_t best_class = 0U;
    float best_score = -3.402823466e+38f;

    for (class_id = 0U; class_id < N_CLASSES; ++class_id) {
        float score = logistic_intercept[class_id];
        for (feature = 0U; feature < FEATURE_DIM_RAW; ++feature) {
            float scale = scaler_scale[feature];
            float standardized;
            if (scale < FLOAT_PRECISION_EPS && scale > -FLOAT_PRECISION_EPS) {
                scale = 1.0f;
            }
            standardized = (raw_voltages[feature] - scaler_mean[feature]) / scale;
            score += logistic_coef[class_id][feature] * standardized;
        }
        if (class_id == 0U || score > best_score) {
            best_score = score;
            best_class = class_id;
        }
    }
    return best_class;
}
