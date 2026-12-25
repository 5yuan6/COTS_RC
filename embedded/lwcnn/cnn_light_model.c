#include "cnn_light_model.h"
#include "cnn_light_weights.h"
#include <float.h>

#define INPUT_H 28
#define INPUT_W 7
#define POOL1_H 14
#define POOL1_W 7
#define POOL2_H 7
#define POOL2_W 7
#define RELU(x) ((x) > 0.0f ? (x) : 0.0f)

static float pool1[32 * POOL1_H * POOL1_W];
static float pool2[64 * POOL2_H * POOL2_W];
static float adaptive[64 * 3 * 3];
static float hidden[128];

static float input_at(const float voltage_mv[CNN_INPUT_DIM], int y, int x)
{
    int idx = y * INPUT_W + x;
    return (voltage_mv[idx] - cnn_voltage_mean[idx]) / cnn_voltage_scale[idx];
}

static float conv1_at(const float voltage_mv[CNN_INPUT_DIM], int oc, int y, int x)
{
    float sum = cnn_conv1_b[oc];
    int ky, kx;
    for (ky = 0; ky < 3; ++ky) {
        int iy = y + ky - 1;
        if (iy < 0 || iy >= INPUT_H) continue;
        for (kx = 0; kx < 3; ++kx) {
            int ix = x + kx - 1;
            int wi;
            if (ix < 0 || ix >= INPUT_W) continue;
            wi = (oc * 3 + ky) * 3 + kx;
            sum += cnn_conv1_w[wi] * input_at(voltage_mv, iy, ix);
        }
    }
    return RELU(sum);
}

static void run_conv1_pool(const float voltage_mv[CNN_INPUT_DIM])
{
    int oc, py, x;
    for (oc = 0; oc < 32; ++oc) {
        for (py = 0; py < POOL1_H; ++py) {
            for (x = 0; x < POOL1_W; ++x) {
                float a = conv1_at(voltage_mv, oc, py * 2, x);
                float b = conv1_at(voltage_mv, oc, py * 2 + 1, x);
                pool1[(oc * POOL1_H + py) * POOL1_W + x] = a > b ? a : b;
            }
        }
    }
}

static float pool1_at(int c, int y, int x)
{
    return pool1[(c * POOL1_H + y) * POOL1_W + x];
}

static float conv2_at(int oc, int y, int x)
{
    float sum = cnn_conv2_b[oc];
    int ic, ky, kx;
    for (ic = 0; ic < 32; ++ic) {
        for (ky = 0; ky < 3; ++ky) {
            int iy = y + ky - 1;
            if (iy < 0 || iy >= POOL1_H) continue;
            for (kx = 0; kx < 3; ++kx) {
                int ix = x + kx - 1;
                int wi;
                if (ix < 0 || ix >= POOL1_W) continue;
                wi = (((oc * 32 + ic) * 3 + ky) * 3 + kx);
                sum += cnn_conv2_w[wi] * pool1_at(ic, iy, ix);
            }
        }
    }
    return RELU(sum);
}

static void run_conv2_pool(void)
{
    int oc, py, x;
    for (oc = 0; oc < 64; ++oc) {
        for (py = 0; py < POOL2_H; ++py) {
            for (x = 0; x < POOL2_W; ++x) {
                float a = conv2_at(oc, py * 2, x);
                float b = conv2_at(oc, py * 2 + 1, x);
                pool2[(oc * POOL2_H + py) * POOL2_W + x] = a > b ? a : b;
            }
        }
    }
}

static void run_adaptive_average(void)
{
    static const uint8_t start[3] = {0U, 2U, 4U};
    static const uint8_t end[3] = {3U, 5U, 7U};
    int c, oy, ox, y, x;
    for (c = 0; c < 64; ++c) {
        for (oy = 0; oy < 3; ++oy) {
            for (ox = 0; ox < 3; ++ox) {
                float sum = 0.0f;
                int count = 0;
                for (y = start[oy]; y < end[oy]; ++y) {
                    for (x = start[ox]; x < end[ox]; ++x) {
                        sum += pool2[(c * POOL2_H + y) * POOL2_W + x];
                        ++count;
                    }
                }
                adaptive[(c * 3 + oy) * 3 + ox] = sum / (float)count;
            }
        }
    }
}

uint8_t cnn_light_predict(const float voltage_mv[CNN_INPUT_DIM], float logits[CNN_NUM_CLASSES])
{
    int o, i;
    uint8_t best = 0U;
    float best_score = -FLT_MAX;
    run_conv1_pool(voltage_mv);
    run_conv2_pool();
    run_adaptive_average();

    for (o = 0; o < 128; ++o) {
        float sum = cnn_fc1_b[o];
        for (i = 0; i < 576; ++i) sum += cnn_fc1_w[o * 576 + i] * adaptive[i];
        hidden[o] = RELU(sum);
    }

    for (o = 0; o < CNN_NUM_CLASSES; ++o) {
        float sum = cnn_out_b[o];
        for (i = 0; i < 128; ++i) sum += cnn_out_w[o * 128 + i] * hidden[i];
        logits[o] = sum;
        if (sum > best_score) {
            best_score = sum;
            best = (uint8_t)o;
        }
    }
    return best;
}
