#include "./SYSTEM/sys/sys.h"
#include "./SYSTEM/usart/usart.h"
#include "./SYSTEM/delay/delay.h"
#include "./BSP/LED/led.h"
#include "./BSP/KEY/key.h"
#include "./BSP/DAC/dac.h"
#include "./BSP/ADC/adc3.h"
#include "cnn_light_model.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DAC_OUTPUT_CHANNEL       DAC_CHANNEL_1
#define ADC_VOLTAGE_CHANNEL     ADC_CHANNEL_1
#define ADC_REF_MV              3300.0f
#define ADC_RESOLUTION          4096.0f
#define ADC_AVERAGES            1U
#define IMAGE_PIXELS            784U
#define GROUP_SIZE              4U
#define STATE_COUNT             (IMAGE_PIXELS / GROUP_SIZE)
#define USART_BUFFER_SIZE       4096U

typedef struct {
    uint8_t label;
    uint16_t index;
    uint8_t pixels[IMAGE_PIXELS];
} ImageSample;

extern DAC_HandleTypeDef g_dac_handle;
extern ADC_HandleTypeDef g_adc3_handle;
extern UART_HandleTypeDef g_uart1_handle;
extern uint8_t g_usart_rx_buf[USART_REC_LEN];
extern uint16_t g_usart_rx_sta;

static ImageSample image;
static float states_mv[STATE_COUNT];
static char parse_buffer[USART_BUFFER_SIZE];
static const uint32_t bit_width_us[GROUP_SIZE] = {
    1000U, 2000U, 3000U, 4000U
};
static uint32_t cycles_per_us;

static void send_text(const char *text)
{
    if (text != NULL) {
        HAL_UART_Transmit(&g_uart1_handle, (uint8_t *)text,
                          (uint16_t)strlen(text), 5000);
    }
}

static uint32_t crc32_ascii(const char *text, uint32_t length)
{
    uint32_t crc = 0xFFFFFFFFU;
    uint32_t i;
    uint8_t bit;
    for (i = 0; i < length; ++i) {
        crc ^= (uint8_t)text[i];
        for (bit = 0; bit < 8U; ++bit) {
            crc = (crc >> 1) ^ (0xEDB88320U & (0U - (crc & 1U)));
        }
    }
    return ~crc;
}

static void wait_until(uint32_t start_cycle, uint32_t duration_us)
{
    uint32_t target = duration_us * cycles_per_us;
    while ((uint32_t)(DWT->CYCCNT - start_cycle) < target) {
    }
}

static uint8_t read_state_mv(float *voltage_mv)
{
    uint32_t sum = 0;
    uint8_t i;
    for (i = 0; i < ADC_AVERAGES; ++i) {
        if (HAL_ADC_Start(&g_adc3_handle) != HAL_OK) return 0;
        if (HAL_ADC_PollForConversion(&g_adc3_handle, 10) != HAL_OK) {
            HAL_ADC_Stop(&g_adc3_handle);
            return 0;
        }
        sum += HAL_ADC_GetValue(&g_adc3_handle);
        HAL_ADC_Stop(&g_adc3_handle);
    }
    *voltage_mv = ((float)sum / (float)ADC_AVERAGES) *
                  ADC_REF_MV / ADC_RESOLUTION;
    return 1;
}

static uint8_t parse_image_command(uint8_t *rx_data, uint16_t rx_length)
{
    char *token;
    char *end;
    char *bits;
    uint32_t declared_pixels;
    uint32_t expected_crc;
    uint32_t i;

    if (rx_data == NULL || rx_length == 0U ||
        rx_length >= USART_BUFFER_SIZE) return 0;
    memcpy(parse_buffer, rx_data, rx_length);
    parse_buffer[rx_length] = '\0';

    token = strtok(parse_buffer, ",");
    if (token == NULL || strcmp(token, "SEND_IMAGE") != 0) return 0;
    token = strtok(NULL, ",");
    if (token == NULL) return 0;
    image.label = (uint8_t)strtoul(token, &end, 10);
    if (*end != '\0' || image.label > 9U) return 0;

    token = strtok(NULL, ",");
    if (token == NULL) return 0;
    image.index = (uint16_t)strtoul(token, &end, 10);
    if (*end != '\0') return 0;

    token = strtok(NULL, ",");
    if (token == NULL) return 0;
    declared_pixels = strtoul(token, &end, 10);
    if (*end != '\0' || declared_pixels != IMAGE_PIXELS) return 0;

    token = strtok(NULL, ",");
    if (token == NULL) return 0;
    expected_crc = strtoul(token, &end, 16);
    if (*end != '\0') return 0;

    bits = strtok(NULL, ",");
    if (bits == NULL || strlen(bits) != IMAGE_PIXELS) return 0;
    if (crc32_ascii(bits, IMAGE_PIXELS) != expected_crc) return 0;
    for (i = 0; i < IMAGE_PIXELS; ++i) {
        if (bits[i] == '0') image.pixels[i] = 0U;
        else if (bits[i] == '1') image.pixels[i] = 1U;
        else return 0;
    }
    return 1;
}

static uint8_t acquire_continuous_states(void)
{
    uint32_t group;
    uint32_t bit;
    uint32_t start_cycle;
    uint32_t width_us;
    uint16_t dac_code;

    for (group = 0; group < STATE_COUNT; ++group) {
        for (bit = 0; bit < GROUP_SIZE; ++bit) {
            dac_code = image.pixels[group * GROUP_SIZE + bit] ? 4095U : 0U;
            HAL_DAC_SetValue(&g_dac_handle, DAC_OUTPUT_CHANNEL,
                             DAC_ALIGN_12B_R, dac_code);
            start_cycle = DWT->CYCCNT;
            width_us = bit_width_us[bit];

            wait_until(start_cycle, width_us);
            if (bit == GROUP_SIZE - 1U &&
                !read_state_mv(&states_mv[group])) return 0;
        }
    }
    HAL_DAC_SetValue(&g_dac_handle, DAC_OUTPUT_CHANNEL, DAC_ALIGN_12B_R, 0U);
    return 1;
}

static void send_result(void)
{
    char text[128];
    float logits[10];
    uint8_t predicted = cnn_light_predict(states_mv, logits);
    uint8_t correct = (predicted == image.label) ? 1U : 0U;
    send_text("DATA_START\r\n");
    snprintf(text, sizeof(text), "CNN_RESULT,%u,%u,%u,%u,%.6f\r\n",
             image.label, image.index, predicted, correct, logits[predicted]);
    send_text(text);
    send_text("DATA_END\r\n");
}

static void send_ready(void)
{
    send_text("READY,SEND_IMAGE,784_BITS,196_STATES,CNN_28X7_LIGHT_DEPLOY\r\n");
}

static void handle_uart_command(void)
{
    uint16_t rx_length;
    if ((g_usart_rx_sta & 0x8000U) == 0U) return;
    rx_length = g_usart_rx_sta & 0x3FFFU;

    if (rx_length == 4U && memcmp(g_usart_rx_buf, "PING", 4U) == 0) {
        send_ready();
    } else if (parse_image_command(g_usart_rx_buf, rx_length)) {
        if (acquire_continuous_states()) send_result();
        else send_text("DATA_START\r\nERROR,ADC\r\nDATA_END\r\n");
    } else {
        send_text("DATA_START\r\nERROR,FORMAT_OR_CRC\r\nDATA_END\r\n");
    }

    g_usart_rx_sta = 0U;
    memset(g_usart_rx_buf, 0, USART_REC_LEN);
}

int main(void)
{
    HAL_Init();
    sys_stm32_clock_init(RCC_PLL_MUL9);
    delay_init(72);
    usart_init(115200);
    send_text("BOOT,USART1_OK\r\n");
    led_init();
    key_init();
    adc3_init();
    adc3_channel_set(&g_adc3_handle, ADC_VOLTAGE_CHANNEL,
                     ADC_REGULAR_RANK_1, ADC_SAMPLETIME_239CYCLES_5);

    dac_init(1);
    HAL_DAC_SetValue(&g_dac_handle, DAC_OUTPUT_CHANNEL, DAC_ALIGN_12B_R, 0U);

    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0U;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    cycles_per_us = SystemCoreClock / 1000000U;

    send_ready();
    while (1) {
        handle_uart_command();
    }
}
