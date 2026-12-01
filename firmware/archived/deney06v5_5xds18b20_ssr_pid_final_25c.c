/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : 5x DS18B20 + SSR PID control (PA1)
  *                   Sensor 1 reference, setpoint 42C
  *                   PID output -> slow PWM (10s period)
  *                   2 hour hold then cooldown
  ******************************************************************************
  */
/* USER CODE END Header */

/* Includes ------------------------------------------------------------------*/
#include "main.h"

/* USER CODE BEGIN Includes */
#include <stdio.h>
#include <string.h>
#include <stdarg.h>
/* USER CODE END Includes */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */
#define ONEWIRE_PORT GPIOB
#define ONEWIRE_PIN  GPIO_PIN_5
#define MAX_SENSORS  8

#define SSR_PORT     GPIOA
#define SSR_PIN      GPIO_PIN_1

#define SETPOINT     42.0f
#define HOLD_TIME_S  7200   /* 2 saat = 7200 saniye */
#define COOLDOWN_STOP 25.0f

/* PID parametreleri — v4 FINAL
 * Sistem: Rth=0.0592 K/W, P=300W, steady-state dT~17.75K
 * Steady-state duty cycle: ~%23 (Deney 4 verisinden)
 *
 * Kp=15: P<100 sadece >35.3C de → integral yalniz son 7C de birikir
 * Ki=0.1: Steady-state offset'i sifirlar
 * Kd=0: Termal sistem yavas, D terimi gurultu yapar (PI kontrolcu)
 *
 * INTEGRAL_MAX=250: Ki*250=%25 → steady-state %23 e yakin
 *   42C de overshoot: +%2 fazla guc → ~+0.3C (kabul edilebilir)
 *   Recovery (40C): P=%30 + I=%25 = %55 (hizli toparlanma)
 *
 * Back-calculation anti-windup: cikis doygunken integral birikmesin
 * HOLDING gecisinde integral reset YOK: birikimis deger korunur
 */
#define PID_KP       15.0f
#define PID_KI       0.1f
#define PID_KD       0.0f

#define PID_OUT_MIN  0.0f
#define PID_OUT_MAX  100.0f
#define PID_INTEGRAL_MAX  250.0f  /* Ki*250=%25, SS ihtiyaci %23 */

#define PWM_PERIOD_MS  10000  /* 10 saniye slow PWM periyodu */

/* Durum makinesi */
#define STATE_HEATING   0
#define STATE_HOLDING   1
#define STATE_COOLING   2
#define STATE_DONE      3
/* USER CODE END PD */

/* Private variables ---------------------------------------------------------*/
TIM_HandleTypeDef htim2;
UART_HandleTypeDef huart2;

/* USER CODE BEGIN PV */
char uart_buf[128];

uint8_t found_roms[MAX_SENSORS][8];
uint8_t found_count = 0;

static uint8_t ROM_NO[8];
static uint8_t LastDiscrepancy = 0;
static uint8_t LastDeviceFlag = 0;
static uint8_t LastFamilyDiscrepancy = 0;

/* SSR & deney durumu */
uint8_t ssr_state = 0;
uint8_t exp_state = STATE_HEATING;
uint32_t hold_start_tick = 0;

/* PID degiskenleri */
float pid_integral = 0.0f;
float pid_prev_error = 0.0f;
float pid_output = 0.0f;      /* 0-100 % */
uint32_t pwm_cycle_start = 0;
/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
static void MX_GPIO_Init(void);
static void MX_TIM2_Init(void);
static void MX_USART2_UART_Init(void);

/* USER CODE BEGIN PFP */
void delay_us(uint32_t us);
void ow_write_low(void);
void ow_release(void);
uint8_t ow_read_pin(void);
uint8_t ow_reset(void);
void ow_write_bit(uint8_t bit);
uint8_t ow_read_bit(void);
void ow_write_byte(uint8_t data);
uint8_t ow_read_byte(void);

void uart_print(const char *s);
void uart_printf(const char *fmt, ...);

void ow_reset_search(void);
uint8_t ow_search(uint8_t *newAddr);
void print_rom(uint8_t *rom);

void ds18b20_match_rom(uint8_t *rom);
void ds18b20_start_conversion_all(void);
uint8_t ds18b20_crc8(uint8_t *data, uint8_t len);
int16_t ds18b20_read_temp_raw_by_rom(uint8_t *rom);

void ssr_on(void);
void ssr_off(void);
float pid_compute(float setpoint, float measured, float dt);
void pwm_update(float duty_percent);
/* USER CODE END PFP */

/* USER CODE BEGIN 0 */

void delay_us(uint32_t us)
{
    __HAL_TIM_SET_COUNTER(&htim2, 0);
    while (__HAL_TIM_GET_COUNTER(&htim2) < us);
}

void ow_write_low(void)
{
    HAL_GPIO_WritePin(ONEWIRE_PORT, ONEWIRE_PIN, GPIO_PIN_RESET);
}

void ow_release(void)
{
    HAL_GPIO_WritePin(ONEWIRE_PORT, ONEWIRE_PIN, GPIO_PIN_SET);
}

uint8_t ow_read_pin(void)
{
    return (uint8_t)HAL_GPIO_ReadPin(ONEWIRE_PORT, ONEWIRE_PIN);
}

void uart_print(const char *s)
{
    HAL_UART_Transmit(&huart2, (uint8_t *)s, strlen(s), HAL_MAX_DELAY);
}

void uart_printf(const char *fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    vsnprintf(uart_buf, sizeof(uart_buf), fmt, args);
    va_end(args);
    uart_print(uart_buf);
}

uint8_t ow_reset(void)
{
    uint8_t presence = 0;

    ow_write_low();
    delay_us(480);

    ow_release();
    delay_us(70);

    presence = (ow_read_pin() == GPIO_PIN_RESET) ? 1 : 0;

    delay_us(410);
    return presence;
}

void ow_write_bit(uint8_t bit)
{
    if (bit)
    {
        ow_write_low();
        delay_us(6);
        ow_release();
        delay_us(64);
    }
    else
    {
        ow_write_low();
        delay_us(60);
        ow_release();
        delay_us(10);
    }
}

uint8_t ow_read_bit(void)
{
    uint8_t bit;

    ow_write_low();
    delay_us(6);
    ow_release();
    delay_us(9);

    bit = ow_read_pin();

    delay_us(55);
    return bit;
}

void ow_write_byte(uint8_t data)
{
    for (uint8_t i = 0; i < 8; i++)
    {
        ow_write_bit(data & 0x01);
        data >>= 1;
    }
}

uint8_t ow_read_byte(void)
{
    uint8_t value = 0;

    for (uint8_t i = 0; i < 8; i++)
    {
        if (ow_read_bit())
        {
            value |= (1 << i);
        }
    }

    return value;
}

void ow_reset_search(void)
{
    LastDiscrepancy = 0;
    LastDeviceFlag = 0;
    LastFamilyDiscrepancy = 0;
    memset(ROM_NO, 0, sizeof(ROM_NO));
}

uint8_t ow_search(uint8_t *newAddr)
{
    uint8_t id_bit_number = 1;
    uint8_t last_zero = 0;
    uint8_t rom_byte_number = 0;
    uint8_t rom_byte_mask = 1;
    uint8_t search_result = 0;
    uint8_t id_bit, cmp_id_bit;
    uint8_t search_direction;

    if (LastDeviceFlag)
        return 0;

    if (!ow_reset())
    {
        ow_reset_search();
        return 0;
    }

    ow_write_byte(0xF0);

    do
    {
        id_bit = ow_read_bit();
        cmp_id_bit = ow_read_bit();

        if ((id_bit == 1) && (cmp_id_bit == 1))
        {
            break;
        }
        else
        {
            if (id_bit != cmp_id_bit)
            {
                search_direction = id_bit;
            }
            else
            {
                if (id_bit_number < LastDiscrepancy)
                {
                    search_direction = ((ROM_NO[rom_byte_number] & rom_byte_mask) > 0);
                }
                else
                {
                    search_direction = (id_bit_number == LastDiscrepancy);
                }

                if (search_direction == 0)
                {
                    last_zero = id_bit_number;

                    if (last_zero < 9)
                    {
                        LastFamilyDiscrepancy = last_zero;
                    }
                }
            }

            if (search_direction == 1)
            {
                ROM_NO[rom_byte_number] |= rom_byte_mask;
            }
            else
            {
                ROM_NO[rom_byte_number] &= (uint8_t)~rom_byte_mask;
            }

            ow_write_bit(search_direction);

            id_bit_number++;
            rom_byte_mask <<= 1;

            if (rom_byte_mask == 0)
            {
                rom_byte_number++;
                rom_byte_mask = 1;
            }
        }

    } while (rom_byte_number < 8);

    if (!(id_bit_number < 65))
    {
        LastDiscrepancy = last_zero;

        if (LastDiscrepancy == 0)
        {
            LastDeviceFlag = 1;
        }

        search_result = 1;
    }

    if (!search_result || !ROM_NO[0])
    {
        ow_reset_search();
        search_result = 0;
    }
    else
    {
        memcpy(newAddr, ROM_NO, 8);
    }

    return search_result;
}

void print_rom(uint8_t *rom)
{
    for (int i = 0; i < 8; i++)
    {
        uart_printf("%02X", rom[i]);
        if (i < 7)
        {
            uart_print("-");
        }
    }
    uart_print("\r\n");
}

void ds18b20_match_rom(uint8_t *rom)
{
    ow_write_byte(0x55);
    for (int i = 0; i < 8; i++)
    {
        ow_write_byte(rom[i]);
    }
}

void ds18b20_start_conversion_all(void)
{
    if (!ow_reset())
        return;

    ow_write_byte(0xCC);
    ow_write_byte(0x44);
}

uint8_t ds18b20_crc8(uint8_t *data, uint8_t len)
{
    uint8_t crc = 0;

    for (uint8_t i = 0; i < len; i++)
    {
        uint8_t inbyte = data[i];
        for (uint8_t j = 0; j < 8; j++)
        {
            uint8_t mix = (crc ^ inbyte) & 0x01;
            crc >>= 1;
            if (mix)
            {
                crc ^= 0x8C;
            }
            inbyte >>= 1;
        }
    }

    return crc;
}

int16_t ds18b20_read_temp_raw_by_rom(uint8_t *rom)
{
    uint8_t data[9];
    int16_t raw;

    if (!ow_reset())
        return -32768;

    ds18b20_match_rom(rom);
    ow_write_byte(0xBE);

    for (int i = 0; i < 9; i++)
    {
        data[i] = ow_read_byte();
    }

    if (ds18b20_crc8(data, 8) != data[8])
        return -32767;

    raw = (int16_t)((data[1] << 8) | data[0]);
    return raw;
}

void ssr_on(void)
{
    HAL_GPIO_WritePin(SSR_PORT, SSR_PIN, GPIO_PIN_SET);
    ssr_state = 1;
}

void ssr_off(void)
{
    HAL_GPIO_WritePin(SSR_PORT, SSR_PIN, GPIO_PIN_RESET);
    ssr_state = 0;
}

/* PID hesaplama — her olcum dongusunde cagirilir
 *
 * v3: Back-calculation anti-windup
 * Cikis doygunken (0% veya 100%) integral birikmesin.
 * Bu, isitma fazinda integralin gereksiz buyumesini onler.
 * Ayrica HOLDING gecisinde integral disaridan sifirlanir. */
float pid_compute(float setpoint, float measured, float dt)
{
    float error = setpoint - measured;

    /* Proportional */
    float p_term = PID_KP * error;

    /* Integral — back-calculation anti-windup:
     * Oncelikle mevcut cikisi kontrol et.
     * Cikis doygun degilse integral biriksin.
     * Cikis doygunsa integral birikmesin (windup onlenir). */
    float raw_output = p_term + PID_KI * pid_integral;

    if (raw_output > PID_OUT_MIN && raw_output < PID_OUT_MAX)
    {
        /* Cikis doygun degil — normal integral birikimi */
        pid_integral += error * dt;
    }
    /* else: cikis doygun — integral degismez */

    /* Guvenlik siniri (clamp) */
    if (pid_integral > PID_INTEGRAL_MAX)
        pid_integral = PID_INTEGRAL_MAX;
    else if (pid_integral < -PID_INTEGRAL_MAX)
        pid_integral = -PID_INTEGRAL_MAX;

    float i_term = PID_KI * pid_integral;

    /* Derivative */
    float d_term = 0.0f;
    if (dt > 0.0f)
    {
        d_term = PID_KD * (error - pid_prev_error) / dt;
    }
    pid_prev_error = error;

    /* Toplam cikis: 0-100% */
    float output = p_term + i_term + d_term;

    if (output > PID_OUT_MAX)
        output = PID_OUT_MAX;
    else if (output < PID_OUT_MIN)
        output = PID_OUT_MIN;

    return output;
}

/* Slow PWM: 10sn periyot icinde duty_percent kadar SSR ON */
void pwm_update(float duty_percent)
{
    uint32_t now = HAL_GetTick();
    uint32_t elapsed_in_cycle = (now - pwm_cycle_start) % PWM_PERIOD_MS;
    uint32_t on_time_ms = (uint32_t)(duty_percent * PWM_PERIOD_MS / 100.0f);

    /* Yeni periyot baslangici */
    if ((now - pwm_cycle_start) >= PWM_PERIOD_MS)
    {
        pwm_cycle_start = now;
        elapsed_in_cycle = 0;
    }

    if (elapsed_in_cycle < on_time_ms)
        ssr_on();
    else
        ssr_off();
}

/* USER CODE END 0 */

int main(void)
{
  HAL_Init();
  SystemClock_Config();

  MX_GPIO_Init();
  MX_TIM2_Init();
  MX_USART2_UART_Init();

  HAL_TIM_Base_Start(&htim2);

  ssr_off();

  uart_print("\r\n--- 5TC + SSR PID Experiment Start ---\r\n");
  uart_printf("Setpoint: 42.0 C | Kp=%d.%d Ki=0.02 Kd=0.0 | PWM: %d ms\r\n",
      (int)PID_KP, (int)((PID_KP - (int)PID_KP) * 10),
      PWM_PERIOD_MS);

  /* Sensor tarama */
  ow_reset_search();
  found_count = 0;

  while (found_count < MAX_SENSORS && ow_search(found_roms[found_count]))
  {
      uart_printf("Sensor %d ROM: ", found_count + 1);
      print_rom(found_roms[found_count]);
      found_count++;
      HAL_Delay(50);
  }

  uart_printf("Total sensors found: %d\r\n\r\n", found_count);

  exp_state = STATE_HEATING;
  pid_integral = 0.0f;
  pid_prev_error = 0.0f;
  pid_output = 100.0f;  /* baslangicta tam guc */
  pwm_cycle_start = HAL_GetTick();

  uint32_t last_sample_tick = HAL_GetTick();

  while (1)
  {
      ds18b20_start_conversion_all();
      HAL_Delay(750);

      uint32_t now = HAL_GetTick();
      float dt = (float)(now - last_sample_tick) / 1000.0f;
      last_sample_tick = now;

      /* --- Sensor okuma --- */
      float temp1 = -999.0f;

      for (uint8_t i = 0; i < found_count; i++)
      {
          int16_t raw = ds18b20_read_temp_raw_by_rom(found_roms[i]);

          float temp = -999.0f;
          if (raw != -32768 && raw != -32767)
          {
              temp = (float)raw / 16.0f;
          }

          if (i == 0)
          {
              temp1 = temp;
          }

          /* Sensor ciktisi */
          uart_printf("Sensor %d [", i + 1);
          for (int j = 0; j < 8; j++)
          {
              uart_printf("%02X", found_roms[i][j]);
              if (j < 7) uart_print("-");
          }
          uart_print("] = ");

          if (raw == -32768)
              uart_print("BUS ERROR");
          else if (raw == -32767)
              uart_print("CRC ERROR");
          else
          {
              int32_t temp_x100 = ((int32_t)raw * 100) / 16;
              int32_t int_part = temp_x100 / 100;
              int32_t frac_part = temp_x100 % 100;
              if (frac_part < 0) frac_part = -frac_part;
              uart_printf("%ld.%02ld C", (long)int_part, (long)frac_part);
          }
          uart_print("\r\n");
      }

      /* --- Durum makinesi + PID --- */
      if (temp1 > -900.0f)
      {
          switch (exp_state)
          {
          case STATE_HEATING:
              pid_output = pid_compute(SETPOINT, temp1, dt);
              pwm_update(pid_output);

              if (temp1 >= SETPOINT)
              {
                  exp_state = STATE_HOLDING;
                  hold_start_tick = HAL_GetTick();
                  /* v4: Integral reset YOK — back-calc sayesinde
                   * integral zaten ~250 (steady-state'e yakin).
                   * Sifirlamak undershoot'a neden olur. */
                  uart_print(">> STATE: HOLDING (2h timer started)\r\n");
              }
              break;

          case STATE_HOLDING:
              pid_output = pid_compute(SETPOINT, temp1, dt);
              pwm_update(pid_output);

              if ((HAL_GetTick() - hold_start_tick) >= (uint32_t)HOLD_TIME_S * 1000u)
              {
                  ssr_off();
                  pid_output = 0.0f;
                  pid_integral = 0.0f;
                  exp_state = STATE_COOLING;
                  uart_print(">> STATE: COOLING (SSR OFF, waiting for 22 C)\r\n");
              }
              break;

          case STATE_COOLING:
              ssr_off();
              pid_output = 0.0f;
              if (temp1 <= COOLDOWN_STOP)
              {
                  exp_state = STATE_DONE;
                  uart_print(">> STATE: DONE\r\n");
              }
              break;

          case STATE_DONE:
              ssr_off();
              pid_output = 0.0f;
              break;
          }
      }

      /* Durum satiri — logger bunu parse edecek */
      const char *state_names[] = {"HEATING", "HOLDING", "COOLING", "DONE"};
      uint32_t elapsed = 0;
      if (exp_state == STATE_HOLDING)
          elapsed = (HAL_GetTick() - hold_start_tick) / 1000;

      /* PID ciktisini integer olarak yazdir (xx.x %) */
      int pid_int = (int)pid_output;
      int pid_frac = (int)((pid_output - (float)pid_int) * 10.0f);
      if (pid_frac < 0) pid_frac = -pid_frac;

      uart_printf("SSR=%d STATE=%s PID=%d.%d", ssr_state, state_names[exp_state],
                  pid_int, pid_frac);
      if (exp_state == STATE_HOLDING)
          uart_printf(" HOLD_ELAPSED=%lu/%d", (unsigned long)elapsed, HOLD_TIME_S);
      uart_print("\r\n");

      uart_print("-----------------------------\r\n");

      /* PWM guncelleme: kalan surece SSR durumunu guncelle */
      HAL_Delay(250);
      if (exp_state == STATE_HEATING || exp_state == STATE_HOLDING)
          pwm_update(pid_output);
      HAL_Delay(250);
      if (exp_state == STATE_HEATING || exp_state == STATE_HOLDING)
          pwm_update(pid_output);
      HAL_Delay(250);
      if (exp_state == STATE_HEATING || exp_state == STATE_HOLDING)
          pwm_update(pid_output);
      HAL_Delay(250);
  }
}

void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  __HAL_RCC_PWR_CLK_ENABLE();
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE3);

  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSI;
  RCC_OscInitStruct.HSIState = RCC_HSI_ON;
  RCC_OscInitStruct.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSI;
  RCC_OscInitStruct.PLL.PLLM = 16;
  RCC_OscInitStruct.PLL.PLLN = 336;
  RCC_OscInitStruct.PLL.PLLP = RCC_PLLP_DIV4;
  RCC_OscInitStruct.PLL.PLLQ = 2;
  RCC_OscInitStruct.PLL.PLLR = 2;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK
                              | RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV2;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_2) != HAL_OK)
  {
    Error_Handler();
  }
}

static void MX_TIM2_Init(void)
{
  TIM_ClockConfigTypeDef sClockSourceConfig = {0};
  TIM_MasterConfigTypeDef sMasterConfig = {0};

  htim2.Instance = TIM2;
  htim2.Init.Prescaler = 83;
  htim2.Init.CounterMode = TIM_COUNTERMODE_UP;
  htim2.Init.Period = 4294967295;
  htim2.Init.ClockDivision = TIM_CLOCKDIVISION_DIV1;
  htim2.Init.AutoReloadPreload = TIM_AUTORELOAD_PRELOAD_DISABLE;

  if (HAL_TIM_Base_Init(&htim2) != HAL_OK)
  {
    Error_Handler();
  }

  sClockSourceConfig.ClockSource = TIM_CLOCKSOURCE_INTERNAL;
  if (HAL_TIM_ConfigClockSource(&htim2, &sClockSourceConfig) != HAL_OK)
  {
    Error_Handler();
  }

  sMasterConfig.MasterOutputTrigger = TIM_TRGO_RESET;
  sMasterConfig.MasterSlaveMode = TIM_MASTERSLAVEMODE_DISABLE;
  if (HAL_TIMEx_MasterConfigSynchronization(&htim2, &sMasterConfig) != HAL_OK)
  {
    Error_Handler();
  }
}

static void MX_USART2_UART_Init(void)
{
  huart2.Instance = USART2;
  huart2.Init.BaudRate = 115200;
  huart2.Init.WordLength = UART_WORDLENGTH_8B;
  huart2.Init.StopBits = UART_STOPBITS_1;
  huart2.Init.Parity = UART_PARITY_NONE;
  huart2.Init.Mode = UART_MODE_TX_RX;
  huart2.Init.HwFlowCtl = UART_HWCONTROL_NONE;
  huart2.Init.OverSampling = UART_OVERSAMPLING_16;

  if (HAL_UART_Init(&huart2) != HAL_OK)
  {
    Error_Handler();
  }
}

static void MX_GPIO_Init(void)
{
  GPIO_InitTypeDef GPIO_InitStruct = {0};

  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();

  /* OneWire pin - PB5 Open Drain */
  HAL_GPIO_WritePin(GPIOB, GPIO_PIN_5, GPIO_PIN_SET);

  GPIO_InitStruct.Pin = GPIO_PIN_5;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_OD;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOB, &GPIO_InitStruct);

  /* SSR pin - PA1 Push-Pull */
  HAL_GPIO_WritePin(GPIOA, GPIO_PIN_1, GPIO_PIN_RESET);

  GPIO_InitStruct.Pin = GPIO_PIN_1;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOA, &GPIO_InitStruct);
}

void Error_Handler(void)
{
  __disable_irq();
  while (1)
  {
  }
}

#ifdef USE_FULL_ASSERT
void assert_failed(uint8_t *file, uint32_t line)
{
}
#endif
