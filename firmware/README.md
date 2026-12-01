# Embedded STM32F446RE Firmware Architecture and Provenance

This directory preserves the unmodified STM32CubeIDE C sources executed during the six two-hour `42.0 °C` unoccupied wooden beehive heating experiments (`firmware/archived/`).

## 1. Microcontroller & Peripheral Architecture

| Subsystem | Hardware Assignment | Firmware Configuration & Metrological Role |
|---|---|---|
| **MCU & Core Clock** | STMicroelectronics `NUCLEO-F446RE` (`STM32F446RE`, ARM Cortex-M4F) | Internal `16 MHz` HSI RC oscillator driving PLL to `84 MHz` `SYSCLK` |
| **Multipoint Thermometry** | `PB5` (`GPIO_MODE_OUTPUT_OD`, external `4.7 kΩ` pull-up) | Shared 1-Wire bus interrogating 5 `DS18B20` digital probes at 12-bit resolution (`0.0625 °C` step, `750 ms` conversion wait, `0x8C` reflected CRC-8) |
| **Microsecond Timing** | `TIM2` (`Prescaler = 84 - 1`) | `1 µs` hardware timer tick driving 1-Wire reset, presence, write-slot, and read-sample timing |
| **Power Switching Pin** | `PA1` (`GPIO_MODE_OUTPUT_PP`) | Binary actuator gate driving Stage 1 (`Hanyoung Nux HSR-2D102Z` zero-crossing SSR) or Stage 2 (`MOC3063` zero-crossing optocoupler + `BTA16-600` triac) on `230 V AC` (`50 Hz`) |
| **Telemetry Stream** | `USART2` (`115,200` baud, `8N1`) | Periodic serial frames streaming five probe temperatures, binary switch state (`SSR`), FSM `STATE`, continuous PI command (`PID`), and elapsed holding seconds |

## 2. Experimental Firmware Provenance & SSR/Triac Firmware Parity

All four firmware files under `firmware/archived/` are verified by SHA-256 in `data/SHA256SUMS.txt`. The SSR (`deney06v5_5xds18b20_ssr_pid_final_25c.c`, `Run 1` and `Run 4`) and optocoupler–triac (`deney08_5xds18b20_triyak_pid_final_25c.c`, `Run 2` and `Run 3`) C sources share the same SHA-256 digest, confirming that identical control logic drove both power-switching stages.

| Repository Path | Analyzed Runs | Control Law & Power Stage | SHA-256 Digest |
|---|---|---|---|
| `archived/deney04_5xds18b20_ssr_hyst050.c` | `BB-050` | On–off hysteresis (`42.0 ± 0.50 °C`, SSR) | `776e14229b796083d5b67ba7e0de3c9c11ceba60b68added18b6f41dfb925a24` |
| `archived/deney05_5xds18b20_ssr_hyst025.c` | `BB-025` | On–off hysteresis (`42.0 ± 0.25 °C`, SSR) | `7be6dd9b59f0b478948486987fde8d7e972766aefcda4f41ea6d0f5eb7e59e38` |
| `archived/deney06v5_5xds18b20_ssr_pid_final_25c.c` | `Run 1`, `Run 4` | Conditional-integration PI (`Kp=15, Ki=0.10, Imax=250`, SSR) | `e2588f406700301baf5a132af558d0791ddf353e63ab1836d1abea1e058158c1` |
| `archived/deney08_5xds18b20_triyak_pid_final_25c.c` | `Run 2`, `Run 3` | Conditional-integration PI (identical to `deney06v5`, Triac) | `e2588f406700301baf5a132af558d0791ddf353e63ab1836d1abea1e058158c1` |

*Legacy UART banner note:* The archived PI sources (`deney06v5` and identical `deney08`) are preserved unmodified as executed. Two cosmetic `uart_printf`/`uart_print` strings retain earlier draft literals that do not affect control execution: line 530 prints a static startup banner `Ki=0.02` while the compiled PI controller executes `#define PID_KI 0.1f` (`0.10`), and line 637 prints `waiting for 22 C` upon entering `STATE_COOLING` while line 644 evaluates `#define COOLDOWN_STOP 25.0f` (`25.0 °C`). By contrast, the earlier on–off hysteresis binaries (`deney04`, `deney05`) used `#define COOLDOWN_STOP 22.0f`.

## 3. Field-Deployment Electrical & Thermal Notes

Before `230 V AC ± 10%` (`TS EN 50160`) field apiary deployment:
1. **Low-Side `5 V` Transistor Buffer:** Direct `3.3 V` `PA1` logic falls below the `4–32 V DC` guaranteed pickup rating of the `HSR-2D102Z` SSR and drops below the `6.25 mA` cold (`0 °C`) trigger current of the `MOC3063` optocoupler through `330 Ω`; adding a `5 V` low-side transistor buffer restores datasheet margin across ambient conditions for both stages.
2. **Triac Thermal Derating & Protection:** Unheatsinked TO-220 `BTA16-600` operates near `T_j = 40.8 °C` during `23%` steady holding and `93.5 °C` at `100%` continuous duty in `25 °C` laboratory air, but exceeds `T_j,max = 125 °C` (`129.9 °C`) inside a `50 °C` enclosure at `253 V` and `−5%` cable resistance. Field PCBs should verify/retain a gate–MT1 shunt resistor (`R_G-MT1`) and add a compact TO-220 heatsink, RC snubber/MOV, `≥6 mm` mains creepage, and an independent series `46–48 °C` bimetallic thermal cutout.
