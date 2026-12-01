# Embedded Wall-Groove Resistance Heating in an Unoccupied Wooden Beehive: SSR Versus Triac PI Control, Multipoint Thermal Dynamics, and Grey-Box System Identification

[![License: MIT](https://img.shields.io/badge/Code_License-MIT-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data_License-CC_BY_4.0-lightgrey.svg)](LICENSE-DATA)

Open-science reproducibility archive accompanying the manuscript submitted to *Computers and Electronics in Agriculture* (Elsevier):

- **Authors:** **Mehmet Solak**<sup>a,*</sup> (`mehmetsolak@siirt.edu.tr`), **Mustafa Kibar**<sup>b</sup>
- **Affiliations:** <sup>a</sup> Department of Biosystems Engineering; <sup>b</sup> Department of Animal Science, Faculty of Agriculture, Siirt University, 56100 Siirt, Türkiye
- **Funding:** Siirt University Scientific Research Projects Coordination Unit (Project No. `2025-SİÜZİR-029`)
- **Release:** `v1.0.2` (archival Zenodo DOI assigned upon release publication)

## Repository Contents

- `data/raw_telemetry/` — Six SHA-256-verified five-probe `DS18B20` CSV telemetry logs (`51,943` rows total) covering the six two-hour `42.0 °C` unoccupied wooden Langstroth beehive heating experiments:
  - `BB-050` (`On–off ±0.50 °C`, SSR), `BB-025` (`On–off ±0.25 °C`, SSR)
  - `Run 1` & `Run 4` (`Conditional-integration PI 42.0 °C`, SSR `Hanyoung Nux HSR-2D102Z`)
  - `Run 2` & `Run 3` (`Conditional-integration PI 42.0 °C`, Discrete `MOC3063` + `BTA16-600` optocoupler–triac)
- `data/dataset_manifest.json` & `data/SHA256SUMS.txt` — Cryptographic checksums (`10/10` files) and column schema.
- `firmware/archived/` — The four unmodified `STM32F446RE` (`NUCLEO-F446RE`) C firmware sources executed in the six experiments (confirming identical PI firmware across the SSR and triac runs).
- `loggers/record_telemetry.py` — Lossless host Python serial telemetry recorder (`115,200` baud `USART2` raw byte capture plus parsed JSONL/CSV views).
- `scripts/reproduce_all.py` — Standalone convenience wrapper invoking `beehive-thermal reproduce` directly without prior `pip` installation.
- `src/beehive_thermal/` — Deterministic Python package computing:
  1. `controller_comparison.py`: Six-run transient/steady metrics, 12-bit DS18B20 de-truncation, JCGM 100:2008 (GUM) uncertainty budgets, 3-way MSE decomposition, and energy partitioning (`Table 1–5`).
  2. `greybox_identification.py`: Cascaded two-node RC (`2RC-Cascade`, `τ₁ = 27.46 min`, `τ₂ = 76.17 min`) vs. single-node `1RC` identification, four-fold LORO cross-validation, blind `BB-050` / `BB-025` wall-state propagation, `Run 3` phase-space hysteresis loop, and 20-curve blind cooling-tail extrapolation (`Table 6`, `Table S3`).
  3. `controllability_and_scaling.py`: Steady-state single-input output-controllability bound across the five monitored probes (`Equation 10`: `G_min / G_max = 0.538 < 0.948`), seasonal apiary sweep (`5–35 °C`), empirical enclosure conductance (`4.39–4.51 W K⁻¹` nominal cold-equilibrated bulk across Run 3–Run 4; `4.39–4.97 W K⁻¹` full 4-run span), and occupied 10-frame Langstroth colony thermodynamic and psychrometric (RH/VPD) scaling.
  4. `pwm_and_power_audit.py`: Software-PWM timing calibration (`1,087 ms` unserviced window, `11,070 ms` cycle, delivered GPIO energy `E_actual`, `Table S2`) and packaged SSR vs. discrete optocoupler–triac electrical/thermal comparison (`Table 7`).
- `results/metrics/` — Six deterministic JSON analysis artifacts.
- `results/tables/` — Ten canonical UTF-8 CSV tables (`Table_1.csv`..`Table_7.csv`, `Table_S1.csv`..`Table_S3.csv`).
- `results/figures/` — Eleven publication-grade figure assets (`Figure_1`..`Figure_9`, `Figure_S1`, and `Graphical_Abstract`): pure vector PDFs (`Figure_2`..`Figure_8`, `Graphical_Abstract`), hybrid PDFs with `350 DPI` embedded photographs (`Figure_1`, `Figure_9`, `Figure_S1`), `600 DPI` PNGs (`Figure_1`..`Figure_9`, `Figure_S1`), and a `531 DPI` (`5312 × 2125 px`) `Graphical_Abstract.png`.
- `tests/` — Automated unit test suite verifying SHA-256 integrity, GUM metrology, 2RC identification, controllability bounds, SSR vs. triac calculations, and lossless telemetry parsing.

## Quickstart & Exact Reproduction

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
beehive-thermal reproduce
beehive-thermal verify
pytest -v
```
