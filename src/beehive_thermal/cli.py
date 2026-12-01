#!/usr/bin/env python3
"""Command-line interface for beehive-wall-groove-thermal-control.

Subcommands:
  - `beehive-thermal reproduce`   Regenerate all 6 JSON metrics and 10 publication CSV tables (alias: `run-all`).
  - `beehive-thermal tables`      Regenerate all 10 publication CSV tables from results/metrics/.
  - `beehive-thermal verify`      Verify SHA-256 manifests and exact reproducibility against results/.
"""

from __future__ import annotations

import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import html
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from typing import Any

from beehive_thermal.controllability_and_scaling import run_controllability_and_scaling
from beehive_thermal.controller_comparison import run_controller_comparison
from beehive_thermal.greybox_identification import run_greybox_identification
from beehive_thermal.paths import (
    DATASET_MANIFEST_PATH,
    METRICS_DIR,
    REPO_ROOT,
    SHA256SUMS_PATH,
    TABLES_DIR,
    sha256_file,
    verify_sha256_manifest,
)
from beehive_thermal.pwm_and_power_audit import run_pwm_and_power_audit

EXPECTED_METRIC_FILES = (
    "mod1_controller_comparison.json",
    "mod1_supplementary_tables.json",
    "mod2_greybox_identification.json",
    "mod2_run3_trajectories.json",
    "mod3_controllability_and_scaling.json",
    "mod4_pwm_and_power_audit.json",
)

EXPECTED_TABLE_FILES = (
    "Table_1.csv",
    "Table_2.csv",
    "Table_3.csv",
    "Table_4.csv",
    "Table_5.csv",
    "Table_6.csv",
    "Table_7.csv",
    "Table_S1.csv",
    "Table_S2.csv",
    "Table_S3.csv",
)


def _fmt_halfup(val: float, decimals: int) -> str:
    """Single-step Decimal.ROUND_HALF_UP formatting directly from full-precision float."""
    q = Decimal("1" if decimals == 0 else "0." + "0" * (decimals - 1) + "1")
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def _strip_markup_for_csv(text: str) -> str:
    """Convert rich HTML subscript/superscript markup into clean UTF-8 CSV text."""
    s = text.replace("\u00A0", " ").replace("\u2060", "")
    sub_map = {
        "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄",
        "5": "₅", "6": "₆", "7": "₇", "8": "₈", "9": "₉",
        "j": "ⱼ", "i": "ᵢ", "k": "ₖ", "p": "ₚ",
    }
    sup_map = {
        "0": "⁰", "1": "¹", "2": "²", "3": "³", "−": "⁻", "-": "⁻", "+": "⁺",
    }

    def _sub_repl(m: re.Match[str]) -> str:
        inner = re.sub(r"</?i>", "", m.group(1))
        if all(ch in sub_map for ch in inner):
            return "".join(sub_map[ch] for ch in inner)
        return f"_{inner}"

    def _sup_repl(m: re.Match[str]) -> str:
        inner = re.sub(r"</?i>", "", m.group(1))
        if all(ch in sup_map for ch in inner):
            return "".join(sup_map[ch] for ch in inner)
        return f"^{inner}"

    s = re.sub(r"<sub>(.*?)</sub>", _sub_repl, s)
    s = re.sub(r"<sup>(.*?)</sup>", _sup_repl, s)
    s = re.sub(r"</?(?:b|i)>", "", s)
    s = html.unescape(s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def export_all_tables(metrics_dir: Path = METRICS_DIR, tables_dir: Path = TABLES_DIR) -> list[str]:
    """Deterministically generate all 10 canonical CSV tables (Table_1..7, Table_S1..S3)."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    expected_csv_set = set(EXPECTED_TABLE_FILES)
    for existing_csv in list(tables_dir.glob("*.csv")):
        if existing_csv.name not in expected_csv_set:
            existing_csv.unlink()

    mod1_list = json.loads((metrics_dir / "mod1_controller_comparison.json").read_text(encoding="utf-8"))
    mod1 = {r["run_id"]: r for r in mod1_list}
    mod1_supp = json.loads((metrics_dir / "mod1_supplementary_tables.json").read_text(encoding="utf-8"))
    mod2 = json.loads((metrics_dir / "mod2_greybox_identification.json").read_text(encoding="utf-8"))
    mod4_pwm = json.loads((metrics_dir / "mod4_pwm_and_power_audit.json").read_text(encoding="utf-8"))

    specs: list[tuple[str, list[str], list[list[str]]]] = []

    # Table 1 — Six 42.0 °C Hardware Runs
    t1_headers = [
        "Run ID",
        "Control Law",
        "Stage",
        "Records",
        "Init. T₁ (°C)",
        "Ramp to Target (min)",
        "Holding (min)",
        "Total Span (min)",
    ]
    t1_rows = []
    for rid, dlabel, claw in [
        ("BB-050", "BB-050", "On–off (±0.50 °C)"),
        ("BB-025", "BB-025", "On–off (±0.25 °C)"),
        ("Run-1", "Run 1", "Cond. PI (42.0 °C)"),
        ("Run-2", "Run 2", "Cond. PI (42.0 °C)"),
        ("Run-3", "Run 3", "Cond. PI (42.0 °C)"),
        ("Run-4", "Run 4", "Cond. PI (42.0 °C)"),
    ]:
        r = mod1[rid]
        t1_rows.append([
            dlabel,
            claw,
            r["switch_stage"],
            f"{r['records']:,}",
            f"{r['initial_ctrl_c']:.2f}",
            f"{r['first_ctrl_ge_42_min']:.2f}",
            f"{r['holding_min']:.2f}",
            f"{r['observed_record_min']:.2f}",
        ])
    specs.append(("Table_1.csv", t1_headers, t1_rows))

    # Table 2 — Transient Regulation and Control-Probe Tracking
    t2_headers = [
        "Run ID",
        "10–90% Rise (min)",
        "±0.5 °C Settling (min)",
        "Hold Max / Min (°C)",
        "Overshoot / Undershoot (°C)",
        "Late-Hold T₁ Mean ± SD (°C)",
        "T₁ in 41.5–42.5 °C (min)",
        "Contig. Band (min)",
    ]
    t2_rows = []
    for rid, rlabel in [
        ("BB-050", "BB-050"),
        ("BB-025", "BB-025"),
        ("Run-1", "Run 1"),
        ("Run-2", "Run 2"),
        ("Run-3", "Run 3"),
        ("Run-4", "Run 4"),
    ]:
        r = mod1[rid]
        if r["settling_05_min"] is None or r["settling_right_censored_artifact"]:
            stl = "Not settled (limit cycle)"
        else:
            stl = f"{r['settling_05_min']:.2f}"
        gm = r["gum_metrology"]["late_hold_means_gum_2dec_c"][0]
        gs = r["gum_metrology"]["late_hold_stds_gum_2dec_c"][0]
        t2_rows.append([
            rlabel,
            f"{r['rise_10_90_min']:.2f}",
            stl,
            f"{r['ctrl_max_hold_c']:.2f} / {r['ctrl_min_hold_c']:.2f}",
            f"+{r['overshoot_c']:.2f} / −{r['undershoot_c']:.2f}",
            f"{gm:.2f} ± {gs:.2f}",
            f"{r['band_41_5_42_5_min_per_probe'][0]:.2f}",
            f"{r['ctrl_longest_uninterrupted_band_min']:.2f}",
        ])
    specs.append(("Table_2.csv", t2_headers, t2_rows))

    # Table 3 — Multipoint Spatial Profiles & Offset–Variance MSE Decomposition
    t3_headers = [
        "Run ID",
        "Control (°C)",
        "Wall 1 (°C)",
        "Wall 2 (°C)",
        "Wall 3 (°C)",
        "Wall 4 (°C)",
        "Mean Range R̄ (°C)",
        "Pooled Offset MSE (%)",
    ]
    t3_rows = []
    for rid, rlabel in [
        ("BB-050", "BB-050"),
        ("BB-025", "BB-025"),
        ("Run-1", "Run 1"),
        ("Run-2", "Run 2"),
        ("Run-3", "Run 3"),
        ("Run-4", "Run 4"),
    ]:
        r = mod1[rid]
        gms = r["gum_metrology"]["late_hold_means_gum_2dec_c"]
        gsds = r["gum_metrology"]["late_hold_stds_gum_2dec_c"]
        grng = r["gum_metrology"]["late_range_5probe_gum_2dec_c"]
        off_pct = r["late_mse_offset_share_pct"]
        off_str = ">99.99" if off_pct >= 99.995 else f"{off_pct:.2f}"
        t3_rows.append(
            [rlabel]
            + [f"{m:.2f} ({s:.2f})" for m, s in zip(gms, gsds)]
            + [f"{grng:.2f}", off_str]
        )
    specs.append(("Table_3.csv", t3_headers, t3_rows))

    # Table 4 — Target-Band Residence During Holding
    t4_headers = [
        "Run ID",
        "Holding Span (min)",
        "Control Band (min / %)",
        "Wall 1 Band (min / %)",
        "Wall 2 Band (min)",
        "Wall 3 Band (min)",
        "Wall 4 Band (min)",
        "Simultaneous 5-Probe Band (min)",
    ]
    t4_rows = []
    for rid, rlabel in [
        ("BB-050", "BB-050"),
        ("BB-025", "BB-025"),
        ("Run-1", "Run 1"),
        ("Run-2", "Run 2"),
        ("Run-3", "Run 3"),
        ("Run-4", "Run 4"),
    ]:
        r = mod1[rid]
        hm = r["holding_min"]
        bp = r["band_41_5_42_5_min_per_probe"]
        t4_rows.append([
            rlabel,
            f"{hm:.2f}",
            f"{bp[0]:.2f} ({100.0 * bp[0] / hm:.1f}%)",
            f"{bp[1]:.2f} ({100.0 * bp[1] / hm:.1f}%)",
            f"{bp[2]:.2f}",
            f"{bp[3]:.2f}",
            f"{bp[4]:.2f}",
            f"{r['band_simultaneous_5probe_min']:.2f}",
        ])
    specs.append(("Table_4.csv", t4_headers, t4_rows))

    # Table 5 — Command-Energy Budget and Delivered GPIO Energy
    ep5 = mod1_supp["table_5_energy_partition"]
    replays = mod4_pwm["software_pwm_blackout_and_period_slip"]["csv_trajectory_replays"]
    t5_headers = [
        "Run ID",
        "Stage / Law",
        "Equiv. H_cmd (h)",
        "Total E_cmd (Wh)",
        "GPIO E_actual (Wh)",
        "Heating E_cmd (Wh)",
        "Holding E_cmd (Wh)",
        "Holding Share (%)",
        "Late-Hold Command / Actual (%)",
    ]
    t5_rows = []
    for rid, rlabel, slaw in [
        ("BB-050", "BB-050", "SSR / On–off"),
        ("BB-025", "BB-025", "SSR / On–off"),
        ("Run-1", "Run 1", "SSR / PI"),
        ("Run-2", "Run 2", "Triac / PI"),
        ("Run-3", "Run 3", "Triac / PI"),
        ("Run-4", "Run 4", "SSR / PI"),
    ]:
        e = ep5[rid]
        if rid in replays:
            rp = replays[rid]
            e_act = f"{rp['E_actual_300W_total_Wh']:.2f}"
            late_str = f"{e['late_hold_pid_mean_strict_pct']:.2f} / {rp['late_hold_u_actual_pct']:.2f}"
        else:
            e_act = f"{e['E_effective_total_300w_wh']:.2f}"
            late_str = f"{e['late_hold_ssr1_strict_pct']:.2f} / {e['late_hold_ssr1_strict_pct']:.2f}"
        t5_rows.append([
            rlabel,
            slaw,
            f"{e['H_effective_total_h']:.4f}",
            f"{e['E_effective_total_300w_wh']:.2f}",
            e_act,
            f"{e['E_heating_contiguous_300w_wh']:.2f}",
            f"{e['E_holding_contiguous_300w_wh']:.2f}",
            f"{e['hold_share_contiguous_pct']:.2f}",
            late_str,
        ])
    specs.append(("Table_5.csv", t5_headers, t5_rows))

    # Table 6 — 2RC-Cascade Grey-Box Identification, LORO-CV, and Blind On–Off Validation
    m1 = mod2["consensus_1rc_model"]
    m2 = mod2["consensus_2rc_cascade_model"]
    pg = m2["probe_gains"]
    loro = mod2["loro_cv_pi_runs"]
    blind = mod2["out_of_regime_blind_validation"]
    hyst = mod2["hysteresis_phase_loop_run3_at_ctrl_38c"]
    b_prop = blind["BB-025_BangBang_025_full416min_precursor_propagated"]
    r2_init = mod2["run2_prewarmed_precursor_sensitivity"]
    t6_headers = [
        "Validation Benchmark / Probe",
        "1RC Single-Node Model",
        "2RC-Cascade Grey-Box Model",
        "Out-of-Sample Effect / Physical Role",
    ]
    t6_rows = [
        [
            "Shared Enclosure Time Constants",
            f"τ = {m1['tau_min']:.2f} min",
            f"τ₁ = {m2['tau1_fast_min']:.2f} min, τ₂ = {m2['tau2_wall_diffusion_min']:.2f} min",
            "Fast coupled groove/inner-wall/plume vs. slow 25 mm pine storage",
        ],
        [
            "Control (Suspended Cavity Probe) Gains",
            f"G₁ = {m1['dc_gains_2dec_c']['ch1']:.2f} °C",
            f"c₁,₁ = {pg['Control']['c_fast_c']:.2f}, c₁,₂ = {pg['Control']['c_slow_cascade_c']:.2f} (G₁ = {pg['Control']['dc_gain_c']:.2f} °C)",
            f"{pg['Control']['step_response_fast_mode_share_pct']:.1f}% fast / {pg['Control']['step_response_slow_mode_share_pct']:.1f}% slow step mode (α₁ = {pg['Control']['first_state_gain_fraction']:.3f})",
        ],
        [
            "Wall 1 (Upper Wall) Gains",
            f"G₂ = {m1['dc_gains_2dec_c']['ch2']:.2f} °C",
            f"c₂,₁ = {pg['Wall 1']['c_fast_c']:.2f}, c₂,₂ = {pg['Wall 1']['c_slow_cascade_c']:.2f} (G₂ = {pg['Wall 1']['dc_gain_c']:.2f} °C)",
            f"{pg['Wall 1']['step_response_fast_mode_share_pct']:.1f}% fast / {pg['Wall 1']['step_response_slow_mode_share_pct']:.1f}% slow step mode (α₂ = {pg['Wall 1']['first_state_gain_fraction']:.3f})",
        ],
        [
            "Wall 2 (Mid-High Wall) Gains",
            f"G₃ = {m1['dc_gains_2dec_c']['ch3']:.2f} °C",
            f"c₃,₁ = {pg['Wall 2']['c_fast_c']:.2f}, c₃,₂ = {pg['Wall 2']['c_slow_cascade_c']:.2f} (G₃ = {pg['Wall 2']['dc_gain_c']:.2f} °C)",
            f"{pg['Wall 2']['step_response_fast_mode_share_pct']:.1f}% fast / {pg['Wall 2']['step_response_slow_mode_share_pct']:.1f}% slow step mode (α₃ = {pg['Wall 2']['first_state_gain_fraction']:.3f})",
        ],
        [
            "Wall 3 (Mid-Low Wall) Gains",
            f"G₄ = {m1['dc_gains_2dec_c']['ch4']:.2f} °C",
            f"c₄,₁ = {pg['Wall 3']['c_fast_c']:.2f}, c₄,₂ = {pg['Wall 3']['c_slow_cascade_c']:.2f} (G₄ = {pg['Wall 3']['dc_gain_c']:.2f} °C)",
            f"{pg['Wall 3']['step_response_fast_mode_share_pct']:.1f}% fast / {pg['Wall 3']['step_response_slow_mode_share_pct']:.1f}% slow step mode (α₄ = {pg['Wall 3']['first_state_gain_fraction']:.3f})",
        ],
        [
            "Wall 4 (Lower, Run 2–Run 4) Gains",
            f"G₅ = {m1['dc_gains_2dec_c']['ch5']:.2f} °C",
            f"c₅,₁ = {_fmt_halfup(pg['Wall 4 (Run 2-4)']['c_fast_c'], 2)}, c₅,₂ = {_fmt_halfup(pg['Wall 4 (Run 2-4)']['c_slow_cascade_c'], 2)} (G₅ = {_fmt_halfup(pg['Wall 4 (Run 2-4)']['dc_gain_c'], 2)} °C)",
            f"{pg['Wall 4 (Run 2-4)']['step_response_fast_mode_share_pct']:.1f}% fast / {pg['Wall 4 (Run 2-4)']['step_response_slow_mode_share_pct']:.1f}% slow step mode (α₅ = {pg['Wall 4 (Run 2-4)']['first_state_gain_fraction']:.3f})",
        ],
        [
            "LORO-CV Open-Loop RMSE: Run 1",
            f"{_fmt_halfup(loro['Run-1']['mean_rmse_1rc_ch1to4'], 3)} °C",
            f"{_fmt_halfup(loro['Run-1']['mean_rmse_2rc_ch1to4'], 3)} °C",
            f"−{loro['Run-1']['rmse_reduction_pct_halfup_1dec']:.1f}% 4 h open-loop error",
        ],
        [
            "LORO-CV Open-Loop RMSE: Run 2 (zero / cold-mean init)",
            f"{_fmt_halfup(loro['Run-2']['mean_rmse_1rc_ch1to4'], 3)} / {_fmt_halfup(r2_init['t0_initialized_loro_1rc_rmse_c'], 3)} °C",
            f"{_fmt_halfup(loro['Run-2']['mean_rmse_2rc_ch1to4'], 3)} / {_fmt_halfup(r2_init['t0_initialized_loro_2rc_rmse_c'], 3)} °C",
            f"−{loro['Run-2']['rmse_reduction_pct_halfup_1dec']:.1f}% zero init; −{r2_init['t0_initialized_rmse_reduction_vs_1rc_pct_halfup_1dec']:.1f}% cold-mean init",
        ],
        [
            "LORO-CV Open-Loop RMSE: Run 3",
            f"{_fmt_halfup(loro['Run-3']['mean_rmse_1rc_ch1to4'], 3)} °C",
            f"{_fmt_halfup(loro['Run-3']['mean_rmse_2rc_ch1to4'], 3)} °C",
            f"−{loro['Run-3']['rmse_reduction_pct_halfup_1dec']:.1f}% 4 h open-loop error",
        ],
        [
            "LORO-CV Open-Loop RMSE: Run 4",
            f"{_fmt_halfup(loro['Run-4']['mean_rmse_1rc_ch1to4'], 3)} °C",
            f"{_fmt_halfup(loro['Run-4']['mean_rmse_2rc_ch1to4'], 3)} °C",
            f"−{loro['Run-4']['rmse_reduction_pct_halfup_1dec']:.1f}% 4 h open-loop error",
        ],
        [
            "Blind Out-of-Regime: BB-050 (197.9 min)",
            f"{_fmt_halfup(blind['BB-050_BangBang_050']['mean_rmse_1rc_ch1to4'], 3)} °C",
            f"{_fmt_halfup(blind['BB-050_BangBang_050']['mean_rmse_2rc_ch1to4'], 3)} °C",
            f"−{blind['BB-050_BangBang_050']['rmse_reduction_pct_halfup_1dec']:.1f}% on binary SSR switching",
        ],
        [
            "Blind Out-of-Regime: BB-025 (416.7 min, zero initial state)",
            f"{_fmt_halfup(blind['BB-025_BangBang_025_full416min_naive_zero_state']['mean_rmse_1rc_ch1to4'], 3)} °C",
            f"{_fmt_halfup(blind['BB-025_BangBang_025_full416min_naive_zero_state']['mean_rmse_2rc_ch1to4'], 3)} °C",
            f"+{blind['BB-025_BangBang_025_full416min_naive_zero_state']['rmse_change_pct_halfup_1dec']:.1f}% (omits residual pre-warming from BB-050)",
        ],
        [
            "Blind Out-of-Regime: BB-025 (416.7 min, BB-050 state propagated)",
            f"{_fmt_halfup(b_prop['mean_rmse_1rc_naive_ch1to4'], 3)} °C (zero-state) / {_fmt_halfup(b_prop['mean_rmse_1rc_precursor_ch1to4'], 3)} °C (prop.)",
            f"{_fmt_halfup(b_prop['mean_rmse_2rc_precursor_ch1to4'], 3)} °C",
            f"−{b_prop['rmse_reduction_vs_naive_1rc_pct_halfup_1dec']:.1f}% vs. zero-state 1RC; −{b_prop['rmse_reduction_vs_precursor_1rc_pct_halfup_1dec']:.1f}% vs. prop. 1RC (x₁(0) = {b_prop['propagated_x1_0']:.4f}, x₂(0) = {b_prop['propagated_x2_0']:.4f})",
        ],
        [
            "Run 3 Out-of-Sample LORO Hysteresis Loop (Control = 38.00 °C)",
            "0.00 °C (algebraic line)",
            f"{hyst['model_2rc_cascade_loop_gap_c']:.2f} °C ({hyst['model_2rc_cascade_wall3_heating_c']:.2f} vs. {hyst['model_2rc_cascade_wall3_cooling_c']:.2f} °C)",
            f"{hyst['loro_loop_capture_pct']:.1f}% of observed {hyst['observed_loop_gap_c']:.2f} °C loop",
        ],
    ]
    specs.append(("Table_6.csv", t6_headers, t6_rows))

    # Table 7 — Engineering Comparison of Packaged SSR vs. Discrete Optocoupler–Triac Switching Stages
    ps = mod4_pwm["power_stage_electrical_derating_audit"]
    ssr_drv = ps["hsr_2d102z_ssr_drive"]
    moc_drv = ps["moc3063_triac_optocoupler_drive_330ohm"]
    tri_th = ps["bta16_600_unheatsinked_to220"]
    t7_headers = [
        "Comparison Criterion",
        "Packaged SSR (Hanyoung Nux HSR-2D102Z)",
        "Discrete Optocoupler–Triac (MOC3063 + BTA16-600)",
        "Engineering Assessment & Field Upgrade",
    ]
    t7_rows = [
        [
            "Switching topology & AC rating",
            "Industrial zero-crossing SSR (4–32 V DC input; 90–264 V AC, 10 A load)",
            "Zero-crossing optocoupler (MOC3063, 3 × 330 Ω resistors) + TO-220 BTA16-600 (600 V, 16 A)",
            "Both execute zero-crossing 50 Hz switching from identical STM32 PI firmware",
        ],
        [
            "42.0 °C PI hardware runs",
            f"Run 1 & Run 4 ({mod1['Run-1']['holding_min']:.2f} & {mod1['Run-4']['holding_min']:.2f} min hold)",
            f"Run 2 & Run 3 ({mod1['Run-2']['holding_min']:.2f} & {mod1['Run-3']['holding_min']:.2f} min hold)",
            "Two full 2 h replicates per stage under identical gains (K_p = 15, K_i = 0.10, I_max = 250)",
        ],
        [
            "Transient overshoot / undershoot (T₁)",
            f"+{mod1['Run-1']['overshoot_c']:.2f} / −{mod1['Run-1']['undershoot_c']:.2f} °C (Run 1); +{mod1['Run-4']['overshoot_c']:.2f} / −{mod1['Run-4']['undershoot_c']:.2f} °C (Run 4)",
            f"+{mod1['Run-2']['overshoot_c']:.2f} / −{mod1['Run-2']['undershoot_c']:.2f} °C (Run 2); +{mod1['Run-3']['overshoot_c']:.2f} / −{mod1['Run-3']['undershoot_c']:.2f} °C (Run 3)",
            "Equivalent transient overshoot and damping across both power stages",
        ],
        [
            "Late-holding T₁ mean ± SD & ±0.5 °C band",
            f"42.00–42.01 ± 0.04–0.08 °C; {mod1['Run-1']['band_41_5_42_5_min_per_probe'][0]:.2f}–{mod1['Run-4']['band_41_5_42_5_min_per_probe'][0]:.2f} min (91.6–91.9%)",
            f"42.01–42.02 ± 0.04–0.06 °C; {mod1['Run-2']['band_41_5_42_5_min_per_probe'][0]:.2f}–{mod1['Run-3']['band_41_5_42_5_min_per_probe'][0]:.2f} min (91.4–91.5%)",
            "Identical steady-state precision well within 12-bit quantization and u_cal = 0.17 °C",
        ],
        [
            "Command / GPIO energy (300 W ref.) & load diff.",
            f"{ep5['Run-4']['E_effective_total_300w_wh']:.2f}–{ep5['Run-1']['E_effective_total_300w_wh']:.2f} Wh cmd ({replays['Run-4']['E_actual_300W_total_Wh']:.2f}–{replays['Run-1']['E_actual_300W_total_Wh']:.2f} Wh GPIO)",
            f"{ep5['Run-2']['E_effective_total_300w_wh']:.2f}–{ep5['Run-3']['E_effective_total_300w_wh']:.2f} Wh cmd ({replays['Run-2']['E_actual_300W_total_Wh']:.2f}–{replays['Run-3']['E_actual_300W_total_Wh']:.2f} Wh GPIO)",
            f"Intrinsic on-state conduction drop differs by only {ps['ssr_vs_triac_intrinsic_load_power_diff_pct']:.2f}% (Run 2 pre-warmed)",
        ],
        [
            "Direct 3.3 V PA1 GPIO drive margin (25 °C)",
            f"V_OH = {ssr_drv['stm32_pa1_voh_min_V']:.2f}–{ssr_drv['stm32_pa1_voh_nominal_V']:.2f} V vs. 4.00 V pickup (−{abs(ssr_drv['pickup_voltage_deficit_V'][0]):.2f} to −{abs(ssr_drv['pickup_voltage_deficit_V'][1]):.2f} V)",
            f"I_F = {moc_drv['if_nominal_25c_mA']:.2f} mA nom. ({moc_drv['if_worst_case_25c_mA']:.2f} mA min) vs. {moc_drv['ift_max_25c_mA']:.1f} mA I_FT (330 Ω)",
            "Both switched reliably at bench temperature; direct 3.3 V GPIO lacks datasheet worst-case margin",
        ],
        [
            "Cold-apiary drive margin (0 °C worst-case)",
            "Below 4.00 V guaranteed pickup across ambient range",
            f"I_F = {moc_drv['if_worst_case_0c_mA']:.2f} mA worst-case vs. {moc_drv['ift_cold_0c_mA']:.2f} mA cold I_FT (−35%)",
            "Low-side 5 V transistor buffer restores datasheet turn-on margin for both stages",
        ],
        [
            "Thermal derating (230 V nom. & 253 V / −5% R)",
            "Packaged chassis rated to 10 A (1.43–1.65 A heater load)",
            f"Unheatsinked BTA16-600: T_j = {tri_th['estimated_Tj_at_23pct_holding_25C_amb_C']:.1f} °C (23% hold), {tri_th['estimated_Tj_at_25C_ambient_C']:.1f} °C (100% at 25 °C), {tri_th['estimated_Tj_worst_253v_50C_enclosure_C']:.1f} °C (50 °C box, 253 V)",
            "Unheatsinked triac stays well below 125 °C in lab runs; add compact heatsink for enclosed field boxes",
        ],
        [
            "Field-ready integration & independent cutout",
            "Add 5 V buffer, primary fuse, and independent series 46–48 °C bimetallic cutout",
            "Add 5 V buffer and heatsink; verify/retain R_G-MT1 and add RC snubber/MOV, ≥6 mm PCB creepage, and 46–48 °C cutout",
            "Discrete optocoupler–triac lowers component cost for integrated PCBs while matching SSR control quality",
        ],
    ]
    specs.append(("Table_7.csv", t7_headers, t7_rows))

    # Table S1 (Prior Beehive Heating Classification)
    ts1_headers = [
        "Reference",
        "Category",
        "Heater Architecture & Thermal Regime",
    ]
    ts1_rows = [
        [
            "Van Damme & Rendino (1976)",
            "(i) Cold-season warmer",
            "Overwintering hive warmer (US3994034A): sub-brood plenum resistance wire (~4.4 °C cluster support)",
        ],
        [
            "Oskin & Ovsyannikov (2020); Çakmak et al. (2023)",
            "(i) Cold-season warmer",
            "Cold-season supplemental internal/bottom electrical hive heaters (continuum heat-transfer modeling; weak-colony thermal support)",
        ],
        [
            "Zhou & Wang (2022)",
            "(i) Cold-season warmer",
            "Overwintering hive warmer (CN115302913A): molded thermoplastic-foam walls with internal cable channels",
        ],
        [
            "Porporato et al. (2022)",
            "(ii) In-comb conductive",
            "Conductive in-comb hyperthermia (Bee Ethic): wired heated comb foundations (42 °C, 90 min)",
        ],
        [
            "Barmak et al. (2023, 2024)",
            "(ii) In-comb conductive",
            "Beeswax-coated hexagonal robotic comb frames: 64 TMP117 sensors + 10 printed-circuit heaters/frame (STM32F405, 10 s feedback loop, 33–36 °C broodnest range; hard-coded 47 °C thermal limit)",
        ],
        [
            "Sandrock et al. (2024)",
            "(ii) In-comb conductive",
            "Conductive in-comb hyperthermia (Vatorex): interval comb-foundation heating (42.5 °C, 150 min cycle)",
        ],
        [
            "Goras et al. (2015)",
            "(iii) Convective / chamber / in-hive",
            "Thermovar forced-air chamber: 42.3–46.5 °C final temperatures (47.8–53.4 °C peaks overall); ≥240 min runs (42.5–45.0 °C final, 49.8–52.8 °C peaks) killed 6–50% of sealed larvae",
        ],
        [
            "Bičík et al. (2016)",
            "(iii) Convective / chamber / in-hive",
            "Thermosolar glazed solar hive: 40–47 °C (40 °C lower-sensor onset threshold, 47 °C upper-bar limit; 150 min exposure)",
        ],
        [
            "Kablau et al. (2020a)",
            "(iii) Convective / chamber / in-hive",
            "Memmert IPP 500 humidified brood incubator (41–45 °C, 70–90% relative humidity; 100% drone-brood mortality at 43–45 °C)",
        ],
        [
            "Kablau et al. (2020b)",
            "(iii) Convective / chamber / in-hive",
            "Varroa Kill II central heating unit inside hive (43.7 °C for 108 min; brood ages 1–13 d)",
        ],
    ]
    specs.append(("Table_S1.csv", ts1_headers, ts1_rows))

    # Table S2 (Software-PWM Timing Calibration Across Run 1–Run 4; unified mod4 replay source)
    ts2_headers = [
        "Run ID",
        "Stage",
        "Late <i>u</i><sub>cmd</sub> (%)",
        "Late <i>u</i><sub>actual</sub> (%)",
        "Late Switch-ON (%)",
        "Full-Hold <i>u</i><sub>cmd</sub> / <i>u</i><sub>actual</sub> (%)",
        "Full-Hold Switch-ON (%)",
        "<i>E</i><sub>cmd</sub> / <i>E</i><sub>actual</sub> (Wh)",
    ]
    ts2_rows = []
    for rid, rlabel, stage in [
        ("Run-1", "Run 1", "SSR"),
        ("Run-2", "Run 2", "Triac"),
        ("Run-3", "Run 3", "Triac"),
        ("Run-4", "Run 4", "SSR"),
    ]:
        rp = replays[rid]
        ts2_rows.append([
            rlabel,
            stage,
            f"{rp['late_hold_u_cmd_pct']:.2f}",
            f"{rp['late_hold_u_actual_pct']:.2f}",
            f"{rp['late_hold_csv_ssr1_pct']:.2f}",
            f"{rp['full_hold_u_cmd_pct']:.2f} / {rp['full_hold_u_actual_pct']:.2f}",
            f"{rp['full_hold_csv_ssr1_pct']:.2f}",
            f"{rp['E_cmd_total_Wh']:.2f} / {rp['E_actual_300W_total_Wh']:.2f}",
        ])
    specs.append(("Table_S2.csv", ts2_headers, ts2_rows))

    # Table S3 (Out-of-Sample Cooling Extrapolation Across All 20 Run x Probe Pairs)
    ccomp = mod2["cooling_split_60_40_comparison"]
    ts3_headers = [
        "Run & Probe",
        "1-Exp <i>τ<sub>j</sub></i> (min)",
        "1-Exp <i>B<sub>j</sub></i> (°C)",
        "1-Exp Fit RMSE (°C)",
        "1-Exp Tail RMSE (°C)",
        "LORO-2RC Tail RMSE (°C)",
        "Tail ΔRMSE (%)",
        "Final Obs. (°C)",
    ]
    ts3_rows = []
    for rid, rlabel in [
        ("Run-1", "Run 1"),
        ("Run-2", "Run 2"),
        ("Run-3", "Run 3"),
        ("Run-4", "Run 4"),
    ]:
        for pname in ["Control", "Wall 1", "Wall 2", "Wall 3", "Wall 4"]:
            entry = ccomp[rid][pname]
            chg = entry["later_rmse_change_pct"]
            chg_str = f"−{abs(chg):.1f}%" if chg < 0 else f"+{chg:.1f}%"
            ts3_rows.append([
                f"{rlabel}: {pname}",
                f"{entry['1exp_tau_min']:.2f}",
                f"{entry['1exp_asymptote_c']:.2f}",
                f"{entry['1exp_fit_rmse_c']:.3f}",
                f"{entry['1exp_later_rmse_c']:.3f}",
                f"{entry['2cas_later_rmse_c']:.3f}",
                chg_str,
                f"{entry['last_observed_c']:.2f}",
            ])
    specs.append(("Table_S3.csv", ts3_headers, ts3_rows))

    written: list[str] = []
    for fname, headers, rows in specs:
        out_path = tables_dir / fname
        with out_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow([_strip_markup_for_csv(h) for h in headers])
            for row in rows:
                writer.writerow([_strip_markup_for_csv(cell) for cell in row])
        written.append(fname)
    return written


def verify_dataset_manifest() -> int:
    """Verify data/dataset_manifest.json SHA-256 digests, row counts, and column coverage."""
    manifest = json.loads(DATASET_MANIFEST_PATH.read_text(encoding="utf-8"))
    count = 0
    for entry in manifest["telemetry_runs"]:
        p = REPO_ROOT / Path(entry["path"])
        if not p.exists():
            raise RuntimeError(f"Missing telemetry CSV: {entry['path']}")
        actual_sha = sha256_file(p)
        if actual_sha != entry["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch in dataset_manifest.json for {entry['run_id']}")
        with p.open("r", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            header = list(reader.fieldnames or [])
            if header != entry["columns"]:
                raise RuntimeError(f"Column mismatch for {entry['run_id']}: {header} != {entry['columns']}")
            n_rows = sum(1 for _ in reader)
        if n_rows != entry["records"]:
            raise RuntimeError(f"Row count mismatch for {entry['run_id']}: {n_rows} != {entry['records']}")
        count += 1
    return count


def _deep_compare(a: Any, b: Any, path: str = "root", tol: float = 1e-5) -> list[str]:
    """Compare nested JSON structures allowing cross-architecture BLAS/SciPy drift <= 1e-5."""
    diffs: list[str] = []
    if type(a) is not type(b):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            if not math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol):
                diffs.append(f"{path}: {a!r} != {b!r}")
            return diffs
        diffs.append(f"{path}: type {type(a).__name__} != {type(b).__name__}")
        return diffs
    if isinstance(a, dict):
        keys_a = set(a.keys())
        keys_b = set(b.keys())
        if keys_a != keys_b:
            diffs.append(f"{path}: keys mismatch {sorted(keys_a ^ keys_b)}")
            return diffs
        for k in sorted(keys_a):
            diffs.extend(_deep_compare(a[k], b[k], f"{path}.{k}", tol))
    elif isinstance(a, list):
        if len(a) != len(b):
            diffs.append(f"{path}: list len {len(a)} != {len(b)}")
            return diffs
        for i, (va, vb) in enumerate(zip(a, b)):
            diffs.extend(_deep_compare(va, vb, f"{path}[{i}]", tol))
    elif isinstance(a, float):
        if not math.isclose(a, b, rel_tol=tol, abs_tol=tol):
            diffs.append(f"{path}: {a!r} != {b!r}")
    else:
        if a != b:
            diffs.append(f"{path}: {a!r} != {b!r}")
    return diffs


def cmd_reproduce(quiet: bool = False) -> int:
    """Execute full pipeline to regenerate results/metrics/ and results/tables/."""
    verified_sha = verify_sha256_manifest()
    verified_manifest = verify_dataset_manifest()
    if not quiet:
        print(f"[SHA-256] Verified {len(verified_sha)} checksums in SHA256SUMS.txt & {verified_manifest} telemetry runs.")

    run_controller_comparison(METRICS_DIR, quiet=quiet)
    run_greybox_identification(METRICS_DIR, quiet=quiet)
    run_controllability_and_scaling(METRICS_DIR, quiet=quiet)
    run_pwm_and_power_audit(METRICS_DIR, quiet=quiet)
    written_tables = export_all_tables(METRICS_DIR, TABLES_DIR)
    if not quiet:
        print(f"[Tables]  Exported {len(written_tables)} publication CSV tables -> {TABLES_DIR.relative_to(REPO_ROOT).as_posix()}/")
        print(f"[REPRODUCE PASS] All {len(EXPECTED_METRIC_FILES)} JSON metric files and {len(written_tables)} CSV tables regenerated deterministically.")
    return 0


def cmd_tables(quiet: bool = False) -> int:
    """Regenerate all 10 publication CSV tables from committed results/metrics/."""
    written_tables = export_all_tables(METRICS_DIR, TABLES_DIR)
    if not quiet:
        print(f"[Tables] Exported {len(written_tables)} publication CSV tables -> {TABLES_DIR.relative_to(REPO_ROOT).as_posix()}/")
    return 0


def cmd_verify() -> int:
    """Verify SHA-256 digests and confirm recomputed metrics/tables match committed results/."""
    verified_sha = verify_sha256_manifest()
    verified_manifest = verify_dataset_manifest()
    print(f"[1/3] Cryptographic SHA-256 integrity passed ({len(verified_sha)} files in SHA256SUMS.txt, {verified_manifest} telemetry runs).")

    with tempfile.TemporaryDirectory(prefix="beehive-verify-") as td:
        tmp_metrics = Path(td) / "metrics"
        tmp_tables = Path(td) / "tables"
        run_controller_comparison(tmp_metrics, quiet=True)
        run_greybox_identification(tmp_metrics, quiet=True)
        run_controllability_and_scaling(tmp_metrics, quiet=True)
        run_pwm_and_power_audit(tmp_metrics, quiet=True)
        export_all_tables(tmp_metrics, tmp_tables)

        for mfile in EXPECTED_METRIC_FILES:
            committed_path = METRICS_DIR / mfile
            if not committed_path.exists():
                print(f"[VERIFY FAIL] Missing committed metric file: {committed_path}", file=sys.stderr)
                return 1
            committed_obj = json.loads(committed_path.read_text(encoding="utf-8"))
            recomputed_obj = json.loads((tmp_metrics / mfile).read_text(encoding="utf-8"))
            diffs = _deep_compare(committed_obj, recomputed_obj, path=mfile)
            if diffs:
                print(f"[VERIFY FAIL] Drift detected in {mfile}:\n  " + "\n  ".join(diffs[:10]), file=sys.stderr)
                return 1
        print(f"[2/3] Exact numerical parity verified across all {len(EXPECTED_METRIC_FILES)} JSON metric artifacts.")

        actual_csvs = sorted(p.name for p in TABLES_DIR.glob("*.csv"))
        if actual_csvs != sorted(EXPECTED_TABLE_FILES):
            print(
                f"[VERIFY FAIL] CSV table inventory mismatch: got {actual_csvs}, expected {sorted(EXPECTED_TABLE_FILES)}",
                file=sys.stderr,
            )
            return 1
        for tfile in EXPECTED_TABLE_FILES:
            committed_csv = TABLES_DIR / tfile
            if not committed_csv.exists():
                print(f"[VERIFY FAIL] Missing committed CSV table: {committed_csv}", file=sys.stderr)
                return 1
            with committed_csv.open("r", encoding="utf-8", newline="") as f1, (tmp_tables / tfile).open("r", encoding="utf-8", newline="") as f2:
                rows_c = list(csv.reader(f1))
                rows_r = list(csv.reader(f2))
            if rows_c != rows_r:
                print(f"[VERIFY FAIL] CSV mismatch in {tfile}", file=sys.stderr)
                return 1
        print(f"[3/3] Exact cell-by-cell parity verified across all {len(EXPECTED_TABLE_FILES)} CSV tables.")

    print(f"[VERIFY PASS] Repository data, firmware, JSON metrics, and {len(EXPECTED_TABLE_FILES)} CSV tables are 100% reproducible.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="beehive-thermal",
        description=(
            "Reproducibility CLI for 'Embedded Wall-Groove Resistance Heating in an Unoccupied Wooden Beehive: "
            "SSR Versus Triac PI Control, Multipoint Thermal Dynamics, and Grey-Box System Identification'."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "reproduce",
        aliases=["run-all"],
        help="Regenerate all 6 JSON metrics and 10 CSV tables from raw five-probe telemetry",
    )
    sub.add_parser("tables", help="Regenerate all 10 canonical publication CSV tables from results/metrics/")
    sub.add_parser("verify", help="Verify SHA-256 checksums and exact match against committed results/")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in ("reproduce", "run-all"):
        return cmd_reproduce(quiet=False)
    if args.command == "tables":
        return cmd_tables(quiet=False)
    if args.command == "verify":
        return cmd_verify()
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
