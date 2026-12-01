#!/usr/bin/env python3
"""Multi-architecture hardware telemetry, GUM metrology, quantization, and supplementary audit.

Evaluates unmodified raw five-probe DS18B20 CSV telemetry across the six
two-hour 42.0 C Varroa hyperthermia runs:
  - BB-050: 5x DS18B20, SSR, on-off hysteresis +-0.50 C
  - BB-025: 5x DS18B20, SSR, on-off hysteresis +-0.25 C
  - Run-1:  5x DS18B20, SSR, conditional-integration PI (42.0 C)
  - Run-2:  5x DS18B20, Triac, conditional-integration PI (42.0 C)
  - Run-3:  5x DS18B20, Triac, conditional-integration PI (42.0 C)
  - Run-4:  5x DS18B20, SSR, conditional-integration PI (42.0 C)

Computes both C-truncated CSV values and bijectively restored exact 12-bit DS18B20 register
values (raw / 16.0), JCGM 100:2008 (GUM) uncertainty budgets, 3-way spatio-temporal MSE
decompositions, multi-band residences, and enclosure energy metrics.
"""

from __future__ import annotations

import csv
from decimal import Decimal, ROUND_HALF_UP
import json
import math
from pathlib import Path
import struct
from typing import Any
import numpy as np

from beehive_thermal.paths import METRICS_DIR, REPO_ROOT, TELEMETRY_FILES, sha256_file

PROBE_NAMES = ["Control", "Wall 1", "Wall 2", "Wall 3", "Wall 4"]


def round_half_up(x: float, ndigits: int) -> float:
    """Single-step standard half-up rounding via Decimal (avoids IEEE round-to-even drift)."""
    q = Decimal("1") if ndigits == 0 else Decimal(f"1e-{ndigits}")
    val = Decimal(f"{float(x):.12f}").quantize(q, rounding=ROUND_HALF_UP)
    out = float(val)
    return 0.0 if out == 0.0 else out

# Bijective map from STM32 C integer truncation ((raw * 100) // 16) % 100 -> remainder r in 0..15
FRAC_TO_REM = {((r * 100) // 16): r for r in range(16)}
assert len(FRAC_TO_REM) == 16, "DS18B20 centidegree truncation must be bijective on 0..15"

# Theoretical uniform C truncation bias across the 16 remainders
TRUNC_ERRORS_16 = [(((100 * r) // 16) / 100.0) - (r / 16.0) for r in range(16)]
THEORETICAL_UNIFORM_TRUNC_BIAS_C = sum(TRUNC_ERRORS_16) / 16.0  # -0.00375 C exact

# JCGM 100:2008 (GUM) Type B constants for uncalibrated DS18B20 (+-0.5 C over -10 to +85 C):
# (a) Maxim Integrated DS18B20 datasheet (19-7487, Rev 6, 7/19, p. 2, DC Electrical Characteristics, Note 3):
#     "See typical performance curve in Figure 1. Thermometer Error limits are 3-sigma values."
U_CAL_1SIGMA_C = 0.5 / 3.0
U_DIFF_2PROBE_1SIGMA_C = math.sqrt(2.0) * U_CAL_1SIGMA_C
# (b) Conservative JCGM 100:2008 §4.3.7 Eq. (7) (p. 13) rectangular bound (for limits without a coverage
#     factor, pre-Rev 5 datasheets lacking the 3-sigma clause, or non-zero mean error shown in Rev 6 Fig. 1):
U_CAL_RECT_1SIGMA_C = 0.5 / math.sqrt(3.0)
U_DIFF_2PROBE_RECT_1SIGMA_C = math.sqrt(2.0) * U_CAL_RECT_1SIGMA_C
U_QUANT_12BIT_C = 0.0625 / math.sqrt(12.0)

# Verified as-built enclosure geometry constants
INNER_LENGTH_M = 0.455
INNER_WIDTH_M = 0.385
INNER_HEIGHT_M = 0.260
WALL_THICKNESS_M = 0.025
ACTIVE_CABLE_LENGTH_M = 6.0
NOMINAL_HEATER_POWER_W = 300.0


def recover_raw16(val_trunc: float) -> int:
    """Bijectively invert positive STM32 centidegree truncation to signed 12-bit DS18B20 code."""
    centi = int(round(val_trunc * 100.0))
    deg = centi // 100
    frac = centi % 100
    if frac not in FRAC_TO_REM:
        raise ValueError(f"Value {val_trunc} (frac={frac}) is not a valid C-truncated DS18B20 code")
    return deg * 16 + FRAC_TO_REM[frac]


def load_5ch_csv(path: Path) -> list[dict[str, Any]]:
    """Load a 5-probe DS18B20 telemetry CSV and restore exact 12-bit register values."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for r in reader:
            t = float(r["timestamp"])
            s = [float(r[f"sensor{k}"]) for k in range(1, 6)]
            raw16 = [recover_raw16(v) for v in s]
            s_exact = [rv / 16.0 for rv in raw16]
            ssr = int(r["ssr"]) if r.get("ssr", "") != "" else None
            state = r.get("state", "").strip()
            pid = float(r["pid_output"]) if r.get("pid_output", "") not in ("", None) else None
            rows.append({
                "t": t,
                "s": s,
                "raw16": raw16,
                "s_exact": s_exact,
                "ssr": ssr,
                "state": state,
                "pid": pid,
                "raw_dict": r,
            })
    for i in range(len(rows) - 1):
        dt = rows[i + 1]["t"] - rows[i]["t"]
        if dt <= 0:
            raise ValueError(f"Non-positive dt={dt} at index {i} in {path}")
    return rows


def left_weights(rows: list[dict[str, Any]]) -> list[float]:
    n = len(rows)
    w = [0.0] * n
    for i in range(n - 1):
        w[i] = rows[i + 1]["t"] - rows[i]["t"]
    return w


def weighted_mean_std(vals: list[float], weights: list[float]) -> tuple[float | None, float | None]:
    total_w = sum(weights)
    if total_w <= 0:
        return None, None
    mu = sum(v * w for v, w in zip(vals, weights)) / total_w
    var = sum(w * (v - mu) ** 2 for v, w in zip(vals, weights)) / total_w
    return mu, math.sqrt(max(0.0, var))


def interp_crossing_time(rows: list[dict[str, Any]], thresh: float, key: str = "s") -> float | None:
    for i in range(len(rows) - 1):
        v0 = rows[i][key][0]
        v1 = rows[i + 1][key][0]
        if v0 >= thresh:
            return rows[i]["t"]
        if v0 <= thresh <= v1 and v1 > v0:
            frac = (thresh - v0) / (v1 - v0)
            return rows[i]["t"] + frac * (rows[i + 1]["t"] - rows[i]["t"])
    return None


def compute_3way_mse_decomposition(
    means_5: list[float], stds_5: list[float], target_c: float = 42.0
) -> dict[str, Any]:
    off_sq = [(m - target_c) ** 2 for m in means_5]
    var_t = [sd ** 2 for sd in stds_5]
    mse_per_probe = [o + v for o, v in zip(off_sq, var_t)]
    total_mse_sum = sum(mse_per_probe)
    mse_5_mean = total_mse_sum / 5.0

    mu_bar = sum(means_5) / 5.0
    global_deficit_sq = (mu_bar - target_c) ** 2
    pure_inter_probe_var = sum((m - mu_bar) ** 2 for m in means_5) / 5.0
    intra_probe_temp_var = sum(var_t) / 5.0
    assert abs((global_deficit_sq + pure_inter_probe_var + intra_probe_temp_var) - mse_5_mean) < 1e-10

    per_probe_shares = [100.0 * o / m if m > 0 else 0.0 for o, m in zip(off_sq, mse_per_probe)]
    pooled_offset_pct = 100.0 * sum(off_sq) / total_mse_sum if total_mse_sum > 0 else 0.0

    return {
        "target_c": target_c,
        "spatial_grand_mean_c": round(mu_bar, 4),
        "mse_5probe_mean_c2": round(mse_5_mean, 4),
        "pooled_offset_share_pct": round(pooled_offset_pct, 4),
        "global_mean_target_deficit_share_pct": round(100.0 * global_deficit_sq / mse_5_mean, 3),
        "pure_inter_probe_spatial_var_share_pct": round(100.0 * pure_inter_probe_var / mse_5_mean, 3),
        "intra_probe_temporal_var_share_pct": round(100.0 * intra_probe_temp_var / mse_5_mean, 4),
        "per_probe_offset_shares_pct": {
            PROBE_NAMES[j]: round(per_probe_shares[j], 3) for j in range(5)
        },
        "unweighted_mean_of_probe_offset_shares_pct": round(sum(per_probe_shares) / 5.0, 3),
    }


def compute_band_metrics(
    hold_rows: list[dict[str, Any]], w_hold: list[float], lo: float, hi: float, key: str = "s"
) -> dict[str, Any] | None:
    w_tot_s = sum(w_hold[:-1]) if len(w_hold) >= 2 else 0.0
    if w_tot_s <= 0:
        return None
    per_probe_min = []
    per_probe_pct = []
    for ch in range(5):
        dur_s = sum(w_hold[i] for i in range(len(hold_rows) - 1) if lo <= hold_rows[i][key][ch] <= hi)
        per_probe_min.append(round(dur_s / 60.0, 2))
        per_probe_pct.append(round(100.0 * dur_s / w_tot_s, 2))
    sim_s = sum(
        w_hold[i]
        for i in range(len(hold_rows) - 1)
        if all(lo <= hold_rows[i][key][ch] <= hi for ch in range(5))
    )
    contig_s = 0.0
    cur = 0.0
    for i in range(len(hold_rows) - 1):
        if lo <= hold_rows[i][key][0] <= hi:
            cur += w_hold[i]
            if cur > contig_s:
                contig_s = cur
        else:
            cur = 0.0
    return {
        "band_c": [lo, hi],
        "per_probe_min": per_probe_min,
        "per_probe_pct": per_probe_pct,
        "simultaneous_5probe_min": round(sim_s / 60.0, 2),
        "ctrl_longest_contiguous_min": round(contig_s / 60.0, 2),
    }


def analyze_fixed_setpoint_run(
    run_id: str,
    label: str,
    controller_type: str,
    switch_stage: str,
    path: Path,
    has_pid: bool = True,
) -> dict[str, Any]:
    rows = load_5ch_csv(path)
    n = len(rows)
    w_all = left_weights(rows)
    total_min = sum(w_all) / 60.0

    hold_indices = [i for i, r in enumerate(rows) if r["state"] == "HOLDING"]
    heat_indices = [i for i, r in enumerate(rows) if r["state"] == "HEATING"]

    t0 = rows[0]["t"]
    init_ctrl = rows[0]["s"][0]
    init_ctrl_exact = rows[0]["s_exact"][0]
    first_ge42_idx = next((i for i, r in enumerate(rows) if r["s"][0] >= 42.0), None)
    first_hold_min = (rows[hold_indices[0]]["t"] - t0) / 60.0 if hold_indices else (
        (rows[first_ge42_idx]["t"] - t0) / 60.0 if first_ge42_idx is not None else None
    )

    overall_ctrl = [r["s"][0] for r in rows]
    overall_ctrl_ex = [r["s_exact"][0] for r in rows]
    max_idx_overall = int(np.argmax(overall_ctrl_ex))
    min_idx_overall = int(np.argmin(overall_ctrl_ex))
    overall_max_ctrl_c = overall_ctrl[max_idx_overall]
    overall_max_ctrl_exact_c = overall_ctrl_ex[max_idx_overall]
    overall_max_ctrl_time_min = (rows[max_idx_overall]["t"] - t0) / 60.0
    overall_min_ctrl_c = overall_ctrl[min_idx_overall]
    overall_min_ctrl_exact_c = overall_ctrl_ex[min_idx_overall]

    hold_rows = [rows[i] for i in hold_indices]
    w_hold = left_weights(hold_rows) if len(hold_rows) >= 2 else [0.0] * len(hold_rows)
    hold_span_min = sum(w_hold) / 60.0 if len(hold_rows) >= 2 else 0.0
    w_hold_contiguous = [w_all[i] for i in hold_indices]
    hold_span_contiguous_min = sum(w_hold_contiguous) / 60.0 if hold_indices else 0.0

    hold_ctrl = [r["s"][0] for r in hold_rows]
    hold_ctrl_ex = [r["s_exact"][0] for r in hold_rows]
    ctrl_max_hold = max(hold_ctrl) if hold_ctrl else None
    ctrl_min_hold = min(hold_ctrl) if hold_ctrl else None
    ctrl_max_hold_ex = max(hold_ctrl_ex) if hold_ctrl_ex else None
    ctrl_min_hold_ex = min(hold_ctrl_ex) if hold_ctrl_ex else None

    overshoot_c = (ctrl_max_hold - 42.0) if ctrl_max_hold is not None else None
    undershoot_c = (42.0 - ctrl_min_hold) if ctrl_min_hold is not None else None
    overshoot_ex_c = (ctrl_max_hold_ex - 42.0) if ctrl_max_hold_ex is not None else None
    undershoot_ex_c = (42.0 - ctrl_min_hold_ex) if ctrl_min_hold_ex is not None else None

    t10_thresh = init_ctrl + 0.1 * (42.0 - init_ctrl)
    t90_thresh = init_ctrl + 0.9 * (42.0 - init_ctrl)
    t10 = next((r["t"] for r in rows if r["s"][0] >= t10_thresh), None)
    t90 = next((r["t"] for r in rows if r["s"][0] >= t90_thresh), None)
    rise_10_90_min = ((t90 - t10) / 60.0) if (t10 is not None and t90 is not None) else None
    t10_i = interp_crossing_time(rows, t10_thresh, "s")
    t90_i = interp_crossing_time(rows, t90_thresh, "s")
    rise_10_90_interp_min = ((t90_i - t10_i) / 60.0) if (t10_i is not None and t90_i is not None) else None

    settling_05_min = None
    settling_rem_hold_min = 0.0
    if hold_rows:
        for idx in range(len(hold_rows)):
            if all(41.5 <= hr["s"][0] <= 42.5 for hr in hold_rows[idx:]):
                settling_05_min = (hold_rows[idx]["t"] - t0) / 60.0
                settling_rem_hold_min = (hold_rows[-1]["t"] - hold_rows[idx]["t"]) / 60.0
                break

    late_means: list[float] = []
    late_stds: list[float] = []
    late_means_ex: list[float] = []
    late_stds_ex: list[float] = []
    late_range_all_mean = None
    late_range_all_mean_ex = None
    late_range_1to4_mean = None
    late_mse_offset_pct = None
    late_ssr_duty_pct = None
    late_pid_mean_pct = None
    mse_3way_trunc = None
    mse_3way_exact = None
    quant_occupancy = None
    trunc_bias_tw_per_probe = None

    if len(hold_rows) >= 10 and hold_span_min >= 15.0:
        t_hold_end = hold_rows[-1]["t"]
        late_rows = [r for r in hold_rows if r["t"] >= t_hold_end - 900.0]
        w_late = left_weights(late_rows)
        trunc_bias_tw_per_probe = {}
        quant_occupancy = {}
        for ch in range(5):
            mu, sd = weighted_mean_std([r["s"][ch] for r in late_rows], w_late)
            mu_ex, sd_ex = weighted_mean_std([r["s_exact"][ch] for r in late_rows], w_late)
            assert mu is not None and sd is not None and mu_ex is not None and sd_ex is not None
            late_means.append(mu)
            late_stds.append(sd)
            late_means_ex.append(mu_ex)
            late_stds_ex.append(sd_ex)
            bias_tw, _ = weighted_mean_std([r["s"][ch] - r["s_exact"][ch] for r in late_rows], w_late)
            assert bias_tw is not None
            trunc_bias_tw_per_probe[PROBE_NAMES[ch]] = round(bias_tw, 6)

            raw_arr = np.array([r["raw16"][ch] for r in late_rows], dtype=int)
            codes, counts = np.unique(raw_arr, return_counts=True)
            dom_idx = int(np.argmax(counts))
            quant_occupancy[PROBE_NAMES[ch]] = {
                "n_samples": len(late_rows),
                "distinct_codes": int(len(codes)),
                "codes_exact_c": [round(float(c / 16.0), 4) for c in codes],
                "counts": [int(c) for c in counts],
                "dominant_code_exact_c": round(float(codes[dom_idx] / 16.0), 4),
                "max_code_share_pct": round(100.0 * float(counts[dom_idx]) / len(late_rows), 2),
                "sample_mean_trunc_bias_c": round(
                    float(np.mean([r["s"][ch] - r["s_exact"][ch] for r in late_rows])), 6
                ),
                "time_weighted_trunc_bias_c": round(bias_tw, 6),
            }

        ranges_all = [max(r["s"]) - min(r["s"]) for r in late_rows]
        ranges_all_ex = [max(r["s_exact"]) - min(r["s_exact"]) for r in late_rows]
        ranges_1to4 = [max(r["s"][:4]) - min(r["s"][:4]) for r in late_rows]
        late_range_all_mean, _ = weighted_mean_std(ranges_all, w_late)
        late_range_all_mean_ex, _ = weighted_mean_std(ranges_all_ex, w_late)
        late_range_1to4_mean, _ = weighted_mean_std(ranges_1to4, w_late)

        mse_3way_trunc = compute_3way_mse_decomposition(late_means, late_stds, 42.0)
        mse_3way_exact = compute_3way_mse_decomposition(late_means_ex, late_stds_ex, 42.0)
        late_mse_offset_pct = mse_3way_trunc["pooled_offset_share_pct"]

        late_ssr_duty_pct, _ = weighted_mean_std([100.0 * r["ssr"] for r in late_rows], w_late)
        if has_pid:
            late_pid_mean_pct, _ = weighted_mean_std([r["pid"] for r in late_rows], w_late)

    b_415_425 = compute_band_metrics(hold_rows, w_hold, 41.5, 42.5, "s") if len(hold_rows) >= 2 else None
    b_405_415 = compute_band_metrics(hold_rows, w_hold, 40.5, 41.5, "s") if len(hold_rows) >= 2 else None
    b_400_425 = compute_band_metrics(hold_rows, w_hold, 40.0, 42.5, "s") if len(hold_rows) >= 2 else None
    b_320_335 = compute_band_metrics(hold_rows, w_hold, 32.0, 33.5, "s") if len(hold_rows) >= 2 else None
    b_lt_400 = compute_band_metrics(hold_rows, w_hold, -100.0, 39.9999, "s") if len(hold_rows) >= 2 else None

    band_min_per_probe = b_415_425["per_probe_min"] if b_415_425 else None
    sim_band_min = b_415_425["simultaneous_5probe_min"] if b_415_425 else 0.0
    max_uninterrupted_ctrl_min = b_415_425["ctrl_longest_contiguous_min"] if b_415_425 else 0.0

    settling_right_censored = bool(
        settling_05_min is not None
        and settling_rem_hold_min < 5.0
        and max_uninterrupted_ctrl_min < 10.0
    )

    ssr_transitions_hold = 0
    ssr_duty_hold_strict_pct = None
    ssr_duty_hold_contig_pct = None
    pid_duty_hold_strict_pct = None
    pid_duty_hold_contig_pct = None
    if len(hold_rows) >= 2:
        for i in range(len(hold_rows) - 1):
            if hold_rows[i]["ssr"] != hold_rows[i + 1]["ssr"]:
                ssr_transitions_hold += 1
        ssr_duty_hold_strict_pct, _ = weighted_mean_std([100.0 * r["ssr"] for r in hold_rows], w_hold)
        ssr_duty_hold_contig_pct, _ = weighted_mean_std([100.0 * r["ssr"] for r in hold_rows], w_hold_contiguous)
        if has_pid:
            pid_duty_hold_strict_pct, _ = weighted_mean_std([r["pid"] for r in hold_rows], w_hold)
            pid_duty_hold_contig_pct, _ = weighted_mean_std([r["pid"] for r in hold_rows], w_hold_contiguous)

    v_eff = [(r["pid"] / 100.0) if has_pid else float(r["ssr"]) for r in rows]
    h_ssr_h = sum((rows[i]["ssr"] * w_all[i]) / 3600.0 for i in range(n - 1))
    e_ssr_300w_wh = 300.0 * h_ssr_h
    h_cmd_h = sum((v_eff[i] * w_all[i]) / 3600.0 for i in range(n - 1)) if has_pid else None
    e_cmd_300w_wh = 300.0 * h_cmd_h if h_cmd_h is not None else None

    h_eff_total_h = sum((v_eff[i] * w_all[i]) / 3600.0 for i in range(n - 1))
    h_heat_contig_h = sum((v_eff[i] * w_all[i]) / 3600.0 for i in heat_indices if i < n - 1)
    h_hold_contig_h = sum((v_eff[i] * w_all[i]) / 3600.0 for i in hold_indices if i < n - 1)
    h_hold_strict_h = (
        sum((v_eff[hold_indices[k]] * w_hold[k]) / 3600.0 for k in range(len(hold_indices) - 1))
        if len(hold_indices) >= 2
        else 0.0
    )

    dts = w_all[:-1]
    mean_dt_s = sum(dts) / len(dts) if dts else None
    max_dt_s = max(dts) if dts else None
    gaps_gt_5s = sum(1 for dt in dts if dt > 5.0)

    min_range_hold = min((max(r["s"]) - min(r["s"]) for r in hold_rows), default=None)
    max_range_hold = max((max(r["s"]) - min(r["s"]) for r in hold_rows), default=None)

    gum_combined_c = (
        [
            round(math.sqrt(U_CAL_1SIGMA_C ** 2 + U_QUANT_12BIT_C ** 2 + (sd_ex ** 2)), 3)
            for sd_ex in late_stds_ex
        ]
        if late_stds_ex
        else None
    )
    gum_combined_rect_c = (
        [
            round(math.sqrt(U_CAL_RECT_1SIGMA_C ** 2 + U_QUANT_12BIT_C ** 2 + (sd_ex ** 2)), 3)
            for sd_ex in late_stds_ex
        ]
        if late_stds_ex
        else None
    )

    return {
        "run_id": run_id,
        "label": label,
        "controller_type": controller_type,
        "switch_stage": switch_stage,
        "source_csv": path.relative_to(REPO_ROOT).as_posix(),
        "sha256": sha256_file(path),
        "records": n,
        "epoch_start_s": round(rows[0]["t"], 3),
        "epoch_end_s": round(rows[-1]["t"], 3),
        "mean_dt_s": round(mean_dt_s, 4) if mean_dt_s else None,
        "max_dt_s": round(max_dt_s, 4) if max_dt_s else None,
        "gaps_gt_5s": gaps_gt_5s,
        "observed_record_min": round(total_min, 2),
        "initial_ctrl_c": init_ctrl,
        "initial_5probe_c": rows[0]["s"],
        "first_ctrl_ge_42_min": round(first_hold_min, 2) if first_hold_min is not None else None,
        "rise_10_90_min": round(rise_10_90_min, 2) if rise_10_90_min is not None else None,
        "rise_10_90_interp_min": round(rise_10_90_interp_min, 2) if rise_10_90_interp_min is not None else None,
        "holding_min": round(hold_span_min, 2),
        "settling_05_min": round(settling_05_min, 2) if settling_05_min is not None else None,
        "settling_remaining_hold_min": round(settling_rem_hold_min, 2) if settling_05_min is not None else None,
        "settling_right_censored_artifact": settling_right_censored,
        "overall_max_ctrl_c": overall_max_ctrl_c,
        "overall_max_ctrl_time_min": round(overall_max_ctrl_time_min, 2),
        "overall_min_ctrl_c": overall_min_ctrl_c,
        "ctrl_max_hold_c": ctrl_max_hold,
        "ctrl_min_hold_c": ctrl_min_hold,
        "overshoot_c": round_half_up(overshoot_c, 2) if overshoot_c is not None else None,
        "undershoot_c": round_half_up(undershoot_c, 2) if undershoot_c is not None else None,
        "late_hold_means_c": [round(x, 3) for x in late_means] if late_means else None,
        "late_hold_stds_c": [round(x, 3) for x in late_stds] if late_stds else None,
        "late_range_5probe_c": round(late_range_all_mean, 3) if late_range_all_mean is not None else None,
        "late_range_ctrl_wall1to3_c": round(late_range_1to4_mean, 3) if late_range_1to4_mean is not None else None,
        "min_range_hold_c": round(min_range_hold, 2) if min_range_hold is not None else None,
        "max_range_hold_c": round(max_range_hold, 2) if max_range_hold is not None else None,
        "late_mse_offset_share_pct": round(late_mse_offset_pct, 3) if late_mse_offset_pct is not None else None,
        "band_41_5_42_5_min_per_probe": band_min_per_probe,
        "band_simultaneous_5probe_min": round(sim_band_min, 2),
        "ctrl_longest_uninterrupted_band_min": round(max_uninterrupted_ctrl_min, 2),
        "ssr_sampled_transitions_hold": ssr_transitions_hold,
        "ssr_sampled_duty_hold_pct": round(ssr_duty_hold_strict_pct, 2) if ssr_duty_hold_strict_pct is not None else None,
        "late_ssr_sampled_duty_pct": round(late_ssr_duty_pct, 2) if late_ssr_duty_pct is not None else None,
        "late_pid_cmd_mean_pct": round(late_pid_mean_pct, 2) if late_pid_mean_pct is not None else None,
        "H_cmd_h": round(h_cmd_h, 4) if h_cmd_h is not None else None,
        "E_cmd_300w_wh": round(e_cmd_300w_wh, 2) if e_cmd_300w_wh is not None else None,
        "H_ssr_sampled_h": round(h_ssr_h, 4),
        "E_ssr_sampled_300w_wh": round(e_ssr_300w_wh, 2),
        "end_state": rows[-1]["state"],
        "end_ctrl_c": rows[-1]["s"][0],
        "end_5probe_c": rows[-1]["s"],
        "exact_12bit": {
            "initial_ctrl_exact_c": round(init_ctrl_exact, 4),
            "overall_max_ctrl_exact_c": round(overall_max_ctrl_exact_c, 4),
            "overall_min_ctrl_exact_c": round(overall_min_ctrl_exact_c, 4),
            "ctrl_max_hold_exact_c": round(ctrl_max_hold_ex, 4) if ctrl_max_hold_ex is not None else None,
            "ctrl_min_hold_exact_c": round(ctrl_min_hold_ex, 4) if ctrl_min_hold_ex is not None else None,
            "overshoot_exact_c": round_half_up(overshoot_ex_c, 4) if overshoot_ex_c is not None else None,
            "overshoot_exact_2dec_c": round_half_up(overshoot_ex_c, 2) if overshoot_ex_c is not None else None,
            "undershoot_exact_c": round_half_up(undershoot_ex_c, 4) if undershoot_ex_c is not None else None,
            "undershoot_exact_2dec_c": round_half_up(undershoot_ex_c, 2) if undershoot_ex_c is not None else None,
            "end_ctrl_exact_c": round_half_up(rows[-1]["s_exact"][0], 4),
            "late_hold_means_exact_c": [round_half_up(x, 4) for x in late_means_ex] if late_means_ex else None,
            "late_hold_means_exact_2dec_c": [round_half_up(x, 2) for x in late_means_ex] if late_means_ex else None,
            "late_hold_stds_exact_c": [round_half_up(x, 4) for x in late_stds_ex] if late_stds_ex else None,
            "late_hold_stds_exact_2dec_c": [round_half_up(x, 2) for x in late_stds_ex] if late_stds_ex else None,
            "late_range_5probe_exact_c": round_half_up(late_range_all_mean_ex, 4) if late_range_all_mean_ex is not None else None,
            "late_range_5probe_exact_2dec_c": round_half_up(late_range_all_mean_ex, 2) if late_range_all_mean_ex is not None else None,
            "late_truncation_bias_tw_c": trunc_bias_tw_per_probe,
        },
        "gum_metrology": {
            "u_cal_1sigma_c": round_half_up(U_CAL_1SIGMA_C, 3),
            "u_diff_2probe_1sigma_c": round_half_up(U_DIFF_2PROBE_1SIGMA_C, 3),
            "u_cal_rect_1sigma_c": round_half_up(U_CAL_RECT_1SIGMA_C, 3),
            "u_diff_2probe_rect_1sigma_c": round_half_up(U_DIFF_2PROBE_RECT_1SIGMA_C, 3),
            "u_quant_12bit_c": round_half_up(U_QUANT_12BIT_C, 3),
            "u_combined_per_probe_1sigma_c": gum_combined_c,
            "u_combined_ctrl_1sigma_c": gum_combined_c[0] if gum_combined_c else None,
            "u_combined_per_probe_rect_1sigma_c": gum_combined_rect_c,
            "u_combined_ctrl_rect_1sigma_c": gum_combined_rect_c[0] if gum_combined_rect_c else None,
            "late_hold_means_gum_2dec_c": [round_half_up(x, 2) for x in late_means] if late_means else None,
            "late_hold_stds_gum_2dec_c": [round_half_up(x, 2) for x in late_stds] if late_stds else None,
            "late_range_5probe_gum_2dec_c": round_half_up(late_range_all_mean, 2) if late_range_all_mean is not None else None,
            "quantization_code_occupancy": quant_occupancy,
        },
        "mse_decomposition_3way": {
            "truncated_csv": mse_3way_trunc,
            "exact_12bit": mse_3way_exact,
        } if mse_3way_trunc is not None else None,
        "multi_band_residence": {
            "band_41_5_42_5_controller": b_415_425,
            "band_40_5_41_5_kablau_drone_safe": b_405_415,
            "band_40_0_42_5_broad_hyperthermia": b_400_425,
            "band_32_0_33_5_varroa_reproductive_optimum": b_320_335,
            "below_40_0_sublethal_zone": b_lt_400,
        } if b_415_425 is not None else None,
        "energy_and_hold_duty": {
            "H_effective_total_h": round(h_eff_total_h, 4),
            "E_effective_total_300w_wh": round(300.0 * h_eff_total_h, 2),
            "E_heating_contiguous_300w_wh": round(300.0 * h_heat_contig_h, 2),
            "E_holding_contiguous_300w_wh": round(300.0 * h_hold_contig_h, 2),
            "E_holding_strict_wn0_300w_wh": round(300.0 * h_hold_strict_h, 2),
            "hold_share_contiguous_pct": round(100.0 * h_hold_contig_h / h_eff_total_h, 2) if h_eff_total_h > 0 else 0.0,
            "hold_share_strict_wn0_pct": round(100.0 * h_hold_strict_h / h_eff_total_h, 2) if h_eff_total_h > 0 else 0.0,
            "holding_span_strict_min": round(hold_span_min, 2),
            "holding_span_contiguous_min": round(hold_span_contiguous_min, 2),
            "full_hold_pid_mean_strict_pct": round(pid_duty_hold_strict_pct, 2) if pid_duty_hold_strict_pct is not None else None,
            "full_hold_pid_mean_contiguous_pct": round(pid_duty_hold_contig_pct, 2) if pid_duty_hold_contig_pct is not None else None,
            "full_hold_ssr1_strict_pct": round(ssr_duty_hold_strict_pct, 2) if ssr_duty_hold_strict_pct is not None else None,
            "full_hold_ssr1_contiguous_pct": round(ssr_duty_hold_contig_pct, 2) if ssr_duty_hold_contig_pct is not None else None,
            "late_hold_pid_mean_strict_pct": round(late_pid_mean_pct, 2) if late_pid_mean_pct is not None else None,
            "late_hold_ssr1_strict_pct": round(late_ssr_duty_pct, 2) if late_ssr_duty_pct is not None else None,
        },
    }


def compute_enclosure_geometry_summary(runs_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Verified as-built enclosure geometry and volumetric command-energy metrics."""
    v_air_m3 = INNER_LENGTH_M * INNER_WIDTH_M * INNER_HEIGHT_M
    v_a_l = v_air_m3 * 1000.0  # 45.5455 L
    inner_perimeter_m = 2.0 * (INNER_LENGTH_M + INNER_WIDTH_M)  # 1.6800 m
    a_inner_wall_m2 = inner_perimeter_m * INNER_HEIGHT_M  # 0.4368 m^2
    v_wood_m3 = (
        (INNER_LENGTH_M + 2.0 * WALL_THICKNESS_M)
        * (INNER_WIDTH_M + 2.0 * WALL_THICKNESS_M)
        * INNER_HEIGHT_M
    ) - v_air_m3  # 0.01157 m^3
    c_air_j_k = v_air_m3 * 1.16 * 1005.0  # 53.09 J/K
    c_wall_kj_k = (v_wood_m3 * 500.0 * 1600.0) / 1000.0  # 9.256 -> 9.26 kJ/K
    courses_full_perim = ACTIVE_CABLE_LENGTH_M / inner_perimeter_m  # 3.5714
    four_courses_req_m = 4.0 * inner_perimeter_m  # 6.72 m

    per_run = {}
    for rid in ["BB-050", "BB-025", "Run-1", "Run-2", "Run-3", "Run-4"]:
        e_wh = runs_map[rid]["energy_and_hold_duty"]["E_effective_total_300w_wh"]
        e_mj = e_wh * 0.0036
        per_run[rid] = {
            "E_cmd_wh": round(e_wh, 2),
            "vol_A_wh_per_L": round(e_wh / v_a_l, 2),
            "vol_A_MJ_per_m3": round(e_mj / v_air_m3, 2),
        }
    return {
        "geometry_basis": "Verified as-built inner cavity 455 x 385 x 260 mm, 25 mm Scots pine wall thickness",
        "inner_length_mm": round(INNER_LENGTH_M * 1000.0, 1),
        "inner_width_mm": round(INNER_WIDTH_M * 1000.0, 1),
        "inner_height_mm": round(INNER_HEIGHT_M * 1000.0, 1),
        "wall_thickness_mm": round(WALL_THICKNESS_M * 1000.0, 1),
        "inner_perimeter_m": round(inner_perimeter_m, 4),
        "V_primary_inner_L": round(v_a_l, 4),
        "V_wood_shell_m3": round(v_wood_m3, 5),
        "C_air_J_per_K": round(c_air_j_k, 2),
        "C_wall_kJ_per_K": round(c_wall_kj_k, 2),
        "active_cable_length_300w_m": ACTIVE_CABLE_LENGTH_M,
        "linear_power_density_w_per_m": round(NOMINAL_HEATER_POWER_W / ACTIVE_CABLE_LENGTH_M, 2),
        "grooved_wall_ref_area_m2": round(a_inner_wall_m2, 4),
        "nominal_wall_flux_w_per_m2": round(NOMINAL_HEATER_POWER_W / a_inner_wall_m2, 2),
        "cable_courses_at_full_inner_perimeter": round(courses_full_perim, 2),
        "four_full_courses_required_length_m": round(four_courses_req_m, 2),
        "cable_length_per_course_if_4_courses_m": round(ACTIVE_CABLE_LENGTH_M / 4.0, 2),
        "wall_groove_profile_mm": 7.5,
        "control_probe_nominal_drop_below_lid_mm": 150.0,
        "control_probe_nominal_height_above_floor_mm": round((INNER_HEIGHT_M * 1000.0) - 150.0, 1),
        "per_run_volumetric_energy": per_run,
    }


def run_controller_comparison(
    out_dir: Path | None = None, quiet: bool = False
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run full Module 1 analysis across the six 42.0 C hardware runs."""
    target_dir = out_dir if out_dir is not None else METRICS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    runs_spec = [
        ("BB-050", "BB-050 — On–off ±0.50 °C (SSR)", "On–off (±0.50 °C)", "SSR", TELEMETRY_FILES["BB-050"], False),
        ("BB-025", "BB-025 — On–off ±0.25 °C (SSR)", "On–off (±0.25 °C)", "SSR", TELEMETRY_FILES["BB-025"], False),
        ("Run-1", "Run 1 — Cond. PI 42.0 °C (SSR)", "Cond. PI (Kp=15, Ki=0.10)", "SSR", TELEMETRY_FILES["Run-1"], True),
        ("Run-2", "Run 2 — Cond. PI 42.0 °C (Triac)", "Cond. PI (Kp=15, Ki=0.10)", "Triac", TELEMETRY_FILES["Run-2"], True),
        ("Run-3", "Run 3 — Cond. PI 42.0 °C (Triac)", "Cond. PI (Kp=15, Ki=0.10)", "Triac", TELEMETRY_FILES["Run-3"], True),
        ("Run-4", "Run 4 — Cond. PI 42.0 °C (SSR)", "Cond. PI (Kp=15, Ki=0.10)", "SSR", TELEMETRY_FILES["Run-4"], True),
    ]

    results = []
    prev_end = None
    prev_id = None
    chronology = []
    for spec in runs_spec:
        res = analyze_fixed_setpoint_run(*spec)
        gap_min = round((res["epoch_start_s"] - prev_end) / 60.0, 2) if prev_end is not None else None
        res["gap_after_prev_run_min"] = gap_min
        res["prev_run_id"] = prev_id
        chronology.append({
            "run_id": res["run_id"],
            "records": res["records"],
            "span_min": res["observed_record_min"],
            "gap_after_prev_min": gap_min,
            "prev_run_id": prev_id,
            "init_5probe_c": res["initial_5probe_c"],
            "overall_max_ctrl_c": res["overall_max_ctrl_c"],
            "end_ctrl_c": res["end_ctrl_c"],
            "end_state": res["end_state"],
        })
        prev_end = res["epoch_end_s"]
        prev_id = res["run_id"]
        results.append(res)

    runs_map = {r["run_id"]: r for r in results}

    all_late_biases = [
        b
        for rid in ["BB-050", "BB-025", "Run-1", "Run-2", "Run-3", "Run-4"]
        for b in runs_map[rid]["exact_12bit"]["late_truncation_bias_tw_c"].values()
    ]

    w4_runs = ["BB-050", "BB-025", "Run-1", "Run-2", "Run-3", "Run-4"]
    w4_late_means = {
        rid: runs_map[rid]["gum_metrology"]["late_hold_means_gum_2dec_c"][4]
        for rid in w4_runs
    }
    w4_min_c = min(w4_late_means.values())
    w4_max_c = max(w4_late_means.values())
    w4_range_c = w4_max_c - w4_min_c
    w4_half_width_c = w4_range_c / 2.0
    u_wall_seating_rect_c = w4_half_width_c / math.sqrt(3.0)
    u_wall_total_3sigma_elec_c = math.sqrt(U_CAL_1SIGMA_C ** 2 + U_QUANT_12BIT_C ** 2 + u_wall_seating_rect_c ** 2)
    u_wall_total_rect_elec_c = math.sqrt(U_CAL_RECT_1SIGMA_C ** 2 + U_QUANT_12BIT_C ** 2 + u_wall_seating_rect_c ** 2)

    supp_payload = {
        "truncation_and_gum_metrology_summary": {
            "theoretical_uniform_c_trunc_bias_c": THEORETICAL_UNIFORM_TRUNC_BIAS_C,
            "per_code_c_trunc_bias_range_c": [min(TRUNC_ERRORS_16), max(TRUNC_ERRORS_16)],
            "observed_late_hold_trunc_bias_range_c": [round(min(all_late_biases), 4), round(max(all_late_biases), 4)],
            "ds18b20_datasheet_citation": (
                "Maxim Integrated / Analog Devices DS18B20 (19-7487, Rev 6, 7/19), p. 2, "
                "DC Electrical Characteristics, Note 3: 'See typical performance curve in Figure 1. "
                "Thermometer Error limits are 3-sigma values.'"
            ),
            "jcgm_rectangular_citation": "JCGM 100:2008 §4.3.7, Eq. (7), p. 13: u(x) = a / sqrt(3) for symmetric bounds +-a.",
            "u_cal_1sigma_c": round(U_CAL_1SIGMA_C, 3),
            "u_diff_2probe_1sigma_c": round(U_DIFF_2PROBE_1SIGMA_C, 3),
            "u_cal_rect_1sigma_c": round(U_CAL_RECT_1SIGMA_C, 3),
            "u_diff_2probe_rect_1sigma_c": round(U_DIFF_2PROBE_RECT_1SIGMA_C, 3),
            "u_quant_12bit_c": round(U_QUANT_12BIT_C, 3),
            "pi_runs_u_combined_ctrl_range_c": [
                min(runs_map[k]["gum_metrology"]["u_combined_ctrl_1sigma_c"] for k in ["Run-1", "Run-2", "Run-3", "Run-4"]),
                max(runs_map[k]["gum_metrology"]["u_combined_ctrl_1sigma_c"] for k in ["Run-1", "Run-2", "Run-3", "Run-4"]),
            ],
            "pi_runs_u_combined_ctrl_rect_range_c": [
                min(runs_map[k]["gum_metrology"]["u_combined_ctrl_rect_1sigma_c"] for k in ["Run-1", "Run-2", "Run-3", "Run-4"]),
                max(runs_map[k]["gum_metrology"]["u_combined_ctrl_rect_1sigma_c"] for k in ["Run-1", "Run-2", "Run-3", "Run-4"]),
            ],
            "wall_probe_seating_uncertainty_budget": {
                "basis": "Empirical late-hold Wall 4 inter-run variation across unsealed friction-fit bores (BB-050, BB-025, Run-1..Run-4)",
                "observed_wall4_late_hold_means_c": w4_late_means,
                "observed_wall4_min_c": round(w4_min_c, 2),
                "observed_wall4_max_c": round(w4_max_c, 2),
                "observed_wall4_range_c": round(w4_range_c, 2),
                "rectangular_half_width_a_seat_c": round(w4_half_width_c, 3),
                "u_seating_rect_1sigma_c": round(u_wall_seating_rect_c, 3),
                "u_wall_combined_with_3sigma_elec_1sigma_c": round(u_wall_total_3sigma_elec_c, 3),
                "u_wall_combined_with_rect_elec_1sigma_c": round(u_wall_total_rect_elec_c, 3),
            },
            "pi_runs_ctrl_quantization_locking": {
                k: runs_map[k]["gum_metrology"]["quantization_code_occupancy"]["Control"]
                for k in ["Run-1", "Run-2", "Run-3", "Run-4"]
            },
            "overshoot_undershoot_exact_vs_truncated": {
                k: {
                    "overshoot_trunc_c": runs_map[k]["overshoot_c"],
                    "overshoot_exact_c": runs_map[k]["exact_12bit"]["overshoot_exact_c"],
                    "overshoot_exact_2dec_c": runs_map[k]["exact_12bit"]["overshoot_exact_2dec_c"],
                    "undershoot_trunc_c": runs_map[k]["undershoot_c"],
                    "undershoot_exact_c": runs_map[k]["exact_12bit"]["undershoot_exact_c"],
                    "undershoot_exact_2dec_c": runs_map[k]["exact_12bit"]["undershoot_exact_2dec_c"],
                }
                for k in ["BB-050", "BB-025", "Run-1", "Run-2", "Run-3", "Run-4"]
            },
        },
        "mse_3way_summary": {
            k: runs_map[k]["mse_decomposition_3way"]
            for k in ["BB-050", "BB-025", "Run-1", "Run-2", "Run-3", "Run-4"]
        },
        "multi_band_summary": {
            k: runs_map[k]["multi_band_residence"]
            for k in ["BB-050", "BB-025", "Run-1", "Run-2", "Run-3", "Run-4"]
        },
        "table_5_energy_partition": {
            k: runs_map[k]["energy_and_hold_duty"]
            for k in ["BB-050", "BB-025", "Run-1", "Run-2", "Run-3", "Run-4"]
        },
        "enclosure_geometry_summary": compute_enclosure_geometry_summary(runs_map),
        "table_s2_pwm_aliasing_and_hold_means": {
            k: {
                "late_pid_mean_pct": runs_map[k]["energy_and_hold_duty"]["late_hold_pid_mean_strict_pct"],
                "late_ssr1_pct": runs_map[k]["energy_and_hold_duty"]["late_hold_ssr1_strict_pct"],
                "full_hold_pid_mean_pct": runs_map[k]["energy_and_hold_duty"]["full_hold_pid_mean_strict_pct"],
                "full_hold_ssr1_pct": runs_map[k]["energy_and_hold_duty"]["full_hold_ssr1_strict_pct"],
                "full_hold_pid_mean_contiguous_pct": runs_map[k]["energy_and_hold_duty"]["full_hold_pid_mean_contiguous_pct"],
                "full_hold_ssr1_contiguous_pct": runs_map[k]["energy_and_hold_duty"]["full_hold_ssr1_contiguous_pct"],
            }
            for k in ["Run-1", "Run-2", "Run-3", "Run-4"]
        },
        "archive_chronology": chronology,
    }

    out_main = target_dir / "mod1_controller_comparison.json"
    out_supp = target_dir / "mod1_supplementary_tables.json"
    out_main.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_supp.write_text(json.dumps(supp_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not quiet:
        print(f"[Module 1] Saved {len(results)} 42.0 C run analyses -> {out_main.name}")
        print(f"[Module 1] Saved GUM metrology, 3-way MSE, and geometry tables -> {out_supp.name}")
    return results, supp_payload


def main() -> None:
    run_controller_comparison(quiet=False)


if __name__ == "__main__":
    main()
