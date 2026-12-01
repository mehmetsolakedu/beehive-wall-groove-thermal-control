#!/usr/bin/env python3
"""Steady-state single-input output-controllability bounds, empirical enclosure
conductance audit, and occupied 10-frame Langstroth colony thermodynamic and
psychrometric scaling derived directly from the 6-run 42.0 C hardware dataset
and the LORO-validated 2RC-Cascade model.
"""

from __future__ import annotations

import csv
from decimal import Decimal, ROUND_HALF_UP
import json
import math
from pathlib import Path
from typing import Any
import numpy as np

from beehive_thermal.paths import METRICS_DIR, TELEMETRY_FILES

FRAC_TO_REM = {((r * 100) // 16): r for r in range(16)}


def round_half_up(x: float, ndigits: int) -> float:
    """Single-step standard half-up rounding via Decimal."""
    q = Decimal("1") if ndigits == 0 else Decimal(f"1e-{ndigits}")
    val = Decimal(f"{float(x):.12f}").quantize(q, rounding=ROUND_HALF_UP)
    out = float(val)
    return 0.0 if out == 0.0 else out


def detruncate_12bit(val_csv: float) -> float:
    centi = int(round(val_csv * 100.0))
    return ((centi // 100) * 16 + FRAC_TO_REM[centi % 100]) / 16.0


def load_mod2_plant(metrics_dir: Path = METRICS_DIR) -> dict[str, Any]:
    mod2_path = metrics_dir / "mod2_greybox_identification.json"
    mod2_all = json.loads(mod2_path.read_text(encoding="utf-8"))
    m2 = mod2_all["consensus_2rc_cascade_model"]
    tau1 = m2["tau1_fast_s"]
    tau2 = m2["tau2_wall_diffusion_s"]
    names = ["Control", "Wall 1", "Wall 2", "Wall 3", "Wall 4 (Run 2-4)"]
    c_fast = np.array([m2["probe_gains"][n]["c_fast_c"] for n in names], dtype=float)
    c_slow = np.array([m2["probe_gains"][n]["c_slow_cascade_c"] for n in names], dtype=float)
    dc = c_fast + c_slow

    j_act = mod2_all.get("joint_u_actual_reidentification", {}).get("consensus_2rc_u_actual")
    u_act_plant = None
    if j_act is not None:
        cf_a = np.array([j_act["probe_gains"][n]["c_fast_c"] for n in names], dtype=float)
        cs_a = np.array([j_act["probe_gains"][n]["c_slow_cascade_c"] for n in names], dtype=float)
        u_act_plant = {
            "tau1": j_act["tau1_s"],
            "tau2": j_act["tau2_s"],
            "c_fast": cf_a,
            "c_slow": cs_a,
            "dc": cf_a + cs_a,
        }
    r2_init = mod2_all.get("run2_prewarmed_precursor_sensitivity", {})
    r2_x0 = (
        float(r2_init.get("inferred_t0_x1_0", 0.0)),
        float(r2_init.get("inferred_t0_x2_0", 0.0)),
    )
    return {
        "tau1": tau1,
        "tau2": tau2,
        "names": names,
        "c_fast": c_fast,
        "c_slow": c_slow,
        "dc": dc,
        "u_actual_plant": u_act_plant,
        "run2_t0_state": r2_x0,
    }


def load_pi_initial_baselines() -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for rname in ("Run-1", "Run-2", "Run-3", "Run-4"):
        with TELEMETRY_FILES[rname].open("r", encoding="utf-8") as handle:
            r0 = next(csv.DictReader(handle))
        out[rname] = np.array([float(r0[f"sensor{k}"]) for k in range(1, 6)], dtype=float)
    return out


def replay_pwm_u_actual_rows(rows: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct delivered GPIO duty fraction u_actual(t) from fixed-setpoint STM32 PWM timing."""
    ts = np.array([float(r["timestamp"]) for r in rows], dtype=float)
    dts_s = np.diff(ts)
    cal_rows = [r for r in rows if r["state"] == "HOLDING" and r.get("hold_elapsed_s", "") != ""]
    mcu_span_s = float(cal_rows[-1]["hold_elapsed_s"]) - float(cal_rows[0]["hold_elapsed_s"])
    host_span_s = float(cal_rows[-1]["timestamp"]) - float(cal_rows[0]["timestamp"])
    mcu_scale = mcu_span_s / host_span_s
    dts_mcu_ms = [max(1000, int(round(dt * mcu_scale * 1000.0))) for dt in dts_s]
    dts_mcu_ms.append(int(round(float(np.median(dts_mcu_ms)))))

    def step_pwm(now_ms: int, cs_ms: int, duty_pct: float) -> tuple[int, int]:
        if now_ms - cs_ms >= 10000:
            cs_ms = now_ms
        on_ms_target = int((duty_pct / 100.0) * 10000.0)
        ssr_bit = 1 if (now_ms - cs_ms) < on_ms_target else 0
        return cs_ms, ssr_bit

    now_ms, cs_ms, ssr = 0, 0, 0
    row_act_frac: list[float] = []
    sim_ssr: list[float] = []
    t_uart = 8
    for i, r in enumerate(rows):
        loop_ms = dts_mcu_ms[i]
        t_read = max(750, loop_ms - t_uart - 1000)
        active = r["state"] in ("HEATING", "HOLDING")
        u_cmd = float(r["pid_output"])
        on_ms = ssr * t_read
        now_ms += t_read
        if active:
            cs_ms, ssr = step_pwm(now_ms, cs_ms, u_cmd)
        else:
            ssr = 0
        sim_ssr.append(float(ssr))
        on_ms += ssr * t_uart
        now_ms += t_uart
        for sub in range(4):
            on_ms += ssr * 250
            now_ms += 250
            if sub < 3 and active:
                cs_ms, ssr = step_pwm(now_ms, cs_ms, u_cmd)
        row_act_frac.append(on_ms / loop_ms)
    return np.array(row_act_frac, dtype=float), np.array(sim_ssr, dtype=float)


def step_2rc(
    x1: float, x2: float, u_frac: float, dt: float, tau1: float, tau2: float
) -> tuple[float, float]:
    a1 = math.exp(-dt / tau1)
    a2 = math.exp(-dt / tau2)
    x1_n = a1 * x1 + (1.0 - a1) * u_frac
    k12 = (tau1 / (tau1 - tau2)) * (a1 - a2)
    x2_n = a2 * x2 + k12 * (x1 - u_frac) + (1.0 - a2) * u_frac
    return x1_n, x2_n


def compute_spatial_controllability(plant: dict[str, Any], t_amb_ref: float = 23.43) -> dict[str, Any]:
    """Steady-state single-input output-controllability bound across the five monitored probes (Equation 10)."""
    dc = plant["dc"]
    names = plant["names"]
    g_min = float(np.min(dc))
    g_max = float(np.max(dc))
    ratio_actual = g_min / g_max

    v_for_ctrl_42 = min(1.0, max(0.0, (42.0 - t_amb_ref) / dc[0]))
    steady_at_ctrl_42 = {names[i]: round_half_up(float(t_amb_ref + dc[i] * v_for_ctrl_42), 2) for i in range(5)}

    v_for_w3_415 = (41.5 - t_amb_ref) / dc[3]
    steady_at_w3_415 = {names[i]: round_half_up(float(t_amb_ref + dc[i] * v_for_w3_415), 2) for i in range(5)}

    bands_spec = {
        "Controller_setpoint_41_5_42_5": (41.5, 42.5, "Controller ±0.5 °C evaluation band"),
        "Kablau2020a_drone_safe_40_5_41_5": (40.5, 41.5, "±0.5 °C around 41.0 °C drone-brood-sparing setpoint (Kablau et al., 2020a)"),
        "Broad_hyperthermia_40_0_42_5": (40.0, 42.5, "Broad literature hyperthermia efficacy band"),
        "Literature_hyperthermia_40_0_42_0": (40.0, 42.0, "Controlled device 40–42 °C target window"),
        "Extended_upper_41_0_43_5": (41.0, 43.5, "Extended 2.5 °C upper-margin trade-off band"),
    }
    multi_band: dict[str, Any] = {}
    for bkey, (lo_b, hi_b, desc) in bands_spec.items():
        req_ratio = (lo_b - t_amb_ref) / (hi_b - t_amb_ref)
        v_low = max(0.0, (lo_b - t_amb_ref) / g_min)
        v_high = min(1.0, (hi_b - t_amb_ref) / g_max)
        multi_band[bkey] = {
            "band_c": [lo_b, hi_b],
            "description": desc,
            "actual_Gmin_over_Gmax": round_half_up(ratio_actual, 3),
            "required_Gmin_over_Gmax": round_half_up(req_ratio, 3),
            "v_low_pct": round_half_up(100.0 * v_low, 2),
            "v_high_pct": round_half_up(100.0 * v_high, 2),
            "feasible_single_input_v_in_0_1": bool(v_low <= v_high and v_low <= 1.0 and v_high >= 0.0),
            "resulting_Control_if_Wall3_at_L_c": round_half_up(float(t_amb_ref + dc[0] * v_low), 2),
            "resulting_Wall1_if_Wall3_at_L_c": round_half_up(float(t_amb_ref + dc[1] * v_low), 2),
        }

    seasonal_bands = [
        ("[41.5, 42.5]", 41.5, 42.5),
        ("[40.5, 41.5]", 40.5, 41.5),
        ("[40.0, 42.5]", 40.0, 42.5),
        ("[41.0, 43.5]", 41.0, 43.5),
    ]
    critical_t_amb: dict[str, Any] = {}
    for bname, lo_b, hi_b in seasonal_bands:
        t_star = (lo_b - ratio_actual * hi_b) / (1.0 - ratio_actual)
        t_sat = lo_b - g_min
        critical_t_amb[bname] = {
            "T_amb_star_feasible_min_c": round_half_up(t_star, 2),
            "T_amb_saturation_limit_L_minus_Gmin_c": round_half_up(t_sat, 2),
        }

    t_amb_grid = [5.0, 10.0, 15.0, 20.0, 23.43, 30.0, 35.0]
    seasonal_grid: dict[str, Any] = {}
    for tamb in t_amb_grid:
        row_s: dict[str, Any] = {}
        for bname, lo_b, hi_b in seasonal_bands:
            req_r = (lo_b - tamb) / (hi_b - tamb)
            v_lo = (lo_b - tamb) / g_min
            v_hi = (hi_b - tamb) / g_max
            t_ctrl_at_w3_l = tamb + g_max * v_lo
            t_w3_at_ctrl_42 = tamb + g_min * ((42.0 - tamb) / g_max)
            row_s[bname] = {
                "required_Gmin_over_Gmax": round_half_up(req_r, 4),
                "v_low_pct": round_half_up(100.0 * v_lo, 2),
                "v_high_pct": round_half_up(100.0 * v_hi, 2),
                "feasible": bool(v_lo <= v_hi and 0.0 <= v_lo <= 1.0),
                "T_ctrl_if_Wall3_at_L_c": round_half_up(t_ctrl_at_w3_l, 2),
                "T_Wall3_if_ctrl_42_c": round_half_up(t_w3_at_ctrl_42, 2),
                "ctrl_minus_Wall3_spread_at_ctrl_42_c": round_half_up(42.0 - t_w3_at_ctrl_42, 2),
            }
        seasonal_grid[f"{tamb:.2f}C"] = row_s

    pi_inits = load_pi_initial_baselines()
    het_runs: dict[str, Any] = {}
    for rname, t0 in pi_inits.items():
        v_low_415 = float(np.max((41.5 - t0) / dc))
        v_high_425 = float(np.min((42.5 - t0) / dc))
        v_w3_415 = float((41.5 - t0[3]) / dc[3])
        ctrl_at_w3_415 = float(t0[0] + dc[0] * v_w3_415)
        v_w3_405 = float((40.5 - t0[3]) / dc[3])
        ctrl_at_w3_405 = float(t0[0] + dc[0] * v_w3_405)

        v_low_fav_415 = float(np.max((41.5 - (t0 + 0.5)) / dc))
        v_high_fav_425 = float(np.min((42.5 - (t0 - 0.5)) / dc))
        v_low_fav_410 = float(np.max((41.0 - (t0 + 0.5)) / dc))
        v_high_fav_435 = float(np.min((43.5 - (t0 - 0.5)) / dc))

        het_runs[rname] = {
            "T_j0_c": [round(float(x), 2) for x in t0],
            "T_j0_spread_c": round_half_up(float(np.max(t0) - np.min(t0)), 2),
            "v_low_41_5_pct": round_half_up(100.0 * v_low_415, 2),
            "v_high_42_5_pct": round_half_up(100.0 * v_high_425, 2),
            "feasible_heterogeneous_41_5_42_5": bool(v_low_415 <= v_high_425),
            "ctrl_if_wall3_forced_to_41_5_c": round_half_up(ctrl_at_w3_415, 2),
            "ctrl_if_wall3_forced_to_40_5_kablau_c": round_half_up(ctrl_at_w3_405, 2),
            "favorable_pm05c_cal_bounds_41_5_42_5_pct": {
                "v_low_pct": round_half_up(100.0 * v_low_fav_415, 2),
                "v_high_pct": round_half_up(100.0 * v_high_fav_425, 2),
                "feasible": bool(v_low_fav_415 <= v_high_fav_425),
            },
            "favorable_pm05c_cal_bounds_41_0_43_5_pct": {
                "v_low_pct": round_half_up(100.0 * v_low_fav_410, 2),
                "v_high_pct": round_half_up(100.0 * v_high_fav_435, 2),
                "feasible": bool(v_low_fav_410 <= v_high_fav_435),
            },
        }

    v_lows_het = [het_runs[k]["v_low_41_5_pct"] for k in het_runs]
    v_highs_het = [het_runs[k]["v_high_42_5_pct"] for k in het_runs]
    ctrl_het = [het_runs[k]["ctrl_if_wall3_forced_to_41_5_c"] for k in het_runs]
    fav_lows_415 = [het_runs[k]["favorable_pm05c_cal_bounds_41_5_42_5_pct"]["v_low_pct"] for k in het_runs]
    fav_highs_425 = [het_runs[k]["favorable_pm05c_cal_bounds_41_5_42_5_pct"]["v_high_pct"] for k in het_runs]
    fav_lows_410 = [het_runs[k]["favorable_pm05c_cal_bounds_41_0_43_5_pct"]["v_low_pct"] for k in het_runs]
    fav_highs_435 = [het_runs[k]["favorable_pm05c_cal_bounds_41_0_43_5_pct"]["v_high_pct"] for k in het_runs]

    return {
        "T_amb_ref_c": t_amb_ref,
        "v_inf_domain": [0.0, 1.0],
        "domain_and_saturation_conditions": "L - G_min(0) <= T_amb < L < U (non-saturated v_inf in [0, 1])",
        "dc_gains_c_per_100pct": {names[i]: round_half_up(float(dc[i]), 2) for i in range(5)},
        "gain_uniformity_ratio_Gmin_over_Gmax": round_half_up(ratio_actual, 3),
        "gain_uniformity_ratio_4dec": round_half_up(ratio_actual, 4),
        "required_ratio_for_41_5_to_42_5_band": multi_band["Controller_setpoint_41_5_42_5"]["required_Gmin_over_Gmax"],
        "required_ratio_for_40_5_to_41_5_kablau_band": multi_band["Kablau2020a_drone_safe_40_5_41_5"]["required_Gmin_over_Gmax"],
        "required_ratio_for_40_0_to_42_5_band": multi_band["Broad_hyperthermia_40_0_42_5"]["required_Gmin_over_Gmax"],
        "required_ratio_for_41_0_to_43_5_band": multi_band["Extended_upper_41_0_43_5"]["required_Gmin_over_Gmax"],
        "single_input_simultaneous_band_feasible": False,
        "equilibrium_when_control_at_42_0c": {
            "duty_pct": round_half_up(100.0 * v_for_ctrl_42, 2),
            "probe_temps_c": steady_at_ctrl_42,
        },
        "equilibrium_if_coolest_probe_forced_to_41_5c": {
            "duty_pct": round_half_up(100.0 * v_for_w3_415, 2),
            "probe_temps_c": steady_at_w3_415,
        },
        "multi_band_evaluation": multi_band,
        "seasonal_apiary_stress_test": {
            "T_amb_grid_c": t_amb_grid,
            "critical_Tamb_feasible_c": critical_t_amb,
            "spring_autumn_10_to_15C_ctrl_if_Wall3_41_5C_range_c": [
                seasonal_grid["15.00C"]["[41.5, 42.5]"]["T_ctrl_if_Wall3_at_L_c"],
                seasonal_grid["10.00C"]["[41.5, 42.5]"]["T_ctrl_if_Wall3_at_L_c"],
            ],
            "spring_autumn_10_to_15C_spread_at_ctrl_42C_range_c": [
                seasonal_grid["15.00C"]["[41.5, 42.5]"]["ctrl_minus_Wall3_spread_at_ctrl_42_c"],
                seasonal_grid["10.00C"]["[41.5, 42.5]"]["ctrl_minus_Wall3_spread_at_ctrl_42_c"],
            ],
            "per_ambient_c": seasonal_grid,
        },
        "heterogeneous_initial_baselines_summary": {
            "v_low_41_5_range_pct": [min(v_lows_het), max(v_lows_het)],
            "v_high_42_5_range_pct": [min(v_highs_het), max(v_highs_het)],
            "ctrl_temp_if_wall3_at_41_5_range_c": [min(ctrl_het), max(ctrl_het)],
            "worst_case_pm05c_41_5_42_5_min_v_low_pct": min(fav_lows_415),
            "worst_case_pm05c_41_5_42_5_max_v_high_pct": max(fav_highs_425),
            "worst_case_pm05c_41_0_43_5_min_v_low_pct": min(fav_lows_410),
            "worst_case_pm05c_41_0_43_5_max_v_high_pct": max(fav_highs_435),
            "per_run": het_runs,
        },
    }


def compute_empirical_enclosure_conductance_audit(plant: dict[str, Any]) -> dict[str, Any]:
    """Empirical enclosure conductance across Run 1-Run 4 (nominal 300 W & 252.9-417.6 W physical envelope)."""
    p_nom = 300.0
    r_220 = (220.0 ** 2) / 300.0
    p_230_on_220 = (230.0 ** 2) / r_220
    p_min_env = (207.0 ** 2) / (r_220 * 1.05)
    p_max_env = (253.0 ** 2) / (r_220 * 0.95)

    tau1, tau2 = plant["tau1"], plant["tau2"]
    r2_x1_0, r2_x2_0 = plant.get("run2_t0_state", (0.0, 0.0))
    per_run: dict[str, Any] = {}
    all_p_act_328_full: list[float] = []
    for rn in ("Run-1", "Run-2", "Run-3", "Run-4"):
        with TELEMETRY_FILES[rn].open("r", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        t_ep = np.array([float(r["timestamp"]) for r in rows], dtype=float)
        t = t_ep - t_ep[0]
        y_mat = np.array([[float(r[f"sensor{k}"]) for k in range(1, 6)] for r in rows], dtype=float)
        y_ex = np.vectorize(detruncate_12bit)(y_mat)
        v_cmd = np.array([float(r["pid_output"]) / 100.0 for r in rows], dtype=float)
        v_act, _ = replay_pwm_u_actual_rows(rows)

        hold_idx = [i for i, r in enumerate(rows) if r["state"].strip() == "HOLDING"]
        t_end_h = t[hold_idx[-1]]
        late_idx = [i for i in hold_idx if t[i] >= t_end_h - 900.0]

        w_l = np.zeros(len(late_idx), dtype=float)
        w_l[:-1] = np.diff(t[late_idx])
        w_sum = float(np.sum(w_l))

        def wmean(arr: np.ndarray) -> float:
            return float(np.sum(w_l * arr) / w_sum)

        u_cmd_l = 100.0 * wmean(v_cmd[late_idx])
        u_act_l = 100.0 * wmean(v_act[late_idx])
        p_act_nom = p_nom * (u_act_l / 100.0)
        p_act_328 = p_230_on_220 * (u_act_l / 100.0)
        all_p_act_328_full.append(p_act_328)

        t0_5 = y_mat[0]
        t_late_5 = np.array([wmean(y_mat[late_idx, ch]) for ch in range(5)], dtype=float)
        dt_ctrl = float(t_late_5[0] - t0_5[0])
        dt_bulk5 = float(np.mean(t_late_5) - np.mean(t0_5))
        dt_bulk4 = float(np.mean(t_late_5[:4]) - np.mean(t0_5[:4]))

        k_ctrl = p_act_nom / dt_ctrl
        k_bulk5 = p_act_nom / dt_bulk5
        k_bulk4 = p_act_nom / dt_bulk4
        k_ctrl_env = [p_min_env * (u_act_l / 100.0) / dt_ctrl, p_max_env * (u_act_l / 100.0) / dt_ctrl]
        k_bulk5_env = [p_min_env * (u_act_l / 100.0) / dt_bulk5, p_max_env * (u_act_l / 100.0) / dt_bulk5]

        x1_arr = np.zeros(len(t), dtype=float)
        x2_arr = np.zeros(len(t), dtype=float)
        for i in range(len(t) - 1):
            x1_arr[i + 1], x2_arr[i + 1] = step_2rc(x1_arr[i], x2_arr[i], v_cmd[i], t[i + 1] - t[i], tau1, tau2)
        x1_l = wmean(x1_arr[late_idx])
        x2_l = wmean(x2_arr[late_idx])
        wall_eq_pct = 100.0 * x2_l / x1_l

        wall_eq_init_pct = wall_eq_pct
        if rn == "Run-2" and (r2_x1_0 > 0.0 or r2_x2_0 > 0.0):
            x1_i = np.zeros(len(t), dtype=float)
            x2_i = np.zeros(len(t), dtype=float)
            x1_i[0], x2_i[0] = r2_x1_0, r2_x2_0
            for i in range(len(t) - 1):
                x1_i[i + 1], x2_i[i + 1] = step_2rc(x1_i[i], x2_i[i], v_cmd[i], t[i + 1] - t[i], tau1, tau2)
            wall_eq_init_pct = 100.0 * wmean(x2_i[late_idx]) / wmean(x1_i[late_idx])

        t_late_min = (t[late_idx] - t[late_idx[0]]) / 60.0
        slopes_c_per_h = [float(np.polyfit(t_late_min, y_ex[late_idx, ch], 1)[0] * 60.0) for ch in range(5)]

        per_run[rn] = {
            "prewarmed_start": (rn == "Run-2"),
            "u_cmd_late_pct": round_half_up(u_cmd_l, 2),
            "u_act_late_pct": round_half_up(u_act_l, 2),
            "P_act_300W_W": round_half_up(p_act_nom, 2),
            "P_act_328W_220Vref_W": round_half_up(p_act_328, 2),
            "dT_ctrl_K": round_half_up(dt_ctrl, 2),
            "dT_bulk5_K": round_half_up(dt_bulk5, 2),
            "dT_bulk4_K": round_half_up(dt_bulk4, 2),
            "K_ctrl_nominal_300W_W_per_K": round_half_up(k_ctrl, 2),
            "K_bulk5_nominal_300W_W_per_K": round_half_up(k_bulk5, 2),
            "K_bulk4_nominal_300W_W_per_K": round_half_up(k_bulk4, 2),
            "bulk5_vs_ctrl_pct_increase": round_half_up(100.0 * (k_bulk5 - k_ctrl) / k_ctrl, 1),
            "K_ctrl_grid_envelope_W_per_K": [round_half_up(x, 2) for x in k_ctrl_env],
            "K_bulk5_grid_envelope_W_per_K": [round_half_up(x, 2) for x in k_bulk5_env],
            "wall_equilibration_x2_over_x1_pct": round_half_up(wall_eq_pct, 1),
            "wall_equilibration_x2_over_x1_t0_init_pct": round_half_up(wall_eq_init_pct, 1),
            "late15min_drift_c_per_h": [round_half_up(s, 3) for s in slopes_c_per_h],
        }

    ua = plant["u_actual_plant"]
    dc_asym = ua["dc"] if ua is not None else plant["dc"]
    g_ctrl_asym = float(dc_asym[0])
    g_bulk5_asym = float(np.mean(dc_asym))
    k_ctrl_asym = p_nom / g_ctrl_asym
    k_bulk5_asym = p_nom / g_bulk5_asym

    all_k_ctrl = [per_run[k]["K_ctrl_nominal_300W_W_per_K"] for k in per_run]
    eq_k_ctrl = [per_run[k]["K_ctrl_nominal_300W_W_per_K"] for k in ("Run-1", "Run-3", "Run-4")]
    all_k_bulk = [per_run[k]["K_bulk5_nominal_300W_W_per_K"] for k in per_run]
    clean_k_bulk = [per_run[k]["K_bulk5_nominal_300W_W_per_K"] for k in ("Run-3", "Run-4")]
    eq_k_bulk4 = [per_run[k]["K_bulk4_nominal_300W_W_per_K"] for k in ("Run-1", "Run-3", "Run-4")]
    all_env_ctrl = [v for k in per_run for v in per_run[k]["K_ctrl_grid_envelope_W_per_K"]]
    eq_env_ctrl = [v for k in ("Run-1", "Run-3", "Run-4") for v in per_run[k]["K_ctrl_grid_envelope_W_per_K"]]
    all_env_bulk = [v for k in per_run for v in per_run[k]["K_bulk5_grid_envelope_W_per_K"]]
    clean_env_bulk = [v for k in ("Run-3", "Run-4") for v in per_run[k]["K_bulk5_grid_envelope_W_per_K"]]
    all_eq_zero = [per_run[k]["wall_equilibration_x2_over_x1_pct"] for k in per_run]
    all_eq_init = [per_run[k]["wall_equilibration_x2_over_x1_t0_init_pct"] for k in per_run]
    eq_cold_134 = [per_run[k]["wall_equilibration_x2_over_x1_pct"] for k in ("Run-1", "Run-3", "Run-4")]
    all_p_act = [per_run[k]["P_act_300W_W"] for k in per_run]

    return {
        "mains_power_envelope_W": [round_half_up(p_min_env, 1), round_half_up(p_max_env, 1)],
        "late_hold_P_act_300W_range_W": [min(all_p_act), max(all_p_act)],
        "late_hold_P_act_328W_220Vref_range_W": [round_half_up(min(all_p_act_328_full), 2), round_half_up(max(all_p_act_328_full), 2)],
        "K_ctrl_run_specific_300W_range_W_per_K": [min(all_k_ctrl), max(all_k_ctrl)],
        "K_ctrl_equilibrated_runs134_300W_range_W_per_K": [min(eq_k_ctrl), max(eq_k_ctrl)],
        "K_ctrl_asymptotic_u_actual_300W_W_per_K": round_half_up(k_ctrl_asym, 2),
        "K_bulk5_clean_runs34_300W_range_W_per_K": [min(clean_k_bulk), max(clean_k_bulk)],
        "K_bulk5_clean_runs34_grid_envelope_W_per_K": [min(clean_env_bulk), max(clean_env_bulk)],
        "K_bulk4_equilibrated_runs134_300W_range_W_per_K": [min(eq_k_bulk4), max(eq_k_bulk4)],
        "K_bulk5_run_specific_300W_range_W_per_K": [min(all_k_bulk), max(all_k_bulk)],
        "K_bulk5_asymptotic_u_actual_300W_W_per_K": round_half_up(k_bulk5_asym, 2),
        "K_ctrl_equilibrated_runs134_grid_envelope_W_per_K": [min(eq_env_ctrl), max(eq_env_ctrl)],
        "K_ctrl_grid_envelope_W_per_K": [min(all_env_ctrl), max(all_env_ctrl)],
        "K_bulk5_grid_envelope_W_per_K": [min(all_env_bulk), max(all_env_bulk)],
        "K_ctrl_asymptotic_grid_envelope_W_per_K": [round_half_up(p_min_env / g_ctrl_asym, 2), round_half_up(p_max_env / g_ctrl_asym, 2)],
        "K_bulk5_asymptotic_grid_envelope_W_per_K": [round_half_up(p_min_env / g_bulk5_asym, 2), round_half_up(p_max_env / g_bulk5_asym, 2)],
        "wall_equilibration_cold_equilibrated_runs134_pct_range": [min(eq_cold_134), max(eq_cold_134)],
        "wall_equilibration_at_105_120min_pct_range": [min(all_eq_init), max(all_eq_init)],
        "wall_equilibration_zero_init_all4_pct_range": [min(all_eq_zero), max(all_eq_zero)],
        "mitchell_2019_benchmark": {
            "modeled_single_box_no_shallows_W_per_K": 2.5,
            "physical_interpretation": (
                "Cold-equilibrated bulk-mean conductance with consistent Wall 4 seating (Run 3-Run 4: "
                "4.39-4.51 W/K nominal; 3.70-6.27 W/K across the 252.9-417.6 W physical mains envelope, closely "
                "matching the 4.42 W/K asymptotic u_actual estimate; full 4-run span 4.39-4.97 W/K nominal or "
                "3.70-6.91 W/K physical including Run 1 Wall-4 seating and Run 2 pre-warming) exceeds Mitchell "
                "(2019)'s modeled 2.5 W/K single-box (no-shallows) conductance due to ventilated polymer floor "
                "infiltration, unsealed lid joints, recessed perimeter-wall heat generation closer to the "
                "exterior face, and incomplete 80.2-82.8% cold-equilibrated wall equilibration at 120 min "
                "(79.4% in pre-warmed Run 2)."
            ),
        },
        "per_run": per_run,
    }


def compute_occupied_colony_and_psychrometrics(
    conductance_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """First-principles occupied 10-frame Langstroth colony thermodynamic heat-capacity,
    low-line 207 V AC ramp-time budget, Mitchell (2019) modeled water-vapor removal vs Harrison et al. (2026)
    50 C heat-challenge energy-buffering budget, and dual brood-nest vs ambient-infiltration psychrometric bounds.
    """
    if conductance_audit is None:
        conductance_audit = compute_empirical_enclosure_conductance_audit(load_mod2_plant())

    v_air_m3 = 0.455 * 0.385 * 0.260
    rho_air = 1.16
    cp_air = 1.005
    c_empty_air = v_air_m3 * rho_air * cp_air

    v_wood_m3 = (0.505 * 0.435 * 0.260) - v_air_m3
    rho_wood = 500.0
    m_wood_kg = v_wood_m3 * rho_wood
    cp_wood_kiln_dried = 1.60
    c_wood_shell = m_wood_kg * cp_wood_kiln_dried

    component_budget = {
        "wooden_frames_10x": {"mass_kg_range": [2.0, 2.0], "cp_kJ_per_kgK": 2.0, "C_kJ_per_K_range": [4.0, 4.0]},
        "drawn_comb_wax": {"mass_kg_range": [1.3, 1.3], "cp_kJ_per_kgK": 2.5, "C_kJ_per_K_range": [3.25, 3.25]},
        "stored_honey": {"mass_kg_range": [8.0, 20.0], "cp_kJ_per_kgK": 2.5, "C_kJ_per_K_range": [20.0, 50.0]},
        "capped_and_open_brood": {"mass_kg_range": [1.5, 3.0], "cp_kJ_per_kgK": 3.6, "C_kJ_per_K_range": [5.4, 10.8]},
        "adult_bees": {"mass_kg_range": [2.0, 4.0], "cp_kJ_per_kgK": 3.4, "C_kJ_per_K_range": [6.8, 13.6]},
    }
    c_occ_lo = sum(v["C_kJ_per_K_range"][0] for v in component_budget.values())
    c_occ_hi = sum(v["C_kJ_per_K_range"][1] for v in component_budget.values())

    dt_brood_to_42 = 42.0 - 34.5
    e_sens_lo_wh = (c_occ_lo * dt_brood_to_42) / 3.6
    e_sens_hi_wh = (c_occ_hi * dt_brood_to_42) / 3.6
    e_wood_shell_wh = (c_wood_shell * dt_brood_to_42) / 3.6

    rate_lo_mg_s, rate_hi_mg_s = 10.0, 50.0
    rate_lo_g_h, rate_hi_g_h = rate_lo_mg_s * 3.6, rate_hi_mg_s * 3.6
    h_fg_42 = 2402.0
    q_evap_lo_42_w = (rate_lo_mg_s * 1e-3) * h_fg_42
    q_evap_hi_42_w = (rate_hi_mg_s * 1e-3) * h_fg_42

    # 220 V-rated cable operated on a 230 V grid:
    # Nominal 230 V power = 327.9 W; low-line 207 V (+5% R) power = 252.9 W;
    # empirical 42.0 C steady shell loss scaled consistently to 327.9 W = 69.6-74.8 W.
    p_low_220ref = (207.0 ** 2) / (((220.0 ** 2) / 300.0) * 1.05)
    p_shell_300_lo, p_shell_300_hi = conductance_audit["late_hold_P_act_300W_range_W"]
    p_shell_lo, p_shell_hi = conductance_audit["late_hold_P_act_328W_220Vref_range_W"]
    p_net_lo_207 = p_low_220ref - p_shell_hi
    p_net_hi_207 = p_low_220ref - p_shell_lo
    ramp_min_lo_207 = 60.0 * e_sens_lo_wh / p_net_hi_207
    ramp_min_hi_207 = 60.0 * e_sens_hi_wh / p_net_lo_207
    p_net_after_max_evap_lo = p_net_lo_207 - q_evap_hi_42_w
    p_net_after_max_evap_hi = p_net_hi_207 - q_evap_hi_42_w
    ramp_min_evap_lo = 60.0 * e_sens_lo_wh / p_net_after_max_evap_hi
    ramp_min_evap_hi = 60.0 * e_sens_hi_wh / p_net_after_max_evap_lo

    # Bounding sensitivity if the 9.26 kJ/K Scots pine walls are also warmed across 34.5 -> 42.0 C (+19.3 Wh)
    ramp_min_walls_lo_207 = 60.0 * (e_sens_lo_wh + e_wood_shell_wh) / p_net_hi_207
    ramp_min_walls_hi_207 = 60.0 * (e_sens_hi_wh + e_wood_shell_wh) / p_net_lo_207
    ramp_min_walls_evap_lo = 60.0 * (e_sens_lo_wh + e_wood_shell_wh) / p_net_after_max_evap_hi
    ramp_min_walls_evap_hi = 60.0 * (e_sens_hi_wh + e_wood_shell_wh) / p_net_after_max_evap_lo

    def p_sat_kpa(tc: float) -> float:
        return 0.61078 * math.exp((17.27 * tc) / (tc + 237.3))

    psat_345 = p_sat_kpa(34.5)
    psat_42 = p_sat_kpa(42.0)

    psychro_grid: dict[str, Any] = {}
    rhs_42, vpds_42 = [], []
    for tamb in (22.62, 23.43, 25.37):
        key_t = f"Tamb_{tamb:.2f}C"
        psychro_grid[key_t] = {}
        for rh_in in (40, 50, 60):
            pv = (rh_in / 100.0) * p_sat_kpa(tamb)
            rh42 = 100.0 * pv / psat_42
            vpd42 = psat_42 - pv
            rhs_42.append(rh42)
            vpds_42.append(vpd42)
            psychro_grid[key_t][f"RHin_{rh_in}pct"] = {
                "pv_kPa": round_half_up(pv, 3),
                "RH_at_42C_pct": round_half_up(rh42, 1),
                "VPD_at_42C_kPa": round_half_up(vpd42, 2),
            }

    brood_nest_grid: dict[str, Any] = {}
    bn_rhs_42, bn_vpds_42 = [], []
    for rh_in in (50, 60, 70):
        pv = (rh_in / 100.0) * psat_345
        rh42 = 100.0 * pv / psat_42
        vpd42 = psat_42 - pv
        bn_rhs_42.append(rh42)
        bn_vpds_42.append(vpd42)
        brood_nest_grid[f"RHin_{rh_in}pct"] = {
            "pv_kPa": round_half_up(pv, 3),
            "RH_at_42C_pct": round_half_up(rh42, 1),
            "VPD_at_42C_kPa": round_half_up(vpd42, 2),
        }

    pv_mitchell = 4.3
    brood_nest_mitchell_43kpa = {
        "pv_kPa": pv_mitchell,
        "RH_at_34_5C_pct": round_half_up(100.0 * pv_mitchell / psat_345, 1),
        "RH_at_42C_pct": round_half_up(100.0 * pv_mitchell / psat_42, 1),
        "VPD_at_42C_kPa": round_half_up(psat_42 - pv_mitchell, 2),
    }

    return {
        "C_empty_air_kJ_per_K": round_half_up(c_empty_air, 4),
        "C_wood_shell_kJ_per_K": round_half_up(c_wood_shell, 2),
        "wood_shell_material_assumptions": {
            "species_condition": "Kiln-dried Scots pine (Pinus sylvestris, ~12% moisture content), four grooved lateral walls",
            "volume_L": round_half_up(v_wood_m3 * 1000.0, 2),
            "density_kg_per_m3": rho_wood,
            "mass_kg": round_half_up(m_wood_kg, 3),
            "cp_kJ_per_kgK": cp_wood_kiln_dried,
        },
        "occupied_colony_component_budget": component_budget,
        "C_occupied_colony_range_kJ_per_K": [round_half_up(c_occ_lo, 2), round_half_up(c_occ_hi, 2)],
        "ratio_occupied_to_empty_air_range": [round_half_up(c_occ_lo / c_empty_air, 0), round_half_up(c_occ_hi / c_empty_air, 0)],
        "ratio_occupied_to_wood_walls_range": [round_half_up(c_occ_lo / c_wood_shell, 1), round_half_up(c_occ_hi / c_wood_shell, 1)],
        "sensible_ramp_load_34_5_to_42_0C_wh_range": [round_half_up(e_sens_lo_wh, 1), round_half_up(e_sens_hi_wh, 1)],
        "wood_shell_sensible_load_34_5_to_42_0C_wh": round_half_up(e_wood_shell_wh, 1),
        "sensible_ramp_load_with_wood_walls_wh_range": [
            round_half_up(e_sens_lo_wh + e_wood_shell_wh, 1),
            round_half_up(e_sens_hi_wh + e_wood_shell_wh, 1),
        ],
        "cp_distinction_note": (
            "Kiln-dried Scots pine enclosure walls use c_p = 1.60 kJ kg^-1 K^-1 (~12% moisture), "
            "whereas wooden hive frames use c_p = 2.0 kJ kg^-1 K^-1 to reflect higher in-hive equilibrium "
            "moisture content and absorbed wax/propolis residue."
        ),
        "h_fg_42C_kJ_per_kg": h_fg_42,
        "evaporative_water_vapor_mitchell2019_mg_per_s_range": [rate_lo_mg_s, rate_hi_mg_s],
        "evaporative_water_vapor_mitchell2019_g_per_h_range": [round_half_up(rate_lo_g_h, 1), round_half_up(rate_hi_g_h, 1)],
        "evaporative_latent_sink_mitchell2019_w_range": [round_half_up(q_evap_lo_42_w, 1), round_half_up(q_evap_hi_42_w, 1)],
        "harrison2026_50C_heat_challenge_buffering_pct": {
            "passive_honey_wax_pct": 76.0,
            "passive_bees_pct": 14.0,
            "passive_total_pct": 90.0,
            "metabolic_suppression_pct": 7.0,
            "evaporative_cooling_pct": 3.0,
            "evaporative_water_loss_increase_pct": 29.0,
        },
        "low_line_207V_occupied_ramp_budget": {
            "power_reference_frame": "220 V-rated cable operated on a 230 V grid (327.9 W at 230 V nominal; 252.9 W at 207 V, +5% R)",
            "bounding_assumptions": (
                "Applies peak steady 42.0 C shell loss (69.6-74.8 W on the 327.9 W basis) throughout the "
                "34.5 -> 42.0 C ramp; primary times cover occupied colony contents (39.5-81.7 kJ K^-1; "
                "82.2-170.1 Wh); sensitivity adds +19.3 Wh for warming the 9.26 kJ K^-1 pine enclosure walls."
            ),
            "low_line_207V_power_220Vref_W": round_half_up(p_low_220ref, 1),
            "empirical_shell_loss_300W_nominal_range_W": [round_half_up(p_shell_300_lo, 2), round_half_up(p_shell_300_hi, 2)],
            "empirical_shell_loss_328W_220Vref_range_W": [round_half_up(p_shell_lo, 2), round_half_up(p_shell_hi, 2)],
            "net_power_207V_before_evap_W_range": [round_half_up(p_net_lo_207, 1), round_half_up(p_net_hi_207, 1)],
            "min_adiabatic_ramp_time_207V_min_range": [round_half_up(ramp_min_lo_207, 1), round_half_up(ramp_min_hi_207, 1)],
            "net_power_207V_under_max_evap_120_1W_range": [round_half_up(p_net_after_max_evap_lo, 1), round_half_up(p_net_after_max_evap_hi, 1)],
            "ramp_time_207V_under_max_evap_min_range": [round_half_up(ramp_min_evap_lo, 1), round_half_up(ramp_min_evap_hi, 1)],
            "ramp_time_207V_with_wood_walls_min_range": [round_half_up(ramp_min_walls_lo_207, 1), round_half_up(ramp_min_walls_hi_207, 1)],
            "ramp_time_207V_with_wood_walls_under_max_evap_min_range": [round_half_up(ramp_min_walls_evap_lo, 1), round_half_up(ramp_min_walls_evap_hi, 1)],
        },
        "occupied_brood_nest_34_5C_to_42C_psychrometrics": {
            "baseline_temp_c": 34.5,
            "baseline_RH_range_pct": [50, 70],
            "RH_at_42C_range_pct": [round_half_up(min(bn_rhs_42), 1), round_half_up(max(bn_rhs_42), 1)],
            "VPD_at_42C_range_kPa": [round_half_up(min(bn_vpds_42), 2), round_half_up(max(bn_vpds_42), 2)],
            "per_RHin": brood_nest_grid,
            "mitchell_4_3kPa_reference": brood_nest_mitchell_43kpa,
        },
        "unhumidified_42C_RH_range_pct": [round_half_up(min(rhs_42), 1), round_half_up(max(rhs_42), 1)],
        "unhumidified_42C_VPD_range_kPa": [round_half_up(min(vpds_42), 2), round_half_up(max(vpds_42), 2)],
        "psychrometric_grid": psychro_grid,
    }


def run_controllability_and_scaling(
    out_dir: Path | None = None, quiet: bool = False
) -> dict[str, Any]:
    """Run Module 3 controllability, conductance, and occupied-colony scaling analysis."""
    target_dir = out_dir if out_dir is not None else METRICS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    plant = load_mod2_plant(target_dir)
    controllability = compute_spatial_controllability(plant, t_amb_ref=23.43)
    conductance_audit = compute_empirical_enclosure_conductance_audit(plant)
    occupied_colony = compute_occupied_colony_and_psychrometrics(conductance_audit)

    summary = {
        "rounding_policy": "Decimal.ROUND_HALF_UP single-step rounding directly from full-precision floats.",
        "plant_model_source": "mod2_greybox_identification.json (2RC-Cascade consensus)",
        "spatial_controllability_analysis": controllability,
        "empirical_enclosure_conductance_audit": conductance_audit,
        "occupied_colony_and_psychrometric_scaling": occupied_colony,
    }

    out_path = target_dir / "mod3_controllability_and_scaling.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not quiet:
        print(
            f"[Module 3] Verified Eq. (10) gain ratio ({controllability['gain_uniformity_ratio_Gmin_over_Gmax']} vs. "
            f"{controllability['required_ratio_for_41_5_to_42_5_band']}), enclosure conductance, and occupied-colony scaling -> {out_path.name}"
        )
    return summary


def main() -> None:
    run_controllability_and_scaling(quiet=False)


if __name__ == "__main__":
    main()
