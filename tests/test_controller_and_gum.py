"""Unit tests for 12-bit DS18B20 quantization, GUM metrology, 3-way MSE, SSR vs. Triac, and CSV tables."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from beehive_thermal.controller_comparison import (  # noqa: E402
    FRAC_TO_REM,
    THEORETICAL_UNIFORM_TRUNC_BIAS_C,
    U_CAL_1SIGMA_C,
    U_DIFF_2PROBE_1SIGMA_C,
    U_QUANT_12BIT_C,
    recover_raw16,
)
from beehive_thermal.paths import METRICS_DIR, TABLES_DIR  # noqa: E402


class TestControllerComparisonAndGUM(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod1_list = json.loads((METRICS_DIR / "mod1_controller_comparison.json").read_text(encoding="utf-8"))
        cls.mod1 = {r["run_id"]: r for r in cls.mod1_list}
        cls.supp = json.loads((METRICS_DIR / "mod1_supplementary_tables.json").read_text(encoding="utf-8"))
        cls.mod4 = json.loads((METRICS_DIR / "mod4_pwm_and_power_audit.json").read_text(encoding="utf-8"))

    def test_six_completed_runs_only(self) -> None:
        self.assertEqual(len(self.mod1_list), 6)
        self.assertEqual(set(self.mod1.keys()), {"BB-050", "BB-025", "Run-1", "Run-2", "Run-3", "Run-4"})

    def test_12bit_ds18b20_bijection_and_truncation_bias(self) -> None:
        self.assertEqual(len(FRAC_TO_REM), 16)
        self.assertAlmostEqual(THEORETICAL_UNIFORM_TRUNC_BIAS_C, -0.00375, places=8)
        for deg in range(20, 50):
            for rem in range(16):
                raw_expected = deg * 16 + rem
                csv_trunc = ((raw_expected * 100) // 16) / 100.0
                self.assertEqual(recover_raw16(csv_trunc), raw_expected)

    def test_gum_uncertainty_constants_and_combined_budgets(self) -> None:
        self.assertAlmostEqual(U_CAL_1SIGMA_C, 0.5 / 3.0, places=7)
        self.assertAlmostEqual(U_DIFF_2PROBE_1SIGMA_C, math.sqrt(2.0) * (0.5 / 3.0), places=7)
        self.assertAlmostEqual(U_QUANT_12BIT_C, 0.0625 / math.sqrt(12.0), places=7)

        gum_sum = self.supp["truncation_and_gum_metrology_summary"]
        self.assertEqual(gum_sum["u_cal_1sigma_c"], 0.167)
        self.assertEqual(gum_sum["u_diff_2probe_1sigma_c"], 0.236)
        self.assertEqual(gum_sum["u_cal_rect_1sigma_c"], 0.289)
        self.assertEqual(gum_sum["u_diff_2probe_rect_1sigma_c"], 0.408)
        self.assertEqual(gum_sum["u_quant_12bit_c"], 0.018)
        self.assertEqual(gum_sum["pi_runs_u_combined_ctrl_range_c"], [0.172, 0.184])

        seat = gum_sum["wall_probe_seating_uncertainty_budget"]
        self.assertAlmostEqual(seat["observed_wall4_range_c"], 6.99, places=2)
        self.assertAlmostEqual(seat["u_seating_rect_1sigma_c"], 2.018, places=2)

    def test_3way_mse_decomposition_and_spatial_stratification(self) -> None:
        for rid in ("BB-050", "BB-025", "Run-1", "Run-2", "Run-3", "Run-4"):
            r = self.mod1[rid]
            self.assertEqual(r["band_simultaneous_5probe_min"], 0.0)
            mse_t = r["mse_decomposition_3way"]["truncated_csv"]
            total_shares = (
                mse_t["global_mean_target_deficit_share_pct"]
                + mse_t["pure_inter_probe_spatial_var_share_pct"]
                + mse_t["intra_probe_temporal_var_share_pct"]
            )
            self.assertAlmostEqual(total_shares, 100.0, delta=0.02)

        for rid in ("Run-1", "Run-2", "Run-3", "Run-4"):
            r = self.mod1[rid]
            self.assertGreaterEqual(r["late_mse_offset_share_pct"], 99.98)
            self.assertGreaterEqual(r["band_41_5_42_5_min_per_probe"][0], 109.90)
            self.assertLessEqual(r["band_41_5_42_5_min_per_probe"][0], 110.53)
            self.assertGreaterEqual(r["gum_metrology"]["late_range_5probe_gum_2dec_c"], 9.74)
            self.assertLessEqual(r["gum_metrology"]["late_range_5probe_gum_2dec_c"], 10.87)

        # Raw logged CSV column-closed overshoot / undershoot (Table 2 & Table 7 basis)
        self.assertEqual(self.mod1["BB-050"]["overshoot_c"], 2.12)
        self.assertEqual(self.mod1["BB-050"]["undershoot_c"], 0.82)
        self.assertEqual(self.mod1["BB-025"]["overshoot_c"], 2.25)
        self.assertEqual(self.mod1["BB-025"]["undershoot_c"], 0.50)
        for rid in ("Run-1", "Run-3", "Run-4"):
            self.assertEqual(self.mod1[rid]["undershoot_c"], 1.13)
        self.assertEqual(self.mod1["Run-2"]["undershoot_c"], 1.19)
        for rid in ("BB-050", "BB-025", "Run-1", "Run-2", "Run-3", "Run-4"):
            r = self.mod1[rid]
            self.assertAlmostEqual(r["ctrl_max_hold_c"] - 42.0, r["overshoot_c"], places=2)
            self.assertAlmostEqual(42.0 - r["ctrl_min_hold_c"], r["undershoot_c"], places=2)
        # Exact 12-bit register values under uniform Decimal.ROUND_HALF_UP
        self.assertEqual(self.mod1["BB-050"]["exact_12bit"]["overshoot_exact_2dec_c"], 2.13)
        self.assertEqual(self.mod1["BB-050"]["exact_12bit"]["undershoot_exact_2dec_c"], 0.81)
        self.assertEqual(self.mod1["BB-025"]["exact_12bit"]["overshoot_exact_2dec_c"], 2.25)
        for rid in ("Run-1", "Run-3", "Run-4"):
            self.assertEqual(self.mod1[rid]["exact_12bit"]["undershoot_exact_2dec_c"], 1.13)

    def test_geometry_and_ssr_vs_triac_power_audit(self) -> None:
        geom = self.supp["enclosure_geometry_summary"]
        self.assertAlmostEqual(geom["V_primary_inner_L"], 45.5455, places=4)
        self.assertAlmostEqual(geom["inner_perimeter_m"], 1.68, places=4)
        self.assertAlmostEqual(geom["grooved_wall_ref_area_m2"], 0.4368, places=4)
        self.assertAlmostEqual(geom["nominal_wall_flux_w_per_m2"], 686.81, places=2)
        self.assertAlmostEqual(geom["C_wall_kJ_per_K"], 9.26, places=2)

        ps = self.mod4["power_stage_electrical_derating_audit"]
        self.assertEqual(ps["moc3063_triac_optocoupler_drive_330ohm"]["an3004_recommended_drive_mA"], [7.5, 10.0])
        self.assertAlmostEqual(ps["ssr_vs_triac_intrinsic_load_power_diff_pct"], 0.315, places=3)
        self.assertAlmostEqual(ps["bta16_600_unheatsinked_to220"]["estimated_Tj_at_23pct_holding_25C_amb_C"], 40.8, places=1)
        self.assertAlmostEqual(ps["bta16_600_unheatsinked_to220"]["estimated_Tj_at_25C_ambient_C"], 93.5, places=1)
        self.assertAlmostEqual(ps["bta16_600_unheatsinked_to220"]["estimated_Tj_worst_253v_50C_enclosure_C"], 129.9, places=1)

    def test_canonical_10_csv_table_shapes(self) -> None:
        expected_shapes = {
            "Table_1.csv": (7, 8),
            "Table_2.csv": (7, 8),
            "Table_3.csv": (7, 8),
            "Table_4.csv": (7, 8),
            "Table_5.csv": (7, 9),
            "Table_6.csv": (15, 4),
            "Table_7.csv": (10, 4),
            "Table_S1.csv": (11, 3),
            "Table_S2.csv": (5, 8),
            "Table_S3.csv": (21, 8),
        }
        for fname, shape in expected_shapes.items():
            with (TABLES_DIR / fname).open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.reader(f))
            self.assertEqual((len(rows), len(rows[0])), shape, f"Unexpected shape in {fname}")

        # Verify Table 6 Row 13 discloses both zero-state and propagated 1RC baselines & full x(0)
        with (TABLES_DIR / "Table_6.csv").open("r", encoding="utf-8", newline="") as f:
            t6_rows = list(csv.reader(f))
        row13 = t6_rows[13]
        self.assertIn("1.397 °C (zero-state) / 1.609 °C (prop.)", row13[1])
        self.assertIn("−10.8% vs. zero-state 1RC; −22.5% vs. prop. 1RC", row13[3])
        self.assertIn("x₁(0) = 0.0035, x₂(0) = 0.0702", row13[3])

        # Verify Table S2 Late and Full-Hold columns use unified mod4 replay quadrature weights
        with (TABLES_DIR / "Table_S2.csv").open("r", encoding="utf-8", newline="") as f:
            ts2_rows = list(csv.reader(f))
        replays = self.mod4["software_pwm_blackout_and_period_slip"]["csv_trajectory_replays"]
        for row_idx, rid in enumerate(("Run-1", "Run-2", "Run-3", "Run-4"), start=1):
            rp = replays[rid]
            self.assertEqual(ts2_rows[row_idx][2], f"{rp['late_hold_u_cmd_pct']:.2f}")
            self.assertEqual(ts2_rows[row_idx][3], f"{rp['late_hold_u_actual_pct']:.2f}")
            self.assertEqual(ts2_rows[row_idx][4], f"{rp['late_hold_csv_ssr1_pct']:.2f}")
            self.assertEqual(ts2_rows[row_idx][5], f"{rp['full_hold_u_cmd_pct']:.2f} / {rp['full_hold_u_actual_pct']:.2f}")
            self.assertEqual(ts2_rows[row_idx][6], f"{rp['full_hold_csv_ssr1_pct']:.2f}")

    def test_pwm_audit_loads_taus_from_mod2(self) -> None:
        from beehive_thermal.pwm_and_power_audit import _load_consensus_2rc_taus_s

        mod2 = json.loads((METRICS_DIR / "mod2_greybox_identification.json").read_text(encoding="utf-8"))
        m2 = mod2["consensus_2rc_cascade_model"]
        t1_s, t2_s = _load_consensus_2rc_taus_s(METRICS_DIR)
        self.assertEqual(t1_s, m2["tau1_fast_s"])
        self.assertEqual(t2_s, m2["tau2_wall_diffusion_s"])

    def test_pwm_audit_standalone_tau_fallback_matches_mod2(self) -> None:
        import tempfile
        from pathlib import Path
        from beehive_thermal.pwm_and_power_audit import _load_consensus_2rc_taus_s

        mod2 = json.loads((METRICS_DIR / "mod2_greybox_identification.json").read_text(encoding="utf-8"))
        m2 = mod2["consensus_2rc_cascade_model"]
        with tempfile.TemporaryDirectory() as tmp:
            t1_s, t2_s = _load_consensus_2rc_taus_s(Path(tmp), allow_metrics_fallback=False)
        self.assertEqual(t1_s, m2["tau1_fast_s"])
        self.assertEqual(t2_s, m2["tau2_wall_diffusion_s"])


if __name__ == "__main__":
    unittest.main()
