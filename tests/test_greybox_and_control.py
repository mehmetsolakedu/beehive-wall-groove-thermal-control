"""Unit tests for 2RC-Cascade grey-box identification, Eq. (10) controllability, conductance, and colony scaling."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from beehive_thermal.controllability_and_scaling import (  # noqa: E402
    compute_empirical_enclosure_conductance_audit,
    compute_occupied_colony_and_psychrometrics,
    compute_spatial_controllability,
    load_mod2_plant,
)
from beehive_thermal.paths import METRICS_DIR  # noqa: E402


class TestGreyboxAndControllabilityScaling(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod2 = json.loads((METRICS_DIR / "mod2_greybox_identification.json").read_text(encoding="utf-8"))
        cls.mod3 = json.loads((METRICS_DIR / "mod3_controllability_and_scaling.json").read_text(encoding="utf-8"))
        cls.plant = load_mod2_plant(METRICS_DIR)

    def test_2rc_cascade_identification_and_loro_cv(self) -> None:
        m1 = self.mod2["consensus_1rc_model"]
        m2 = self.mod2["consensus_2rc_cascade_model"]
        self.assertEqual(m1["tau_min"], 36.79)
        self.assertEqual(m1["dc_gains_2dec_c"]["ch5"], 61.19)
        self.assertEqual(
            set(m1.keys()),
            {
                "tau_min",
                "tau_min_3dec",
                "tau_s",
                "training_mse_c2",
                "dc_gains_c",
                "dc_gains_2dec_c",
                "ch5_wall4_training_runs",
            },
        )
        self.assertEqual(m2["tau1_fast_min"], 27.46)
        self.assertEqual(m2["tau2_wall_diffusion_min"], 76.17)
        self.assertAlmostEqual(m2["probe_gains"]["Wall 4 (Run 2-4)"]["dc_gain_c"], 65.835, delta=0.01)

        hess = m2["hessian_conditioning"]
        self.assertEqual(hess["kappa_log"], 29.68)
        self.assertEqual(hess["parameter_correlation_r"], 0.763)

        loro = self.mod2["loro_cv_pi_runs"]
        self.assertEqual(loro["Run-1"]["rmse_reduction_pct_halfup_1dec"], 19.6)
        self.assertEqual(loro["Run-2"]["rmse_reduction_pct_halfup_1dec"], 3.6)
        self.assertEqual(loro["Run-3"]["rmse_reduction_pct_halfup_1dec"], 18.2)
        self.assertEqual(loro["Run-4"]["rmse_reduction_pct_halfup_1dec"], 13.3)
        for rname in ("Run-1", "Run-2", "Run-3", "Run-4"):
            self.assertLess(loro[rname]["mean_rmse_2rc_ch1to4"], loro[rname]["mean_rmse_1rc_ch1to4"])

    def test_passive_2rc_equivalence_cold_mean_run2_init_and_u_actual(self) -> None:
        pf = self.mod2["bidirectional_2rc_equivalence_check"]
        self.assertEqual(pf["random_passive_bidirectional_2rc_trials"], 5000)
        self.assertEqual(pf["violations_tau_z_gt_tau2"], 0)
        self.assertTrue(pf["passive_two_node_rc_canonical_equivalence_verified"])
        self.assertTrue(pf["nonneg_vs_unconstrained_fit_check"]["identical_mse_confirmed"])

        r2p = self.mod2["run2_prewarmed_precursor_sensitivity"]
        self.assertAlmostEqual(r2p["t0_initialized_loro_2rc_rmse_c"], 0.7505, delta=0.002)
        self.assertEqual(r2p["t0_initialized_rmse_change_vs_1rc_pct_halfup_1dec"], -28.9)

        ju = self.mod2["joint_u_actual_reidentification"]["consensus_2rc_u_actual"]
        self.assertEqual(ju["tau1_min"], 27.13)
        self.assertEqual(ju["tau2_min"], 63.39)
        self.assertEqual(ju["Gmin_over_Gmax"], 0.530)
        self.assertEqual(ju["training_mse_change_vs_u_cmd_pct_1dec"], -4.6)

    def test_blind_validation_and_bb025_wall_memory(self) -> None:
        blind = self.mod2["out_of_regime_blind_validation"]
        self.assertEqual(blind["BB-050_BangBang_050"]["rmse_reduction_pct_halfup_1dec"], 11.5)

        bb25_prop = blind["BB-025_BangBang_025_full416min_precursor_propagated"]
        self.assertEqual(bb25_prop["cooldown_gap_after_BB050_min"], 46.25)
        self.assertAlmostEqual(bb25_prop["propagated_x2_0"], 0.0702, places=4)
        self.assertEqual(bb25_prop["rmse_change_vs_naive_1rc_pct_halfup_1dec"], -10.8)

    def test_3dof_cooling_extrapolation_and_phase_hysteresis(self) -> None:
        cool = self.mod2["cooling_split_60_40_summary"]
        self.assertEqual(cool["total_run_probe_pairs"], 20)
        self.assertEqual(cool["loro_2rc_wins_count"], 17)
        self.assertEqual(cool["loro_2rc_win_rate_pct"], 85.0)
        self.assertEqual(cool["median_tail_rmse_reduction_pct"], 40.5)

        hyst = self.mod2["hysteresis_phase_loop_run3_at_ctrl_38c"]
        self.assertEqual(hyst["observed_loop_gap_c"], 4.03)
        self.assertEqual(hyst["model_2rc_cascade_loop_gap_c"], 2.64)
        self.assertEqual(hyst["loro_loop_capture_pct"], 65.3)

    def test_exact_step_response_modal_shares_and_timescales(self) -> None:
        pg = self.mod2["consensus_2rc_cascade_model"]["probe_gains"]
        self.assertAlmostEqual(pg["Control"]["step_response_fast_mode_share_pct"], 73.4, delta=0.1)
        self.assertAlmostEqual(pg["Control"]["step_response_slow_mode_share_pct"], 26.6, delta=0.1)
        self.assertAlmostEqual(pg["Wall 3"]["step_response_fast_mode_share_pct"], 32.9, delta=0.1)
        self.assertAlmostEqual(pg["Wall 3"]["step_response_slow_mode_share_pct"], 67.1, delta=0.1)

        ts = self.mod2["bidirectional_2rc_equivalence_check"]["physical_eigenmode_timescale_audit"]
        self.assertAlmostEqual(ts["slab_eigenmode_both_faces_held_1dec_min"], 6.5, delta=0.1)
        self.assertAlmostEqual(ts["slab_eigenmode_one_face_insulated_1dec_min"], 26.0, delta=0.1)
        self.assertEqual(ts["lumped_C_wall_over_K_range_3p5_to_4p4_W_per_K_min"], [35.1, 44.1])

    def test_spatial_controllability_conductance_and_colony_scaling(self) -> None:
        thm = compute_spatial_controllability(self.plant, t_amb_ref=23.43)
        self.assertEqual(thm["gain_uniformity_ratio_Gmin_over_Gmax"], 0.538)
        self.assertEqual(thm["required_ratio_for_41_5_to_42_5_band"], 0.948)
        self.assertEqual(thm["required_ratio_for_40_5_to_41_5_kablau_band"], 0.945)
        self.assertEqual(thm["required_ratio_for_40_0_to_42_5_band"], 0.869)
        self.assertFalse(thm["single_input_simultaneous_band_feasible"])

        cond = compute_empirical_enclosure_conductance_audit(self.plant)
        self.assertEqual(cond["mains_power_envelope_W"], [252.9, 417.6])
        self.assertEqual(cond["K_ctrl_run_specific_300W_range_W_per_K"], [3.47, 3.91])
        self.assertEqual(cond["K_ctrl_asymptotic_u_actual_300W_W_per_K"], 3.54)
        self.assertEqual(cond["K_bulk5_clean_runs34_300W_range_W_per_K"], [4.39, 4.51])
        self.assertEqual(cond["K_bulk5_clean_runs34_grid_envelope_W_per_K"], [3.70, 6.27])
        self.assertEqual(cond["K_bulk5_run_specific_300W_range_W_per_K"], [4.39, 4.97])
        self.assertEqual(cond["K_bulk5_asymptotic_u_actual_300W_W_per_K"], 4.42)
        self.assertEqual(cond["K_bulk5_grid_envelope_W_per_K"], [3.70, 6.91])
        self.assertEqual(cond["wall_equilibration_cold_equilibrated_runs134_pct_range"], [80.2, 82.8])
        self.assertEqual(cond["wall_equilibration_at_105_120min_pct_range"], [79.4, 82.8])
        self.assertEqual(cond["mitchell_2019_benchmark"]["modeled_single_box_no_shallows_W_per_K"], 2.5)

        col = compute_occupied_colony_and_psychrometrics(cond)
        self.assertEqual(col["C_empty_air_kJ_per_K"], 0.0531)
        self.assertEqual(col["C_wood_shell_kJ_per_K"], 9.26)
        self.assertEqual(col["C_occupied_colony_range_kJ_per_K"], [39.45, 81.65])
        self.assertEqual(col["wood_shell_sensible_load_34_5_to_42_0C_wh"], 19.3)
        self.assertEqual(col["evaporative_latent_sink_mitchell2019_w_range"], [24.0, 120.1])
        harr = col["harrison2026_50C_heat_challenge_buffering_pct"]
        self.assertEqual(harr["passive_total_pct"], 90.0)
        self.assertEqual(harr["passive_bees_pct"], 14.0)
        self.assertEqual(col["low_line_207V_occupied_ramp_budget"]["empirical_shell_loss_328W_220Vref_range_W"], [69.60, 74.75])
        self.assertEqual(col["low_line_207V_occupied_ramp_budget"]["min_adiabatic_ramp_time_207V_min_range"], [26.9, 57.3])
        self.assertEqual(col["low_line_207V_occupied_ramp_budget"]["ramp_time_207V_under_max_evap_min_range"], [78.0, 175.7])
        self.assertEqual(col["low_line_207V_occupied_ramp_budget"]["ramp_time_207V_with_wood_walls_min_range"], [33.2, 63.8])
        self.assertEqual(col["low_line_207V_occupied_ramp_budget"]["ramp_time_207V_with_wood_walls_under_max_evap_min_range"], [96.3, 195.6])
        self.assertEqual(col["occupied_brood_nest_34_5C_to_42C_psychrometrics"]["RH_at_42C_range_pct"], [33.4, 46.7])
        self.assertEqual(col["occupied_brood_nest_34_5C_to_42C_psychrometrics"]["VPD_at_42C_range_kPa"], [4.37, 5.46])
        self.assertEqual(col["unhumidified_42C_RH_range_pct"], [13.4, 23.7])


if __name__ == "__main__":
    unittest.main()
