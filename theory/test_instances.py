"""Checks for the analytic references and finite-precision diagnostics in Section 5.5."""

import math
import unittest

import numpy as np

import instances as theory


class TheoryExperimentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = theory.compute()

    def test_exact_quadratic_counts_and_stability(self):
        result = self.data["quadratic_scaling"]
        self.assertEqual(result["local_steps"], 1)
        self.assertAlmostEqual(result["fedavg_round_scaling"]["slope"], 1, places=2)
        for case in result["cases"]:
            avg = case["fedavg"]
            fhan = case["fhan"]
            self.assertEqual(avg["rounds_to_target"], case["fedavg_predicted_rounds"])
            self.assertGreaterEqual(avg["rounds_to_target"], case["fedavg_theorem_round_lower_bound"])
            self.assertLessEqual(fhan["rounds_to_target"], case["fhan_theorem_round_upper_bound"])
            for method in (avg, fhan):
                self.assertGreater(method["relative_errors"][-2], result["target"])
                self.assertLessEqual(method["relative_errors"][-1], result["target"])
            amplitudes = []
            for probe in case["stability_probe"]:
                measured = probe["measured_top_mode_amplitude_after_64"]
                self.assertAlmostEqual(measured, probe["predicted_top_mode_amplitude_after_64"], places=10)
                amplitudes.append(measured)
            self.assertLess(amplitudes[0], 1)
            self.assertAlmostEqual(amplitudes[1], 1, places=10)
            self.assertGreater(amplitudes[2], 1)

    def test_true_residuals_and_before_floor_rates(self):
        results = self.data["smooth_orders"]
        self.assertEqual(results["reference_stationarity_gradient_norm"], 0.)
        self.assertLess(results["certified_residual_control_ball"]["q_upper_bound_both"], 1.)
        references = {
            "fixed": (1., .02),
            "residual_half": (1.5, .15),
            "residual_one": (2., .15),
            "fednewton": (2., .04),
            "damped_fednewton": (1., .04),
        }
        for method, (order, tolerance) in references.items():
            data = results["methods"][method]
            self.assertEqual(data["pooled_fit"]["initial_errors_with_fit_pairs"], 4)
            self.assertAlmostEqual(data["pooled_fit"]["slope"], order, delta=tolerance)
            for trial in data["trials"]:
                self.assertGreater(trial["fit"]["pairs"], 1)
                for row in trial["rounds"][1:]:
                    self.assertAlmostEqual(row["error_ratio_1"] * row["previous_error"], row["error"])
                    for solve in row["solve_diagnostics"]:
                        if method == "damped_fednewton":
                            self.assertLessEqual(
                                abs(solve["eta_theorem"] - solve["delta_step_norm_over_g"]),
                                solve["eta_solve"] + 1e-15,
                            )
                        else:
                            self.assertEqual(solve["eta_theorem"], solve["eta_solve"])
                        if solve["theta"] is not None:
                            self.assertLessEqual(solve["eta_theorem"], solve["theta"])
                            self.assertGreaterEqual(solve["refinement_hvps"], solve["refinement_cg_steps"] + 1)
                if method == "damped_fednewton":
                    self.assertLess(trial["rounds"][-2]["eta_solve_max"], 5e-15)
                    self.assertGreater(trial["rounds"][-2]["eta_theorem_max"], .1)

    def test_analytic_axial_separation_and_globalization(self):
        data = self.data["basin_scan"]
        boundary = data["axial_threshold"]
        self.assertAlmostEqual((1 + boundary**2) * math.atan(boundary), 2 * boundary, places=13)
        self.assertLess(data["sufficient_theorem_radius"], boundary)
        self.assertLess(data["theorem_q_bar"], 1)
        for row in data["scan"]:
            prediction = "converged" if row["initial_error"] < boundary else "diverged"
            self.assertEqual(row["unit"]["status"], prediction)
            for method in ("damped", "armijo"):
                self.assertEqual(row[method]["status"], "converged")
                self.assertLessEqual(row[method]["rounds"][-1]["error"], data["error_target"])

    def test_noncancelling_drift_and_uniform_bound(self):
        data = self.data["drift_platform"]
        constants = data["uniform_constants"]
        offsets = np.asarray(data["axial_client_gradient_coefficients"])
        values = np.asarray(data["client_axial_preconditioner_values"])
        curvatures = np.asarray(data["axial_client_curvatures"])
        self.assertEqual(offsets.mean(), 0.0)
        self.assertAlmostEqual(data["global_gradient_at_zero_norm"], 0.0)
        local_contraction = 1 - data["local_step_size"] * values * curvatures
        predicted_endpoint_shift = -data["sigma0"] * np.mean(
            offsets * values * data["local_step_size"] * (1 + local_contraction)
        )
        self.assertAlmostEqual(data["mean_axial_endpoint_shift_at_zero_constant_drift"], predicted_endpoint_shift)
        self.assertGreater(abs(predicted_endpoint_shift), 1e-4)
        self.assertAlmostEqual(data["measured_constant_platform_reference"], data["predicted_constant_platform_reference"])
        self.assertLess(data["measured_constant_platform_reference"], constants["B"])
        for label, rows in data["rounds"].items():
            for row in rows[1:]:
                self.assertLess(row["error_reference"], row["envelope"])
                self.assertLess(row["error_reference"], row["one_round_bound"])
                self.assertLess(row["max_error_of_local_iterates"], data["ball_radius"])
            if label != "constant":
                self.assertLess(rows[-1]["error_reference"], 1e-11)


if __name__ == "__main__":
    unittest.main()
