#!/usr/bin/env python3
"""Reproduce the four controlled convergence panels in Section 5.5 on CPU in float64."""

from __future__ import annotations

import math
import platform

import numpy as np


DIMENSION = 32
CLIENTS = 3
RIDGE = 1.0
SMOOTHING = 1e-4
SEED = 319
FLOOR = 1e-12
PLOT_INITIAL_ERROR = 0.80
AXIS = np.full(DIMENSION, 1 / math.sqrt(DIMENSION), dtype=np.float64)
OUTER = np.outer(AXIS, AXIS)
IDENTITY = np.eye(DIMENSION, dtype=np.float64)


def norm(vector):
    return float(np.linalg.norm(vector))


def fhan_candidate(gradient, hessian, point, budget, rng):
    """NumPy implementation of the sketched update with squared-gradient sampling."""
    raw_gradient = gradient - RIDGE * point
    weights = np.square(raw_gradient)
    positive = np.flatnonzero(weights)
    n_weighted = min(len(positive), budget)
    selected = rng.choice(
        positive, n_weighted, replace=False, p=weights[positive] / weights.sum()
    ) if n_weighted else np.empty(0, dtype=int)
    if n_weighted < budget:
        rest = np.flatnonzero(weights == 0)
        selected = np.concatenate((selected, rng.choice(rest, budget - n_weighted, replace=False)))
    rows = (hessian - RIDGE * IDENTITY)[selected]
    core = rows[:, selected] + rows @ rows.T / RIDGE
    left, values, right = np.linalg.svd(core)
    inverse = (right.T / np.sqrt(values * values + SMOOTHING)) @ left.T
    return -(gradient - rows.T @ (inverse @ (rows @ gradient)) / RIDGE) / RIDGE


def refinement(hessian, gradient, initial, theta):
    """CG starting at the sampled-column candidate, accepting by the true residual."""
    gnorm = norm(gradient)
    if gnorm == 0:
        return np.zeros_like(gradient), 0.0, 0, 0
    point = initial.copy()
    residual = -gradient - hessian @ point
    work = 1
    ratio = norm(residual) / gnorm
    if ratio <= theta:
        return point, ratio, 0, work
    direction = residual.copy()
    squared = residual @ residual
    for iteration in range(1, 4 * len(gradient) + 1):
        product = hessian @ direction
        work += 1
        curvature = direction @ product
        if curvature <= 0 or not np.isfinite(curvature):
            raise FloatingPointError("CG requires a positive-definite Hessian")
        step = squared / curvature
        point += step * direction
        residual -= step * product
        next_squared = residual @ residual
        if math.sqrt(next_squared) <= theta * gnorm:
            true_residual = -gradient - hessian @ point
            work += 1
            ratio = norm(true_residual) / gnorm
            if ratio <= theta:
                return point, ratio, iteration, work
            # Restart from the recomputed residual when the recursive test is optimistic.
            residual = true_residual
            direction = residual.copy()
            squared = residual @ residual
            continue
        direction = residual + (next_squared / squared) * direction
        squared = next_squared
    raise FloatingPointError(f"CG did not satisfy the requested true residual {theta:g}")


def fit_power(x, y):
    """Fit log10(y)=p log10(x)+constant, retaining the diagnostics."""
    a, b = np.log10(x), np.log10(y)
    slope, intercept = np.polyfit(a, b, 1)
    variation = np.sum((b - np.mean(b)) ** 2)
    r_squared = 1.0 - np.sum((b - (slope * a + intercept)) ** 2) / variation if variation else None
    return {
        "slope": float(slope), "intercept_log10": float(intercept),
        "r_squared": None if r_squared is None else float(r_squared), "pairs": len(a),
    }


def quadratic_scaling():
    rng = np.random.default_rng(SEED)
    target = 1e-6
    slow = np.zeros(DIMENSION, dtype=np.float64)
    slow[:2] = [1 / math.sqrt(2), -1 / math.sqrt(2)]
    cases = []
    for kappa in (10, 100, 1000):
        beta = kappa - RIDGE
        hessian = RIDGE * IDENTITY + beta * OUTER
        start = (slow + AXIS / math.sqrt(kappa)) / math.sqrt(2)
        initial_error = math.sqrt(float(start @ (hessian @ start)))
        optimal_step = 2 / (RIDGE + kappa)
        stability_limit = 2 / kappa
        core = beta * (1 + beta / RIDGE) / DIMENSION
        # Rationalize 1 - core/sqrt(core^2+s) to avoid loss of significant digits.
        length = math.sqrt(core * core + SMOOTHING)
        preconditioned_error = (beta / RIDGE) * SMOOTHING / (length * (length + core))
        theoretical_gd_factor = (kappa - RIDGE) / (kappa + RIDGE)
        expected_rounds = math.ceil(math.log(target) / math.log(theoretical_gd_factor))

        def simulate(method):
            point = start.copy()
            errors = [1.0]
            for _ in range(expected_rounds + 2):
                gradient = hessian @ point
                if method == "fedavg":
                    # Identical clients have identical endpoints for a one-step FedAvg round.
                    point -= optimal_step * gradient
                else:
                    endpoints = [
                        point + fhan_candidate(gradient, hessian, point, 1, rng) for _ in range(CLIENTS)
                    ]
                    point = np.mean(endpoints, axis=0)
                errors.append(math.sqrt(float(point @ (hessian @ point))) / initial_error)
                if errors[-1] <= target:
                    return {"rounds_to_target": len(errors) - 1, "relative_errors": errors}
            raise RuntimeError(f"{method} missed the target for condition number {kappa}")

        stability = []
        for multiplier in (0.99, 1.0, 1.01):
            step = multiplier * stability_limit
            point = AXIS.copy()
            for _ in range(64):
                point -= step * (hessian @ point)
            stability.append({
                "step": step, "multiple_of_2_over_L": multiplier,
                "measured_top_mode_amplitude_after_64": abs(float(AXIS @ point)),
                "predicted_top_mode_amplitude_after_64": abs(1 - step * kappa) ** 64,
            })
        cases.append({
            "kappa": kappa, "spectrum": [
                {"eigenvalue": RIDGE, "multiplicity": DIMENSION - 1},
                {"eigenvalue": kappa, "multiplicity": 1},
            ],
            "initial_reference_norm": initial_error, "initial_slow_mode_fraction": 1 / math.sqrt(2),
            "fedavg_stability_boundary": stability_limit, "fedavg_optimal_fixed_step": optimal_step,
            "fedavg_predicted_rounds": expected_rounds,
            "fedavg_theorem_round_lower_bound": math.ceil(
                math.log((1 / math.sqrt(2)) / target) / -math.log1p(-2 / kappa)),
            "fhan_reference_contraction_upper_bound_per_round": preconditioned_error,
            "fhan_theorem_round_upper_bound": math.ceil(math.log(target) / math.log(preconditioned_error)),
            "stability_probe": stability, "fedavg": simulate("fedavg"), "fhan": simulate("fhan"),
        })
    return {
        "design": "Three identical equally weighted clients, H=I+(kappa-1)uu^T, "
                  "u=ones/sqrt(32); every sampled column spans the rank-one unregularized curvature.",
        "error_norm": "relative H_* norm", "target": target, "local_steps": 1,
        "fhan_step": 1.0, "fhan_column_budget": 1, "fedavg_stability_probe_rounds": 64,
        "fedavg_round_scaling": fit_power(
            [case["kappa"] for case in cases], [case["fedavg"]["rounds_to_target"] for case in cases]
        ),
        "cases": cases,
    }


def smooth_orders():
    diagonal = np.geomspace(1.02, 3.6, DIMENSION)
    betas = (0.45, 0.60, 0.75)
    gamma = 0.55
    damping = 0.25
    cap = 0.30
    initial_radii = (0.50, 0.65, 0.80, 1.00)
    fit_max_error = 0.1
    fit_min_error = FLOOR
    settings = {
        "fixed": {"scale": 0.30, "damping": 0.0},
        "residual_half": {"power": 0.5, "coefficient": 0.65, "damping": 0.0},
        "residual_one": {"power": 1.0, "coefficient": 0.20, "damping": 0.0},
        "fednewton": {"damping": 0.0},
        "damped_fednewton": {"damping": damping},
    }
    rng = np.random.default_rng(SEED)
    orthogonal = rng.normal(size=DIMENSION)
    orthogonal -= float(AXIS @ orthogonal) * AXIS
    direction = 0.9 * AXIS + math.sqrt(1 - 0.9**2) * orthogonal / norm(orthogonal)

    def derivatives(point):
        projection = float(AXIS @ point)
        gbase = diagonal * point - 2 * gamma * math.sin(projection / 2)**2 * AXIS
        hbase = np.diag(diagonal) - gamma * math.sin(projection) * OUTER
        return [(gbase + beta * projection * AXIS, hbase + beta * OUTER) for beta in betas]

    def run(method, radius, setup):
        rng = np.random.default_rng(SEED)
        point = radius * direction
        rows = [{"round": 0, "error": norm(point)}]
        for index in range(1, 101):
            previous = norm(point)
            if previous <= FLOOR:
                break
            local = derivatives(point)
            if method in {"fednewton", "damped_fednewton"}:
                global_gradient = np.mean([g for g, _ in local], axis=0)
                global_hessian = np.mean([h for _, h in local], axis=0)
                local = [(global_gradient, global_hessian)]
            else:
                global_hessian = global_gradient = None
            endpoints, diagnostics = [], []
            delta = setup["damping"]
            for gradient, hessian in local:
                gradient_norm = norm(gradient)
                system = hessian + delta * IDENTITY
                theta = None
                cg_steps = hvps = 0
                if global_hessian is not None:
                    step = np.linalg.solve(system, -gradient)
                    damped_residual = norm(system @ step + gradient) / gradient_norm
                else:
                    step = fhan_candidate(gradient, hessian, point, 2, rng)
                    if method == "fixed":
                        step *= setup["scale"]
                        damped_residual = norm(system @ step + gradient) / gradient_norm
                    else:
                        theta = min(cap, setup["coefficient"] * gradient_norm ** setup["power"])
                        step, damped_residual, cg_steps, hvps = refinement(system, gradient, step, theta)
                # For the shifted comparator, Hp+g = [(H+delta I)p+g] - delta p.
                undamped_residual = norm(hessian @ step + gradient) / gradient_norm if delta else damped_residual
                endpoints.append(point + step)
                diagnostics.append({
                    "gradient_norm": gradient_norm, "theta": theta,
                    "eta_solve": damped_residual, "eta_theorem": undamped_residual,
                    "delta_step_norm_over_g": delta * norm(step) / gradient_norm,
                    "refinement_cg_steps": cg_steps, "refinement_hvps": hvps,
                })
            point = np.mean(endpoints, axis=0)
            error = norm(point)
            rows.append({
                "round": index, "error": error, "previous_error": previous,
                "error_ratio_1": error / previous, "error_ratio_1p5": error / previous**1.5,
                "error_ratio_2": error / previous**2,
                "eta_solve_max": max(row["eta_solve"] for row in diagnostics),
                "eta_theorem_max": max(row["eta_theorem"] for row in diagnostics),
                "theta_max": max((row["theta"] for row in diagnostics if row["theta"] is not None), default=None),
                "residual_scope": "aggregated gradient/Hessian" if global_hessian is not None else "all local steps",
                "solve_diagnostics": diagnostics,
                "above_reporting_floor": error >= FLOOR,
            })
        return rows

    results = {}
    for method, setup in settings.items():
        trials = []
        fit_points = []
        for radius in initial_radii:
            rows = run(method, radius, setup)
            pairs = [
                (row["previous_error"], row["error"]) for row in rows[1:]
                if row["previous_error"] <= fit_max_error and row["error"] >= fit_min_error
            ]
            fit_points.extend(pairs)
            trial_fit = fit_power(*zip(*pairs)) if len(pairs) >= 2 else None
            trials.append({"initial_error": radius, "fit": trial_fit, "rounds": rows})
        pooled = fit_power(*zip(*fit_points))
        pooled["initial_errors_with_fit_pairs"] = sum(
            any(row["previous_error"] <= fit_max_error and row["error"] >= fit_min_error
                for row in trial["rounds"][1:])
            for trial in trials
        )
        results[method] = {"settings": setup, "pooled_fit": pooled, "trials": trials}
        if "power" in setup:
            forcing_pairs = [
                (row["previous_error"], row["eta_theorem_max"])
                for trial in trials for row in trial["rounds"][1:]
                if row["previous_error"] <= fit_max_error and row["error"] >= fit_min_error
                and row["eta_theorem_max"] > 0
            ]
            results[method]["pooled_forcing_fit"] = fit_power(*zip(*forcing_pairs))
    certified_radius = .01
    certified_mu = float(diagonal.min())
    certified_l = float(diagonal.max() + max(betas) + gamma * math.sin(certified_radius))
    certified_theta = min(cap, settings["residual_half"]["coefficient"] * (certified_l * certified_radius)**0.5)
    certified_q = certified_l / certified_mu * certified_theta + gamma / (2 * certified_mu) * certified_radius
    # The a=1 policy has a smaller tolerance on this ball, so the same q bound applies.
    if not (certified_q < 1 and settings["residual_one"]["coefficient"] * certified_l * certified_radius <= certified_theta):
        raise ValueError("The inner ball does not certify the two residual policies")
    return {
        "design": "F_i(w)=0.5*w^T diag(D) w + beta_i*(u^T w)^2/2 "
                  "+ gamma*(sin(u^T w)-u^T w); shared exact stationary point w*=0.",
        "dimension": DIMENSION, "client_count": CLIENTS, "local_steps": 1,
        "hessian_diagonal_base": diagonal.tolist(), "client_rank_one_coefficients": list(betas),
        "nonlinearity_gamma": gamma, "initial_unit_direction": direction.tolist(),
        "reference_stationarity_gradient_norm": max(norm(g) for g, _ in derivatives(np.zeros(DIMENSION))),
        "hessian_mu_lower_bound_on_unit_ball": min(diagonal) + min(0., min(betas) - gamma * math.sin(1)),
        "hessian_l_upper_bound_on_unit_ball": max(diagonal) + max(betas) + gamma * math.sin(1),
        "hessian_lipschitz_upper_bound": gamma,
        "certified_residual_control_ball": {
            "radius": certified_radius, "mu": certified_mu, "L": certified_l,
            "theta_upper_bound_both": certified_theta, "q_upper_bound_both": certified_q,
            "scope": "Sufficient local ball for both residual policies once reached. "
                     "The larger starting radii are empirical initializations.",
        },
        "initial_errors": list(initial_radii), "theta_cap": cap, "column_budget": 2,
        "fit_protocol": {
            "maximum_input_error": fit_max_error, "minimum_output_error": fit_min_error,
            "regression": "OLS log10(e_{t+1}) on log10(e_t); all eligible, unweighted transitions over four starts",
            "interpretation": "Finite-window empirical slopes along four radii of one direction. "
                              "CG iteration granularity and floating-point floor affect observable slopes.",
        },
        "residual_protocol": {
            "solve": "||(H+delta I)p+g||/||g||", "theorem": "||Hp+g||/||g||",
            "scale": "p includes the applied step scale for fixed-budget FHaN",
            "damping_identity": "Hp+g=((H+delta I)p+g)-delta*p",
            "threshold_role": "Accepted residual is measured, set by CG rather than imposed as an equality.",
        },
        "methods": results,
    }


def basin_scan():
    # F(w)=0.5||w_perp||^2+z*atan(z)-log(1+z^2)/2, z=u^T w.
    # Along u the undamped Newton map is z-(1+z^2)atan(z).
    radius_bound = 1.0
    global_lipschitz = 9 / (8 * math.sqrt(3))
    sufficient_contraction = global_lipschitz * radius_bound * (1 + radius_bound**2) / 2
    left, right = 1.0, 2.0
    for _ in range(60):
        middle = (left + right) / 2
        if (1 + middle**2) * math.atan(middle) < 2 * middle:
            left = middle
        else:
            right = middle
    threshold = (left + right) / 2
    target = 1e-10
    damping = 0.20
    armijo_c = 1e-4
    round_limit = 60
    divergence = 1e6
    radii = sorted(set(np.geomspace(0.03, 32, 46).tolist() + [radius_bound, .999 * threshold, 1.001 * threshold]))

    def objective(z):
        return z * math.atan(z) - math.log1p(z * z) / 2

    def run(z, method):
        rows = [{"round": 0, "error": abs(z)}]
        for index in range(1, round_limit + 1):
            gradient = math.atan(z)
            hessian = 1 / (1 + z * z)
            shift = damping if method == "damped" else 0.0
            step = -gradient / (hessian + shift)
            scale = 1.0
            if method == "armijo":
                while objective(z + scale * step) > objective(z) + armijo_c * scale * gradient * step:
                    scale /= 2
                    if scale < 2**-50:
                        raise FloatingPointError("Armijo failed to accept a step")
            z += scale * step
            rows.append({"round": index, "error": abs(z), "scale": scale})
            if abs(z) <= target:
                return {"status": "converged", "rounds_to_target": index, "rounds": rows}
            if abs(z) > divergence:
                return {"status": "diverged", "rounds_to_target": None, "rounds": rows}
        return {"status": "round_limit", "rounds_to_target": None, "rounds": rows}

    return {
        "design": "Identical globally convex smooth objectives in R^32 "
                  "F(w)=0.5||w_perp||^2 + z atan(z) - 0.5 log(1+z^2), z=u^T w. "
                  "Scan holds w_perp=0 and evaluates the induced scalar map in FP64; all axial starts.",
        "local_steps": 1, "client_count": CLIENTS, "error_target": target, "round_limit": round_limit,
        "divergence_threshold": divergence, "sufficient_theorem_radius": radius_bound,
        "mu_on_sufficient_ball": 1 / (1 + radius_bound**2), "L_on_sufficient_ball": 1.0,
        "hessian_lipschitz_bound": global_lipschitz, "theorem_q_bar": sufficient_contraction,
        "axial_threshold": threshold, "threshold_definition": "(1+z^2)atan(z)=2z; a nonzero Newton two-cycle",
        "damping_shift": damping, "armijo_c": armijo_c, "armijo_backtrack_factor": 0.5,
        "scan": [
            {"initial_error": start, **{method: run(start, method) for method in ("unit", "damped", "armijo")}}
            for start in radii
        ],
    }


def drift_platform():
    # All directions orthogonal to u have unit curvature. The axial spectra differ.
    curvatures = np.array([2.4, 3.0, 3.6])
    offsets = np.array([-1.0, 0.0, 1.0])
    mean_curvature = float(curvatures.mean())
    root = math.sqrt(mean_curvature)
    hessians = [IDENTITY + (value - 1) * OUTER for value in curvatures]
    # For each client all columns produce the same positive scalar Woodbury core.
    beta = curvatures - RIDGE
    core = beta * (1 + beta / RIDGE) / DIMENSION
    values = 1 / RIDGE - beta**2 / (RIDGE**2 * DIMENSION * np.sqrt(core**2 + SMOOTHING))
    # Uniform operator/relative-gradient bounds in the H_* norm; no grid approximation.
    e = float(np.max(np.abs(1 - mean_curvature * values)))
    h = float(np.max(np.abs(curvatures / mean_curvature - 1)))
    rho = e + (1 + e) * h
    scale = 0.5
    q = 1 - scale * (1 - rho)
    local_steps = 2
    radius = 1.0
    sigma0 = 0.025
    decay = 0.70
    bmax = sigma0 / root
    bbound = (1 + e) * bmax / (1 - rho)
    start = 0.2 * AXIS / root
    t_max = 60
    initial_error = 0.2
    if not (rho < 1 and max(bbound, initial_error) <= radius):
        raise ValueError("Drift construction violates the fixed-budget theorem's hypotheses")

    def error(point):
        return math.sqrt(float(point @ point + (mean_curvature - 1) * (AXIS @ point)**2))

    results = {}
    for label in ("zero", "constant", "decaying"):
        rng = np.random.default_rng(SEED)
        point = start.copy()
        envelope = max(initial_error, 0. if label == "zero" else bbound)
        rows = [{"round": 0, "error_reference": error(point), "error_euclidean": norm(point), "envelope": envelope}]
        for t in range(t_max):
            sigma = {"zero": 0., "constant": sigma0, "decaying": sigma0 * decay**t}[label]
            b = sigma / root
            if label == "constant":
                bound = bbound + q**(local_steps * (t + 1)) * max(initial_error - bbound, 0.)
            else:
                # Iterate the proof's affine one-step bound with the current uniform b_t.
                bound = q**local_steps * envelope + (1 - q**local_steps) * (1 + e) * b / (1 - rho)
            endpoints, endpoint_errors = [], []
            for i, hessian in enumerate(hessians):
                local = point.copy()
                for _ in range(local_steps):
                    gradient = hessian @ local + sigma * offsets[i] * AXIS
                    local += scale * fhan_candidate(gradient, hessian, local, 1, rng)
                    endpoint_errors.append(error(local))
                endpoints.append(local)
            point = np.mean(endpoints, axis=0)
            previous_error = rows[-1]["error_reference"]
            one_round_bound = q**local_steps * previous_error + (
                1 - q**local_steps
            ) * (1 + e) * b / (1 - rho)
            rows.append({
                "round": t + 1, "sigma_in_round": sigma, "b_t_reference_norm": b,
                "error_reference": error(point), "error_euclidean": norm(point),
                "one_round_bound": one_round_bound, "envelope": bound,
                "max_error_of_local_iterates": max(endpoint_errors),
            })
            envelope = bound
        results[label] = rows

    # The axial local map is x -> a_i*x - scale*P_i*sigma*c_i in Euclidean units.
    local_linear = 1 - scale * values * curvatures
    round_linear = float(np.mean(local_linear**local_steps))
    endpoint_bias_at_zero = float(np.mean(-scale * values * sigma0 * offsets * (1 + local_linear)))
    fixed_point = endpoint_bias_at_zero / (1 - round_linear)
    return {
        "design": "Three equally weighted clients with F_ib(w)=w^T H_i w/2 + sigma_t*c_i*u^T w, "
                  "H_i=I+(h_i-1)uu^T, and offsets (-1,0,+1). "
                  "The global objective is fixed and w*=0. Different inverse curvatures give "
                  "a nonzero mean endpoint displacement despite zero mean gradients at w*=0.",
        "drift_schedule": "sigma_t=0, sigma0, or sigma0*0.70^t. "
                          "Vanishing drift uses a round-dependent minibatch objective.",
        "theorem": "Fixed-budget local contraction, H_* norm. "
                   "For decreasing b_t, iterate the proof's affine bound with the current b_t.",
        "error_norm": "H_* norm", "axial_client_curvatures": curvatures.tolist(),
        "axial_client_gradient_coefficients": offsets.tolist(), "local_steps": local_steps,
        "column_budget": 1, "local_step_size": scale, "ball_radius": radius,
        "sigma0": sigma0, "decay": decay, "initial_error_reference": initial_error,
        "uniform_constants": {"e": e, "h": h, "rho": rho, "q": q, "bmax": bmax, "B": bbound},
        "client_axial_preconditioner_values": values.tolist(), "global_gradient_at_zero_norm": 0.,
        "mean_axial_endpoint_shift_at_zero_constant_drift": endpoint_bias_at_zero,
        "predicted_constant_platform_reference": root * abs(fixed_point),
        "measured_constant_platform_reference": float(np.mean([row["error_reference"] for row in results["constant"][-10:]])),
        "measured_constant_platform_euclidean": float(np.mean([row["error_euclidean"] for row in results["constant"][-10:]])),
        "rounds": results,
    }


def compute():
    return {
        "schema_version": 1, "device": "CPU", "dtype": np.dtype(np.float64).name,
        "python": platform.python_version(), "numpy": np.__version__,
        "sampling_seed": SEED, "dimension": DIMENSION, "round_error_reporting_floor": FLOOR,
        "fhan_ridge": RIDGE, "fhan_woodbury_smoothing": SMOOTHING,
        "quadratic_scaling": quadratic_scaling(), "smooth_orders": smooth_orders(),
        "basin_scan": basin_scan(), "drift_platform": drift_platform(),
    }
