"""Smooth concave ellipsoidal SOCP solver, KKT differentiable layer, Leverage Dial, and simplex baselines.

Grounding:
- Yeh et al. (2025), *End-to-End Conformal Calibration for Optimization Under Uncertainty*
  [models/algo_traiding/Yeh_2025_E2E_Conformal_Calibration.pdf | pp. 7, 23 | Prop. 3.3, App. C.2].
- Charbonnier et al. (1997) smooth turnover regularizer & Leverage Dial exposure control
  [notes/02_conformal_portfolio/Аналитический_отчет_Проблематика_и_перспективы_гладкой_конформной_оптимизации_портфеля.pdf | pp. 2, 5 | Sec. 3.2, 5.3].
- Duchi et al. (2008) O(N log N) Euclidean simplex projection; Spinu (2013) convex ERC log-barrier;
  Rockafellar & Uryasev (2000) Min-CVaR convex formulation.
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch

SOCPMode = Literal["socp", "markowitz", "box_lp"]
SolverBackend = Literal["auto", "native", "cvxpy"]

_HAS_CVXPY: bool = importlib.util.find_spec("cvxpy") is not None


@dataclass(frozen=True)
class SOCPSolveResult:
    """Primal/dual solution and risk-budgeted allocation of one smooth Stage 2 portfolio step."""

    weights_simplex: np.ndarray  # [N] float64
    leverage_c: float
    weights_risky: np.ndarray  # [N] float64
    cash_weight: float
    objective: float
    expected_return: float
    ellipsoid_sigma: float
    worst_case_loss: float
    solver_ms: float
    n_iter: int
    kkt_residual: float


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Project a 1D vector ``v [n]`` onto the unit simplex ``Delta_n`` in ``O(n log n)`` (Duchi et al., 2008)."""
    arr = np.asarray(v, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"project_simplex expects a non-empty 1D array, got shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("project_simplex received non-finite entries")
    if arr.size == 1:
        return np.ones(1, dtype=np.float64)
    u = np.sort(arr)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, arr.size + 1, dtype=np.float64)
    rho = int(np.nonzero(u - cssv / ind > 0.0)[0][-1])
    theta = float(cssv[rho]) / float(rho + 1)
    return np.maximum(arr - theta, 0.0)


def project_capped_simplex(v: np.ndarray, w_max: float) -> np.ndarray:
    """Project a 1D vector ``v [n]`` onto the capped simplex ``{0 <= w <= eff_w_max, sum(w) == 1}`` in ``O(n log n)``."""
    arr = np.asarray(v, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"project_capped_simplex expects a non-empty 1D array, got shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("project_capped_simplex received non-finite entries")
    if not (math.isfinite(w_max) and float(w_max) > 0.0):
        raise ValueError(f"project_capped_simplex requires finite w_max > 0, got {w_max}")
    if float(w_max) >= 1.0:
        return project_simplex(arr)
    n = arr.size
    if n == 1:
        return np.ones(1, dtype=np.float64)
    u = max(min(float(w_max), 1.0), 1.0 / float(n))
    if u * float(n) <= 1.0 + 1e-15:
        return np.full(n, 1.0 / float(n), dtype=np.float64)

    bps = np.sort(np.concatenate([arr - u, arr]))
    lo = 0
    hi = bps.size - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        s_mid = float(np.sum(np.clip(arr - bps[mid], 0.0, u)))
        if s_mid >= 1.0:
            lo = mid
        else:
            hi = mid

    lo_val = float(bps[lo])
    hi_val = float(bps[hi])
    if hi_val - lo_val <= 1e-16:
        theta = lo_val
    else:
        t_mid = 0.5 * (lo_val + hi_val)
        upper = (arr - t_mid) >= u
        free = ((arr - t_mid) > 0.0) & (~upper)
        if np.any(free):
            theta = (float(np.sum(upper)) * u + float(np.sum(arr[free])) - 1.0) / float(np.sum(free))
            theta = min(max(theta, lo_val), hi_val)
        else:
            theta = t_mid

    if abs(float(np.sum(np.clip(arr - theta, 0.0, u))) - 1.0) > 1e-13:
        s_lo = float(np.sum(np.clip(arr - lo_val, 0.0, u)))
        s_hi = float(np.sum(np.clip(arr - hi_val, 0.0, u)))
        b_lo = lo_val if s_lo >= 1.0 else float(bps[0])
        b_hi = hi_val if s_hi <= 1.0 else float(bps[-1])
        for _ in range(60):
            b_mid = 0.5 * (b_lo + b_hi)
            if float(np.sum(np.clip(arr - b_mid, 0.0, u))) >= 1.0:
                b_lo = b_mid
            else:
                b_hi = b_mid
        theta = 0.5 * (b_lo + b_hi)

    return np.ascontiguousarray(np.clip(arr - theta, 0.0, u), dtype=np.float64)


def _capped_simplex_fw_gap(w: np.ndarray, g: np.ndarray, u: float) -> float:
    """Compute exact Frank-Wolfe duality gap ``max_{0 <= v <= u, sum(v)=1} <g, w - v>`` in ``O(n)``."""
    if u >= 1.0 - 1e-15:
        min_dot = float(np.min(g))
    else:
        k_full = min(w.size, math.floor(1.0 / u))
        rem = max(0.0, 1.0 - float(k_full) * u)
        part = np.partition(g, k_full) if k_full < g.size else g
        min_dot = u * float(np.sum(part[:k_full])) + (
            rem * float(part[k_full]) if (k_full < g.size and rem > 0.0) else 0.0
        )
    return max(0.0, float(np.dot(w, g)) - min_dot)


def compute_leverage_dial(
    expected_return: float,
    ellipsoid_sigma: float,
    radius: float,
    *,
    tau_risk: float | None,
    c_min: float = 0.0,
) -> tuple[float, float]:
    """Scale risky simplex exposure ``c_star in [c_min, 1]`` to satisfy conformal worst-case loss budget ``tau_risk``."""
    if not (0.0 <= c_min <= 1.0):
        raise ValueError(f"c_min must lie in [0, 1], got {c_min}")
    raw_worst_loss = max(0.0, float(radius) * float(ellipsoid_sigma) - float(expected_return))
    if tau_risk is None:
        return 1.0, raw_worst_loss
    if tau_risk <= 0.0:
        raise ValueError(f"tau_risk must be > 0 when provided, got {tau_risk}")
    denom = max(raw_worst_loss, float(tau_risk))
    c_star = float(np.clip(float(tau_risk) / denom, float(c_min), 1.0))
    return c_star, float(c_star * raw_worst_loss)


def _validate_active_mask(n_assets: int, active_mask: np.ndarray | None) -> np.ndarray:
    if active_mask is None:
        return np.ones(n_assets, dtype=bool)
    mask = np.asarray(active_mask, dtype=bool)
    if mask.shape != (n_assets,):
        raise ValueError(f"active_mask shape mismatch: expected ({n_assets},), got {mask.shape}")
    if not np.any(mask):
        raise ValueError("active_mask must contain at least one active asset")
    return mask


def _solve_active_native(
    *,
    lin_reward: np.ndarray,  # [n]
    factor_f: np.ndarray,  # [n, K]
    diag_d: np.ndarray,  # [n]
    radius: float,
    w_prev: np.ndarray | None,  # [n] | None
    eps_w: float,
    eps_tc: float,
    lambda_tc: float,
    eff_lambda_div: float,
    mode: SOCPMode,
    markowitz_risk_aversion: float,
    tol: float,
    max_iter: int,
    init_w: np.ndarray | None,
    w_max: float = 1.0,
) -> tuple[np.ndarray, float, float, int]:
    """Solve active-subset convex objective on capped simplex via adaptive-restart FISTA + Woodbury active-set Newton."""
    n, k_fac = factor_f.shape
    eff_w_max = max(min(float(w_max), 1.0), 1.0 / float(n))

    def eval_fg(x: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, float]:
        return _eval_active_obj_grad(
            x,
            lin_reward=lin_reward,
            factor_f=factor_f,
            diag_d=diag_d,
            radius=radius,
            w_prev=w_prev,
            eps_w=eps_w,
            eps_tc=eps_tc,
            lambda_tc=lambda_tc,
            eff_lambda_div=eff_lambda_div,
            mode=mode,
            markowitz_risk_aversion=markowitz_risk_aversion,
        )

    if n == 1 or eff_w_max * float(n) <= 1.0 + 1e-15:
        w_unif = np.full(n, 1.0 / float(n), dtype=np.float64)
        val_unif, _, _, _ = eval_fg(w_unif)
        return w_unif, val_unif, 0.0, 0

    if init_w is None:
        w = np.full(n, 1.0 / float(n), dtype=np.float64)
    else:
        w = project_capped_simplex(init_w, eff_w_max)

    use_tc = w_prev is not None and lambda_tc > 0.0
    eye_k = np.eye(k_fac, dtype=np.float64)
    target_tol = min(max(float(tol), 1e-15), 1e-12)

    def woodbury_newton_dir(
        x: np.ndarray,
        gw: np.ndarray,
        ftx: np.ndarray,
        sig_eps: float,
        idx: np.ndarray,
    ) -> np.ndarray:
        fs = factor_f[idx]  # [m, K]
        ds = diag_d[idx]  # [m]
        gs = gw[idx]  # [m]
        ones = np.ones(idx.size, dtype=np.float64)

        if mode == "socp":
            c_quad = float(radius) / sig_eps
            ps = fs @ ftx + ds * x[idx]  # [m]
            gamma_p = float(radius) / (sig_eps * sig_eps * sig_eps)
        elif mode == "markowitz":
            c_quad = float(markowitz_risk_aversion)
            ps = np.zeros(idx.size, dtype=np.float64)
            gamma_p = 0.0
        else:
            c_quad = 0.0
            ps = np.zeros(idx.size, dtype=np.float64)
            gamma_p = 0.0

        diag_part = c_quad * ds + eff_lambda_div
        if use_tc and w_prev is not None:
            diff = x[idx] - w_prev[idx]
            stc = np.sqrt(diff * diff + eps_tc * eps_tc)
            diag_part = diag_part + lambda_tc * (eps_tc * eps_tc) / (stc * stc * stc)
        reg = max(1e-12, 1e-10 * float(np.mean(diag_part))) if float(np.max(diag_part)) > 0.0 else 1e-8
        inv_d = 1.0 / (diag_part + reg)

        if gamma_p > 0.0:
            rhs = np.column_stack([gs, ones, ps])  # [m, 3]
        else:
            rhs = np.column_stack([gs, ones])  # [m, 2]
        inv_d_rhs = inv_d[:, None] * rhs

        if k_fac > 0 and c_quad > 0.0:
            inv_d_fs = inv_d[:, None] * fs  # [m, K]
            cap = eye_k + c_quad * (fs.T @ inv_d_fs)  # [K, K]
            h0_inv_rhs = inv_d_rhs - c_quad * (inv_d_fs @ np.linalg.solve(cap, fs.T @ inv_d_rhs))
        else:
            h0_inv_rhs = inv_d_rhs

        if gamma_p > 0.0:
            u_p = h0_inv_rhs[:, 2]
            denom = max(1.0 - gamma_p * float(np.dot(ps, u_p)), 1e-12)
            pt_v = ps @ h0_inv_rhs[:, :2]  # [2]
            sol = h0_inv_rhs[:, :2] + (gamma_p / denom) * u_p[:, None] * pt_v[None, :]
        else:
            sol = h0_inv_rhs

        v1, v2 = sol[:, 0], sol[:, 1]
        denom_v2 = max(float(np.dot(ones, v2)), 1e-18)
        nu = -float(np.dot(ones, v1)) / denom_v2
        return -(v1 + nu * v2)

    lip_init = eff_lambda_div + (lambda_tc / max(eps_tc, 1e-8) if use_tc else 0.0)
    if mode == "socp":
        lip_init += float(np.max(diag_d)) * max(float(radius), 0.0) / max(np.sqrt(eps_w), 1e-6) * 1e-3
    elif mode == "markowitz":
        lip_init += float(markowitz_risk_aversion) * max(float(np.max(diag_d)), 1e-4)
    lip = float(np.clip(lip_init, 1e-2, 50.0))

    fista_budget = min(25, max(1, max_iter // 4))
    newton_budget = max(1, max_iter - fista_budget)
    y = w.copy()
    t_fista = 1.0
    n_iter = 0

    for _ in range(fista_budget):
        fy, gy, _, _ = eval_fg(y)
        if (
            _capped_simplex_fw_gap(y, gy, eff_w_max) <= target_tol
            and np.all(y >= -1e-14)
            and np.all(y <= eff_w_max + 1e-14)
        ):
            w = project_capped_simplex(y, eff_w_max)
            break
        n_iter += 1
        w_cand = w
        for _ in range(25):
            w_cand = project_capped_simplex(y - gy / lip, eff_w_max)
            diff = w_cand - y
            fc, _, _, _ = eval_fg(w_cand)
            if fc <= fy + float(np.dot(gy, diff)) + 0.5 * lip * float(np.dot(diff, diff)) + 1e-15:
                break
            lip *= 2.0
        if float(np.dot(y - w_cand, w_cand - w)) > 0.0:
            t_next = 1.0
            y = w_cand.copy()
        else:
            t_next = 0.5 * (1.0 + float(np.sqrt(1.0 + 4.0 * t_fista * t_fista)))
            y = w_cand + ((t_fista - 1.0) / t_next) * (w_cand - w)
        w = w_cand
        t_fista = t_next
        lip = max(lip * 0.85, 1e-4)

    enter_slack = 0.1 * max(target_tol, 1e-14)
    for _ in range(newton_budget):
        fw, gw, ftx, sig_eps = eval_fg(w)
        gap = _capped_simplex_fw_gap(w, gw, eff_w_max)
        if gap <= target_tol:
            return w, fw, gap, n_iter
        n_iter += 1

        at_lower = w <= 1e-13
        at_upper = (w >= eff_w_max - 1e-13) & (~at_lower)
        interior = (~at_lower) & (~at_upper)
        if np.any(interior):
            weights_int = w[interior] * (eff_w_max - w[interior])
            sum_w_int = float(np.sum(weights_int))
            dual_nu = (
                float(np.average(gw[interior], weights=weights_int))
                if sum_w_int > 0.0
                else float(np.mean(gw[interior]))
            )
        else:
            hi_u = float(np.max(gw[at_upper])) if np.any(at_upper) else float(np.min(gw))
            lo_l = float(np.min(gw[at_lower])) if np.any(at_lower) else float(np.max(gw))
            dual_nu = 0.5 * (hi_u + lo_l)

        frozen_lower = at_lower & (gw >= dual_nu - enter_slack)
        frozen_upper = at_upper & (gw <= dual_nu + enter_slack)
        free = np.flatnonzero(~(frozen_lower | frozen_upper))
        accepted = False
        if free.size >= 2:
            d_free = woodbury_newton_dir(w, gw, ftx, sig_eps, free)
            bad_zero = at_lower[free] & (d_free <= 0.0)
            bad_upper = at_upper[free] & (d_free >= 0.0)
            if np.any(bad_zero | bad_upper):
                frozen_lower[free[bad_zero]] = True
                frozen_upper[free[bad_upper]] = True
                free = free[~(bad_zero | bad_upper)]
                if free.size >= 2:
                    d_free = woodbury_newton_dir(w, gw, ftx, sig_eps, free)
            fixed_upper_idx = np.flatnonzero(frozen_upper)
            rem_mass = 1.0 - float(fixed_upper_idx.size) * eff_w_max
            if free.size >= 2 and 1e-14 < rem_mass < float(free.size) * eff_w_max - 1e-14:
                alpha = 1.0
                cap_ratio = eff_w_max / rem_mass
                for _ in range(25):
                    trial_sub = w[free] + alpha * d_free
                    w_sub = np.minimum(
                        rem_mass * project_capped_simplex(trial_sub / rem_mass, cap_ratio),
                        eff_w_max,
                    )
                    w_cand = np.zeros_like(w)
                    w_cand[fixed_upper_idx] = eff_w_max
                    w_cand[free] = w_sub
                    diff = w_cand - w
                    directional = float(np.dot(gw, diff))
                    if directional < 0.0:
                        fc, _, _, _ = eval_fg(w_cand)
                        if fc <= fw + 1e-4 * directional + 1e-15:
                            w = w_cand
                            accepted = True
                            break
                    alpha *= 0.5

        if not accepted:
            step_lip = max(lip, 1e-3)
            moved = False
            for _ in range(35):
                w_cand = project_capped_simplex(w - gw / step_lip, eff_w_max)
                diff = w_cand - w
                fc, _, _, _ = eval_fg(w_cand)
                if fc <= fw + float(np.dot(gw, diff)) + 0.5 * step_lip * float(np.dot(diff, diff)) + 1e-15:
                    moved = float(np.max(np.abs(diff))) > 1e-16
                    w = w_cand
                    lip = step_lip
                    break
                step_lip *= 2.0
            if not moved:
                break

    fw, gw, _, _ = eval_fg(w)
    gap = _capped_simplex_fw_gap(w, gw, eff_w_max)
    return w, fw, gap, n_iter


def _eval_active_obj_grad(
    x: np.ndarray,
    *,
    lin_reward: np.ndarray,
    factor_f: np.ndarray,
    diag_d: np.ndarray,
    radius: float,
    w_prev: np.ndarray | None,
    eps_w: float,
    eps_tc: float,
    lambda_tc: float,
    eff_lambda_div: float,
    mode: SOCPMode,
    markowitz_risk_aversion: float,
) -> tuple[float, np.ndarray, np.ndarray, float]:
    """Evaluate active-subset convex objective ``g(x)`` and gradient ``grad_x g(x)`` in ``O(n K)``."""
    ftx = factor_f.T @ x  # [K]
    dx = diag_d * x  # [n]
    quad = max(0.0, float(np.dot(ftx, ftx) + np.dot(x, dx)))
    sig_eps = float(np.sqrt(quad + eps_w))

    val = -float(np.dot(x, lin_reward)) + 0.5 * eff_lambda_div * float(np.dot(x, x))
    grad = -lin_reward + eff_lambda_div * x

    if mode == "socp":
        p = factor_f @ ftx + dx  # [n]
        val += float(radius) * sig_eps
        grad = grad + (float(radius) / sig_eps) * p
    elif mode == "markowitz":
        p = factor_f @ ftx + dx  # [n]
        val += 0.5 * float(markowitz_risk_aversion) * quad
        grad = grad + float(markowitz_risk_aversion) * p

    if w_prev is not None and lambda_tc > 0.0:
        diff = x - w_prev
        stc = np.sqrt(diff * diff + eps_tc * eps_tc)
        val += float(lambda_tc) * float(np.sum(stc - eps_tc))
        grad = grad + float(lambda_tc) * (diff / stc)

    return val, grad, ftx, sig_eps


def _solve_active_cvxpy(
    *,
    lin_reward: np.ndarray,
    factor_f: np.ndarray,
    diag_d: np.ndarray,
    radius: float,
    w_prev: np.ndarray | None,
    eps_w: float,
    eps_tc: float,
    lambda_tc: float,
    eff_lambda_div: float,
    mode: SOCPMode,
    markowitz_risk_aversion: float,
    tol: float,
    max_iter: int,
    w_max: float = 1.0,
) -> tuple[np.ndarray, float, float, int]:
    """Optional ``cvxpy`` (Clarabel/ECOS) backend when ``cvxpy`` is installed and requested."""
    if not _HAS_CVXPY:
        raise RuntimeError("backend='cvxpy' requested, but cvxpy is not installed in the active environment.")
    cp: Any = importlib.import_module("cvxpy")

    n = lin_reward.size
    eff_w_max = max(min(float(w_max), 1.0), 1.0 / float(n))
    if n == 1 or eff_w_max * float(n) <= 1.0 + 1e-15:
        w_unif = np.full(n, 1.0 / float(n), dtype=np.float64)
        val_unif, _, _, _ = _eval_active_obj_grad(
            w_unif,
            lin_reward=lin_reward,
            factor_f=factor_f,
            diag_d=diag_d,
            radius=radius,
            w_prev=w_prev,
            eps_w=eps_w,
            eps_tc=eps_tc,
            lambda_tc=lambda_tc,
            eff_lambda_div=eff_lambda_div,
            mode=mode,
            markowitz_risk_aversion=markowitz_risk_aversion,
        )
        return w_unif, val_unif, 0.0, 0

    w_var = cp.Variable(n, nonneg=True)
    expr: Any = -lin_reward @ w_var
    if mode == "socp" and radius > 0.0:
        cone_vec = cp.hstack([factor_f.T @ w_var, cp.multiply(np.sqrt(diag_d), w_var), np.sqrt(eps_w)])
        expr = expr + float(radius) * cp.norm2(cone_vec)
    elif mode == "markowitz" and markowitz_risk_aversion > 0.0:
        expr = expr + 0.5 * float(markowitz_risk_aversion) * (
            cp.sum_squares(factor_f.T @ w_var) + cp.sum(cp.multiply(diag_d, cp.square(w_var)))
        )
    if w_prev is not None and lambda_tc > 0.0:
        tc_mat = cp.vstack([w_var - w_prev, np.full(n, eps_tc, dtype=np.float64)])
        expr = expr + float(lambda_tc) * cp.sum(cp.norm(tc_mat, axis=0) - eps_tc)
    if eff_lambda_div > 0.0:
        expr = expr + 0.5 * float(eff_lambda_div) * cp.sum_squares(w_var)

    constraints: list[Any] = [cp.sum(w_var) == 1.0]
    if eff_w_max < 1.0:
        constraints.append(w_var <= eff_w_max)
    prob = cp.Problem(cp.Minimize(expr), constraints)
    solved = False
    solver_errors: list[str] = []
    for solver_name in ("CLARABEL", "ECOS", "SCS"):
        if solver_name in cp.installed_solvers():
            try:
                prob.solve(solver=solver_name, max_iter=max_iter)
                if w_var.value is not None:
                    solved = True
                    break
            except (cp.error.SolverError, ValueError, RuntimeError) as exc:
                solver_errors.append(f"{solver_name}: {exc}")
    if not solved or w_var.value is None:
        prob.solve()
    if w_var.value is None:
        raise RuntimeError(f"cvxpy failed to solve SOCP (status={prob.status}, errors={solver_errors})")

    w_sol = project_capped_simplex(np.asarray(w_var.value, dtype=np.float64), eff_w_max)
    val, grad, _, _ = _eval_active_obj_grad(
        w_sol,
        lin_reward=lin_reward,
        factor_f=factor_f,
        diag_d=diag_d,
        radius=radius,
        w_prev=w_prev,
        eps_w=eps_w,
        eps_tc=eps_tc,
        lambda_tc=lambda_tc,
        eff_lambda_div=eff_lambda_div,
        mode=mode,
        markowitz_risk_aversion=markowitz_risk_aversion,
    )
    gap = _capped_simplex_fw_gap(w_sol, grad, eff_w_max)
    n_it = int(getattr(prob.solver_stats, "num_iters", 0) or 0)
    if gap > max(tol * 10.0, 1e-8):
        return _solve_active_native(
            lin_reward=lin_reward,
            factor_f=factor_f,
            diag_d=diag_d,
            radius=radius,
            w_prev=w_prev,
            eps_w=eps_w,
            eps_tc=eps_tc,
            lambda_tc=lambda_tc,
            eff_lambda_div=eff_lambda_div,
            mode=mode,
            markowitz_risk_aversion=markowitz_risk_aversion,
            tol=tol,
            max_iter=max_iter,
            init_w=w_sol,
            w_max=eff_w_max,
        )
    return w_sol, val, gap, n_it


def solve_smooth_socp(
    mu_eff: np.ndarray,
    factor_f: np.ndarray,
    diag_d: np.ndarray,
    radius: float,
    *,
    active_mask: np.ndarray | None = None,
    w_prev: np.ndarray | None = None,
    eps_w: float = 1e-8,
    eps_tc: float = 1e-4,
    lambda_tc: float = 0.0,
    lambda_div: float = 0.0,
    tau_risk: float | None = None,
    c_min: float = 0.0,
    mode: Literal["socp", "markowitz", "box_lp"] = "socp",
    box_lower: np.ndarray | None = None,
    markowitz_risk_aversion: float = 5.0,
    backend: Literal["auto", "native", "cvxpy"] = "auto",
    tol: float = 1e-9,
    max_iter: int = 400,
    init_w: np.ndarray | None = None,
    w_max: float = 1.0,
) -> SOCPSolveResult:
    """Minimize smooth Stage 2 portfolio objective ``g(w)`` over capped simplex with ``w[~active_mask] = 0``."""
    t_start = time.perf_counter()

    mu = np.asarray(mu_eff, dtype=np.float64)
    f_mat = np.asarray(factor_f, dtype=np.float64)
    d_vec = np.asarray(diag_d, dtype=np.float64)
    if mu.ndim != 1 or mu.size == 0:
        raise ValueError(f"mu_eff must be non-empty 1D [N], got shape={mu.shape}")
    n_assets = mu.size
    if f_mat.ndim != 2 or f_mat.shape[0] != n_assets:
        raise ValueError(f"factor_f must have shape ({n_assets}, K), got {f_mat.shape}")
    if d_vec.shape != (n_assets,):
        raise ValueError(f"diag_d must have shape ({n_assets},), got {d_vec.shape}")
    if np.any(d_vec < 0.0):
        raise ValueError("diag_d entries must be non-negative")
    if eps_w <= 0.0 or eps_tc <= 0.0:
        raise ValueError(f"eps_w and eps_tc must be > 0, got eps_w={eps_w}, eps_tc={eps_tc}")
    if radius < 0.0:
        raise ValueError(f"radius must be >= 0, got {radius}")
    if lambda_tc < 0.0 or lambda_div < 0.0:
        raise ValueError(f"lambda_tc and lambda_div must be >= 0, got ({lambda_tc}, {lambda_div})")
    if mode not in ("socp", "markowitz", "box_lp"):
        raise ValueError(f"Invalid mode={mode!r}; expected 'socp', 'markowitz', or 'box_lp'")
    if backend not in ("auto", "native", "cvxpy"):
        raise ValueError(f"Invalid backend={backend!r}; expected 'auto', 'native', or 'cvxpy'")
    if not (math.isfinite(w_max) and 0.0 < float(w_max) <= 1.0):
        raise ValueError(f"w_max must lie in (0, 1], got {w_max}")

    mask = _validate_active_mask(n_assets, active_mask)
    n_active = int(np.sum(mask))
    eff_w_max = max(min(float(w_max), 1.0), 1.0 / float(n_active))

    w_prev_full: np.ndarray | None = None
    w_prev_act: np.ndarray | None = None
    if w_prev is not None:
        w_prev_full = np.asarray(w_prev, dtype=np.float64)
        if w_prev_full.shape != (n_assets,):
            raise ValueError(f"w_prev must have shape ({n_assets},), got {w_prev_full.shape}")
        w_prev_act = w_prev_full[mask]

    init_act: np.ndarray | None = None
    if init_w is not None:
        init_arr = np.asarray(init_w, dtype=np.float64)
        if init_arr.shape == (n_assets,):
            init_act = init_arr[mask]
        elif init_arr.shape == (int(np.sum(mask)),):
            init_act = init_arr
        else:
            raise ValueError(f"init_w has incompatible shape {init_arr.shape}")

    if mode == "box_lp":
        if box_lower is None:
            raise ValueError("box_lower must be provided when mode='box_lp'")
        box_arr = np.asarray(box_lower, dtype=np.float64)
        if box_arr.shape != (n_assets,):
            raise ValueError(f"box_lower must have shape ({n_assets},), got {box_arr.shape}")
        lin_reward_act = np.where(np.isfinite(box_arr[mask]), box_arr[mask], 0.0)
        eff_lambda_div = max(float(lambda_div), 1e-8)
    else:
        lin_reward_act = np.where(np.isfinite(mu[mask]), mu[mask], 0.0)
        eff_lambda_div = float(lambda_div)

    f_act = np.where(np.isfinite(f_mat[mask]), f_mat[mask], 0.0)
    d_act = np.where(np.isfinite(d_vec[mask]), d_vec[mask], 0.0)

    resolved_backend = ("cvxpy" if _HAS_CVXPY else "native") if backend == "auto" else backend
    if resolved_backend == "cvxpy":
        w_act, obj_act, gap, n_it = _solve_active_cvxpy(
            lin_reward=lin_reward_act,
            factor_f=f_act,
            diag_d=d_act,
            radius=float(radius),
            w_prev=w_prev_act,
            eps_w=float(eps_w),
            eps_tc=float(eps_tc),
            lambda_tc=float(lambda_tc),
            eff_lambda_div=eff_lambda_div,
            mode=mode,
            markowitz_risk_aversion=float(markowitz_risk_aversion),
            tol=float(tol),
            max_iter=int(max_iter),
            w_max=eff_w_max,
        )
    else:
        w_act, obj_act, gap, n_it = _solve_active_native(
            lin_reward=lin_reward_act,
            factor_f=f_act,
            diag_d=d_act,
            radius=float(radius),
            w_prev=w_prev_act,
            eps_w=float(eps_w),
            eps_tc=float(eps_tc),
            lambda_tc=float(lambda_tc),
            eff_lambda_div=eff_lambda_div,
            mode=mode,
            markowitz_risk_aversion=float(markowitz_risk_aversion),
            tol=float(tol),
            max_iter=int(max_iter),
            init_w=init_act,
            w_max=eff_w_max,
        )

    w_full = np.zeros(n_assets, dtype=np.float64)
    w_full[mask] = w_act

    inactive_tc = 0.0
    if w_prev_full is not None and lambda_tc > 0.0 and not np.all(mask):
        inactive_prev = w_prev_full[~mask]
        inactive_tc = float(lambda_tc) * float(np.sum(np.sqrt(inactive_prev * inactive_prev + eps_tc * eps_tc) - eps_tc))
    total_objective = float(obj_act + inactive_tc)

    mu_clean = np.where(mask & np.isfinite(mu), mu, 0.0)
    expected_return = float(np.dot(w_full, mu_clean))
    ft_w = f_act.T @ w_act
    quad_w = max(0.0, float(np.dot(ft_w, ft_w) + np.dot(d_act, w_act * w_act)))
    ellipsoid_sigma = float(np.sqrt(quad_w + eps_w))

    leverage_c, worst_case_loss = compute_leverage_dial(
        expected_return=expected_return,
        ellipsoid_sigma=ellipsoid_sigma,
        radius=float(radius),
        tau_risk=tau_risk,
        c_min=c_min,
    )
    weights_risky = leverage_c * w_full
    cash_weight = float(1.0 - leverage_c)

    feas_err = max(
        abs(float(np.sum(w_full)) - 1.0),
        float(np.max(np.maximum(-w_full, 0.0))),
        float(np.max(np.maximum(w_act - eff_w_max, 0.0))),
    )
    kkt_residual = float(max(gap, feas_err))
    solver_ms = float((time.perf_counter() - t_start) * 1000.0)

    return SOCPSolveResult(
        weights_simplex=w_full,
        leverage_c=leverage_c,
        weights_risky=weights_risky,
        cash_weight=cash_weight,
        objective=total_objective,
        expected_return=expected_return,
        ellipsoid_sigma=ellipsoid_sigma,
        worst_case_loss=worst_case_loss,
        solver_ms=solver_ms,
        n_iter=n_it,
        kkt_residual=kkt_residual,
    )


class _DifferentiableSOCPFunction(torch.autograd.Function):
    """Exact KKT implicit differentiation on the free interior support ``S = {j in A : 0 < w_j^* < eff_w_max}``."""

    @staticmethod
    def forward(
        ctx: Any,
        mu_eff: torch.Tensor,  # [N]
        factor_f: torch.Tensor,  # [N, K]
        diag_d: torch.Tensor,  # [N]
        r_fixed: torch.Tensor,  # [] or [1]
        w_prev_tensor: torch.Tensor,  # [N] (dummy zeros when has_w_prev is False)
        active_mask_np: np.ndarray,  # [N] bool
        has_w_prev: bool,
        eps_w: float,
        eps_tc: float,
        lambda_tc: float,
        lambda_div: float,
        tol: float,
        max_iter: int,
        w_max: float,
    ) -> torch.Tensor:
        mu_np = mu_eff.detach().cpu().to(dtype=torch.float64).numpy()
        f_np = factor_f.detach().cpu().to(dtype=torch.float64).numpy()
        d_np = diag_d.detach().cpu().to(dtype=torch.float64).numpy()
        r_val = float(r_fixed.detach().cpu().to(dtype=torch.float64).reshape(()).item())
        w_prev_np = (
            w_prev_tensor.detach().cpu().to(dtype=torch.float64).numpy() if has_w_prev else None
        )
        n_active = int(np.sum(active_mask_np))
        eff_w_max = max(min(float(w_max), 1.0), 1.0 / float(n_active))

        res = solve_smooth_socp(
            mu_eff=mu_np,
            factor_f=f_np,
            diag_d=d_np,
            radius=r_val,
            active_mask=active_mask_np,
            w_prev=w_prev_np,
            eps_w=eps_w,
            eps_tc=eps_tc,
            lambda_tc=lambda_tc,
            lambda_div=lambda_div,
            mode="socp",
            backend="native",
            tol=min(tol, 1e-15),
            max_iter=max_iter,
            w_max=float(w_max),
        )
        w_star = torch.from_numpy(res.weights_simplex).to(device=mu_eff.device, dtype=mu_eff.dtype)

        ctx.save_for_backward(
            mu_eff.detach(),
            factor_f.detach(),
            diag_d.detach(),
            r_fixed.detach(),
            w_prev_tensor.detach(),
        )
        ctx.w_star_np = res.weights_simplex
        ctx.active_mask_np = active_mask_np
        ctx.has_w_prev = has_w_prev
        ctx.eps_w = float(eps_w)
        ctx.eps_tc = float(eps_tc)
        ctx.lambda_tc = float(lambda_tc)
        ctx.lambda_div = float(lambda_div)
        ctx.eff_w_max = eff_w_max
        return w_star

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        need_grads = ctx.needs_input_grad[:5]
        if not any(need_grads):
            return (None,) * 14

        mu_saved, f_saved, d_saved, r_saved, w_prev_saved = ctx.saved_tensors
        w_star_np: np.ndarray = ctx.w_star_np
        active_mask_np: np.ndarray = ctx.active_mask_np
        eff_w_max: float = ctx.eff_w_max
        supp_idx = np.flatnonzero(
            active_mask_np & (w_star_np > 1e-10) & (w_star_np < eff_w_max - 1e-10)
        )
        m_supp = int(supp_idx.size)

        def zero_like_or_none(tensor: torch.Tensor, needed: bool) -> torch.Tensor | None:
            return torch.zeros_like(tensor) if needed else None

        if m_supp <= 1:
            return (
                zero_like_or_none(mu_saved, need_grads[0]),
                zero_like_or_none(f_saved, need_grads[1]),
                zero_like_or_none(d_saved, need_grads[2]),
                zero_like_or_none(r_saved, need_grads[3]),
                zero_like_or_none(w_prev_saved, need_grads[4]),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        u_full_np = grad_output.detach().cpu().to(dtype=torch.float64).numpy()
        u_s = u_full_np[supp_idx]  # [m]
        w_s = w_star_np[supp_idx]  # [m]
        w_act_np = np.where(active_mask_np, w_star_np, 0.0)  # [N]

        f_all_np = f_saved.detach().cpu().to(dtype=torch.float64).numpy()  # [N, K]
        d_all_np = d_saved.detach().cpu().to(dtype=torch.float64).numpy()  # [N]
        f_s_np = f_all_np[supp_idx]  # [m, K]
        d_s_np = d_all_np[supp_idx]  # [m]
        r_val = float(r_saved.detach().cpu().to(dtype=torch.float64).reshape(()).item())
        eps_w = ctx.eps_w
        eps_tc = ctx.eps_tc
        lambda_tc = ctx.lambda_tc
        lambda_div = ctx.lambda_div

        ft_w = f_all_np.T @ w_act_np  # [K]
        quad = max(0.0, float(np.dot(ft_w, ft_w) + np.dot(d_all_np, w_act_np * w_act_np)))
        sig = float(np.sqrt(quad + eps_w))
        p_s = f_s_np @ ft_w + d_s_np * w_s  # [m_supp]

        c_quad = r_val / sig
        gamma_p = r_val / (sig * sig * sig)
        diag_h = c_quad * d_s_np + lambda_div + 1e-12
        if ctx.has_w_prev and lambda_tc > 0.0:
            w_prev_s_np = w_prev_saved.detach().cpu().to(dtype=torch.float64).numpy()[supp_idx]
            diff_s = w_s - w_prev_s_np
            stc_s = np.sqrt(diff_s * diff_s + eps_tc * eps_tc)
            diag_h = diag_h + lambda_tc * (eps_tc * eps_tc) / (stc_s * stc_s * stc_s)

        # O(m_supp K^2 + K^3) Woodbury + rank-1 Sherman-Morrison solve for H_SS^{-1} [u_S, 1_m].
        inv_d = 1.0 / diag_h  # [m_supp]
        ones_m = np.ones(m_supp, dtype=np.float64)  # [m_supp]
        rhs3 = (
            np.column_stack([u_s, ones_m, p_s])  # [m_supp, 3]
            if gamma_p > 0.0
            else np.column_stack([u_s, ones_m])  # [m_supp, 2]
        )
        inv_d_rhs = inv_d[:, None] * rhs3
        k_fac = int(f_s_np.shape[1])
        if k_fac > 0 and c_quad > 0.0:
            inv_d_fs = inv_d[:, None] * f_s_np  # [m_supp, K]
            cap = np.eye(k_fac, dtype=np.float64) + c_quad * (f_s_np.T @ inv_d_fs)  # [K, K]
            assert cap.shape == (k_fac, k_fac)
            h0_inv_rhs = inv_d_rhs - c_quad * (inv_d_fs @ np.linalg.solve(cap, f_s_np.T @ inv_d_rhs))
        else:
            h0_inv_rhs = inv_d_rhs

        if gamma_p > 0.0:
            u_p = h0_inv_rhs[:, 2]  # [m_supp]
            denom = max(1.0 - gamma_p * float(np.dot(p_s, u_p)), 1e-15)
            pt_v = p_s @ h0_inv_rhs[:, :2]  # [2]
            sol = h0_inv_rhs[:, :2] + (gamma_p / denom) * u_p[:, None] * pt_v[None, :]  # [m_supp, 2]
        else:
            sol = h0_inv_rhs  # [m_supp, 2]
        assert sol.shape == (m_supp, 2)

        v1, v2 = sol[:, 0], sol[:, 1]
        lam_adj = -float(np.dot(ones_m, v1)) / max(float(np.dot(ones_m, v2)), 1e-18)
        xi_s_np = -(v1 + lam_adj * v2)  # [m_supp]

        device = mu_saved.device
        supp_t = torch.as_tensor(supp_idx, device=device, dtype=torch.long)
        w_s_t = torch.as_tensor(w_s, device=device, dtype=torch.float64)
        w_all_t = torch.as_tensor(w_act_np, device=device, dtype=torch.float64)
        xi_s_t = torch.as_tensor(xi_s_np, device=device, dtype=torch.float64)

        with torch.enable_grad():
            mu_f64 = mu_saved.to(dtype=torch.float64).detach().requires_grad_(bool(need_grads[0]))
            f_f64 = f_saved.to(dtype=torch.float64).detach().requires_grad_(bool(need_grads[1]))
            d_f64 = d_saved.to(dtype=torch.float64).detach().requires_grad_(bool(need_grads[2]))
            r_f64 = r_saved.to(dtype=torch.float64).detach().requires_grad_(bool(need_grads[3]))
            wp_f64 = w_prev_saved.to(dtype=torch.float64).detach().requires_grad_(
                bool(need_grads[4] and ctx.has_w_prev and lambda_tc > 0.0)
            )

            mu_s = mu_f64.index_select(0, supp_t)  # [m]
            f_s = f_f64.index_select(0, supp_t)  # [m, K]
            d_s = d_f64.index_select(0, supp_t)  # [m]
            r_scalar = r_f64.reshape(())

            ft_w_t = torch.matmul(f_f64.transpose(0, 1), w_all_t)  # [K]
            quad_t = torch.sum(ft_w_t * ft_w_t) + torch.sum(d_f64 * (w_all_t * w_all_t))
            sig_t = torch.sqrt(quad_t + eps_w)
            p_s_t = torch.matmul(f_s, ft_w_t) + d_s * w_s_t  # [m]

            grad_w_s = -mu_s + (r_scalar / sig_t) * p_s_t + lambda_div * w_s_t
            if ctx.has_w_prev and lambda_tc > 0.0:
                wp_s = wp_f64.index_select(0, supp_t)
                diff_t = w_s_t - wp_s
                grad_w_s = grad_w_s + lambda_tc * (diff_t / torch.sqrt(diff_t * diff_t + eps_tc * eps_tc))

            diff_inputs: list[torch.Tensor] = []
            input_slots: list[int] = []
            candidates = [mu_f64, f_f64, d_f64, r_f64, wp_f64]
            for slot_idx, cand in enumerate(candidates):
                if cand.requires_grad:
                    diff_inputs.append(cand)
                    input_slots.append(slot_idx)

            computed_grads: tuple[torch.Tensor, ...] = ()
            if diff_inputs:
                scalar_adj = torch.sum(grad_w_s * xi_s_t.detach())
                computed_grads = torch.autograd.grad(scalar_adj, diff_inputs, allow_unused=True)

        orig_saved = [mu_saved, f_saved, d_saved, r_saved, w_prev_saved]
        out_grads: list[torch.Tensor | None] = [
            torch.zeros_like(orig_saved[i]) if need_grads[i] else None for i in range(5)
        ]
        for slot_idx, g_val in zip(input_slots, computed_grads, strict=True):
            if g_val is not None:
                out_grads[slot_idx] = g_val.to(dtype=orig_saved[slot_idx].dtype)

        return (
            out_grads[0],
            out_grads[1],
            out_grads[2],
            out_grads[3],
            out_grads[4],
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def solve_socp_differentiable(
    mu_eff: torch.Tensor,
    factor_f: torch.Tensor,
    diag_d: torch.Tensor,
    r_fixed: torch.Tensor,
    *,
    active_mask: torch.Tensor | None = None,
    w_prev: torch.Tensor | None = None,
    eps_w: float = 1e-8,
    eps_tc: float = 1e-4,
    lambda_tc: float = 0.0,
    lambda_div: float = 1e-2,
    tol: float = 1e-10,
    max_iter: int = 400,
    w_max: float = 1.0,
) -> torch.Tensor:
    """Differentiable Stage 2 SOCP layer (``Port-5``) returning ``w^* [N]`` via KKT implicit differentiation."""
    if mu_eff.ndim != 1 or mu_eff.numel() == 0:
        raise ValueError(f"mu_eff must be 1D [N], got shape={tuple(mu_eff.shape)}")
    n_assets = int(mu_eff.shape[0])
    if factor_f.ndim != 2 or int(factor_f.shape[0]) != n_assets:
        raise ValueError(f"factor_f must have shape ({n_assets}, K), got {tuple(factor_f.shape)}")
    if tuple(diag_d.shape) != (n_assets,):
        raise ValueError(f"diag_d must have shape ({n_assets},), got {tuple(diag_d.shape)}")
    if r_fixed.numel() != 1:
        raise ValueError(f"r_fixed must be a scalar tensor, got shape={tuple(r_fixed.shape)}")
    if not (math.isfinite(w_max) and 0.0 < float(w_max) <= 1.0):
        raise ValueError(f"w_max must lie in (0, 1], got {w_max}")

    if active_mask is None:
        mask_np = np.ones(n_assets, dtype=bool)
    else:
        if tuple(active_mask.shape) != (n_assets,):
            raise ValueError(f"active_mask must have shape ({n_assets},), got {tuple(active_mask.shape)}")
        mask_np = active_mask.detach().cpu().to(dtype=torch.bool).numpy()
        if not np.any(mask_np):
            raise ValueError("active_mask must contain at least one active asset")

    has_w_prev = w_prev is not None
    if w_prev is None:
        w_prev_tensor = torch.zeros_like(mu_eff)
    else:
        if tuple(w_prev.shape) != (n_assets,):
            raise ValueError(f"w_prev must have shape ({n_assets},), got {tuple(w_prev.shape)}")
        w_prev_tensor = w_prev

    out: torch.Tensor = _DifferentiableSOCPFunction.apply(
        mu_eff,
        factor_f,
        diag_d,
        r_fixed,
        w_prev_tensor,
        mask_np,
        has_w_prev,
        float(eps_w),
        float(eps_tc),
        float(lambda_tc),
        float(lambda_div),
        float(tol),
        int(max_iter),
        float(w_max),
    )
    assert out.shape == (n_assets,)
    return out


def solve_min_variance_simplex(
    cov_matrix: np.ndarray,
    *,
    active_mask: np.ndarray | None = None,
    tol: float = 1e-9,
    w_max: float = 1.0,
) -> np.ndarray:
    """Solve long-only capped minimum-variance portfolio ``min_{0 <= w <= w_max, sum(w)=1} 0.5 w^T Sigma w``."""
    if isinstance(w_max, (bool, np.bool_)) or not (math.isfinite(w_max) and 0.0 < float(w_max) <= 1.0):
        raise ValueError(f"w_max must lie in (0, 1], got {w_max!r}")
    cov = np.asarray(cov_matrix, dtype=np.float64)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.shape[0] == 0:
        raise ValueError(f"cov_matrix must be non-empty square [N, N], got shape={cov.shape}")
    n_assets = cov.shape[0]
    mask = _validate_active_mask(n_assets, active_mask)
    act_idx = np.flatnonzero(mask)
    m = act_idx.size
    if m == 1:
        out1 = np.zeros(n_assets, dtype=np.float64)
        out1[act_idx[0]] = 1.0
        return out1

    eff_w_max = max(min(float(w_max), 1.0), 1.0 / float(m))
    if eff_w_max * float(m) <= 1.0 + 1e-15:
        w_full = np.zeros(n_assets, dtype=np.float64)
        w_full[act_idx] = 1.0 / float(m)
        return w_full

    cov_sub = cov[np.ix_(act_idx, act_idx)]
    cov_sub = np.where(np.isfinite(cov_sub), cov_sub, 0.0)
    sym_cov = 0.5 * (cov_sub + cov_sub.T)
    mean_diag = max(float(np.mean(np.maximum(np.diag(sym_cov), 0.0))), 1e-8)
    sym_cov[np.diag_indices(m)] += 1e-10 * mean_diag

    target_tol = min(max(float(tol), 1e-13), 1e-11)
    w = np.full(m, 1.0 / float(m), dtype=np.float64)
    y = w.copy()
    t_fista = 1.0
    lip = max(float(np.max(np.diag(sym_cov))), 1e-4)

    if eff_w_max >= 1.0 - 1e-15:
        for _ in range(30):
            gy = sym_cov @ y
            fy = 0.5 * float(np.dot(y, gy))
            if float(np.dot(y, gy) - np.min(gy)) <= target_tol and np.all(y >= -1e-14):
                w = project_simplex(y)
                break
            w_cand = w
            for _ in range(25):
                w_cand = project_simplex(y - gy / lip)
                diff = w_cand - y
                fc = 0.5 * float(np.dot(w_cand, sym_cov @ w_cand))
                if fc <= fy + float(np.dot(gy, diff)) + 0.5 * lip * float(np.dot(diff, diff)) + 1e-15:
                    break
                lip *= 2.0
            if float(np.dot(y - w_cand, w_cand - w)) > 0.0:
                t_next = 1.0
                y = w_cand.copy()
            else:
                t_next = 0.5 * (1.0 + float(np.sqrt(1.0 + 4.0 * t_fista * t_fista)))
                y = w_cand + ((t_fista - 1.0) / t_next) * (w_cand - w)
            w = w_cand
            t_fista = t_next
            lip = max(lip * 0.85, 1e-6)

        for _ in range(60):
            gw = sym_cov @ w
            fw = 0.5 * float(np.dot(w, gw))
            dual_nu = float(np.dot(w, gw))
            if dual_nu - float(np.min(gw)) <= target_tol:
                break
            pos = w > 1e-13
            free = np.flatnonzero(pos | (gw < dual_nu - 0.1 * target_tol))
            accepted = False
            if free.size >= 2:
                h_ff = sym_cov[np.ix_(free, free)].copy()
                h_ff[np.diag_indices(free.size)] += 1e-12 * mean_diag
                ones = np.ones(free.size, dtype=np.float64)
                rhs = np.column_stack([gw[free], ones])
                try:
                    sol = np.linalg.solve(h_ff, rhs)
                    v1, v2 = sol[:, 0], sol[:, 1]
                    nu = -float(np.dot(ones, v1)) / max(float(np.dot(ones, v2)), 1e-18)
                    d_free = -(v1 + nu * v2)
                    alpha = 1.0
                    for _ in range(25):
                        w_sub = project_simplex(w[free] + alpha * d_free)
                        w_cand = np.zeros_like(w)
                        w_cand[free] = w_sub
                        diff = w_cand - w
                        directional = float(np.dot(gw, diff))
                        if directional < 0.0:
                            fc = 0.5 * float(np.dot(w_cand, sym_cov @ w_cand))
                            if fc <= fw + 1e-4 * directional + 1e-15:
                                w = w_cand
                                accepted = True
                                break
                        alpha *= 0.5
                except np.linalg.LinAlgError:
                    accepted = False
            if not accepted:
                step_lip = max(lip, 1e-4)
                for _ in range(30):
                    w_cand = project_simplex(w - gw / step_lip)
                    diff = w_cand - w
                    fc = 0.5 * float(np.dot(w_cand, sym_cov @ w_cand))
                    if fc <= fw + float(np.dot(gw, diff)) + 0.5 * step_lip * float(np.dot(diff, diff)) + 1e-15:
                        w = w_cand
                        lip = step_lip
                        break
                    step_lip *= 2.0

        w_full = np.zeros(n_assets, dtype=np.float64)
        w_full[act_idx] = project_simplex(w)
        return w_full

    def _solve_capped_sub_newton(idx: np.ndarray, grad_w: np.ndarray) -> np.ndarray:
        h_ff = sym_cov[np.ix_(idx, idx)].copy()
        h_ff[np.diag_indices(idx.size)] += 1e-12 * mean_diag
        ones = np.ones(idx.size, dtype=np.float64)
        rhs = np.column_stack([grad_w[idx], ones])
        sol = np.linalg.solve(h_ff, rhs)
        v1, v2 = sol[:, 0], sol[:, 1]
        nu = -float(np.dot(ones, v1)) / max(float(np.dot(ones, v2)), 1e-18)
        return -(v1 + nu * v2)

    for _ in range(30):
        gy = sym_cov @ y
        fy = 0.5 * float(np.dot(y, gy))
        if (
            _capped_simplex_fw_gap(y, gy, eff_w_max) <= target_tol
            and np.all(y >= -1e-14)
            and np.all(y <= eff_w_max + 1e-14)
        ):
            w = project_capped_simplex(y, eff_w_max)
            break
        w_cand = w
        for _ in range(25):
            w_cand = project_capped_simplex(y - gy / lip, eff_w_max)
            diff = w_cand - y
            fc = 0.5 * float(np.dot(w_cand, sym_cov @ w_cand))
            if fc <= fy + float(np.dot(gy, diff)) + 0.5 * lip * float(np.dot(diff, diff)) + 1e-15:
                break
            lip *= 2.0
        if float(np.dot(y - w_cand, w_cand - w)) > 0.0:
            t_next = 1.0
            y = w_cand.copy()
        else:
            t_next = 0.5 * (1.0 + float(np.sqrt(1.0 + 4.0 * t_fista * t_fista)))
            y = w_cand + ((t_fista - 1.0) / t_next) * (w_cand - w)
        w = w_cand
        t_fista = t_next
        lip = max(lip * 0.85, 1e-6)

    all_idx = np.arange(m)
    for _ in range(60):
        gw = sym_cov @ w
        fw = 0.5 * float(np.dot(w, gw))
        if _capped_simplex_fw_gap(w, gw, eff_w_max) <= target_tol:
            break
        at_lower = w <= 1e-13
        at_upper = (w >= eff_w_max - 1e-13) & (~at_lower)
        interior = (~at_lower) & (~at_upper)
        if np.any(interior):
            weights_int = w[interior] * (eff_w_max - w[interior])
            sum_w_int = float(np.sum(weights_int))
            dual_nu = (
                float(np.average(gw[interior], weights=weights_int))
                if sum_w_int > 0.0
                else float(np.mean(gw[interior]))
            )
        else:
            hi_u = float(np.max(gw[at_upper])) if np.any(at_upper) else float(np.min(gw))
            lo_l = float(np.min(gw[at_lower])) if np.any(at_lower) else float(np.max(gw))
            dual_nu = 0.5 * (hi_u + lo_l)

        frozen_lower = at_lower & (gw >= dual_nu - 0.1 * target_tol)
        frozen_upper = at_upper & (gw <= dual_nu + 0.1 * target_tol)
        free = np.flatnonzero(~(frozen_lower | frozen_upper))
        accepted = False
        if free.size >= 2:
            try:
                d_free = _solve_capped_sub_newton(free, gw)
                bad_out = (at_lower[free] & (d_free <= 0.0)) | (at_upper[free] & (d_free >= 0.0))
                if np.any(bad_out):
                    free = free[~bad_out]
                    if free.size >= 2:
                        d_free = _solve_capped_sub_newton(free, gw)
                fixed_upper_idx = np.flatnonzero((~np.isin(all_idx, free)) & at_upper)
                rem_mass = 1.0 - float(fixed_upper_idx.size) * eff_w_max
                if free.size >= 2 and 1e-14 < rem_mass < float(free.size) * eff_w_max - 1e-14:
                    alpha = 1.0
                    cap_ratio = eff_w_max / rem_mass
                    for _ in range(25):
                        trial = w[free] + alpha * d_free
                        w_sub = np.minimum(
                            rem_mass * project_capped_simplex(trial / rem_mass, cap_ratio),
                            eff_w_max,
                        )
                        w_cand = np.zeros_like(w)
                        w_cand[fixed_upper_idx] = eff_w_max
                        w_cand[free] = w_sub
                        diff = w_cand - w
                        directional = float(np.dot(gw, diff))
                        if directional < 0.0:
                            fc = 0.5 * float(np.dot(w_cand, sym_cov @ w_cand))
                            if fc <= fw + 1e-4 * directional + 1e-15:
                                w = w_cand
                                accepted = True
                                break
                        alpha *= 0.5
            except np.linalg.LinAlgError:
                accepted = False
        if not accepted:
            step_lip = max(lip, 1e-4)
            moved = False
            for _ in range(30):
                w_cand = project_capped_simplex(w - gw / step_lip, eff_w_max)
                diff = w_cand - w
                fc = 0.5 * float(np.dot(w_cand, sym_cov @ w_cand))
                if fc <= fw + float(np.dot(gw, diff)) + 0.5 * step_lip * float(np.dot(diff, diff)) + 1e-15:
                    moved = float(np.max(np.abs(diff))) > 1e-16
                    w = w_cand
                    lip = step_lip
                    break
                step_lip *= 2.0
            if not moved:
                break

    w_full = np.zeros(n_assets, dtype=np.float64)
    w_full[act_idx] = project_capped_simplex(w, eff_w_max)
    return w_full


def solve_risk_parity_simplex(
    cov_matrix: np.ndarray,
    *,
    active_mask: np.ndarray | None = None,
    tol: float = 1e-9,
) -> np.ndarray:
    """Solve Equal Risk Contribution (Risk Parity) on ``Delta_N`` via Spinu (2013) convex log-barrier Newton."""
    cov = np.asarray(cov_matrix, dtype=np.float64)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or cov.shape[0] == 0:
        raise ValueError(f"cov_matrix must be non-empty square [N, N], got shape={cov.shape}")
    n_assets = cov.shape[0]
    mask = _validate_active_mask(n_assets, active_mask)
    act_idx = np.flatnonzero(mask)
    m = act_idx.size
    if m == 1:
        out1 = np.zeros(n_assets, dtype=np.float64)
        out1[act_idx[0]] = 1.0
        return out1

    cov_sub = cov[np.ix_(act_idx, act_idx)]
    cov_sub = np.where(np.isfinite(cov_sub), cov_sub, 0.0)
    sym_cov = 0.5 * (cov_sub + cov_sub.T)
    diag_raw = np.diag(sym_cov)
    mean_diag = max(float(np.mean(np.maximum(diag_raw, 0.0))), 1e-6)
    min_eig = float(np.linalg.eigvalsh(sym_cov)[0])
    shift = max(1e-10 * mean_diag, -min_eig + 1e-8 * mean_diag)
    sym_cov[np.diag_indices(m)] += shift

    inv_m = 1.0 / float(m)
    y = 1.0 / np.sqrt(np.maximum(np.diag(sym_cov), 1e-12))
    q0 = float(np.dot(y, sym_cov @ y))
    if q0 > 0.0:
        y = y / float(np.sqrt(q0))

    def barrier_obj(yv: np.ndarray) -> float:
        return 0.5 * float(np.dot(yv, sym_cov @ yv)) - inv_m * float(np.sum(np.log(yv)))

    target_tol = max(float(tol), 1e-12)
    for _ in range(60):
        cy = sym_cov @ y
        if float(np.max(np.abs(y * cy - inv_m))) <= target_tol:
            break
        grad = cy - inv_m / y
        hess = sym_cov.copy()
        hess[np.diag_indices(m)] += inv_m / (y * y)
        try:
            dy = np.linalg.solve(hess, -grad)
        except np.linalg.LinAlgError:
            break
        neg = dy < 0.0
        alpha_max = 0.98 * float(np.min(-y[neg] / dy[neg])) if np.any(neg) else 1.0
        alpha = min(1.0, alpha_max)
        f0 = barrier_obj(y)
        slope = float(np.dot(grad, dy))
        if slope >= 0.0:
            break
        accepted = False
        for _ in range(30):
            y_cand = y + alpha * dy
            if np.all(y_cand > 0.0) and barrier_obj(y_cand) <= f0 + 1e-4 * alpha * slope + 1e-15:
                y = y_cand
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    w_sub = np.maximum(y, 0.0)
    y_sum = float(np.sum(w_sub))
    w_sub = w_sub / y_sum if y_sum > 0.0 else np.full(m, inv_m, dtype=np.float64)

    w_full = np.zeros(n_assets, dtype=np.float64)
    w_full[act_idx] = w_sub
    return w_full


def solve_historical_min_cvar_simplex(
    returns_window: np.ndarray,
    *,
    active_mask: np.ndarray | None = None,
    alpha: float = 0.05,
    l2_reg: float = 1e-5,
    w_max: float = 1.0,
) -> np.ndarray:
    """Solve Rockafellar & Uryasev (2000) historical sample Min-CVaR on capped simplex via smooth envelope FISTA."""
    if isinstance(w_max, (bool, np.bool_)) or not (math.isfinite(w_max) and 0.0 < float(w_max) <= 1.0):
        raise ValueError(f"w_max must lie in (0, 1], got {w_max!r}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    if l2_reg < 0.0:
        raise ValueError(f"l2_reg must be >= 0, got {l2_reg}")

    rets = np.asarray(returns_window, dtype=np.float64)
    if rets.ndim != 2 or rets.shape[1] == 0:
        raise ValueError(f"returns_window must be 2D [M, N] with N > 0, got shape={rets.shape}")
    n_samples, n_assets = rets.shape
    mask = _validate_active_mask(n_assets, active_mask)
    act_idx = np.flatnonzero(mask)
    m = act_idx.size

    if m == 1:
        out1 = np.zeros(n_assets, dtype=np.float64)
        out1[act_idx[0]] = 1.0
        return out1
    if n_samples == 0:
        out_ew = np.zeros(n_assets, dtype=np.float64)
        out_ew[act_idx] = 1.0 / float(m)
        return out_ew

    eff_w_max = max(min(float(w_max), 1.0), 1.0 / float(m))
    if eff_w_max * float(m) <= 1.0 + 1e-15:
        w_full = np.zeros(n_assets, dtype=np.float64)
        w_full[act_idx] = 1.0 / float(m)
        return w_full

    rets_act = np.where(np.isfinite(rets[:, act_idx]), rets[:, act_idx], 0.0)  # [M, m]
    eps_hinge = 1e-4
    scale = 1.0 / (float(alpha) * float(n_samples))
    eff_l2 = max(float(l2_reg), 1e-10)

    w = np.full(m, 1.0 / float(m), dtype=np.float64)
    init_losses = -(rets_act @ w)
    zeta_cache = [float(np.quantile(init_losses, 1.0 - float(alpha)))]

    def solve_zeta_1d(losses: np.ndarray, z_init: float) -> tuple[float, np.ndarray, np.ndarray]:
        lo = float(np.min(losses)) - 1.0
        hi = float(np.max(losses)) + 1.0
        z = float(np.clip(z_init, lo, hi))
        for _ in range(18):
            u = losses - z
            s = np.sqrt(u * u + eps_hinge * eps_hinge)
            dh = 0.5 * (1.0 + u / s)
            fp = 1.0 - scale * float(np.sum(dh))
            if abs(fp) <= 1e-12:
                return z, u, s
            if fp < 0.0:
                lo = max(lo, z)
            else:
                hi = min(hi, z)
            fpp = scale * 0.5 * (eps_hinge * eps_hinge) * float(np.sum(1.0 / (s * s * s)))
            if fpp > 1e-14:
                z_new = z - fp / fpp
                z = z_new if (lo < z_new < hi) else 0.5 * (lo + hi)
            else:
                z = 0.5 * (lo + hi)
        u = losses - z
        s = np.sqrt(u * u + eps_hinge * eps_hinge)
        return z, u, s

    def eval_cvar_fg(wv: np.ndarray) -> tuple[float, np.ndarray]:
        losses = -(rets_act @ wv)
        z, u, s = solve_zeta_1d(losses, zeta_cache[0])
        zeta_cache[0] = z
        val = z + scale * float(np.sum(0.5 * (s + u))) + 0.5 * eff_l2 * float(np.dot(wv, wv))
        dh = 0.5 * (1.0 + u / s)
        grad = -scale * (rets_act.T @ dh) + eff_l2 * wv
        return val, grad

    y = w.copy()
    t_fista = 1.0
    lip = max(eff_l2 + float(np.mean(rets_act * rets_act)) * float(m) / max(eps_hinge, 1e-4) * 1e-2, 1e-1)
    if eff_w_max >= 1.0 - 1e-15:
        for _ in range(150):
            fy, gy = eval_cvar_fg(y)
            if float(np.dot(y, gy) - np.min(gy)) <= 1e-7 and np.all(y >= -1e-14):
                w = project_simplex(y)
                break
            w_cand = w
            for _ in range(25):
                w_cand = project_simplex(y - gy / lip)
                diff = w_cand - y
                fc, _ = eval_cvar_fg(w_cand)
                if fc <= fy + float(np.dot(gy, diff)) + 0.5 * lip * float(np.dot(diff, diff)) + 1e-14:
                    break
                lip *= 2.0
            if float(np.dot(y - w_cand, w_cand - w)) > 0.0:
                t_next = 1.0
                y = w_cand.copy()
            else:
                t_next = 0.5 * (1.0 + float(np.sqrt(1.0 + 4.0 * t_fista * t_fista)))
                y = w_cand + ((t_fista - 1.0) / t_next) * (w_cand - w)
            w = w_cand
            t_fista = t_next
            lip = max(lip * 0.85, 1e-4)

        w_full = np.zeros(n_assets, dtype=np.float64)
        w_full[act_idx] = project_simplex(w)
        return w_full

    for _ in range(250):
        fy, gy = eval_cvar_fg(y)
        if (
            _capped_simplex_fw_gap(y, gy, eff_w_max) <= 1e-7
            and np.all(y >= -1e-14)
            and np.all(y <= eff_w_max + 1e-14)
        ):
            w = project_capped_simplex(y, eff_w_max)
            break
        w_cand = w
        for _ in range(25):
            w_cand = project_capped_simplex(y - gy / lip, eff_w_max)
            diff = w_cand - y
            fc, _ = eval_cvar_fg(w_cand)
            if fc <= fy + float(np.dot(gy, diff)) + 0.5 * lip * float(np.dot(diff, diff)) + 1e-14:
                break
            lip *= 2.0
        if float(np.dot(y - w_cand, w_cand - w)) > 0.0:
            t_next = 1.0
            y = w_cand.copy()
        else:
            t_next = 0.5 * (1.0 + float(np.sqrt(1.0 + 4.0 * t_fista * t_fista)))
            y = w_cand + ((t_fista - 1.0) / t_next) * (w_cand - w)
        w = w_cand
        t_fista = t_next
        lip = max(lip * 0.85, 1e-4)

    def eval_cvar_fgh(wv: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        losses = -(rets_act @ wv)
        z, u, s = solve_zeta_1d(losses, zeta_cache[0])
        zeta_cache[0] = z
        val = z + scale * float(np.sum(0.5 * (s + u))) + 0.5 * eff_l2 * float(np.dot(wv, wv))
        dh = 0.5 * (1.0 + u / s)
        grad = -scale * (rets_act.T @ dh) + eff_l2 * wv
        d2h = 0.5 * (eps_hinge * eps_hinge) / (s * s * s)
        return val, grad, d2h

    cvar_polish_tol = 1e-10
    all_idx = np.arange(m)
    for _ in range(40):
        fw, gw, d2h = eval_cvar_fgh(w)
        if _capped_simplex_fw_gap(w, gw, eff_w_max) <= cvar_polish_tol:
            break
        at_lower = w <= 1e-13
        at_upper = (w >= eff_w_max - 1e-13) & (~at_lower)
        interior = (~at_lower) & (~at_upper)
        if np.any(interior):
            weights_int = w[interior] * (eff_w_max - w[interior])
            sum_w_int = float(np.sum(weights_int))
            dual_nu = (
                float(np.average(gw[interior], weights=weights_int))
                if sum_w_int > 0.0
                else float(np.mean(gw[interior]))
            )
        else:
            hi_u = float(np.max(gw[at_upper])) if np.any(at_upper) else float(np.min(gw))
            lo_l = float(np.min(gw[at_lower])) if np.any(at_lower) else float(np.max(gw))
            dual_nu = 0.5 * (hi_u + lo_l)

        frozen_lower = at_lower & (gw >= dual_nu - 0.1 * cvar_polish_tol)
        frozen_upper = at_upper & (gw <= dual_nu + 0.1 * cvar_polish_tol)
        free = np.flatnonzero(~(frozen_lower | frozen_upper))
        accepted = False
        if free.size >= 2:
            sd2 = scale * d2h
            fzz = float(np.sum(sd2))

            def _solve_cvar_sub(idx: np.ndarray, grad_w: np.ndarray, sd2_vec: np.ndarray, fzz_val: float) -> np.ndarray:
                r_sub = rets_act[:, idx]
                h_ff = r_sub.T @ (sd2_vec[:, None] * r_sub)
                if fzz_val > 1e-16:
                    gwz = r_sub.T @ sd2_vec
                    h_ff = h_ff - np.outer(gwz, gwz) / fzz_val
                h_ff[np.diag_indices(idx.size)] += eff_l2 + 1e-12
                ones = np.ones(idx.size, dtype=np.float64)
                sol = np.linalg.solve(h_ff, np.column_stack([grad_w[idx], ones]))
                v1, v2 = sol[:, 0], sol[:, 1]
                nu = -float(np.dot(ones, v1)) / max(float(np.dot(ones, v2)), 1e-18)
                return -(v1 + nu * v2)

            try:
                d_free = _solve_cvar_sub(free, gw, sd2, fzz)
                bad_out = (at_lower[free] & (d_free <= 0.0)) | (at_upper[free] & (d_free >= 0.0))
                if np.any(bad_out):
                    free = free[~bad_out]
                    if free.size >= 2:
                        d_free = _solve_cvar_sub(free, gw, sd2, fzz)
                fixed_upper_idx = np.flatnonzero((~np.isin(all_idx, free)) & at_upper)
                rem_mass = 1.0 - float(fixed_upper_idx.size) * eff_w_max
                if free.size >= 2 and 1e-14 < rem_mass < float(free.size) * eff_w_max - 1e-14:
                    step_a = 1.0
                    cap_ratio = eff_w_max / rem_mass
                    for _ in range(25):
                        trial = w[free] + step_a * d_free
                        w_sub = np.minimum(
                            rem_mass * project_capped_simplex(trial / rem_mass, cap_ratio),
                            eff_w_max,
                        )
                        w_cand = np.zeros_like(w)
                        w_cand[fixed_upper_idx] = eff_w_max
                        w_cand[free] = w_sub
                        diff = w_cand - w
                        directional = float(np.dot(gw, diff))
                        if directional < 0.0:
                            fc, _ = eval_cvar_fg(w_cand)
                            if fc <= fw + 1e-4 * directional + 1e-14:
                                w = w_cand
                                accepted = True
                                break
                        step_a *= 0.5
            except np.linalg.LinAlgError:
                accepted = False
        if not accepted:
            step_lip = max(lip, 1e-4)
            moved = False
            for _ in range(25):
                w_cand = project_capped_simplex(w - gw / step_lip, eff_w_max)
                diff = w_cand - w
                fc, _ = eval_cvar_fg(w_cand)
                if fc <= fw + float(np.dot(gw, diff)) + 0.5 * step_lip * float(np.dot(diff, diff)) + 1e-14:
                    moved = float(np.max(np.abs(diff))) > 1e-16
                    w = w_cand
                    lip = step_lip
                    break
                step_lip *= 2.0
            if not moved:
                break

    w_full = np.zeros(n_assets, dtype=np.float64)
    w_full[act_idx] = project_capped_simplex(w, eff_w_max)
    return w_full


__all__ = [
    "SOCPMode",
    "SOCPSolveResult",
    "SolverBackend",
    "compute_leverage_dial",
    "project_capped_simplex",
    "project_simplex",
    "solve_historical_min_cvar_simplex",
    "solve_min_variance_simplex",
    "solve_risk_parity_simplex",
    "solve_smooth_socp",
    "solve_socp_differentiable",
]
