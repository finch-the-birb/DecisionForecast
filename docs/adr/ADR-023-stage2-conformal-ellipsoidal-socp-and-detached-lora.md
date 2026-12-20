# ADR-023: Stage 2 Conformal Ellipsoidal SOCP Portfolio & Detached-Radius Val-2 LoRA

- **Date:** 2026-12-20
- **Status:** Accepted
- **Sprint:** Track 3 — Stage 2 (`feat/stage2-socp`)

## Context
Following `GATE-2` (`v1.2-stage1-level3-verified`), Stage 1 distributional forecasts on `N = 300` S&P 500 equities (`PatchTST + MSGCA`, 5-seed `CAL CRPS = 0.024700 ± 1.18e-5`) demonstrated strong conditional scale and left-tail calibration (`CRPS`, `WQL`, `h = 1` Winkler/FZ0/DQ, Basel III capital) alongside near-zero median predictability (`q_0.50 ≈ 0%`, sign accuracy `41–49%`). Translating `Stage1Output` into risk-controlled multi-asset portfolios at `N = 300` requires solving four coupled problems:
1. **Selection Bias of Marginal Intervals:** Optimizing portfolio weights over per-asset marginal `σ-CQR` boxes (`Cal-1`) systematically selects assets with finite-sample underestimated lower bounds, collapsing joint and portfolio-level coverage below `1 - α`.
2. **High-Dimensional Covariance Inversion & Marchenko–Pastur Overfitting (`N = 300, M = 250`):** Dense `N × N` sample covariance matrices become singular or ill-conditioned when `N > M`, and scoring calibration residuals with a factor covariance fitted on those same `M` rows inflates sample eigenvalues and undercovers out-of-sample.
3. **Turnover vs Adaptation & Near-Zero Mean Noise:** Chasing noisy `q_0.50` point forecasts or rapidly shifting conformal bounds erodes net Sharpe under realistic `5–10` bps transaction costs.
4. **Quantile Gradient Collapse in End-to-End Fine-Tuning (`Yeh et al., 2025 Theorem D.1`):** Differentiating directly through an empirical conformal order statistic routes gradient through a single boundary day (`0` on the remaining `M - 1` days), causing high-variance index jumping on financial series.

## Decision
Created a decoupled `src/stage2/` package (`contracts.py`, `covariance.py`, `conformal_set.py`, `socp_solver.py`, `lora_adapter.py`, `backtest.py`, `__init__.py`), `configs/stage2/default.yaml`, `scripts/run_stage2_socp.py`, and `tests/test_stage2_socp_smoke.py` consuming ONLY `Stage1Output` (`src.stage1.contracts`) without modifying or importing `src/models/` or `src/stage1/forecaster.py`:
1. **Causal 4-Stage Split, Trajectory Funnel & Near-Zero Mean Safeguard (`covariance.py`, `contracts.py`):**
   - Enforced strict causal calibration window $\mathcal{I}_{\mathrm{cal}}^{(t,h)} = \{i : \max(\text{min\_idx}, t - h - M + 1) \le i \le t - h\}$ ($M = 250$, strictly $i + h \le t$) and `Val-2` partition (`split_val2_lora_and_warmup`) separating early `Val-2_lora` from `Val-2_cal` by `purge_bars + embargo_bars` (`9 + 14 = 23` bars).
   - Implemented Trajectory Funnel ($\omega_h \propto \beta^{h-1}, \beta = 0.85$) and locked `mean_mode = "risk_only"` ($\bar{\mu}_t \equiv 0$) as the primary default, with `mean_mode = "shrunk_mu"` ($\bar{\mu}_t = c_\mu \hat{q}_{0.50}^{\mathrm{fun}}, c_\mu \in \{0.25, 0.50\}$) as an explicit ablation.
2. **Low-Rank $K$-Factor Residual Covariance & $O(N K^2 + K^3)$ Woodbury Whitening (`covariance.py`, `conformal_set.py`):**
   - Estimated standardized $K$-factor residual covariance $\hat{\Sigma}_{u,t} = B_t B_t^\top + \Psi_t$ ($\Psi_t \ge 10^{-4} I$, $K \in \{5, 10\}$) via thin SVD and implemented exact $O(N K^2 + K^3)$ Sherman–Morrison–Woodbury Cholesky inversion and symmetric whitening $M_{\mathrm{white}} = (I_N - G A^\top) D^{-1/2}$ (`< 1e-12` parity vs dense `np.linalg.inv` at `N = 300, K = 10`, zero dense `N × N` inversions in inner loops).
   - Enforced **strictly out-of-sample per-step scoring**: every calibration score $S_i = \|\hat{\Omega}_i^{-1/2}(Y_i^{\mathrm{fun}} - \bar{\mu}_i)\|_2$ is evaluated against step-$i$'s own strictly-past covariance $\hat{\Omega}_i$, eliminating Marchenko–Pastur in-sample overfitting across `Cal-0..Cal-5` (`Cal-3` lagged ellipsoidal ACI, `Cal-4` `CVaR-CQR` superquantile, `Cal-5` `Exo-ACI` news/volatility tightening).
3. **Smooth Concave Simplex SOCP, Leverage Dial & Implicit-KKT Differentiable Layer (`socp_solver.py`):**
   - Implemented smooth strictly convex minimization of $-w^\top \bar{\mu}_t + r_t\sqrt{\|F_t^\top w\|_2^2 + d_t^\top (w \odot w) + \varepsilon_w} + \lambda_{\mathrm{tc}}\sum_k (\sqrt{(w_k - w_{\mathrm{prev},k})^2 + \varepsilon_{\mathrm{tc}}^2} - \varepsilon_{\mathrm{tc}}) + \frac{\lambda_{\mathrm{div}}}{2}\|w\|_2^2$ ($\varepsilon_w = 10^{-8}, \varepsilon_{\mathrm{tc}} = 10^{-4}$) on $\Delta_{|K_t|}$ via adaptive-restart FISTA + $O(N K^2 + K^3)$ Woodbury active-set projected Newton polish (`< 5 ms` per rebalance at `N = 300, K = 10`, multi-start agreement `3.5e-10 < 1e-6`, plus optional `cvxpy` backend), coupled with `Leverage Dial` $c_t^* \in [c_{\min}, 1]$ capping conformal worst-case loss at $\tau_{\mathrm{risk}}$.
   - Implemented `solve_socp_differentiable` via exact float64 active-face KKT implicit differentiation (`gradcheck` verified to `< 1.3e-7`).
4. **Detached-Radius `Val-2` LoRA (`Port-5`) & Walk-Forward Backtest (`lora_adapter.py`, `backtest.py`, `scripts/run_stage2_socp.py`):**
   - Implemented `DetachedRadiusLoRAAdapter` ($\Delta W = \frac{\alpha_{\mathrm{LoRA}}}{r} B A$, $r \in \{2, 4, 8\}$, Frobenius trust region $\|\Delta W\|_F \le \rho_{\mathrm{LoRA}}$) trained strictly on `Val-2_lora` with **detached conformal radius $r_{\mathrm{fixed}}$** ($\partial r_{\mathrm{fixed}} / \partial \Delta W \equiv 0$), followed by post-adaptation causal recalibration on `Val-2_cal -> Test`.
   - Implemented daily mark-to-market drifted backtesting (`h_reb in {5, 10}`, `0/5/10` bps costs) comparing `Port-0..Port-5` against `Equal-Weight 1/N`, `Ledoit–Wolf Min-Var`, `GJR-GARCH Risk-Parity` (Spinu 2013 ERC), and `Historical Sample Min-CVaR` with Ledoit–Wolf (2008) circular block bootstrap Sharpe p-values.

## Grounding
- Paper(s):
  - `[models/algo_traiding/Yeh_2025_E2E_Conformal_Calibration.pdf | pp. 6-7, 23, 25 | Alg. 1, Prop. 3.3, App. C.2, Theorem D.1]`
  - `[models/TSmodels/Romano_2019_CQR.pdf | pp. 3-5]` & `[models/TSmodels/Gibbs_Candes_2021_ACI.pdf | pp. 3-4 | Eq. (2)]`
  - `[notes/02_conformal_portfolio/Аналитический_отчет_Проблематика_и_перспективы_гладкой_конформной_оптимизации_портфеля.pdf | pp. 2-5 | Sec. 3-5]`
  - `[models/algo_traiding/Chen_2025_Adaptive_Alpha_PPO.pdf | p. 13 | Sec. 3.4.4]` (block bootstrap Sharpe difference test; Ledoit & Wolf 2008)
- Canonical Modules: `src/stage2/`, `configs/stage2/default.yaml`, `scripts/run_stage2_socp.py`, `tests/test_stage2_socp_smoke.py`

## Rejected Alternatives
- **Scoring calibration buffer $\mathcal{I}_{\mathrm{cal}}^{(t,h)}$ with step-$t$ covariance $\hat{\Omega}_t$ fitted on $\mathcal{I}_{\mathrm{cal}}^{(t,h)}$:** Rejected because at `N = 300, M = 250`, sample factor loadings fit in-sample noise (Marchenko–Pastur), depressing calibration scores relative to out-of-sample test scores and degrading joint coverage.
- **Backpropagating through empirical conformal quantile order statistics (`∂r/∂ΔW`):** Rejected due to single-sample gradient sparsity and boundary-index jumping (`Yeh et al., 2025 Theorem D.1`).
- **Adding heavy mandatory third-party conic solver dependencies to `pyproject.toml`:** Rejected in favor of an exact native FISTA + Woodbury active-set projected Newton solver (`< 5 ms`, KKT residual `~1e-16`) with optional dynamic `cvxpy` support.

## Verification Results
- `ruff`: `uv run ruff check .` -> `0` errors
- `mypy`: `uv run mypy src/ tests/` -> `0` errors across `75` source files
- `pytest`: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout 240 uv run pytest -q --tb=short` -> `95 passed` (`100%` pass: 90 Stage 1/Level 3 tests + 5 Stage 2 theorem/contract tests)

## Consequences
- Branch `feat/stage2-socp` is ready for empirical Stage 2 evaluation on the 5-seed `GATE-2` champion (`patchtst_msgca_v1`, `N = 300`) and antagonistic `/audit-state` review at `GATE-3`.
