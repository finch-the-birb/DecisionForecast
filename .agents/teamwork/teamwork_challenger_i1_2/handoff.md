# Handoff Report — Challenger 2 (`teamwork_challenger_i1_2`)

**Verdict:** **CONFIRMED / APPROVE** (all substantive technical, numerical, and theoretical claims in `AUDIT_REPORT_2026-11-21.md` across Scopes 1–5 are verified against exact source lines; 1 minor literal-regex caveat noted for `PatchTST` docstring in `src/models/head.py:18`).

---

## 1. Observation

### Scope 1 — Training loop, quantile head, and loss functions
- `src/training/train.py:189`: Inside `build_model(cfg)`, `variant = str(cfg.model.get("variant", ""))` is defined locally; `head_quantiles = tuple(float(q) for q in head_cfg.get("quantiles", (0.1, 0.5, 0.9)))` is defined locally at line 70. Neither `model_variant` nor `head_quantiles` is defined in `run_training(cfg)` (lines 444–595).
- `src/training/train.py:607-612`:
  ```python
  if (
      str(cfg.model.name) in {"c1_dual", "c1_hierarchical", "c1_hierarchical_mlp"}
      or "c1_hierarchical" in str(cfg.model.name)
      or "c1_dual" in str(cfg.model.name)
      or model_variant in {"timexer_dual", "timexer_hierarchical", "timexer_hierarchical_mlp"}
  ):
  ```
- `src/training/train.py:682-694`: Calls `model.compute_loss(out, y, lambda_c=..., ..., lambda_cross=lambda_cross)` without passing `quantiles`.
- `src/models/timexer_hierarchical_mlp.py:18-86`: `TimeXerHierarchicalMLP` subclasses `TimeXerHierarchical` and constructs `self.head = build_head(..., quantiles=self.quantiles)`.
- `src/models/heads.py:46-84`: `QuantileHead.forward` executes `out, _ = torch.sort(out, dim=-1)` unconditionally on line 83.
- `src/models/losses.py:51-80`: `pinball_loss` (lines 51–71) computes unweighted `.mean()` across `[B, H, K]`. `non_crossing_penalty` (lines 74–80) guards `if pred.dim() < 3 or pred.size(-1) < 2:` (line 76) and then indexes `pred[..., 0] - pred[..., 1]` and `pred[..., 1] - pred[..., 2]` (lines 78–79).
- `src/models/outputs.py:32,45` and `src/models/losses.py:92,95`: Default `quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)`.

### Scope 2 — Default signature path stub vs real TreeSHAP signatures
- `configs/data/fnspid_dual_ts.yaml:11`:
  `signature_path: ${oc.env:SIGNATURE_PATH,${data.root}/cache/selected_signatures/paper_fold1_signature_30ts.json}`
- `data/FNSPID/cache/selected_signatures/paper_fold1_signature_30ts.json`: Measured via `Get-Item` at **1,105 bytes** (55 lines); `ts_columns` contains `"close"` plus 30 `log_ret_k{1,2,3,5,10,20}` lag/delta columns.
- `data/signatures/paper_fold{1,2,3}_signature_volatility_30ts.json`: Measured via `Get-Item` at **37,707 bytes** (fold 1), **38,579 bytes** (fold 2), **38,560 bytes** (fold 3) — matching `37.7–38.6 КБ` (decimal KB). Line 80 of each file records `"label_date_max": "2019-12-10"`, `"2020-12-10"`, `"2021-12-10"`.

### Scope 3 — Walk-forward splits vs report labels
- `src/data/walk_forward.py:52-65`: `DEFAULT_FOLDS` defines:
  - Fold 1: `("2015-01-01", "2019-12-31", "2020-01-01", "2020-12-31", "2021-01-01", "2021-12-31")`
  - Fold 2: `("2015-01-01", "2020-12-31", "2021-01-01", "2021-12-31", "2022-01-01", "2022-12-31")`
  - Fold 3: `("2015-01-01", "2021-12-31", "2022-01-01", "2022-12-31", "2023-01-01", "2023-12-31")`
- `agent-handoff/2026-10-14_1200_walkforward-folds-and-garch-baseline/report.md:31`: Table header reads `Fold 1 (2021 H2, Bull) | Fold 2 (2022 H2, Bear) | Fold 3 (2023 H2, Recovery)` (also repeated on lines 67, 72, 77).

### Scope 4 — Conformal ACI, GARCH, `paper_economic_eval.py`, and backtest report
- `src/evaluation/conformal.py:74-106`:
  - Line 74: `z_nom = float(norm.ppf(1.0 - alpha / 2.0))`
  - Line 81: `for t in range(N):` over the entire `preds_tensor` (concatenated across tickers from `test_loader` in `src/training/train.py:838-840`)
  - Lines 85–94: `z_t = norm.ppf(1.0 - alpha_t / 2.0)`, `scale_t = z_t / z_nom`, symmetric multiplicative scaling around `q_med_base`
  - Lines 101–105: `y_t = targets_tensor[t, :]`, immediate 1-step update of `alpha_t` without $H=7$ lag.
- `src/evaluation/garch_baseline.py:57`:
  `am = arch_model(scaled_rets, mean="Constant", vol="Garch", p=1, q=1, dist="normal")`
- `scripts/paper_economic_eval.py:403, 412, 440-446`:
  `sorted_dates` (line 403) is the union of decision dates across all tickers; `step_days = d_next_idx - d_curr_idx` (line 442) indexes `date_to_idx` on `sorted_dates`, and line 444 indexes ticker-local `prices[min(len(prices) - 1, end_idx - 1 + step_days)]`.
- `agent-handoff/2026-10-14_1400_paper-economic-eval/report.md:83`:
  `| **TimeXer Hierarchical (ACI Calibrated SNR)** | Long-Short Top-10 | -17.55 ± 28.00 | 14.28 ± 0.61 | -1.68 ± 2.20 | -1.15 ± 2.76 | 25.51 ± 12.85 |`
  (Executive Summary lines 18–24 and Verdict lines 107–116 omit this Fold 3 loss and Fold 1 Long-Short `-8.46 ± 7.88%` on line 49.)

### Scope 5 — `Articles/` claims and regex sweep in `src/`
- `Articles/text/Драфт_отчета_v5.md`:
  - Line 45: 15-quantile grid with 8 nodes in `[0.005, 0.10]`.
  - Line 56: composite trapezoidal rule for $\widehat{\text{ES}}_{\alpha/2}$.
  - Line 145: uniform $2/Q$ quadrature for $\text{CRPS}$ (overweighting the left-skewed grid vs line 56).
  - Lines 75–77, 216: rejects `Softplus` increments (`N1`) in favor of `Chernozhukov` sorting (`N3`).
  - Lines 107–130: asymmetric $h$-lagged Split-CQR + Online ACI on $M=250$ completed windows $\mathcal{I}_{\text{cal}}^{(t,h)} = \{t-h-M+1,\dots,t-h\}$ with $\widehat{\text{ES}}^{\text{cal}} = \widehat{\text{ES}}^{\text{raw}} + \hat{\eta}^{\text{left}}$.
  - Line 168: $h$-step non-overlapping subsamples + HMP across $h$ shifts (line 155 groups $Z_2$ with two-sided boundary tests before defining $Z_2$ for left-tail ES at line 160).
  - Lines 214–216: ablation axes 1–3 (`M0–M3`, `T0–T2`, `N0–N3`).
- `Articles/text/Диплом.md`:
  - Line 684: $\hat{\alpha}_{t+1} = \hat{\alpha}_t + \gamma_t(\alpha - \text{err}_t)$ with $\text{err}_t = \mathbb{I}\{y_{t+h} \notin \mathcal{C}_{t+h}\}$ ($h$-lag omitted).
  - Lines 686–688: $\gamma_t = \gamma_0(1 + \beta \cdot z_{\text{shock}, t})$.
  - Lines 760–773: $61 \times 61$ Ledoit–Wolf ellipsoid on $T_{\text{cal}}=60$ ($\tau \in [t-T_{\text{cal}}, t]$, no $h$-lag) and symmetric half-width $s_{i,t}$.
- `Articles/notes/03_experiments_and_audit/Сводная_таблица_экспериментов.md`:
  - Lines 14–51 (`B1–P11.1`), 88–107 (`§1.3`), 111–139 (`§2`), 143–190 (two `## 3.` sections): legacy MSE/MAE runs and early notes.
  - Lines 52–56 (`P12.1–P13.1`), 60–68 (`§1.1`), 72–84 (`§1.2`): executed `Q=3` QR runs (also carrying `2021 H2 / 2022 H2 / 2023 H2` label drift on line 64).
- `Articles/notes/03_experiments_and_audit/Протокол_оценки_и_абляции.md`:
  - Lines 230–285 (`§3`) and 351–400 (`§4`): synthetic template tables (`PICP 90.01%`, `FZ0 -3.194` at lines 244/280; `QL 0.00812` at lines 353/378).
  - Lines 329–334, 353, 378, 408: declares `N3 (Architectural Softplus-Increment Head)` optimal, contradicting `Драфт_отчета_v5.md:75-77, 216`.
- Regex check in `src/**/*.py` for `SPY|GSPC|VIX|ScalarMix|LoRA|16:00|New_York|PatchTST|QR_Ridge|Kupiec|Christoffersen|Diebold|MCS|CRPS|WQL|Patton|CQR`:
  - **16 of 17** tokens returned **0 hits** in `src/**/*.py`.
  - **`PatchTST` returned 1 hit** in a docstring at `src/models/head.py:18`:
    `- ``flatten``: ``enc_p.reshape(B, N*D)`` — PatchTST-style; wide, easy to overfit`
  - Case-sensitive `LoRA`, `ScalarMix`, `Scalar Mix` also returned **0 hits** across `Articles/**/*.md` (case-insensitive `LoRA` matches only the substring `lora` inside `exploratory` in `Articles/notes/archive/04_early_strategic_plans/Гипотезы_исследования.md:13, 88`).

---

## 2. Logic Chain

1. From Scope 1 observations, `src/training/train.py` only avoids crashing on `c1_hierarchical_mlp_quantile` because `or` short-circuits on `"c1_hierarchical" in str(cfg.model.name)`; any non-`c1_dual`/`c1_hierarchical` model hits `NameError` at line 611, and any quantile grid other than `(0.1, 0.5, 0.9)` trains against hardcoded `(0.1, 0.5, 0.9)` due to omitted `quantiles` at lines 682–694. Furthermore, `QuantileHead` sorts during training (`heads.py:83`), rendering `non_crossing_penalty` identically zero for `Q=3` (while `non_crossing_penalty` ignores `K > 3` and would raise `IndexError` for `K == 2` at `losses.py:79`).
2. From Scope 2 observations, running `data=fnspid_dual_ts` without an explicit CLI `data.signature_path=...` override silently loads the 1,105-byte `log_ret_k*` stub instead of the 37.7–38.6 KB TreeSHAP volatility signatures.
3. From Scope 3 observations, `DEFAULT_FOLDS` uses full calendar years (2021, 2022, 2023), proving the `21H2`/`22H2`/`23H2` headers in `agent-handoff/2026-10-14_1200_walkforward-folds-and-garch-baseline/report.md:31` (and `paper-economic-eval/report.md:37,54,71`, `Сводная_таблица_экспериментов.md:64`) are documentation label drift.
4. From Scope 4 observations, the `conformal.py` ACI implementation cannot validate Gibbs & Candès (2021) or match `v5` CQR+ACI because of normal-quantile scaling (`norm.ppf`), cross-ticker `alpha_t` state bleed, and 1-step updates on $H=7$ horizons; `garch_baseline.py` tests only symmetric Gaussian GARCH; `paper_economic_eval.py` misindexes ticker price arrays using union-calendar `step_days`; and `paper-economic-eval/report.md` selectively omits Fold 3's `-17.55%` CAGR / `-1.68` Sharpe loss from its Executive Summary and Verdict.
5. From Scope 5 observations, the `Articles/` hierarchy, internal contradictions (`v5` vs `Диплом.md` vs `Протокол_оценки_и_абляции.md`), legacy/synthetic table separation, and absence of all cited theoretical components in `src/` are verified. The sole literal exception in the 17-token regex sweep (`PatchTST` at `src/models/head.py:18`) is a docstring analogy (`"PatchTST-style"`), confirming the report's substantive claim that `PatchTST` / `PatchTST-QR` model implementations are absent.

---

## 3. Caveats

- Strictly static audit: no training, data pipelines, or `pytest` runs were executed (per dispatch constraints).
- One minor literal-string caveat: `PatchTST` is not zero-hit in `src/` because `src/models/head.py:18` mentions `PatchTST-style` in a docstring, though no `PatchTST` model exists.
- One additional edge-case flaw found beyond the audit report's statement: `non_crossing_penalty` (`src/models/losses.py:76-80`) checks `pred.size(-1) < 2` before indexing `pred[..., 2]`, which would raise `IndexError` for `Q=2` in addition to ignoring quantiles beyond index 2 for `Q > 3`.

---

## 4. Conclusion

**APPROVE / CONFIRMED.** Every technical bug, file-size measurement, line-number reference, leakage mechanism, label drift, economic-evaluation discrepancy, and theoretical contradiction cited across Scopes 1–5 in `AUDIT_REPORT_2026-11-21.md` is empirically corroborated by direct static inspection of the repository.

---

## 5. Verification Method

Independent static verification commands (run from `c:\Users\finch\dev\DecisionForecast`, PowerShell):
1. File sizes: `Get-Item data/FNSPID/cache/selected_signatures/paper_fold1_signature_30ts.json, data/signatures/paper_fold*_signature_volatility_30ts.json | Select-Object Name, Length`
2. Regex sweep in `src/**/*.py` (case-sensitive):
   `@('SPY','GSPC','VIX','ScalarMix','Scalar Mix','LoRA','16:00','New_York','PatchTST','QR_Ridge','QR-Ridge','Kupiec','Christoffersen','Diebold','MCS','CRPS','WQL','Patton','CQR') | ForEach-Object { "$($_) : " + ((Get-ChildItem src -Recurse -Filter *.py | Select-String -CaseSensitive -Pattern $_ | Measure-Object).Count) }`
3. Direct file inspection at the exact line ranges listed in Section 1.
