# Техническая архитектура и справочник CLI

Этот документ описывает внутреннее устройство `DecisionForecast` (Stage 1: дистрибутивное вероятностное прогнозирование на панели `FNSPID` и вневыборочный эконометрический аудит `2021–2023`), а также контракты данных, конфигов и артефактов.

---

## 1. Панельный конвейер и каузальные инварианты

### Синхронизация и сплиты
- **Модули:** `src/data/stage1_cache.py`, `src/data/panel_dataset.py`, `src/data/walk_forward.py`.
- **Единый календарь NYSE:** `build_stage1_panel_arrays` выравнивает дневные OHLCV-ряды `N = 61` тикера (`paper`) на торговый календарь `SPY` без заглядывания вперёд. Отсутствующие тикер-дни маскируются флагом `is_tradable_panel[t, k] = False` и заполняются нулями.
- **4-ступенчатый walk-forward сплит:** `stage1_walk_forward_splits` формирует `Train / Val-1 / Val-2 / Test` по фолдам `1` (Test `2021`), `2` (Test `2022`) и `3` (Test `2023`) с барьерами `purge = 9` (`H - 1`) и `embargo = 14` торговых дней.
- **Формат кэша панели:** `cache/stage1_panel_{ticker_set}_fold{fold_id}.npz` хранит `calendar [T]`, `tickers [N]`, `endo_panel [T, N, 3]`, `exo_panel [T, N, 19]`, `close_panel [T, N]`, `is_tradable_panel [T, N]`.

### 4-групповой ортогональный базис и `Selective RevIN`
- **Модули:** `src/features/orthogonal_basis.py`, `src/data/selective_norm.py`.
- **Эндогенный поток (`d_endo = 3`):** лог-доходность и нормированные внутридневные компоненты внутри пооконного `Selective RevIN` (`revin_mu [B, N]`, `revin_sigma [B, N]`).
- **Экзогенный числовой поток (`d_exo = 19`, строго вне `RevIN`):**
  - `12` ортогональных технических каналов (`EXO_TECH_COLUMNS`: моментум/доходности, внутридневная волатильность Паркинсона / Гармана — Класса, *downside semivariance* / негативная EWMA, относительный объём, возврат к среднему).
  - `7` глобальных макроканалов (`EXO_MACRO_COLUMNS`: `SPY` и `VIX`, включая `ln(VIX)` по train median/IQR и импульс).
- `TreeSHAP` и `rFFT` полностью удалены из пайплайна.

---

## 2. Текстовая ветка и `IndexedTextBagStore`

- **Привязка новостей к сессиям (`src/data/news_binding.py`):** метки времени переводятся в `America/New_York`; каждая новость попадает в ближайшую торговую сессию по правилу `NewsBag(t) = (Close(t-1), Close(t)]` с отсечкой в `16:00 ET`.
- **Пофолдовый кэш `FinBERT` (`src/data/stage1_cache.py`):** `extract_finbert_hidden_states` лениво загружает `ProsusAI/finbert` (токенный mean-pooling по `attention_mask`) для слоя `11` (`[N_articles, 768]`) либо слоёв `9–12` (`[N_articles, 4, 768]`). Кэш сохраняется строго с изоляцией по фолдам: `cache/stage1_text_bags_{ticker_set}_{layer_mode}_fold{fold_id}.npz`.
- **Кодировщики (`src/models/text_mil.py`):**
  - `GatedAttentionMILTextEncoder` (`T2`): `FinBERTLayerMixer -> Bottleneck (768 -> d_bot, LayerNorm, GELU, Dropout) -> Gated Attention MIL (Ilse et al., 2018) -> 16D` + скаляр `ln(1 + MsgVol)`. Пустые дни гарантированно дают нулевой вектор `s_empty = 0`.
  - `NaiveMeanTextEncoder` (`T1`): маскированное среднее арифметическое по статьям дня вместо вентильного внимания.
- **Решение проблемы `/dev/shm` (`src/data/indexed_text_bags.py`):**
  - Плотное хранение в DataLoader давало `[B=32, N=61, L=96, M=8, 768]` (`~4.6 ГБ/батч`) и переполняло `/dev/shm` при `num_workers > 0`.
  - `IndexedTextBagStore` выносит непустые `(date, ticker)` слоты в компактный буфер (`float16` или `float32`) и индекс `cell_to_slot [T, N]`. В режиме `text_bag_mode="indexed"` (включён по умолчанию в `build_stage1_panel_loaders`) батчи передают только `date_idx [B]`, а `encode_windows` кодирует каждую уникальную пару `(date, ticker)` в батче ровно один раз, сохраняя градиенты к `text_encoder`.

---

## 3. Модели и матрица абляций Stage 1

### Пул моделей (Таблица 5.1)

| Идентификатор | Тип | Реализация | Конфиг / CLI |
|---|---|---|---|
| `qr_ridge` | Эконометрика | `QRRidgeBaseline` (`src/models/baselines_econometric.py`) | `scripts/run_stage1_econometric.py --model qr_ridge` |
| `gjr_garch` | Эконометрика | `GJRGARCHSkewTBaseline` | `scripts/run_stage1_econometric.py --model gjr_garch` |
| `caviar_as` | Эконометрика | `CAViaRASBaseline` | `scripts/run_stage1_econometric.py --model caviar_as` |
| `dlinear_qr` | Нейросеть (L1) | `DLinearQR` (`src/models/baselines_neural.py`) | `model=dlinear_qr` |
| `patchtst_qr` | Нейросеть (L1) | `PatchTSTQR` | `model=patchtst_qr` |
| `itransformer_qr` | Нейросеть (L1) | `iTransformerQR` | `model=itransformer_qr` |
| `timexer_m1` | Нейросеть (L1) | `TimeXerQR(mode="M1")` (`src/models/timexer_qr.py`) | `model=timexer_qr model.mode=M1` |
| `dlinear_qr_timemmd` | Мультимод. (L2) | `TimeMMDLateFusionWrapper(DLinearQR)` | `model=dlinear_qr_timemmd` |
| `patchtst_qr_timemmd` | Мультимод. (L2) | `TimeMMDLateFusionWrapper(PatchTSTQR)` | `model=patchtst_qr_timemmd` |
| `timexer_late` | Мультимод. (L2) | `TimeMMDLateFusionWrapper(TimeXerQR(M1))` | `model=timexer_late` |
| `timexer_m3` | Мультимод. (L2) | `TimeXerQR(mode="M3")` | `model=timexer_qr model.mode=M3` |

### 4 оси абляций (Таблица 5.2)

- **Ось 1 (модальность и слияние):** `M0` (`model.mode=M0`), `M1` (`model.mode=M1`), `M2` (`model=timexer_qr_m2`, ранняя конкатенация `x_text` с `x_endo` перед `patch_proj`), `M3` (`model.mode=M3`, направленный Cross-Attention), `timexer_late`, `Time-MMD`.
- **Ось 2 (агрегация новостей):** `T0` (`M1`), `T1` (`+data.text.aggregation=naive_mean`), `T2` (`gated_mil`, по умолчанию).
- **Ось 3 (монотонность квантилей):** `N0` (`+model.monotonicity_mode=none model.loss.lambda_cross=0.0`), `N1` (`+model.monotonicity_mode=softplus`, кумулятивные приращения `Softplus` от `tau_1 = 0.005`), `N2` (`+model.monotonicity_mode=pava`, инференсная изотоническая проекция `pava_isotonic_projection`), `N3` (`chernozhukov` + `lambda_cross=1.0`).
- **Ось 4 (декодирование и калибровка):** `D1` (`model=timexer_qr_d1`, рекурсивный 1-step rollout по `h=1..10`) против `D2` (прямой `H=10`); `C0` (`+train.calibration.mode=raw`), `C1` (`+train.calibration.mode=static_split_cqr`), `C2` (`asymmetric_cqr_aci`).

---

## 4. Калибровка, скоринг и эконометрический OOS-пайплайн

- **Калибратор (`src/evaluation/asymmetric_cqr_aci.py`):**
  - `C0`: `calibrate_panel_raw_passthrough` (без сдвига).
  - `C1`: `calibrate_panel_static_split_cqr` (однократный конечновыборочный квантиль по `Val-2` отдельно на тикер, горизонт и хвост).
  - `C2`: `calibrate_panel_asymmetric_cqr_aci` (`h`-лагированное окно `M = 250` на `Val-2 -> Test`, адаптация уровня по Gibbs & Candes Online ACI, перенос `eta_left` на `ES_cal = ES_raw + eta_left`).
- **Скоринг (`src/evaluation/stage1_scoring.py`):** составные трапецеидальные `trapezoidal_es` и `trapezoidal_crps`, `weighted_quantile_loss` (`WQL`), `winkler_interval_score`, `patton_fz0_loss` (`L_FZ0`).
- **OOS-сшивка и тесты (`src/evaluation/oos_pipeline.py`, `src/evaluation/econometric_tests.py`):**
  - Каждый фолд калибруется строго на своём `Val-2`, затем `Test`-траектории (`2021–2023`) сшиваются хронологически (`stitch_calibrated_oos_folds`).
  - Потикерные pass rates (`p >= 0.05`) для левого/правого хвоста `LR_uc`, `LR_cc`, `DQ_OOS` на неперекрывающихся сдвигах + `wilson_hmp`, односторонний левохвостый `acerbi_szekely_z2`, панельные `DM`/`GW` с `Newey–West HAC` (`L_HAC = h - 1`), `holm_bonferroni` и `model_confidence_set` (`block_len = max(h, 10)`).

---

## 5. Контракт артефактов и индекс ADR

Каждая точка входа (`src/training/train.py`, `scripts/run_stage1_econometric.py`, `scripts/run_stage1_oos_eval.py`) атомарно пишет RFC-8259 конверт `artifacts/runs/<run_id>/summary.json` через `src/utils/run_summary.py` (`{run_id, git_sha, status, nan_detected, metrics}`), который агрегирует `scripts/compare_runs.py` (статусы `OK`, `INVALID (nan)`, `OOM`, `FAILED`).

- [ADR-000](adr/ADR-000-pipeline-setup.md) — базовая настройка пайплайна.
- [ADR-001](adr/ADR-001-paper-pipeline-setup.md) — подготовка протокола экспериментальной секции.
- [ADR-002](adr/ADR-002-stage1-core-and-legacy-cleanup.md) — очистка легаси и ядро Stage 1 (`TimeXer-QR`, 4-групповой базис, `Gated MIL`).
- [ADR-003](adr/ADR-003-stage1-calibration-scoring-baselines-wiring.md) — асимметричный `CQR + ACI`, скоринг, эконометрика, бейзлайны и тренировочный цикл.
- [ADR-004](adr/ADR-004-stage1-cache-oos-eval-and-summary-envelope.md) — сбор кэшей, сшитый OOS-аудит и контракт `summary.json`.
- [ADR-005](adr/ADR-005-stage1-completion-ablations-and-indexed-text-bags.md) — эконометрический CLI, недостающие абляции осей 1–4, `IndexedTextBagStore` и драйвер матрицы.

---

## 6. Дорожная карта Stage 2

После завершения полного GPU-прогона матрицы Stage 1 в следующем спринте реализуется Stage 2: лестница калибраторов `Cal-0..Cal-5` (`Exo-ACI`), портфельная лестница `Port-0..Port-5` (Trajectory Funnel + дифференцируемый факторный `SOCP`), `LoRA`-адаптация на `Val-2` (`r in {0, 2, 4, 8}`), сравнительные стратегии (`Strong Markowitz`, `Kato CPPS`, `Bonferroni Box CRO`, `Conformal Kelly`, `Jia & Han PGD-ACI`) и портфельный бэктест.
