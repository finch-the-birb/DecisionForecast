# Статический аудит репозитория DecisionForecast

**Дата аудита:** 2026-11-21  
**Режим проверки:** Строго статический аудит (без запуска обучения, полных пайплайнов данных и динамических прогонов)  
**Ветка / HEAD до архивации:** `feat/phase2-timexer` @ `3a78ead710eeac0f315898d77c91e52138ff613b` (`2026-10-13 23:09:30 +0000`)  
**Рабочая директория:** `c:\Users\finch\dev\DecisionForecast`

---

## Резюме аудита

1. **Состояние кода vs. актуальная теория (`Articles/`):** Последний коммит в коде (`3a78ead`, 13–14 октября 2026) реализует ранний прототип дистрибутивного прогнозирования: единственную квантильную модель `TimeXerHierarchicalMLP` (`configs/model/c1_hierarchical_mlp_quantile.yaml`) с $Q=3$ квантилями `[0.1, 0.5, 0.9]`, окном $T=60$, $H=7$, `pinball_loss`, `30` признаками `TreeSHAP` (`volatility`), `15D` текстом (`ProsusAI/finbert` 3 логита $\to$ 5D + 10D сферический k-means по 768D `FinLang`) с суточным усреднением (`T1`), калибратором `ACI` (`src/evaluation/conformal.py`), гауссовским `GARCH(1,1)` и эвристическим Top-$K$ SNR-бэктестом (`scripts/paper_economic_eval.py`). При этом теоретическая база в `Articles/` активно развивалась до **13 ноября 2026** (`Articles/text/Драфт_отчета_v5.md`): целевая спецификация Stage 1 перешла на $Q=15$ квантилей, $L=96$ ($P=16, S=8$), `Quantile Huber Loss`, `Gated Attention MIL` (`T2`), асимметричный CQR+ACI, $\mathcal{L}_{\text{FZ0}}$, тесты Купика/Кристофферсена/$\text{DQ}_{\text{OOS}}$/$Z_2$/DM/GW/HMP/MCS и 6 квантильных бейзлайнов.
2. **Критические баги и утечки в текущем коде (P0):**
   - `configs/data/fnspid_dual_ts.yaml:11` по умолчанию ссылается на `${data.root}/cache/selected_signatures/paper_fold1_signature_30ts.json` — локально это **1,105-байтная заглушка** (`log_ret_k1..k20` с лагами), подменяющая реальные сигнатуры в `data/signatures/paper_fold{1,2,3}_signature_volatility_30ts.json` при отсутствии явного CLI-override.
   - `src/data/selected_pipeline.py:39` сохраняет кэш компактного текста в `cache/text_compact/{ticker}.parquet` **без индекса фолда**, создавая риск утечки центроидов k-means и среднего $\mu$ между фолдами при перегенерации кэша; `src/data/text_series.py:50` усекает метки времени по UTC (`.tz_convert(None).normalize()`) без отсечки закрытия биржи `16:00 America/New_York`.
   - `src/training/train.py:611` обращается к неопределённой локальной переменной `model_variant` (`NameError` на первом батче для моделей вне `c1_dual`/`c1_hierarchical`), а `train.py:682-694` вызывает `model.compute_loss(...)` **без передачи `quantiles`**, фиксируя лосс на `(0.1, 0.5, 0.9)` даже при изменении `cfg.model.head.quantiles`.
   - `src/evaluation/conformal.py:74-106` использует гауссовское масштабирование `norm.ppf`, допускает перетекание состояния `alpha_t` между 61 тикером и обновляет `alpha_{t+1}` с лагом 1 вместо $H=7$ шагов (утечка будущего при оценке $y_t$ до наступления $t+H$).
   - `scripts/paper_economic_eval.py:440-446` вычисляет шаг `step_days` по **объединённому** календарю всех тикеров `sorted_dates`, но прибавляет его к локальному массиву `prices` отдельного тикера (`end_idx - 1 + step_days`), искажая доходности при пропусках дат; при этом отчёты от 14 октября замалчивают убыток Fold 3 (`-17.55%` CAGR, Sharpe `-1.68`).
3. **Расхождения с 3 эталонными решениями R3 и устаревший guardrail:** В коде отсутствуют 4-групповой ортогональный базис и `SPY`/`VIX` (вместо них — `TreeSHAP`), `Time-MMD Late Fusion` (в `Драфт_отчета_v5.md` и `Диплом.md` отклонён в пользу Cross-Attention `TimeXer`), 11-й слой/`Scalar Mix 9–12` `FinBERT`, bottleneck `768→16` (`LayerNorm`, `Dropout 0.3–0.5`), `Gated Attention MIL`, а также `LoRA`-адаптер поверх замороженной квантильной головы / функции неконформности. Правило `C:\Users\finch\.gemini\config\plugins\decisionforecast-ops\rules\AGENTS.md:3-5` по-прежнему ограничивает задачу точечной MSE/MAE-регрессией и запрещает бэктестинг.
4. **Безопасная архивация легаси:** **109** изолированных устаревших элементов (Группа A) безопасно перенесены в `archive/legacy_candidates_2026-11-21/` (с `MANIFEST.md`), оставив **27** связанных легаси-модулей (Группа B) на месте до развязки импортов. Статическая проверка (`ast.parse` на 82 `.py`, `yaml.safe_load` на 9 `.yaml`, `Select-String`) подтвердила отсутствие сломанных ссылок.

---

## R1. Карта репозитория, фильтрация легаси и архивирование кандидатов на удаление

### 1.1. Состояние Git, ветки, история коммитов и даты файлов

По состоянию `git status`, `git branch -a`, `git remote -v` и `git log`:
- **Активная ветка:** `feat/phase2-timexer` (синхронизирована с `origin/feat/phase2-timexer` по `git@github.com:finch-the-birb/DecisionForecast.git`, `HEAD = 3a78ead710eeac0f315898d77c91e52138ff613b`).
- **Остальные ветки:** `main` (`6fd16de`, начальный `phase01-smoke`) и `feat/phase1-data` (`32d9ef4`, ранние фазы текста и A/B/C0/C1). Тегов (`git tag`) нет.

**Хронология эволюции кода (`feat/phase2-timexer`) vs. документации (`Articles/`):**

| Период | Ключевые коммиты / события | Содержание этапа |
|---|---|---|
| `2026-09-01` – `2026-09-12` | `1d9140d` .. `feat/phase1-data` | Прототипы `A/B/C0/C1` (`TimeXLModelA`, `TimeXerB/C0/C1`), 768D `FinLang`, точечная MSE/MAE регрессия, Phase 4 H3 explainability (`src/explain/*`). |
| `2026-10-02` – `2026-10-10` | `cd1f26e`, `6a9ec54`, `9b22ad2`, `40b5dbc` | 15D компактный текст (`text_compact.py`), Becker/rFFT фичи, `TreeSHAP` (25–30 признаков), `Selective RevIN`, модели `c1_dual`, `c1_hierarchical`, `TimeXerHierarchicalMLP`, Huber/delta-свипы. |
| `2026-10-11` – `2026-10-12` | `3ca9d86`, `296b093`, `1ccdebf`, `03745a3` | Переход к дистрибутивному прогнозу: `QuantileHead` (`torch.sort`), `pinball_loss`, `c1_hierarchical_mlp_quantile.yaml` (`[0.1, 0.5, 0.9]`), `volatility`/`quantile` TreeSHAP. |
| `2026-10-13` – `2026-10-14` | `16b121b`, `872868a`, `19d853e`, `2cf2999`, `3a78ead` | 3-фолдовый walk-forward (`walk_forward.py`), `GARCH(1,1)` (`garch_baseline.py`), `ACI` (`conformal.py`), портфельный бэктест (`scripts/paper_economic_eval.py`). **Последний коммит в коде.** |
| `2026-10-19` – `2026-11-13` | Неотслеживаемая папка `Articles/` (`.gitignore`) | Переосмысление теории диплома: `Сводная_таблица_экспериментов.md` (`11-07`), `Протокол_оценки_и_абляции.md` (`11-10`), `Теория_и_абляции_...md` (`11-11`), `Диплом.md` (`11-12`), **`Драфт_отчета_v5.md` (`2026-11-13 23:28`)**. |

**Сводка дат создания/модификации директорий верхнего уровня:**
- `src/`: `2026-09-01` – `2026-10-13 23:34`
- `configs/`: `2026-09-01` – `2026-10-13 20:36` (`configs/README.md` тронут `2026-10-20`)
- `scripts/`: `2026-06-28` – `2026-10-14 02:31`
- `tests/`: `2026-10-02` – `2026-10-14 01:06`
- `agent-handoff/`: `2026-09-08` – `2026-10-14 01:00`
- `agents/`: `2026-09-08` – `2026-10-20 22:01` (`SYSTEM.md` / `REPO_MAP.md` устарели относительно фаз 7–8)
- `Articles/`: `2026-06-27` – `2026-11-13` (игнорируется Git; `Драфт_отчета_v5.md` — самый свежий теоретический документ)
- `data/`, `outputs/`, `mlruns/`, `mlflow.db`, `.venv/`, `.pytest_cache/`: игнорируются Git (кроме принудительно добавленных `data/signatures/*.json` от `2026-10-11`–`2026-10-13`).

### 1.2. Классификация: Актуальный vs. Устаревший (Legacy)

Критерий разделения: к **актуальным** отнесены модули и конфиги контура `TimeXerHierarchicalMLP` / `QuantileHead` / `Pinball Loss` / `FinBERT` (`15D`) / `ACI` / `GARCH` / `Walk-Forward` / `paper_economic_eval.py` и их действующие зависимости; к **устаревшим (Legacy)** — точечные MSE/MAE/Huber-модели (`A/B/C0/C1`, `TimeXL`, `c1_compact`, `timexer_selected`, `c1_factored/inverted/late_fusion`, `dlinear`, `timexer_plain`), прототипная объяснимость Phase 4 H3 (`src/explain/*`), старые таблицы MSE (`ablation_table.py`, `ablation.py`), старые конфиги/тесты/handoff-отчёты и `TreeSHAP` (`src/features/selection.py` — легаси относительно теории 4 групп + `SPY`/`VIX`, но ещё активно импортируется кодом).

- **`src/`:**
  - *Актуальные:* `src/train.py`, `src/training/train.py` (смешанный: содержит активный квантильный/ACI цикл и легаси-ветки), `src/models/timexer_hierarchical_mlp.py`, `src/models/timexer_hierarchical.py`, `src/models/heads.py`, `src/models/losses.py` (смешанный), `src/models/outputs.py`, `src/models/fft_patch.py`, `src/models/fusion.py`, `src/models/ablate.py`, `src/data/{dataset,walk_forward,selective_norm,text_compact,text_series,selected_pipeline,embeddings,collate,paths}.py`, `src/features/technical.py`, `src/evaluation/{conformal,garch_baseline,metrics,plot_inference}.py`, `src/utils/{device,mlflow_helpers,seed}.py`.
  - *Переходный (Легаси по теории, активен в коде):* `src/features/selection.py` (LightGBM + `TreeSHAP`).
  - *Связанное легаси (Группа B — оставлено на месте до рефакторинга):* `src/evaluation/ablation.py` (импорт в `src/evaluation/__init__.py:3`), `src/explain/{__init__,bank,faithfulness,h3,projection}.py` (вызов `write_h3_artifacts` в `src/training/train.py:16,32,965`), `src/models/{timexer_dual,timexer_backbone,prototypes,timexl_integration}.py` (`timexer_hierarchical.py:27-30` импортирует `n_patches`, `EnEmbeddingDual`, `FlattenHead`, `PrototypeLosses`, `PrototypeResidual`), `src/models/{dlinear,timexl_a,timexer_b,timexer_c0,timexer_c1,timexer_c1_compact,timexer_selected,timexer_factored,timexer_inverted,timexer_late_fusion,timexer_plain,head}.py` (импортируются на верхнем уровне `src/models/__init__.py:3-20` и `src/training/train.py:17-31`).
  - *Изолированное легаси (Группа A — заархивировано):* `src/evaluation/ablation_table.py`, `src/explain/run.py`.
- **`configs/`:**
  - *Актуальные:* `configs/config.yaml`, `configs/train/default.yaml`, `configs/data/{fnspid,fnspid_compact,fnspid_selective,fnspid_dual_ts}.yaml`, `configs/model/c1_hierarchical_mlp_quantile.yaml` (единственный квантильный конфиг).
  - *Связанное легаси (Группа B):* `configs/model/a.yaml` и `configs/explain/default.yaml` (указаны в `configs/config.yaml:5,7`).
  - *Изолированное легаси (Группа A — заархивировано, 31 файл):* `configs/README.md`, `configs/data/fnspid_selected.yaml`, и 29 точечных/MSE/Huber/delta YAML-файлов в `configs/model/`.
- **`scripts/`, `notebooks/`, `tests/`, `agent-handoff/`, `agents/`, `Articles/`:**
  - *Актуальные скрипты (8 сохранены):* `paper_economic_eval.py`, `eval_saved_predictions.py`, `generate_corridor_comparison_plots.py`, `prepare_selected_data.py`, `precache_fnspid_news.py`, `download_fnspid.py`, `purge_agent_handoff_history.{ps1,sh}`. *Группа A (7 заархивировано):* `load_fnspid.py`, `precache_text_embeddings.py` и 5 скриптов диаграмм от 10 окт (`generate_*_diagram*.py`).
  - *Ноутбук (Группа A — 1 заархивирован):* `notebooks/fnspid_streaming.ipynb`.
  - *Тесты:* 19 актуальных тестов оставлены в `tests/`; 19 легаси/сломанных тестов (`test_all_4_architectures.py`, `test_capacity_budgets.py`, `test_model_tokens.py` и др., завязанные на архивные YAML) перенесены в архив.
  - *`agent-handoff/`:* 6 актуальных элементов оставлены (`README.md` + 5 папок от `2026-10-12` по `2026-10-14`); 49 ранних MSE/delta-элементов перенесены в архив.
  - *`agents/`:* `SYSTEM.md` (`2026-09-08`/`10-20`) и `REPO_MAP.md` (`2026-10-09`) устарели (фиксируют MSE/MAE scope).
  - *`Articles/`:* см. иерархию и каталог в разделе R3.

### 1.3. Итоги архивирования и верификация после переноса

- **Архивная директория:** `archive/legacy_candidates_2026-11-21/` (безвозвратное удаление **не** применялось).
- **Перемещено элементов Группы A:** **109** с сохранением относительных путей (`108` отслеживаемых через `git mv`, `1` неотслеживаемый `notebooks/fnspid_streaming.ipynb` через `Move-Item`): `2` в `src/`, `31` в `configs/`, `7` в `scripts/`, `1` в `notebooks/`, `19` в `tests/`, `49` в `agent-handoff/`.
- **Оставлено связанных легаси-файлов (Группа B):** **27** (`23` в `src/`, `2` в `configs/`, `2` заглушки в игнорируемом `data/FNSPID/cache/selected_signatures/`). Полный реестр и шаги отвязки задокументированы в `archive/legacy_candidates_2026-11-21/MANIFEST.md`.
- **Нюанс `.gitignore:22`:** строка `notebooks/` не заякорена ведущим `/`, поэтому `archive/legacy_candidates_2026-11-21/notebooks/fnspid_streaming.ipynb` по-прежнему игнорируется Git (`.gitignore` не модифицировался).
- **Результаты пост-архивационных статических проверок:**
  - `ast.parse` по всем оставшимся `.py` в `src/`, `scripts/`, `tests/`: **82 / 82 файлов — OK**.
  - `yaml.safe_load` по всем оставшимся `.yaml` в `configs/`: **9 / 9 файлов — OK**.
  - `Select-String` по оставшимся `src/`, `configs/`, `scripts/`, `tests/`: **0 сломанных ссылок** на перемещённые файлы Группы A (единственное упоминание `src.explain.run` — комментарий в оставленном `configs/explain/default.yaml:5`).

### 1.4. Дерево актуальных директорий и артефактов после архивации (R1.4)

```text
DecisionForecast/
├── pyproject.toml                                          # Зависимости (torch, hydra-core, arch>=8.0.0, lightgbm)
├── AUDIT_REPORT_2026-11-21.md                              # Данный отчёт статического аудита
├── archive/legacy_candidates_2026-11-21/MANIFEST.md        # Манифест 109 архивированных + 27 связанных легаси-файлов
├── configs/
│   ├── config.yaml                                         # Корневой Hydra-конфиг (пока defaults: model=a, explain=default)
│   ├── train/default.yaml                                  # seed=42, batch_size=32, epochs=20, lr=1e-3, wd=1e-4
│   ├── data/
│   │   ├── fnspid.yaml                                     # Базовый протокол: fold=3, T=60, H=7, P=12, 61 paper-тикер
│   │   ├── fnspid_compact.yaml                             # + 15D compact text
│   │   ├── fnspid_selective.yaml                           # + normalize=selective, patch_stride=6
│   │   └── fnspid_dual_ts.yaml                             # Активный data-конфиг (внимание: строка 11 -> заглушка!)
│   └── model/
│       └── c1_hierarchical_mlp_quantile.yaml               # ЕДИНСТВЕННЫЙ актуальный конфиг квантильной модели (Pinball, Q=3)
├── data/signatures/
│   ├── dev_fold1_signature_volatility_30ts.json            # Сигнатура Top-30 TreeSHAP (volatility), dev фолд 1
│   └── paper_fold{1,2,3}_signature_volatility_30ts.json    # Актуальные сигнатуры Top-30 TreeSHAP для фолдов 1–3
├── src/
│   ├── train.py                                            # CLI-обёртка -> src.training.train
│   ├── training/train.py                                   # Hydra-цикл обучения, pinball/winkler, ACI пост-оценка
│   ├── data/
│   │   ├── dataset.py                                      # FNSPIDForecastDataset, build_datasets (walk-forward folds 1-3)
│   │   ├── walk_forward.py                                 # DEFAULT_FOLDS (1–3, полные годы), purge=H-1, EMBARGO_BARS=14
│   │   ├── selective_norm.py                               # Selective RevIN + статическое масштабирование + train median/IQR
│   │   ├── text_compact.py                                 # 5D ProsusAI/finbert + 10D spherical k-means (FinLang) = 15D
│   │   ├── text_series.py                                  # build_daily_series (UTC normalize, mean pooling, decay=0.03)
│   │   ├── selected_pipeline.py                            # align_compact_text, signature I/O, train_end_indices
│   │   ├── embeddings.py                                   # Кэш 768D SentenceTransformer (FinLang) для k-means
│   │   ├── collate.py                                      # forecast_collate, make_forecast_loader
│   │   └── paths.py                                        # Разрешение локальных путей FNSPID
│   ├── features/
│   │   ├── technical.py                                    # 530 каузальных признаков (OHLCV + Becker + rFFT + календарь)
│   │   └── selection.py                                    # LightGBM + TreeSHAP (переходный модуль Группы B)
│   ├── models/
│   │   ├── __init__.py                                     # Реестр моделей (импортирует также Группу B)
│   │   ├── timexer_hierarchical_mlp.py                     # Активная квантильная модель (build_head)
│   │   ├── timexer_hierarchical.py                         # 3-слойная иерархия TimeXer + Bridge/Patch FFT
│   │   ├── timexer_dual.py                                 # Поставщик EnEmbeddingDual, FlattenHead, PositionalEmbedding
│   │   ├── heads.py                                        # QuantileHead (torch.sort), RegressionHead, LinearHead
│   │   ├── losses.py                                       # pinball_loss, non_crossing_penalty, compute_task_loss
│   │   ├── outputs.py                                      # ModelOutput, compute_pred_loss
│   │   ├── fft_patch.py                                    # PatchFFT
│   │   ├── fusion.py                                       # Инварианты слияния (assert_fusion)
│   │   └── ablate.py                                       # apply_feature_ablation
│   └── evaluation/
│       ├── conformal.py                                    # Online ACI (apply_adaptive_conformal_inference)
│       ├── garch_baseline.py                               # Гауссовский GARCH(1,1) коридор (dist="normal")
│       ├── metrics.py                                      # empirical_coverage, tunnel_sharpness, winkler_score, naive, DA/MAE
│       └── plot_inference.py                               # Графики коридоров на 2023 годе
├── scripts/
│   ├── prepare_selected_data.py                            # Генерация кэшей technical/, text_compact/ и TreeSHAP signatures
│   ├── eval_saved_predictions.py                           # Пост-хок ACI на сохранённом test_predictions.pt
│   ├── paper_economic_eval.py                              # Топ-K SNR симуляция портфеля (Sharpe, Sortino, CAGR, MaxDD)
│   ├── generate_corridor_comparison_plots.py               # Построение графиков для plots/walkforward_garch_aci/
│   ├── precache_fnspid_news.py                             # Прекэш новостей FNSPID
│   └── download_fnspid.py                                  # Загрузка датасета
├── tests/                                                  # 19 актуальных юнит-тестов (pytest)
├── plots/walkforward_garch_aci/fold{1,2,3}_*/              # Отслеживаемые PNG-графики GARCH vs Raw vs ACI
├── agent-handoff/                                          # README.md + 5 актуальных отчётов (12–14 октября)
└── Articles/
    ├── text/Драфт_отчета_v5.md                             # Главный актуальный ориентир (Stage 1 QR, 2026-11-13)
    ├── text/Диплом.md                                      # Полный текст диплома (Stage 1 + Stage 2 SOCP, 2026-11-12)
    └── notes/{01_forecasting_and_risk,02_conformal_portfolio,03_experiments_and_audit}/
```

---

## R2. Сбор ключевых артефактов (Узлы 1–5)

### Узел 1. Конфиги экспериментов (Hydra / YAML / Argparse)

**Корневая композиция и актуальная команда запуска:**
- `configs/config.yaml:3-8` по умолчанию задаёт легаси-состав: `data: fnspid`, `model: a`, `train: default`, `explain: default`.
- Актуальные прогоны (зафиксированные в `agent-handoff/2026-10-14_1200_walkforward-folds-and-garch-baseline/report.md:112-115`) запускаются командой:
  `uv run python -m src.training.train data=fnspid_dual_ts model=c1_hierarchical_mlp_quantile data.fold=$f data.signature_path=data/signatures/paper_fold${f}_signature_volatility_30ts.json train.ticker_set=paper train.seed=$s train.device=cuda train.val_metric=pinball`

**Ключевые параметры актуальной цепочки конфигов (`fnspid.yaml` $\to$ `fnspid_compact.yaml` $\to$ `fnspid_selective.yaml` $\to$ `fnspid_dual_ts.yaml` + `c1_hierarchical_mlp_quantile.yaml` + `train/default.yaml`):**

| Группа | Ключ | Фактическое значение | Источник |
|---|---|---|---|
| Горизонт и окно | `data.horizon` / `lookback_T` | `7` / `60` (неиспользуемые сетки `horizons: [7,14,30]`, `lookbacks: [36,60,96]`) | `configs/data/fnspid.yaml:8-13` |
| Патчинг | `data.patch_len` / `patch_stride` | `12` / `6` (`fnspid_selective.yaml:10` переопределяет `patch_stride: 12 -> 6`) | `configs/data/fnspid.yaml:10-11`, `fnspid_selective.yaml:10` |
| Цель и нормализация | `model.target_mode` / `data.normalize` | `delta` (относ. доходность $(P_{t+h}-P_t)/P_t$) / `selective` | `c1_hierarchical_mlp_quantile.yaml:5`, `fnspid_selective.yaml:9` |
| Квантили и лосс | `model.head.*` / `model.loss.*` | `type: quantile`, `hidden: 128`, `dropout: 0.1`, `quantiles: [0.1, 0.5, 0.9]`, `kind: pinball`, `lambda_cross: 1.0` | `c1_hierarchical_mlp_quantile.yaml:32-46` |
| Архитектура | `d_model`/`n_heads`/`e_layers`/`d_ff` | `64` / `4` / `3` / `256`, `n_ts_features: 30`, `text_dim: 15`, `fft_mode: bridge` | `c1_hierarchical_mlp_quantile.yaml:18-27` |
| Обучение | `train.batch_size`/`epochs`/`lr`/`wd` | `32` / `20` / `0.001` / `0.0001`, `grad_clip: 1.0`, `patience: 7`, `val_metric: pinball` | `configs/train/default.yaml:4-12`, `c1_hierarchical_mlp_quantile.yaml:7-9` |
| Сиды и тикеры | `train.seed` / `train.ticker_set` | по умолч. `42` / `dev` (15 тикеров); в paper-прогонах `paper` (61 тикер, сиды `42, 43, 44`) | `configs/train/default.yaml:1,15`, `fnspid.yaml:30-110` |

**Сверка сплитов Walk-Forward (`walk_forward.py` vs. `request.md`/`report.md`):**
- В `configs/data/fnspid.yaml:20` по умолчанию стоит `fold: 3`. В `src/data/dataset.py:856-868` при `fold in (1, 2, 3)` подгружается `DEFAULT_FOLDS[fold_id - 1]` из `src/data/walk_forward.py:52-65` (с `purge = horizon - 1 = 6` и `EMBARGO_BARS = 14`, `dataset.py:1040,1045`):
  - **Fold 1:** Train `2015-01-01..2019-12-31`, Val `2020-01-01..2020-12-31`, Test `2021-01-01..2021-12-31`
  - **Fold 2:** Train `2015-01-01..2020-12-31`, Val `2021-01-01..2021-12-31`, Test `2022-01-01..2022-12-31`
  - **Fold 3:** Train `2015-01-01..2021-12-31`, Val `2022-01-01..2022-12-31`, Test `2023-01-01..2023-12-31`
- *Выявленное расхождение с отчётами:* в `agent-handoff/2026-10-14_1200_walkforward-folds-and-garch-baseline/request.md:15-17` и `report.md:31` (а также в `Сводная_таблица_экспериментов.md:64`) фолды ошибочно подписаны как полугодовые (`2021 H2 / 2022 H2 / 2023 H2`), однако фактический код (`walk_forward.py:52-65`, `dataset.py:856-868`, `data/signatures/paper_fold*_signature_volatility_30ts.json:5-8`) использовал **полные календарные годы** на Val и Test.

**Опасный дефолт сигнатуры (`configs/data/fnspid_dual_ts.yaml:11`):**
```yaml
signature_path: ${oc.env:SIGNATURE_PATH,${data.root}/cache/selected_signatures/paper_fold1_signature_30ts.json}
```
Локальный файл `data/FNSPID/cache/selected_signatures/paper_fold1_signature_30ts.json` (1,105 байт, 55 строк) — **заглушка** только с `close` и 30 колонками `log_ret_k1..k20` с лагами/дельтами. Без явного CLI-переопределения `data.signature_path=...` модель загружает эту заглушку вместо `data/signatures/paper_fold{f}_signature_volatility_30ts.json` (37.7–38.6 КБ).

**Argparse-скрипты:** `scripts/prepare_selected_data.py` (`--fold`, `--top-k 30`, `--selection-objective {huber,volatility,quantile}`, `--only-signature`), `scripts/eval_saved_predictions.py` (`--conformal-gamma 0.005`, `--conformal-alpha 0.20`), `scripts/paper_economic_eval.py` (`--fold`, `--cost-bps 10.0`, `--top-k 10`, `--rebalance-stride 7`, `--seeds 42,43,44`), `src/evaluation/garch_baseline.py` (`--min-history 252`), `src/evaluation/plot_inference.py`.

---

### Узел 2. Генерация и отбор признаков (Features & Exogenous)

1. **Генерация признаков (`src/features/technical.py`):**
   - `compute_technical_features` (`lines 107-145`) и `_base_features` (`lines 208-235`) формируют 7 блоков (`_block_returns` 9, `_block_volatility` 18, `_block_momentum` 19, `_block_volume` 18, `_block_becker` 28, `_block_fft` 10, `_block_calendar` 4 — итого **106 базовых рядов**, хотя устаревший docstring в `technical.py:17` всё ещё пишет «68 base series x 5 = 340 features» до добавления Becker и rFFT). После `_expand_lags` (`lag1, lag2, lag3, delta`, `lines 485-493`) пул составляет **530 признаков**.
   - **Неиспользуемый код:** функции `revin_window` и `revin_causal_rows` (`technical.py:148-205`) вызываются только в `tests/test_causal_features.py`, но не в `dataset.py`.
2. **Отбор через `TreeSHAP` (`src/features/selection.py`):**
   - `select_fold_features` (`lines 57-208`) **до сих пор активен** в `scripts/prepare_selected_data.py:234`: обучает `lgb.LGBMRegressor` (`n_estimators=200, lr=0.05, num_leaves=31`) по целям `huber`, `volatility` (`|log(close[t+H]/close[t])|`) или `quantile` (`alpha=0.10, 0.90`), вычисляет `model.predict(train_x, pred_contrib=True)` (встроенный TreeSHAP) и отбирает `TOP_K = 30` (`line 27`) с жадной декорреляцией Спирмена `CORR_THRESHOLD = 0.85` (`lines 219-245`). Ортогональный 4-групповой базис вместо TreeSHAP **не реализован**.
3. **Нормализация (`src/data/selective_norm.py`, `src/data/dataset.py`):**
   - В режиме `selective` (`fnspid_dual_ts`) `_load_ticker_series` (`dataset.py:171-182`) и `_attach_exogenous_ts` (`dataset.py:795-803`) вызывают `apply_static_and_robust` (`selective_norm.py:66-99`) строго по `train_mask` (`dates <= train_end`): `level` (`close, open, high, low, vwap`) остаются сырыми; `rsi` $\to (x-50)/50$; `bb_pctb` $\to (x-0.5)\cdot 2$; `mrd_/cgo_/cfi_` клиппятся в `[-1, 1]`; `calendar` без изменений; остальные (`stationary`) масштабируются по train `median/IQR`.
   - В `__getitem__` (`dataset.py:359, 409`) вызывается `selective_window` (`selective_norm.py:102-132`): пооконный RevIN `(x - mean)/std` применяется **только к `role == "level"`** (сырым ценам), а не к доходностям. Цель `y` в `target_mode="delta"` (`dataset.py:360-361`) — простая относительная доходность $(P_{t+h}-P_t)/P_t$ без $\sqrt{h}\sigma_{t,k}$-денормализации.
4. **Рыночные индексы (`SPY`, `^GSPC`, `VIX`):** поиск по `src/`, `configs/`, `scripts/`, `data/` дал **0 совпадений** по `SPY`, `^GSPC`/`GSPC` и `VIX`. Рыночные экзогены полностью отсутствуют.

---

### Узел 3. Текстовая ветка (`FinBERT` + агрегация + интеграция)

1. **Извлечение признаков (`src/data/text_compact.py`, `src/data/embeddings.py`):**
   - В активном `15D` контуре (`COMPACT_DIM = 15`, `text_compact.py:24-38`) используются **не скрытые слои 11 / Scalar Mix 9–12**, а два независимых офлайн-экстрактора:
     1. `finbert_probabilities` (`text_compact.py:236-281`) загружает `ProsusAI/finbert` (`AutoModelForSequenceClassification`) и берёт только **3 классификационных логита** (`positive, negative, neutral`), превращая их в **5D** (`sent_pos, sent_neg, sent_neu, sent_polarity, sent_entropy`, `lines 75-98`).
     2. `TextEmbeddingCache` (`embeddings.py:53-192`) кодирует тексты через `SentenceTransformer("FinLang/finance-embeddings-investopedia")` (`configs/data/fnspid.yaml:116`, `768D`), на train-статьях обучается сферический k-means с `K=10` центроидами (`fit_spherical_kmeans`, `text_compact.py:101-141`), давая **10D** косинусных сходств `event_p0..event_p9`.
2. **Внутридневная агрегация и привязка ко времени (`src/data/text_series.py`, `src/data/selected_pipeline.py`):**
   - `build_daily_series` (`text_series.py:23-84`) усредняет статьи внутри интервала `[day_ns[i-1], day_ns[i])` простым арифметическим средним (`T1`: `vecs[left:right].mean(axis=0) - mu`), с экспоненциальным затуханием `exp(-0.03)` (`DECAY_LAMBDA = 0.03`) в пустые дни. В `dataset.py:630-632` стоит заглушка `if daily_agg != "mean": raise ValueError(...)`. **`T2` (`Gated Attention MIL`) отсутствует полностью.**
   - Привязка дат (`text_series.py:50`, `selected_pipeline.py:378-386`): `pd.DatetimeIndex(pd.to_datetime(article_dates, utc=True)).tz_convert(None).normalize()` усекает время до `00:00:00 UTC` без перевода в `America/New_York` и без отсечки `16:00 ET`.
   - **Критическая коллизия кэша:** `text_compact_cache_path(root, ticker)` (`selected_pipeline.py:39`) пишет в `cache/text_compact/{ticker}.parquet` **без суффикса фолда** (при том, что `text_state_cache_path` фолд содержит).
3. **Проекция и слияние (Fusion):**
   - Bottleneck `768→16` с `LayerNorm` и `Dropout 0.3–0.5` отсутствует. Вместо него `TimeXerHierarchical` (`timexer_hierarchical.py:246`) и `TimeXerDual` (`timexer_dual.py:321`) используют однослойный `self.text_proj = nn.Linear(self.text_dim, d_model)` (`15 -> 64`) без `LayerNorm` и `Dropout`.
   - Двухуровневой обёртки `Time-MMD Late Fusion` (`Unimodal -> Multimodal Wrapper`) нет. В `TimeXerHierarchical` (`timexer_hierarchical.py:33-155, 326-330`) слияние идёт через 3 последовательных слоя с двумя глобальными токенами `[P; G_ts; G_text]`: Слой 1 (`G_ts <- cross_ts`), Слой 2 (`G_text <- cross_text`), Слой 3 (консолидация self-attention).
   - Бейзлайны: `DLinear` (`dlinear.py:56`) и `TimeXerPlain` (`timexer_plain.py:61`) полностью отбрасывают текст (`del text, text_seq`); `PatchTST` и `QR-Ridge` отсутствуют.

---

### Узел 4. Архитектура моделей и функции потерь

1. **`TimeXerHierarchicalMLP` и `QuantileHead`:**
   - Класса с именем `TimeXerQR` в коде нет; его роль выполняет `TimeXerHierarchicalMLP` (`src/models/timexer_hierarchical_mlp.py:18-86`), наследующий `TimeXerHierarchical` и заменяющий `FlattenHead` на `build_head` (`src/models/heads.py:108-143`).
   - `QuantileHead` (`src/models/heads.py:46-84`): `Flatten -> Linear(head_nf, 128) -> GELU -> Dropout(0.1) -> Linear(128, H * K) -> view(B, H, K) -> torch.sort(out, dim=-1)` (`line 83`). Перестановка Черножукова (`torch.sort`) зашита прямо в `forward` (то есть применяется и на обучении, а не только на инференсе), поэтому `non_crossing_penalty` всегда равен `0.0`.
2. **Статус перевода моделей на квантильную сетку:**

| Модель / Бейзлайн | Файл | Выход | Квантили $\tau$ | Текст |
|---|---|---|---|---|
| `TimeXerHierarchicalMLP` | `src/models/timexer_hierarchical_mlp.py:18-86` | `[B, H, K]` / `[B, H]` | **Да** (единственная; в конфиге `Q=3`) | 15D |
| `TimeXerHierarchical` / `TimeXerDual` | `timexer_hierarchical.py`, `timexer_dual.py` | `[B, H]` | **Нет** | 15D |
| `DLinear` / `TimeXerPlain` | `dlinear.py:30-78`, `timexer_plain.py:13-76` | `[B, H]` | **Нет** | **Нет** |
| Остальные 9 моделей (`TimeXLModelA`, `B/C0/C1`, `C1Compact`, `Selected`, `Factored`, `Inverted`, `LateFusion`) | `src/models/*.py` | `[B, H]` | **Нет** | 768D / 15D |
| `PatchTST-QR`, `QR-Ridge`, `CAViaR-AS` | — | — | **Отсутствуют в репозитории** | — |

3. **Функции потерь (`src/models/losses.py`, `src/models/outputs.py`) и баги `train.py`:**
   - `pinball_loss` (`losses.py:51-71`) считает среднее $\max(\tau u, (\tau - 1)u)$ без взвешивания (`WQL` и `Patton L_FZ0` отсутствуют, `Quantile Huber Loss` отсутствует).
   - `non_crossing_penalty` (`losses.py:74-80`) жёстко обращается только к индексам `0, 1, 2` (не работает корректно для $Q > 3$).
   - **Баг 1 (`src/training/train.py:611`):** условие `or model_variant in {...}` использует неопределённую переменную `model_variant` (в `build_model` это `variant` на строке 189) $\to$ `NameError` при первом батче для любых моделей, не попавших в строки 608–610 (`dlinear`, `timexer_plain`, `a`, `b`, `c0`, `c1` и т.д.).
   - **Баг 2 (`src/training/train.py:682-694`):** в `model.compute_loss(...)` не передаётся аргумент `quantiles=head_quantiles`, поэтому `compute_pred_loss` (`outputs.py:32,45`) и `compute_task_loss` (`losses.py:92,95`) всегда используют дефолт `(0.1, 0.5, 0.9)`.
   - **Баг/ограничение 3 (`src/training/train.py:835-853`):** ACI запускается только при `test_preds.shape[-1] == 3` с захардкоженными `alpha=0.20, gamma=0.005`.

---

### Узел 5. Калибровка неопределённости, метрики и портфельный бэктест

1. **Калибровка (`src/evaluation/conformal.py:22-127`):**
   - **`CQR` (Split/Rolling Conformalized Quantile Regression) отсутствует.**
   - `apply_adaptive_conformal_inference` реализует эвристический Online ACI только для 3 колонок (`[q_low, q_med, q_high]`):
     - масштабирует полуширины вокруг медианы через отношение нормальных квантилей `z_t / z_nom` (`norm.ppf(1 - alpha_t/2) / norm.ppf(1 - alpha/2)`, `lines 74, 85-94`) вместо эмпирических невязок CQR;
     - итерирует `t in range(N)` по конкатенации всех 61 тикера из `test_loader` (`train.py:838-840`), из-за чего `alpha_t` перетекает с конца одного тикера на начало следующего;
     - обновляет `alpha_{t+1}` сразу после шага `t` по `y_t = targets_tensor[t, :]` (`lines 101-105`), игнорируя $H=7$-дневную задержку реализации $y_{t+H}$ на перекрывающихся окнах.
2. **Метрики и статистические тесты (`src/evaluation/metrics.py`, `src/evaluation/garch_baseline.py`):**
   - В `metrics.py` реализованы только `mse`, `mae`, `directional_accuracy`, `compute_delta_metrics`, `empirical_coverage`, `tunnel_sharpness`, `winkler_score`, `compute_quantile_metrics` (`pinball`) и `compute_naive_historical_corridor_metrics`.
   - `garch_baseline.py:57` строит симметричный `GARCH(1,1)` с `dist="normal"` (`Z_80 = 1.28155`), а не `GJR-GARCH(1,1) Skew-t`.
   - **Полностью отсутствуют:** `Kupiec LR_uc`, `Christoffersen LR_cc`, `DQ_OOS`, `Acerbi-Székely Z_2`, `Diebold-Mariano (DM)`, `Giacomini-White`, `Newey-West HAC`, `HMP`, `Holm-Bonferroni`, `Model Confidence Set (MCS)`, `CRPS`, `WQL`, `Patton L_FZ0`.
3. **Портфельная симуляция (`scripts/paper_economic_eval.py`):**
   - Реализована чистая эвристика `Estimate-Then-Optimize` без оптимизации ковариации/SOCP и без дифференцируемого слоя: `compute_quantile_snr_signal` (`lines 121-147`: `SNR = q50 / (q90 - q10 + eps)`), ребалансировка каждые `stride=7` дней (`simulate_portfolio_strategy`, `lines 150-263`), равные веса Top-$K$ (`top_k=10`) Long-Short (`±1/k_eff`) или Long-Only (`1/top_k` при `q50 > 0`) с линейными издержками `cost_bps * 1e-4 * turnover` (`10 bps`).
   - **Подтверждённый баг календарной индексации (`lines 403-446`):** `step_days = d_next_idx - d_curr_idx` считается в индексах объединённого календаря `sorted_dates`, но применяется как смещение в локальном массиве тикера `prices[min(len(prices)-1, end_idx - 1 + step_days)]` (`line 444`), что смещает дату реализации при любых пропусках торговых дней у конкретного тикера.

---

## R3. Валидация расхождений по коду, теории и эталонным решениям

### 3.1. Иерархия приоритетов `Articles/` и полный каталог `Articles/notes/`

1. **Приоритет 1 (высший):** `Articles/text/Драфт_отчета_v5.md` (`2026-11-13 23:28`, 217 строк) — актуальная спецификация Stage 1 QR с последними правками научного руководителя (отказ от `Time-MMD`, $Q=15$, $L=96, P=16, S=8$, `Quantile Huber`, `Chernozhukov`, `Gated Attention MIL`, асимметричный CQR+ACI, $\mathcal{L}_{\text{FZ0}}$, Giacomini–White + HMP + Holm + MCS, 4 оси абляций).
2. **Приоритет 2:** `Articles/text/Диплом.md` (`2026-11-12 20:12`) — полный 6-главный текст диплома (Stage 1 + Stage 2 Mahalanobis SOCP); в части Stage 1 ($Q=5$, симметричный CQR, $T_{\text{cal}}=60$) и остатков старых версий (`TreeSHAP` в гл. 1, `rFFT`, глоссарий LLM-рефлексии) уступает `Драфт_отчета_v5.md`.
3. **Приоритет 3:** `Articles/notes/02_conformal_portfolio/` — актуальная теория Stage 2 (в деталях — low-rank фактор, Trajectory Funnel, Leverage Dial $c_t^*$, перенумерованные `Cal-0..5`/`Port-0..5` — расходится с гл. 4–5 `Диплом.md`).
4. **Приоритет 4:** `Articles/notes/01_forecasting_and_risk/` — смешанные по датам (от Phase 5 до `v2`/`v3` и Gated MIL).
5. **Приоритет 5 (требует фильтрации):** `Articles/notes/03_experiments_and_audit/` — содержит как актуальные QR-таблицы, так и устаревшие MSE-таблицы и синтетические шаблоны.

**Полный каталог всех 16 файлов в `Articles/notes/`:**

| Подпапка | Файл | Изменён | Размер | Роль и актуальность |
|---|---|---|---|---|
| `01_forecasting_and_risk` | `Event_driven_prediction_survey.md` | `2026-11-11` | 98.9 KB | Обзор событийного прогнозирования (MIL, Hawkes, TCN, GNN) |
| `01_forecasting_and_risk` | `Анализ_агрегации_новостей_и_дубликатов.md` | `2026-11-11` | 24.5 KB | Анализ `15D` text_compact/text_series, дубликаты, next-session binding |
| `01_forecasting_and_risk` | `Архитектура_подачи_признаков_в_трансформеры.md` | `2026-10-06` | 25.9 KB | Причины деградации от 26 фич vs `DLinear` (устаревший MSE-срез) |
| `01_forecasting_and_risk` | `Инсайты_текстовой_ветки_Gated_MIL.md` | `2026-11-11` | 11.6 KB | Обоснование `T0 -> T1 -> T2` (`Gated Attention MIL`) под complexity budget |
| `01_forecasting_and_risk` | `Квантильная_регрессия_теория.md` | `2026-11-09` | 85.7 KB | Теория QR, VaR/ES, CAViaR, Черножуков |
| `01_forecasting_and_risk` | `Отчет_Финансы_Квантильное_прогнозирование_и_конформная_калибровка.md` | `2026-11-11` | 90.3 KB | Отчёт уровня `v2/v3` (`15–18D` текст, противоречие $Q=11$ vs $Q=15$) |
| `01_forecasting_and_risk` | `План_разбора_статей_текстовой_ветки.md` | `2026-11-11` | 22.9 KB | План разбора 10 статей T.1–T.10 |
| `01_forecasting_and_risk` | `Спецификация_TS_фичей_и_мультимодального_слияния.md` | `2026-10-08` | 84.8 KB | Спецификация Phase 5 (`Selective RevIN`, `rFFT`, разделённый Cross-Attn) |
| `02_conformal_portfolio` | `Аналитический_отчет_Проблематика_и_перспективы_гладкой_конформной_оптимизации_портфеля.pdf` | `2026-11-09` | 625.4 KB | 6-стр. аналитический отчёт по гладкой конформной оптимизации портфеля |
| `02_conformal_portfolio` | `Конформный_выбор_портфеля_анализ.md` | `2026-11-09` | 65.2 KB | Обзор литературы (CPPS, PGD, `cvxpylayers`, ECRO, Conformal Kelly) |
| `02_conformal_portfolio` | `Метрики_бэктеста_стратега.md` | `2026-08-02` | 9.2 KB | Определения Sharpe, Sortino, Calmar, MaxDD |
| `02_conformal_portfolio` | `Теория_и_абляции_гладкой_конформной_оптимизации.md` | `2026-11-11` | 57.7 KB | Актуальная теория Stage 2 (6 проблем, factor SOCP, Funnel, `Cal-0..5`, `Port-0..5`) |
| `03_experiments_and_audit` | `Анализ_SOTA_моделей_и_сравнение_с_DecisionForecast.md` | `2026-10-06` | 34.9 KB | **Устарело (MSE/MAE)** — сравнение TimeXL (0.7639 MSE) с iTransformer/Chronos |
| `03_experiments_and_audit` | `Мощности_и_финансы_калькулятор.md` | `2026-09-05` | 12.1 KB | Калькулятор VRAM/бюджета |
| `03_experiments_and_audit` | `Протокол_оценки_и_абляции.md` | `2026-11-10` | 109.9 KB | План QR-абляций, но §§3–4 — **синтетические шаблоны**, и `Softplus` противоречит `v5` |
| `03_experiments_and_audit` | `Сводная_таблица_экспериментов.md` | `2026-11-07` | 39.5 KB | Смешанный реестр: `B1..P11.1`, §§1.3, 2, 3 — MSE; `P12.1..P13.1`, §§1.1–1.2 — QR (`Q=3`) |

---

### 3.2. Сверка с тремя эталонными решениями (включая зазоры внутри самой `Articles/`)

1. **Эталон 1 — Признаки и экзогены (ортогональный базис 4 групп + `SPY`/`VIX` вместо `TreeSHAP`):**
   - *В коде:* используется 530-колоночный пул + LightGBM `TreeSHAP` (`TOP_K=30`, `src/features/selection.py`), `SPY`/`^GSPC`/`VIX` полностью отсутствуют (`0` упоминаний).
   - *В `Articles/`:* сам точный термин «ортогональный базис из 4 групп индикаторов + глобальные `SPY`/`VIX`» **отсутствует** даже в `Драфт_отчета_v5.md` (`v5:61` упоминает RSI/MACD/BB/OBV и **опускает `SPY`/`VIX`**, тогда как `Диплом.md:445,617,835` и `Tasks.md:20` включают `SPY`/`VIX`, а `Диплом.md:280-290` в гл. 1 всё ещё противоречиво защищает `TreeSHAP`).
2. **Эталон 2 — Текстовая ветка и слияние (`Time-MMD Late Fusion Wrapper` + `FinBERT` 11-й слой / `Scalar Mix 9–12` + bottleneck `768→16` с `LayerNorm`, `Dropout 0.3–0.5` + `Gated Attention MIL`):**
   - *В коде:* используются 3 логита `ProsusAI/finbert` (5D) + 10D k-means over `FinLang`, `T1` mean pooling, линейная проекция `nn.Linear(15, 64)` без `LayerNorm`/`Dropout`, внутренний 3-слойный Cross-Attention (`TimeXerHierarchical`).
   - *В `Articles/`:* **`Драфт_отчета_v5.md:22,91-94,214` и `Диплом.md:240-244,615-645` прямо отвергают `Time-MMD Late Fusion`** в пользу направленного Cross-Attention `TimeXer` (`M3`). Также в `Articles/` **не указаны** ни `11-й слой / Scalar Mix 9–12` `FinBERT`, ни bottleneck `768→16` с `LayerNorm` и `Dropout 0.3–0.5` (`v5:101` ставит линейную матрицу $\mathbf{W}_{\text{proj}}$ *после* MIL-пулинга без нормализации и дропаута).
3. **Эталон 3 — Стыковка с портфелем (`ETO` $\to$ `LoRA`-адаптер поверх замороженной квантильной головы / функции неконформности под дифференцируемый портфельный слой):**
   - *В коде:* только грубый офлайн-ETO (`scripts/paper_economic_eval.py`: Top-10 SNR), нет ни SOCP, ни `cvxpylayers`, ни `LoRA`. Архитектурно `TimeXerHierarchicalMLP` (`self.head` отделён от `layer1..3`) допускает добавление LoRA, но для сквозного дифференцирования мешают: (а) недифференцируемый `NumPy`/`SciPy` цикл в `conformal.py`, (б) невыровненные по датам батчи `(ticker, end_idx)` в `FNSPIDForecastDataset` вместо кросс-секционной панели `[B_dates, N_assets, T, C]`, (в) упакованные веса `in_proj_weight` в `nn.MultiheadAttention`.
   - *В `Articles/`:* **`LoRA` не упоминается ни в одном файле `Articles/`** (`0` вхождений). `Диплом.md:730-825` задаёт строго двухэтапную ETO-схему (`TimeXer-QR -> CQR -> Mahalanobis SOCP`), а `Теория_и_абляции_гладкой_конформной_оптимизации.md:14-35` **явно отвергает** сквозное дифференцирование KKT (`cvxpylayers`) при $N=61$ из-за нестабильности градиентов.

---

### 3.3. Проверка по 4 обязательным направлениям R3

1. **Утечки данных (Lookahead Bias):**
   - *Нормализация:* `apply_static_and_robust` (`dataset.py:795-802`) и `selective_window` (`selective_norm.py:102-132`) утечек не содержат.
   - *TreeSHAP:* `train_end_indices` (`selected_pipeline.py:179-209`) корректно соблюдает `purge = H - 1 = 6` + `embargo = 14` (`label_date_max` в `data/signatures/paper_fold{1,2,3}_*.json` = `2019-12-10`, `2020-12-10`, `2021-12-10`). **Риск утечки между фолдами:** `cache/text_compact/{ticker}.parquet` (`selected_pipeline.py:39`) не содержит идентификатора фолда — запуск `prepare_selected_data.py --fold 3` перезаписывает кэш для фолдов 1–2 центроидами и $\mu$ из 2020–2021 гг.
   - *Привязка новостей к торговым дням:* `text_series.py:50` использует `.tz_convert(None).normalize()` по UTC без парсинга `16:00 America/New_York`. Для записей с точным временем после `19:00 EST`/`20:00 EDT` (`00:00 UTC` следующих суток) дата сдвигается на +1 день, а `compute_train_mu` (`text_series.py:169-174`) фильтрует train по сырой дате статьи вместо даты торговой сессии.
   - *Прочие утечки:* одношаговое обновление `err_t` при $H=7$ в `src/evaluation/conformal.py:101-105` и опечатка без $h$-лага в `Диплом.md:684, 771`.
2. **Переход Point $\to$ Quantile, протокол абляций и очистка от устаревших MSE-таблиц:**
   - Только `TimeXerHierarchicalMLP` (`c1_hierarchical_mlp_quantile`) переведён на квантили (`Q=3`, `[0.1, 0.5, 0.9]`). Все остальные 12 архитектур/бейзлайнов — точечные `[B, H]`; `PatchTST-QR`, `QR-Ridge`, `CAViaR-AS`, `WQL`, `Patton L_FZ0`, `CQR` отсутствуют. Двухуровневой обёртки `Time-MMD` нет (как и в `v5`).
   - **Чёткое разделение таблиц в `Articles/notes/03_experiments_and_audit/` и `agent-handoff/`:**
     - **Категория A — Устаревшие MSE/MAE таблицы (отсечь):** `Сводная_таблица_экспериментов.md` строки `B1–P11.1` (`lines 14-51`), `§1.3` (`lines 88-107`), `§2` (`lines 111-139`), `§3` (`lines 143-190`); `Анализ_SOTA_моделей_...md` (`lines 181-257`); `Архитектура_подачи_...md:13-19`; `Спецификация_TS_фичей_...md:821-843`; все отчёты `agent-handoff/` до `2026-10-11_0200`.
     - **Категория B — Синтетические шаблоны (не реальные прогоны):** `Протокол_оценки_и_абляции.md` `§3` (`lines 230-285`, вымышленные `PICP 90.01%`, `FZ0 -3.194`) и `§4` (`lines 351-400`, вымышленные `QL 0.00812` с `N3 = Softplus`); `План_работы_и_разбор_диплома.md:99-110`.
     - **Категория C — Фактически выполненные QR-таблицы (устаревшая сетка `Q=3, T=60` до `v5`):** `Сводная_таблица_экспериментов.md` строки `P12.1–P13.1` (`lines 52-56`), `§1.1` (`lines 60-68`), `§1.2` (`lines 72-84`), а также 5 актуальных отчётов `agent-handoff/2026-10-12_*` и `2026-10-14_*`.
     - **Категория D — Целевой протокол `v5` (`Q=15, L=96, P=16, S=8`):** не выполнен ни в одном эксперименте.
3. **FinBERT и размерности:** Код использует `ProsusAI/finbert` 3 логита (5D) + 10D `FinLang` k-means с простым средним `T1` и `nn.Linear(15, 64)` без `LayerNorm`/`Dropout`, вместо 11-го слоя / `Scalar Mix 9–12`, `768→16` (`LayerNorm`, `Dropout 0.3–0.5`) и `Gated Attention MIL` (`T2`).
4. **Стыковка со Stage 2 и устаревший guardrail:**
   - Дословная цитата из **`C:\Users\finch\.gemini\config\plugins\decisionforecast-ops\rules\AGENTS.md:3-5`**:
     > `- Scope is LTSF regression (MSE/MAE on horizon H=7) on the FNSPID dataset.`  
     > `- Do NOT implement downstream trading execution, order backtesting, or Strategic agent logic in src/.`
   - Аналогичные устаревшие ограничения сохранились в **`agents/SYSTEM.md:45`** (*«Задача: LTSF regression (MSE/MAE), не classification действий»*) и **`agents/REPO_MAP.md:16`** (*«метрики MSE/MAE. Стратег — downstream и в код не входит»*). Эти правила устарели после перехода на `Pinball Loss` (11 окт) и реализации бэктеста в `scripts/paper_economic_eval.py` (14 окт).

---

### 3.4. Проверка соответствия выводов теории и экспериментальной практики

1. **Оценка `Драфт_отчета_v5.md` (Priority 1):** Математически наиболее строгий документ (алгебраическая согласованность $\widehat{\text{ES}}^{\text{cal}} = \widehat{\text{ES}}^{\text{raw}} + \hat{\eta}^{\text{left}}$ и $\mathcal{L}_{\text{FZ0}}$, корректное $h$-лаговое окно $\mathcal{I}_{\text{cal}}^{(t,h)}$, диффузионный скейлинг $h\mu + \sqrt{h}\sigma\tilde{q}$). Выявлены **2 тонких теоретических замечания**:
   - *Смещение квадратуры CRPS (`v5:45, 145`):* приближение $\text{CRPS} \approx \frac{2}{Q}\sum \rho_{\tau_m}$ с равными весами $2/Q$ несмещено только на равномерной сетке; на левоскошенной сетке из 15 узлов (8 узлов в $[0.005, 0.10]$) оно резко завышает вклад левого хвоста (тогда как в `v5:56` для ES уже корректно применена формула трапеций).
   - *Малая выборка при шаговом прореживании (`v5:168`):* на 1-летнем тесте ($T \approx 252$) при $h=7$ каждая неперекрывающаяся подвыборка содержит лишь $T/h \approx 36$ наблюдений; при $\beta = \alpha/2 \in \{0.025, 0.05\}$ ожидается $0.9\text{–}1.8$ пробоев на подвыборку, что ломает асимптотику $\chi^2$ в $\text{LR}_{\text{uc}}$, $\text{LR}_{\text{cc}}$ и $\text{DQ}_{\text{OOS}}$ до агрегации HMP. Также `v5:155` формально перечисляет $Z_2$ среди двусторонних тестов, хотя в `v5:160` $Z_2$ определён для левого хвоста ES.
2. **Внутренние противоречия в `Articles/` (вне `v5`):**
   - `Протокол_оценки_и_абляции.md:329-334, 353, 408` объявляет лучшей `N3 (Softplus-Increment Head)`, прямо противореча `Драфт_отчета_v5.md:75-77, 216` и `Диплом.md:653-662`, которые отвергают `Softplus` в пользу `Chernozhukov` (`torch.sort`).
   - `Диплом.md:684, 686-688` содержит $h$-утечку в $\text{err}_t$ и реактивную модуляцию $\gamma_t$ (опровергнутую в `Теория_и_абляции_...md:63-68, 156` в пользу сдвига уровня $\tilde{\alpha}_{t,k}$); `Диплом.md:760-773` строит $61 \times 61$ Ledoit–Wolf матрицу на $T_{\text{cal}}=60$ дней ($N > T_{\text{cal}}$) без $h$-лага и с симметричным спредом.
   - `Инсайты_текстовой_ветки_Gated_MIL.md:52` содержит самопротиворечие: *«обучаемый токен отсутствия новостей $\mathbf{c}_{\emptyset} = \mathbf{0}$»*.
3. **Невалидность выводов отчётов 13–14 октября (`agent-handoff/2026-10-14_*` и `Сводная_таблица_экспериментов.md:56-84`):**
   - Вывод о «подтверждении гарантий Gibbs & Candès (2021)» при `79.91%` покрытии невалиден: `conformal.py` применяет гауссовский коэффициент `norm.ppf`, утекает `alpha_t` между 61 тикером и обновляется без $H=7$-лага.
   - Победа над `GARCH(1,1)` зафиксирована против симметричного гауссовского `dist="normal"` (`garch_baseline.py:57`), а не `GJR-GARCH(1,1) Skew-t`.
   - Экономический вывод «`ACI SNR` превращает просадку 2022 в `+25.58%` CAGR (Sharpe `1.31`)» методически несостоятелен из-за: (а) бага `step_days` (`paper_economic_eval.py:440-446`), (б) черри-пикинга режимов (в Fold 3 Long-Short ACI теряет **`-17.55 ± 28.00%` CAGR**, Sharpe **`-1.68 ± 2.20`**; в Fold 1 `-8.46%` CAGR), (в) Selection Bias равновзвешенного Top-10 и (г) неверной подписи `2021 H2 / 2022 H2 / 2023 H2` вместо полных лет.

---

### 3.5. Сводная таблица критических несоответствий (технического долга)

| Приоритет | Узел / Файл | Суть несоответствия | Ссылка на теорию / эталон |
|---|---|---|---|
| **P0** | `src/training/train.py:611, 682-694` | `NameError` из-за неопределённого `model_variant`; в `compute_loss` не передаются `quantiles` | Работоспособность обучения при $Q \neq 3$ и других моделях |
| **P0** | `configs/data/fnspid_dual_ts.yaml:11` | Дефолт `signature_path` ведёт на 1,105-байтную заглушку `log_ret_k*` | Реальные `data/signatures/paper_fold*_signature_volatility_30ts.json` |
| **P0** | `src/data/selected_pipeline.py:39`, `text_series.py:50` | Кэш `text_compact/{ticker}.parquet` без суффикса фолда; UTC `.normalize()` вместо `16:00 ET` | Требование отсутствия Lookahead Bias (`Диплом.md:533`) |
| **P0** | `src/evaluation/conformal.py:74-106` | Гауссовское `norm.ppf` масштабирование, cross-ticker bleed `alpha_t`, 1-step update на $H=7$, нет `CQR` | `Драфт_отчета_v5.md:107-130` (Asymmetric Lagged CQR+ACI) |
| **P0** | `scripts/paper_economic_eval.py:440-446` | Баг индексации `step_days` по union-календарю; Top-K Selection Bias; неполное отражение Fold 3 `-17.55%` | `Диплом.md:749-753`, `Теория_и_абляции_...md:20-21` |
| **P0** | `decisionforecast-ops/rules/AGENTS.md:3-5`, `agents/{SYSTEM,REPO_MAP}.md` | Guardrail запрещает выход за MSE/MAE и бэктестинг | Фактическое состояние `c1_hierarchical_mlp_quantile` + `paper_economic_eval.py` |
| **P1** | `src/features/selection.py`, `src/data/` | Активен `TreeSHAP` (530 $\to$ 30 фич); **0** упоминаний `SPY`/`VIX`; $T=60, P=12, S=6$ вместо $L=96, P=16, S=8$; `delta` вместо log-returns + $\sqrt{h}\sigma$ | Эталон 1 (4-групповой ортогональный базис + `SPY`/`VIX`) и `v5:39-41, 58, 97` |
| **P1** | `c1_hierarchical_mlp_quantile.yaml`, `heads.py`, `losses.py` | Сетка $Q=3$ вместо $Q=15$; `torch.sort` зашит в `train`; `non_crossing_penalty` захардкожен под 3 квантиля; нет `Quantile Huber`, `WQL`, взвеш. `CRPS`, `L_FZ0` | `Драфт_отчета_v5.md:45, 69-77, 83, 143-153` |
| **P1** | `src/data/text_compact.py`, `timexer_hierarchical.py:246` | 3 логита `ProsusAI/finbert` + `FinLang` k-means `T1` mean + `nn.Linear(15,64)` без `LayerNorm`/`Dropout` | Эталон 2 (`11th/ScalarMix`, `768->16 LN+Dropout`), `v5:99-103` (`Gated Attention MIL`) |
| **P1** | `src/models/*`, `src/evaluation/*` | Все 12 др. моделей — точечные; нет `PatchTST-QR`, `QR-Ridge`, `CAViaR-AS`; GARCH использует `dist="normal"`; нет Kupiec/Christoffersen/DQ/$Z_2$/DM/GW/HMP/MCS | `Драфт_отчета_v5.md:28-33, 155-194` |
| **P2** | Stage 2 портфель (`scripts/paper_economic_eval.py`) | Нет Mahalanobis/Factor SOCP, Charbonnier turnover, leverage dial $c_t^*$, `Exo-ACI`, `cvxpylayers`/`LoRA`-адаптера | Эталон 3 (`ETO -> LoRA`), `Диплом.md` гл. 4, `Теория_и_абляции_...md` |

---

## R4. Сводка для переноса и приоритизированный план доработок

### Список файлов для прикрепления

Ровно **7** наиболее актуальных файлов репозитория для переноса в контекст научного ревью:

1. `Articles/text/Драфт_отчета_v5.md` — главный актуальный теоретико-методологический ориентир Stage 1 ($Q=15$, $L=96$, `Gated Attention MIL`, Asymmetric CQR+ACI, $\mathcal{L}_{\text{FZ0}}$, тесты, 4 оси абляций).
2. `configs/model/c1_hierarchical_mlp_quantile.yaml` — единственный актуальный квантильный конфиг (`TimeXerHierarchicalMLP`, `QuantileHead` `[0.1, 0.5, 0.9]`, `pinball`, `e_layers: 3`, `n_ts_features: 30`, `fft_mode: bridge`).
3. `src/models/timexer_hierarchical.py` — базовая 3-слойная архитектура слияния (`_HierarchicalLayer1/2/3`, `_project_ts`, `_project_text`, Bridge FFT).
4. `src/models/heads.py` — реализация `QuantileHead` с `torch.sort` и фабрика `build_head`.
5. `src/data/text_compact.py` — актуальная текстовая ветка (`ProsusAI/finbert` 5D + spherical k-means 10D), демонстрирующая разрыв с `Gated Attention MIL` и 11-м слоем/`Scalar Mix`.
6. `src/evaluation/conformal.py` — текущий калибратор `ACI` (`apply_adaptive_conformal_inference`), фиксирующий причины невалидности (гауссовское масштабирование, перетекание между тикерами, отсутствие $H$-лага).
7. `scripts/paper_economic_eval.py` — текущий ETO-симулятор портфеля (Top-K SNR, линейные издержки, баг `step_days`).

---

### Приоритизированный план доработок (P0 / P1 / P2)

- **P0 — Критические исправления корректности и утечек (до любых новых прогонов):**
  1. Исправить `src/training/train.py:611` (убрать/определить `model_variant`) и `lines 682-694` (передавать `quantiles=tuple(model.quantiles)` в `compute_loss`).
  2. Исправить `configs/data/fnspid_dual_ts.yaml:11` (убрать ссылку на локальную заглушку `paper_fold1_signature_30ts.json`), добавить суффикс `_fold{fold_id}` в `text_compact_cache_path` (`src/data/selected_pipeline.py:39`), перевести привязку новостей (`src/data/text_series.py:50`) на отсечку `16:00 America/New_York`.
  3. Переписать `src/evaluation/conformal.py` на потикерный, погоризонтный асимметричный $h$-лаговый Split-CQR + Online ACI на $M=250$ эмпирических невязках.
  4. Исправить календарный баг `step_days` в `scripts/paper_economic_eval.py:440-446` (поиск по точной дате `d_next` в словаре тикера).
  5. Обновить устаревший guardrail в `C:\Users\finch\.gemini\config\plugins\decisionforecast-ops\rules\AGENTS.md:3-5` и `agents/{SYSTEM,REPO_MAP}.md`.
- **P1 — Приведение к актуальной теории (`Драфт_отчета_v5.md`) и эталонным решениям:**
  1. Заменить `TreeSHAP` (`src/features/selection.py`) на фиксированный 4-групповой ортогональный базис + `SPY`/`VIX`; перевести срез окна на $L=96, P=16, S=8$, цель — кумулятивные лог-доходности с $\sqrt{h}\sigma_{t,k}$-денормализацией.
  2. Расширить квантильную сетку до $Q=15$; добавить `Quantile Huber Loss` ($\delta=10^{-3}$), универсальный `non_crossing_penalty` для $Q>3$, `WQL`, трапецеидальную `CRPS` (вместо $2/Q$), $\mathcal{L}_{\text{FZ0}}$; разделить обучение и пост-хок перестановку Черножукова.
  3. Заменить `text_compact.py` на извлечение 11-го слоя / `Scalar Mix 9–12` `FinBERT` $\to$ `768→16` (`LayerNorm`, `Dropout 0.3–0.5`) $\to$ сквозной `Gated Attention MIL` (`T2`, `s_empty = 0`), оставив переключатель `T0/T1/T2` и `Time-MMD`-обёртку для абляций.
  4. Реализовать квантильные бейзлайны (`DLinear-QR`, `PatchTST-QR`, `iTransformer-QR`, `QR-Ridge`, `CAViaR-AS`), обновить `garch_baseline.py` до `GJR-GARCH(1,1) Skew-t`, добавить $\text{LR}_{\text{uc}}$, $\text{LR}_{\text{cc}}$, $\text{DQ}_{\text{OOS}}$, $Z_2$, DM, Giacomini–White, HAC, HMP, Holm–Bonferroni и Hansen MCS.
- **P2 — Stage 2 портфель и сквозная интеграция (`ETO` $\to$ `LoRA`):**
  1. Заменить Top-K SNR на гладкую конформную SOCP-оптимизацию (Low-Rank фактор $K=5$ + диагональная асимметричная дисперсия, Trajectory Funnel, штраф Чарбонье, `Exo-ACI` сдвигом уровня $\tilde{\alpha}_{t,k}$, leverage dial $c_t^*$).
  2. Подготовить кросс-секционный панельный DataLoader `[B_dates, N_assets, L, C]` и добавить `LoRA`-адаптер поверх замороженного `TimeXer-QR` / функции неконформности под дифференцируемый слой (`cvxpylayers`) с раздельным рекалибровочным сплитом.
