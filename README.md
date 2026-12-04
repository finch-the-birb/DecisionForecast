# DecisionForecast

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![Hydra + uv](https://img.shields.io/badge/Config-Hydra%20%7C%20uv-89B4FA)](pyproject.toml)
[![Tests: 202 passing](https://img.shields.io/badge/Tests-202%20passing%20(128%20smoke)-2EA44F)](tests)

Большинство мультимодальных финансовых пайплайнов страдают от скрытых утечек будущего: новости привязываются по UTC вместо закрытия биржи, текстовые кэши и скейлеры строятся поверх всех лет сразу, а пооконный `RevIN` стирает глобальный уровень волатильности `VIX`.

**DecisionForecast** — каузальный исследовательский стенд для дистрибутивного прогнозирования доходностей акций (`FNSPID`, `N = 61` тикер S&P 500, горизонт `H = 10`, левоскошенная сетка из `Q = 15` квантилей) на базе архитектуры **TimeXer-QR**, вентильной текстовой фильтрации **FinBERT Gated Attention MIL** и потикерной асимметричной калибровки **CQR + Online ACI**. Stage 1 (прогнозирование, калибровка и эконометрический аудит OOS 2021–2023) полностью реализован и готов к GPU-прогонам; Stage 2 (дифференцируемый портфельный `SOCP` + `LoRA`) выделен в следующий этап после завершения экспериментов Stage 1.

```mermaid
flowchart LR
    OHLCV["OHLCV + SPY / VIX<br/>(NYSE Calendar, N=61)"] --> FEAT["4-Group Basis + Macro<br/>(Selective RevIN: endo only)"]
    NEWS["FNSPID News<br/>(16:00 America/New_York, _fold{f})"] --> IDX["IndexedTextBagStore<br/>(unique slots, fp16/fp32)"]
    IDX --> MIL["FinBERT -> Bottleneck<br/>-> Gated Attention MIL (17D)"]
    FEAT --> TX["TimeXer-QR<br/>(Direct H=10, Q=15)"]
    MIL --> TX
    TX --> CAL["Per-Ticker h-Lagged<br/>Asymmetric CQR + ACI (M=250)"]
    CAL --> OOS["Stitched OOS 2021-2023<br/>(WQL, CRPS, FZ0, HMP, Z2, DM/GW, MCS)"]
```

---

## Почему DecisionForecast

- **Строгая временная каузальность (`purge=9`, `embargo=14`)**: 4-ступенчатый расширяющийся walk-forward сплит (`Train / Val-1 / Val-2 / Test`) без пересечений, пофолдовая изоляция текстовых кэшей (`_fold{f}`) и привязка новостей к закрытию NYSE (`16:00 America/New_York`, окно `(Close(t-1), Close(t)]`).
- **Селективная нормализация и чистый базис признаков**: пооконный `Selective RevIN` применяется только к эндогенному потоку (`3` канала), тогда как `12` ортогональных технических факторов (включая *downside semivariance* / негативную EWMA) и `7` макроканалов `SPY` / `VIX` передаются строго вне `RevIN`. `TreeSHAP` и `rFFT` полностью исключены.
- **Быстрая мультимодальность без переполнения `/dev/shm`**: `IndexedTextBagStore` сжимает плотные `[T, N, M, 768]` бэги в компактный индекс непустых `(date, ticker)` слотов (`float16`/`float32`), кодируя каждую уникальную пару в батче один раз и сохраняя полные градиенты на `GatedAttentionMILTextEncoder` (`atol <= 1e-5` в `fp32` против плотного прогона).
- **Левоскошенный квантильный прогноз без пересечений (`H = 10, Q = 15`)**: сетка `0.005 .. 0.99`, диффузионная денормализация `h*mu + sqrt(h)*sigma*q_tilde`, `Quantile Huber Loss` (`delta = 1e-3`) + штраф за пересечение `lambda_cross` и перестановка Черножукова строго на инференсе (`if not self.training:`).
- **Асимметричная калибровка раздельно по хвостам**: потикерный `h`-лагированный `CQR + Online ACI` (`M = 250`, без гауссовской `norm.ppf` и без кросс-тикерного пулинга) отдельно для левого и правого хвоста (`alpha / 2 = 0.05`) с переносом `eta_left` на трапецеидальный `ES_cal`.
- **Полный пул моделей и 4-осевая матрица абляций**: `11` моделей таблицы 5.1 (`QR-Ridge`, `GJR-GARCH Skew-t`, `CAViaR-AS`, `DLinear-QR`, `PatchTST-QR`, `iTransformer-QR`, `TimeXer-QR M1/M3`, `DLinear-QR + Time-MMD`, `PatchTST-QR + Time-MMD`, `TimeXer-Late`) и все 4 оси абляций (`M0–M3`, `T0–T2`, `N0–N3`, `D1/D2 × C0/C1/C2`).

---

## Характеристики и верификация

- **Панель и окна**: `L = 96`, `P = 16`, `S = 8`, `H = 10`, `Q = 15`, `N = 61` тикер (`paper`) / `15` тикеров (`dev`), фолды `1–3` (OOS `2021–2023`).
- **Скрининг и тесты качества**: `202` автотеста (`128` `@pytest.mark.smoke`), нулевой счётчик ошибок `ruff` и `mypy --ignore-missing-imports` по модулям Stage 1.
- **Эконометрика OOS 2021–2023**: трапецеидальные `CRPS` и `ES`, `WQL`, интервальный скор Уинклера, `Patton L_FZ0`, похвостовые `LR_uc` / `LR_cc` / `DQ_OOS` (неперекрывающиеся сдвиги + `Wilson HMP`), односторонний левохвостый `Z2` Ачерби — Секели, панельные `Diebold–Mariano` & `Giacomini–White` (`NW-HAC`, `L_HAC = h - 1`), `Holm–Bonferroni` и `Hansen MCS` (`b = max(h, 10)`).
- **Воспроизводимая матрица**: `scripts/run_stage1_matrix.py` формирует `264` детерминированных запуска (по 3 фолдам и 5 сидам `{42, 123, 456, 789, 2024}`), автоматически пропуская завершённые прогоны по `artifacts/runs/<run_id>/summary.json` (`status == "ok"` и `nan_detected == false`).

Подробнее об устройстве модулей, контрактах тензоров и принятых решениях — в [**Технической архитектуре и справочнике CLI**](docs/ARCHITECTURE.md).

---

## Установка

Проект использует [`uv`](https://docs.astral.sh/uv/) и Python `>= 3.11`:

```bash
git clone https://github.com/finch-the-birb/DecisionForecast.git
cd DecisionForecast
uv sync
```

Быстрая локальная проверка (без загрузки датасета FNSPID и без GPU):

```bash
uv run pytest -o "markers=smoke" -m smoke -q --tb=short
```

---

## Основные команды

### 1. Подготовка пофолдовых кэшей панели и FinBERT

```bash
# По умолчанию берёт configs/data/fnspid_stage1.yaml и FNSPID_ROOT
uv run python scripts/prepare_stage1_cache.py --ticker-set paper --folds 1 2 3
```

### 2. Обучение нейросетевых моделей и абляций Stage 1

```bash
# Целевая модель TimeXer-QR M3 (индексированные бэги включены по умолчанию)
uv run python -m src.training.train \
  model=timexer_qr model.mode=M3 \
  train.ticker_set=paper +data.fold=3 train.seed=42 \
  +experiment.run_id=stage1_timexer_m3_fold3_s42

# Примеры бейзлайнов и абляций (Оси 1-4)
uv run python -m src.training.train model=dlinear_qr train.ticker_set=paper +data.fold=3
uv run python -m src.training.train model=patchtst_qr_timemmd train.ticker_set=paper +data.fold=3
uv run python -m src.training.train model=timexer_qr_m2 train.ticker_set=paper +data.fold=3
uv run python -m src.training.train model=timexer_qr model.mode=M3 +data.text.aggregation=naive_mean +data.fold=3
uv run python -m src.training.train model=timexer_qr_d1 train.ticker_set=paper +data.fold=3
```

### 3. Эконометрические бейзлайны (`QR-Ridge`, `GJR-GARCH Skew-t`, `CAViaR-AS`)

```bash
uv run python scripts/run_stage1_econometric.py \
  --model gjr_garch --ticker-set paper --fold 3 \
  --output-dir outputs/stage1_matrix/gjr_garch_fold3 \
  --run-id stage1_gjr_garch_fold3
```

### 4. Пакетный resume-safe запуск всей матрицы Stage 1

```bash
# Просмотр очереди (всего 264 задания по таблицам 5.1 и 5.2)
uv run python scripts/run_stage1_matrix.py --suite all --ticker-set paper --dry-run

# Последовательный прогон по группам с автоматическим пропуском готовых summary.json
uv run python scripts/run_stage1_matrix.py --suite econometric --ticker-set paper --execute
uv run python scripts/run_stage1_matrix.py --suite core --ticker-set paper --seeds 42 123 456 789 2024 --execute
uv run python scripts/run_stage1_matrix.py --suite ablations --ticker-set paper --seeds 42 123 456 789 2024 --execute
```

### 5. Сшитый OOS-аудит `2021–2023` и сводная таблица

```bash
# Сшивка фолдов 1-3 с фолд-изолированной калибровкой Val-2 -> Test и полным набором эконометрических тестов
uv run python scripts/run_stage1_oos_eval.py \
  --run-id stage1_oos_eval \
  --model-spec timexer_m3=<f1_dir>,<f2_dir>,<f3_dir> \
  --model-spec timexer_m1=<f1_dir>,<f2_dir>,<f3_dir> \
  --reference-model timexer_m3 \
  --calibration-mode asymmetric_cqr_aci

# Сводная Markdown-таблица по всем artifacts/runs/*/summary.json
uv run python scripts/compare_runs.py
```

---

## Структура репозитория

```text
DecisionForecast/
├── configs/                # Hydra-конфиги данных, моделей и обучения Stage 1
├── docs/
│   ├── ARCHITECTURE.md     # Техническая архитектура, контракты и справочник CLI
│   └── adr/                # Архитектурные решения (ADR-000 .. ADR-005)
├── scripts/                # Кэширование, эконометрика, матричный драйвер, OOS-аудит, compare_runs
├── src/
│   ├── data/               # Календарный панельный датасет, IndexedTextBagStore, 16:00 ET, RevIN
│   ├── evaluation/         # Asymmetric CQR+ACI, CRPS/ES/FZ0, эконометрические тесты, OOS-пайплайн
│   ├── features/           # 4-групповой ортогональный базис + макрофакторы SPY/VIX
│   ├── models/             # TimeXer-QR, Gated MIL / NaiveMean, квантильные лоссы и бейзлайны
│   ├── training/           # Пайплайн обучения Stage 1 и обёртка эконометрических бейзлайнов
│   └── utils/              # Атомарная запись summary.json, seed, device, MLflow-хелперы
├── tests/                  # 202 unit и smoke теста (синтетика в tmp_path)
├── pyproject.toml
└── uv.lock
```
