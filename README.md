# DecisionForecast

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13%2B-EE4C2C?logo=pytorch&logoColor=white)](pyproject.toml)
[![Hydra + uv](https://img.shields.io/badge/Config-Hydra%20%7C%20uv-89B4FA)](pyproject.toml)
[![Smoke Tests: 448+](https://img.shields.io/badge/Smoke%20Tests-448%2B%20passing-2EA44F)](tests)

**DecisionForecast (Stage 1)** — каузальный исследовательский фреймворк для мультимодального дистрибутивного прогнозирования многошаговых доходностей акций на датасете FNSPID (`N = 300` ликвидных акций США, окно наблюдения `L = 60` торговых дней, горизонты `H = 10` торговых дней, левоскошенная сетка из `Q = 15` квантилей `0.005 .. 0.99`). Пайплайн спроектирован с нулевой утечкой будущего: используется расширяющаяся walk-forward схема (`purge = 9`, `embargo = 14`), строгая привязка новостей к закрытию торгов NYSE (`16:00 America/New_York`, окно `(Close(t-1), Close(t)]`) и пофолдовая изоляция текстовых и панельных кэшей.

Архитектура построена по модульному plug-in принципу: сменные канально-независимые и многомерные энкодеры временных рядов (`PatchTST`, `TimeMixer`, `DLinear`, `TimeXer`, `iTransformer`), подключаемые текстовые эмбеддинги и агрегаторы дневного пакета новостей (`FinBERT` + `Set Transformer` / `Gated MIL` / `Mean`), вентильное кросс-модальное внимание с балансировкой модальностей `OGM-GE` (с привязкой к априорным весам и избыточной функции потерь), монотонная голова `DirectIQF` на базе распределения Стьюдента-$t$ совместно с каузальной головой масштаба `HAR-v2`, а также потикерная асимметричная $\sigma$-масштабируемая конформная калибровка (`CQR`). Этап 1 (прогнозирование, калибровка и эконометрический аудит OOS `2021–2023`) полностью завершён; Этап 2 (дифференцируемая конформная оптимизация портфеля `SOCP`) запланирован следующим этапом.

---

## Архитектура пайплайна

![Архитектура DecisionForecast Stage 1](docs/report/figures/fig1_framework_architecture.png)

- **Каузальная подготовка данных и `Selective RevIN`**: пооконная нормализация применяется только к эндогенным каналам доходности, тогда как технические факторы и макроиндикаторы (`SPY`, `VIX`) подаются вне `RevIN` с сохранением абсолютного режима рыночной волатильности.
- **Сменные энкодеры временных рядов**: единый интерфейс позволяет подставлять любой базовый энкодер (`PatchTST`, `TimeMixer`, `DLinear`, `TimeXer`, `iTransformer`) без изменения голов прогнозирования и процедуры обучения.
- **Текстовый поток новостей (plug-in MIL)**: дневной пакет новостей после внутридневной дедупликации перепечаток кодируется `FinBERT` и агрегируется через `Set Transformer`, `Gated MIL` или усреднение (`Mean`) поверх компактного индекса `IndexedTextBagStore`.
- **Вентильное кросс-модальное слияние и `OGM-GE`**: промежуточное кросс-модальное внимание интегрирует текстовые представления с временным контекстом под контролем избыточной функции потерь и балансировки градиентов `OGM-GE`.
- **Монотонные квантили и потикерная калибровка**: голова `DirectIQF` (Стьюдент-$t$) вместе с каузальной головой масштаба `HAR-v2` гарантирует отсутствие пересечений квантилей на всех горизонтах $h = 1 \dots 10$, после чего применяется потикерная асимметричная $\sigma$-масштабируемая калибровка `CQR`.

---

## Ключевые результаты (`N = 300`, 5 сидов, OOS `2021–2023`, `T_OOS = 725`)

1. Канально-независимые нейросети (`PatchTST`, `TimeMixer`) с выделенной каузальной головой масштаба и вентильным кросс-модальным вниманием превосходят все эконометрические бейзлайны (`GJR-GARCH`, `CAViaR-AS`, `QR-Ridge`) по интегральным и хвостовым метрикам (`CRPS`, `Winkler`, $\mathcal{L}_{\text{FZ0}}$, $\text{DQ}_{\text{OOS}}$).
2. Преимущество статистически значимо (тесты Диболда–Мариано и Джакомини–Уайта с поправкой Холма–Бонферрони, `5/5` сидов при $p_H < 0.05$) уже на одношаговом горизонте $h = 1$ как до, так и после конформной калибровки.
3. Прямое смешивание эндогенных и экзогенных каналов внутри базового энкодера деградирует обобщающую способность при смене макрорежимов волатильности (`+1.83%` к CRPS и падение CAL MCS с `11/12` до `3/12` у многомерного `TimeMixer`), тогда как отказ от пооконной нормализации экзогенов (`Selective RevIN`) критичен для сохранения уровня `VIX`.
4. Промежуточное кросс-модальное внимание стабильно превосходит позднее слияние на левом хвосте ($\mathcal{L}_{\text{FZ0}}$) и ширине интервалов (`Winkler`), а агрегация дневного пакета новостей через `Set Transformer` с внутридневной дедупликацией перепечаток даёт наилучшее качество среди текстовых агрегаторов.

| Модель | CRPS | Winkler (90%) | $\mathcal{L}_{\text{FZ0}}$ (5% VaR+ES) | $\text{DQ}_{\text{OOS}}$ ($h=1$), % | MCS CAL / RAW (/12) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PatchTST + кросс-модальное внимание** | `0.024727 ± 0.000012` | `0.21225 ± 0.00071` | `-2.31146 ± 0.00441` | `90.80 ± 1.15` | `11.6 / 11.4` |
| **TimeMixer** | `0.024732 ± 0.000018` | `0.21339 ± 0.00021` | `-2.30709 ± 0.00107` | `90.40 ± 1.69` | `10.4 / 10.8` |
| **TimeMixer + кросс-модальное внимание** | `0.024743 ± 0.000042` | `0.21315 ± 0.00135` | `-2.30757 ± 0.00851` | `87.33 ± 3.22` | `11.2 / 12.0` |
| **DLinear** | `0.024765 ± 0.000014` | `0.21490 ± 0.00032` | `-2.29563 ± 0.00303` | `87.93 ± 2.29` | `7.6 / 9.6` |
| **GJR-GARCH (фиксированный)** | `0.024887 ± 0.000000` | `0.21625 ± 0.00000` | `-2.28628 ± 0.00000` | `85.20 ± 0.80` | `4.6 / 3.2` |

![Бенчмарк 5 сидов (N = 300)](docs/report/figures/fig2_benchmark_5seed_c300.png)

**[Подробный отчёт и полные таблицы результатов → docs/report/Отчет_QR.md](docs/report/Отчет_QR.md)**

---

## Быстрый старт и основные команды

Проект использует [`uv`](https://docs.astral.sh/uv/) и Python `>= 3.11`:

```bash
# Установка зависимостей и быстрая локальная проверка (без FNSPID и GPU)
uv sync
uv run pytest -o "markers=smoke" -m smoke -q --tb=short
```

### 1. Подготовка пофолдовых кэшей панели и FinBERT

```bash
uv run python scripts/prepare_stage1_cache.py \
  --ticker-set paper_clean_300 \
  --folds 1 2 3
```

### 2. Обучение нейросетевой модели Stage 1

```bash
uv run python -m src.training.train \
  model=patchtst_s416_msgca \
  data=fnspid_stage1_clean300_ewma_full \
  train.ticker_set=paper_clean_300 \
  +data.fold=3 \
  train.seed=42
```

### 3. Эконометрический бейзлайн (`GJR-GARCH`, фиксированный режим)

```bash
uv run python scripts/run_stage1_econometric.py \
  --model gjr_garch \
  --fit-mode frozen \
  --ticker-set paper_clean_300 \
  --lookback 60 \
  --fold 3 \
  --output-dir outputs/stage1_matrix/gjr_garch_frozen_c300_fold3 \
  --run-id gjr_garch_frozen_c300_fold3
```

### 4. Матричный драйвер (resume-safe)

```bash
uv run python scripts/run_stage1_matrix.py \
  --group s416_gate_c300 \
  --folds 1 2 3 \
  --seeds 42 \
  --dry-run
```

### 5. Сшитый OOS-аудит (`2021–2023`) и генерация иллюстраций отчёта

```bash
uv run python scripts/run_stage1_oos_eval.py \
  --run-id stage1_oos_eval \
  --model-spec patchtst_msgca=<f1_dir>,<f2_dir>,<f3_dir> \
  --model-spec gjr_garch_frozen=<f1_dir>,<f2_dir>,<f3_dir> \
  --reference-model patchtst_msgca \
  --calibration-mode asymmetric_cqr_aci \
  --score-scale-mode sigma \
  --tail-mode endpoint_only \
  --gamma 0.0

# Локальная перегенерация графиков для README и отчёта
uv run python scripts/generate_report_figures.py --mode local
```

---

## Структура репозитория

```text
DecisionForecast/
├── configs/                        # Hydra-конфиги данных, моделей и обучения Stage 1
├── docs/
│   ├── ARCHITECTURE.md             # Техническая архитектура, контракты тензоров и справочник CLI
│   ├── adr/                        # Архитектурные решения (ADR)
│   └── report/
│       ├── Отчет_QR.md             # Полный аналитический отчёт и сводные таблицы результатов
│       └── figures/                # Векторные и растровые иллюстрации отчёта и README
├── scripts/
│   ├── prepare_stage1_cache.py     # Построение пофолдовых панельных и текстовых кэшей
│   ├── run_stage1_matrix.py        # Пакетный resume-safe запуск экспериментальной матрицы
│   ├── run_stage1_econometric.py   # Запуск эконометрических бейзлайнов (GJR-GARCH, CAViaR-AS, QR-Ridge)
│   ├── run_stage1_oos_eval.py      # Сшивка OOS 2021–2023, калибровка CQR и тесты DM/GW/MCS
│   ├── compare_runs.py             # Сводное сравнение прогонов по oos_report.json / summary.json
│   └── generate_report_figures.py  # Генерация графиков для отчёта и README
├── src/
│   ├── data/                       # Walk-forward сплиты, Selective RevIN, IndexedTextBagStore, 16:00 ET
│   ├── features/                   # Ортогональный технический базис и макрофакторы SPY/VIX
│   ├── models/                     # PatchTST, TimeMixer, DLinear, TimeXer, iTransformer, DirectIQF, MIL
│   ├── training/                   # Hydra-пайплайн обучения Stage 1 и OGM-GE
│   ├── evaluation/                 # Асимметричная σ-CQR калибровка, CRPS/Winkler/FZ0, DM/GW/MCS
│   └── utils/                      # Атомарная запись артефактов, seed, device, логирование
├── tests/                          # Unit и smoke тесты (448+ smoke-тестов на синтетике)
├── pyproject.toml
└── uv.lock
```
