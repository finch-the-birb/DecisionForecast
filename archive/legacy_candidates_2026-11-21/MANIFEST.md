# Legacy Candidates Archive Manifest (`2026-11-21`)

**Archive Root:** `archive/legacy_candidates_2026-11-21/`  
**Audit Date:** `2026-11-21`  
**Branch / Base Commit:** `feat/phase2-timexer` @ `3a78ead710eeac0f315898d77c91e52138ff613b`  
**Policy:** Безопасное архивирование без безвозвратного удаления (`git mv` для 108 отслеживаемых элементов; `Move-Item` для 1 неотслеживаемого файла `notebooks/fnspid_streaming.ipynb`). Связанные легаси-модули (Группа B) оставлены на месте до рефакторинга зависимостей.

> **Примечание по `.gitignore` (строка 22):** В `.gitignore:22` указано `notebooks/` без ведущего слэша (`/`), из-за чего `archive/legacy_candidates_2026-11-21/notebooks/fnspid_streaming.ipynb` остаётся игнорируемым Git (как и исходный `notebooks/fnspid_streaming.ipynb`). `.gitignore` намеренно не изменялся в рамках статического аудита; для включения архивной копии в индекс Git потребуется заменить `notebooks/` на `/notebooks/` в `.gitignore:22`.

---

## Part 1 — Archived Standalone Legacy Items (Group A: 109 Items Moved)

### 1.1. Source Code (`src/` — 2 files)
| Original Path | Archived Path | Reason | Date |
|---|---|---|---|
| `src/evaluation/ablation_table.py` | `archive/legacy_candidates_2026-11-21/src/evaluation/ablation_table.py` | 0 входящих импортов; жёстко привязан к старой таблице MSE/MAE (`a`, `b`, `c0`, `c1`) в MLflow | `2026-11-21` |
| `src/explain/run.py` | `archive/legacy_candidates_2026-11-21/src/explain/run.py` | 0 входящих импортов; устаревший CLI для прототипной объяснимости Phase 4 H3 (`models: [a, b, c0, c1]`) | `2026-11-21` |

### 1.2. Configs & Docs (`configs/` — 31 files)
| Original Path | Archived Path | Reason | Date |
|---|---|---|---|
| `configs/README.md` | `archive/legacy_candidates_2026-11-21/configs/README.md` | Документация устаревшего протокола MSE/MAE `A/B/C0/C1` (сентябрь 2026), 0 ссылок из кода | `2026-11-21` |
| `configs/data/fnspid_selected.yaml` | `archive/legacy_candidates_2026-11-21/configs/data/fnspid_selected.yaml` | Устаревший режим `selected_40d`; не используется актуальным `fnspid_dual_ts` | `2026-11-21` |
| `configs/model/b.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/b.yaml` | Точечный MSE/MAE бейзлайн Phase 1–2 (`TimeXerB`) | `2026-11-21` |
| `configs/model/c0.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c0.yaml` | Точечный MSE/MAE бейзлайн Phase 1–3 (`TimeXerC0`) | `2026-11-21` |
| `configs/model/c1.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1.yaml` | Точечный MSE/MAE вариант Phase 1–3 (`TimeXerC1`, 768D текст) | `2026-11-21` |
| `configs/model/dlinear.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/dlinear.yaml` | Точечный MSE бейзлайн (`DLinear`, без квантилей и текста) | `2026-11-21` |
| `configs/model/timexer_plain.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/timexer_plain.yaml` | Точечный MSE бейзлайн (`TimeXerPlain`, без квантилей и текста) | `2026-11-21` |
| `configs/model/timexer_selected.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/timexer_selected.yaml` | Устаревший точечный конфиг (`selected_40d`); 0 входящих ссылок | `2026-11-21` |
| `configs/model/c1_compact.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_compact.yaml` | Точечный MSE-вариант с 15D текстом (`TimeXerC1Compact`) | `2026-11-21` |
| `configs/model/c1_factored.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_factored.yaml` | Промежуточный точечный MSE-свип от 8 окт (`TimeXerFactored`) | `2026-11-21` |
| `configs/model/c1_inverted.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_inverted.yaml` | Промежуточный точечный MSE-свип от 8 окт (`TimeXerInverted`) | `2026-11-21` |
| `configs/model/c1_late_fusion.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_late_fusion.yaml` | Промежуточный точечный MSE-свип от 8 окт (`TimeXerLateFusion`) | `2026-11-21` |
| `configs/model/c1_dual.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_dual.yaml` | Точечный MSE-вариант `TimeXerDual` | `2026-11-21` |
| `configs/model/c1_dual_bridge_fft.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_dual_bridge_fft.yaml` | Точечный MSE-вариант `TimeXerDual` (`fft_mode=bridge`) | `2026-11-21` |
| `configs/model/c1_dual_patch_fft.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_dual_patch_fft.yaml` | Точечный MSE-вариант `TimeXerDual` (`fft_mode=patch`) | `2026-11-21` |
| `configs/model/c1_hierarchical.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_hierarchical.yaml` | Точечный MSE-вариант `TimeXerHierarchical` | `2026-11-21` |
| `configs/model/c1_hierarchical_bridge_fft.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_hierarchical_bridge_fft.yaml` | Точечный MSE-вариант `TimeXerHierarchical` (`bridge`) | `2026-11-21` |
| `configs/model/c1_hierarchical_patch_fft.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_hierarchical_patch_fft.yaml` | Точечный MSE-вариант `TimeXerHierarchical` (`patch`) | `2026-11-21` |
| `configs/model/c1_hierarchical_delta.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_hierarchical_delta.yaml` | Точечный Huber delta-вариант (`TimeXerHierarchical`) | `2026-11-21` |
| `configs/model/c1_hierarchical_penalties_g01_a01.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_hierarchical_penalties_g01_a01.yaml` | Точечный Huber+dir/corr свип (10 окт) | `2026-11-21` |
| `configs/model/c1_hierarchical_penalties_g01_a03.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_hierarchical_penalties_g01_a03.yaml` | Точечный Huber+dir/corr свип (10 окт) | `2026-11-21` |
| `configs/model/c1_hierarchical_penalties_g02_a01.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_hierarchical_penalties_g02_a01.yaml` | Точечный Huber+dir/corr свип (10 окт) | `2026-11-21` |
| `configs/model/c1_hierarchical_penalties_g02_a03.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_hierarchical_penalties_g02_a03.yaml` | Точечный Huber+dir/corr свип (10 окт) | `2026-11-21` |
| `configs/model/c1_hierarchical_mlp_delta_g02_a03.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_hierarchical_mlp_delta_g02_a03.yaml` | Точечный delta-свип (10–11 окт), вытеснен `c1_hierarchical_mlp_quantile.yaml` | `2026-11-21` |
| `configs/model/c1_hierarchical_mlp_delta_g04_a03.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_hierarchical_mlp_delta_g04_a03.yaml` | Точечный delta-свип (10–11 окт), вытеснен `c1_hierarchical_mlp_quantile.yaml` | `2026-11-21` |
| `configs/model/c1_hierarchical_mlp_delta_g04_a05.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_hierarchical_mlp_delta_g04_a05.yaml` | Точечный delta-свип (10–11 окт), вытеснен `c1_hierarchical_mlp_quantile.yaml` | `2026-11-21` |
| `configs/model/c1_hierarchical_mlp_delta_g06_a03.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_hierarchical_mlp_delta_g06_a03.yaml` | Точечный delta-свип (10–11 окт), вытеснен `c1_hierarchical_mlp_quantile.yaml` | `2026-11-21` |
| `configs/model/c1_hierarchical_mlp_delta_g06_a03_b001.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_hierarchical_mlp_delta_g06_a03_b001.yaml` | Точечный scale-penalty delta-свип (11 окт) | `2026-11-21` |
| `configs/model/c1_hierarchical_mlp_delta_g06_a03_b005.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_hierarchical_mlp_delta_g06_a03_b005.yaml` | Точечный scale-penalty delta-свип (11 окт) | `2026-11-21` |
| `configs/model/c1_hierarchical_mlp_delta_g06_a03_b010.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_hierarchical_mlp_delta_g06_a03_b010.yaml` | Точечный scale-penalty delta-свип (11 окт) | `2026-11-21` |
| `configs/model/c1_hierarchical_mlp_delta_g06_a05.yaml` | `archive/legacy_candidates_2026-11-21/configs/model/c1_hierarchical_mlp_delta_g06_a05.yaml` | Точечный delta-свип (10–11 окт) | `2026-11-21` |

*(Примечание: `configs/model/a.yaml` и `configs/explain/default.yaml` оставлены на месте, так как подключены в `configs/config.yaml:5,7`; `configs/model/c1_hierarchical_mlp_quantile.yaml` оставлен как актуальный квантильный конфиг.)*

### 1.3. Scripts (`scripts/` — 7 files)
| Original Path | Archived Path | Reason | Date |
|---|---|---|---|
| `scripts/load_fnspid.py` | `archive/legacy_candidates_2026-11-21/scripts/load_fnspid.py` | 0 входящих ссылок; ранний загрузчик с захардкоженным `Data/FNSPID` | `2026-11-21` |
| `scripts/precache_text_embeddings.py` | `archive/legacy_candidates_2026-11-21/scripts/precache_text_embeddings.py` | 0 ссылок из кода/тестов; устаревший 768D прекэшер без `text_compact` | `2026-11-21` |
| `scripts/generate_architecture_diagrams.py` | `archive/legacy_candidates_2026-11-21/scripts/generate_architecture_diagrams.py` | Разовый скрипт генерации диаграмм (10 окт), 0 входящих ссылок | `2026-11-21` |
| `scripts/generate_canonical_comparison_diagram.py` | `archive/legacy_candidates_2026-11-21/scripts/generate_canonical_comparison_diagram.py` | Разовый скрипт генерации диаграмм (10 окт), 0 входящих ссылок | `2026-11-21` |
| `scripts/generate_canonical_timexer_diagram.py` | `archive/legacy_candidates_2026-11-21/scripts/generate_canonical_timexer_diagram.py` | Разовый скрипт генерации диаграмм (10 окт), 0 входящих ссылок | `2026-11-21` |
| `scripts/generate_dual_diagram.py` | `archive/legacy_candidates_2026-11-21/scripts/generate_dual_diagram.py` | Разовый скрипт генерации диаграмм (10 окт), 0 входящих ссылок | `2026-11-21` |
| `scripts/generate_updated_canonical_diagrams.py` | `archive/legacy_candidates_2026-11-21/scripts/generate_updated_canonical_diagrams.py` | Разовый скрипт генерации диаграмм (10 окт), 0 входящих ссылок | `2026-11-21` |

### 1.4. Notebooks (`notebooks/` — 1 untracked file)
| Original Path | Archived Path | Reason | Date |
|---|---|---|---|
| `notebooks/fnspid_streaming.ipynb` | `archive/legacy_candidates_2026-11-21/notebooks/fnspid_streaming.ipynb` | Ранний исследовательский ноутбук (июнь–сентябрь 2026), 0 входящих ссылок (перемещён `Move-Item`) | `2026-11-21` |

### 1.5. Legacy & Broken Tests (`tests/` — 19 files, co-moved with Group A Configs)
*(Совместное перемещение с устаревшими YAML из `configs/model/` и `configs/data/fnspid_selected.yaml` сохраняет целостность `testpaths = ["tests"]` в `pyproject.toml:37`; все 19 актуальных тестов оставлены в `tests/`.)*

| Original Path | Archived Path | Reason | Date |
|---|---|---|---|
| `tests/test_all_4_architectures.py` | `archive/legacy_candidates_2026-11-21/tests/test_all_4_architectures.py` | Сломан против текущего `src/` (`patch_proj`/`g_ts`) + ссылается на архивные YAML | `2026-11-21` |
| `tests/test_capacity_budgets.py` | `archive/legacy_candidates_2026-11-21/tests/test_capacity_budgets.py` | Сломан против текущего `src/` (`e_layers=3`) + ссылается на архивные YAML | `2026-11-21` |
| `tests/test_model_tokens.py` | `archive/legacy_candidates_2026-11-21/tests/test_model_tokens.py` | Сломан против текущего `src/` + ссылается на `fnspid_selected.yaml` и `b.yaml`/`c1.yaml` | `2026-11-21` |
| `tests/test_timexer_b.py` | `archive/legacy_candidates_2026-11-21/tests/test_timexer_b.py` | Тест устаревшего точечного `TimeXerB` и `b.yaml` | `2026-11-21` |
| `tests/test_timexer_c1.py` | `archive/legacy_candidates_2026-11-21/tests/test_timexer_c1.py` | Тест устаревшего точечного `TimeXerC1` и `c1.yaml` | `2026-11-21` |
| `tests/test_fusion_invariants.py` | `archive/legacy_candidates_2026-11-21/tests/test_fusion_invariants.py` | Тест инвариантов `a/b/c0/c1` | `2026-11-21` |
| `tests/test_feature_overrides.py` | `archive/legacy_candidates_2026-11-21/tests/test_feature_overrides.py` | Тест `a/b/c0/c1` | `2026-11-21` |
| `tests/test_forecast_head.py` | `archive/legacy_candidates_2026-11-21/tests/test_forecast_head.py` | Тест старого `ForecastHead` (`head.py`) и архивных YAML | `2026-11-21` |
| `tests/test_timexer_selected.py` | `archive/legacy_candidates_2026-11-21/tests/test_timexer_selected.py` | Тест устаревшего `TimeXerSelected` | `2026-11-21` |
| `tests/test_c1_compact.py` | `archive/legacy_candidates_2026-11-21/tests/test_c1_compact.py` | Тест устаревшего `TimeXerC1Compact` и `c1_compact.yaml` | `2026-11-21` |
| `tests/test_timexer_backbone.py` | `archive/legacy_candidates_2026-11-21/tests/test_timexer_backbone.py` | Тест устаревшего `timexer_backbone.py` | `2026-11-21` |
| `tests/test_prototypes.py` | `archive/legacy_candidates_2026-11-21/tests/test_prototypes.py` | Тест `PrototypeLosses` (`use_prototypes=false` в актуальном пайплайне) | `2026-11-21` |
| `tests/test_losses.py` | `archive/legacy_candidates_2026-11-21/tests/test_losses.py` | Тестирует только MSE/Huber-потери (строка 78 ожидает `ValueError` от `quantile`) | `2026-11-21` |
| `tests/test_timexer_dual.py` | `archive/legacy_candidates_2026-11-21/tests/test_timexer_dual.py` | Композирует архивные `c1_dual*.yaml` | `2026-11-21` |
| `tests/test_timexer_hierarchical.py` | `archive/legacy_candidates_2026-11-21/tests/test_timexer_hierarchical.py` | Композирует архивный `c1_hierarchical.yaml` | `2026-11-21` |
| `tests/test_canonical_timexers.py` | `archive/legacy_candidates_2026-11-21/tests/test_canonical_timexers.py` | Композирует архивные `c1_dual*.yaml` и `c1_hierarchical*.yaml` | `2026-11-21` |
| `tests/test_penalties_and_deltas.py` | `archive/legacy_candidates_2026-11-21/tests/test_penalties_and_deltas.py` | Композирует архивные `c1_hierarchical_penalties_*.yaml` | `2026-11-21` |
| `tests/test_hierarchical_mlp_and_fft_selection.py` | `archive/legacy_candidates_2026-11-21/tests/test_hierarchical_mlp_and_fft_selection.py` | Композирует архивные `c1_hierarchical_mlp_delta_*.yaml` | `2026-11-21` |
| `tests/test_scale_penalty.py` | `archive/legacy_candidates_2026-11-21/tests/test_scale_penalty.py` | Композирует архивные `c1_hierarchical_mlp_delta_g06_a03_b*.yaml` | `2026-11-21` |

### 1.6. Legacy Handoff History (`agent-handoff/` — 49 items)
*(Оставлены в `agent-handoff/`: `README.md`, `2026-10-12_1000_hierarchical-mlp-quantile-tunnel`, `2026-10-12_1200_quantile-tunnel-methodological-fix`, `2026-10-12_1500_uncertainty-features-and-pareto-validation`, `2026-10-14_1200_walkforward-folds-and-garch-baseline`, `2026-10-14_1400_paper-economic-eval`.)*

Перемещены в `archive/legacy_candidates_2026-11-21/agent-handoff/<item>` (0 входящих ссылок из кода/конфигов/тестов; относятся к ранним MSE/MAE/Huber/delta-фазам от 2026-09-08 до 2026-10-11, дата архивации `2026-11-21`):
1. `agent-handoff/__phase01-smoke`
2. `agent-handoff/2026-09-08_1834_phase1-data-smoke`
3. `agent-handoff/2026-09-08_1854_phase1-fusion-smoke`
4. `agent-handoff/2026-09-08_1904_phase1-finance-encoder-gpu`
5. `agent-handoff/2026-09-08_1914_phase1-public-encoder-gpu`
6. `agent-handoff/2026-09-08_1935_phase2-h1`
7. `agent-handoff/2026-09-08_2001_phase3-ablation`
8. `agent-handoff/2026-09-08_2041_phase3-endo-ohlcv`
9. `agent-handoff/2026-09-10_1616_phase4-h3`
10. `agent-handoff/2026-09-10_1735_text-protocol`
11. `agent-handoff/2026-09-10_1941_phase2-sanity`
12. `agent-handoff/2026-09-10_2001_phase2-model-b`
13. `agent-handoff/2026-09-10_2012_phase3-model-c0`
14. `agent-handoff/2026-09-10_2049_protocol-norm`
15. `agent-handoff/2026-09-10_2135_c1-rewrite`
16. `agent-handoff/2026-09-10_2150_dev-full-ablation`
17. `agent-handoff/2026-09-10_2346_hp-sweep-cap`
18. `agent-handoff/2026-09-11_1051_per-window-norm`
19. `agent-handoff/2026-09-11_1135_hp-uncapped-dev`
20. `agent-handoff/2026-09-11_1320_hp-width-nproto`
21. `agent-handoff/2026-09-11_1405_hp-nproto-bc0c1`
22. `agent-handoff/2026-09-11_1448_seed-shortlist`
23. `agent-handoff/2026-09-11_1540_c0c1-windows`
24. `agent-handoff/2026-09-11_1655_baseline-seed`
25. `agent-handoff/2026-09-11_1735_validation-brief.md`
26. `agent-handoff/2026-09-11_2100_head-cache-sweep`
27. `agent-handoff/2026-09-12_0200_head-pooling-sweep`
28. `agent-handoff/2026-09-12_1000_regularization-sweep`
29. `agent-handoff/2026-09-12_1700_features-and-capacity-sweep`
30. `agent-handoff/2026-09-12_2000_paper-baselines-c1`
31. `agent-handoff/2026-09-12_2300_paper-ablation-a-b-c0`
32. `agent-handoff/2026-10-05_2030_phase4-pipeline-smoke`
33. `agent-handoff/2026-10-06_1000_paper-selected-40d-run`
34. `agent-handoff/2026-10-06_1200_paper-timexer-selected-26ts`
35. `agent-handoff/2026-10-06_1500_paper-timexer-5ts-compact`
36. `agent-handoff/2026-10-06_2000_paper-timexer-dual-fft`
37. `agent-handoff/2026-10-06_2200_paper-timexer-3arch-sweep`
38. `agent-handoff/2026-10-07_1200_paper-timexer-dual-active-ts`
39. `agent-handoff/2026-10-07_2100_paper-c1-hierarchical`
40. `agent-handoff/2026-10-07_2300_paper-capacity-budgets`
41. `agent-handoff/2026-10-08_1500_paper-timexer-3arch-sweep`
42. `agent-handoff/2026-10-09_1630_becker-ts-selection`
43. `agent-handoff/2026-10-09_2000_becker-dual-hierarchical`
44. `agent-handoff/2026-10-09_2200_learnable-tokens-and-dlinear26`
45. `agent-handoff/2026-10-10_0100_paper-becker-sweep-da`
46. `agent-handoff/2026-10-10_1330_canonical-timexer-fft-ablation`
47. `agent-handoff/2026-10-10_1700_hierarchical-penalties-and-deltas`
48. `agent-handoff/2026-10-10_2030_hierarchical-mlp-delta-penalties`
49. `agent-handoff/2026-10-11_0200_hierarchical-mlp-delta-scale-penalty`

**Итого перемещено (Группа A):** `2 + 31 + 7 + 1 + 19 + 49 = 109` элементов (`108` через `git mv`, `1` через `Move-Item`).

---

## Part 2 — Coupled Legacy Items Kept in Place (Group B: 27 Items)

Эти файлы устарели относительно актуальной квантильной/эталонной архитектуры, но **оставлены на месте** в рамках статического аудита, так как их немедленное перемещение нарушит импорты Python, композицию `configs/config.yaml` или дефолтный запуск `fnspid_dual_ts`:

| # | Path | Blocking Dependency | Decoupling Prerequisite |
|---|---|---|---|
| 1 | `src/evaluation/ablation.py` | Безусловный импорт в `src/evaluation/__init__.py:3` (`format_ab_table`, `format_ablation_table`) | Удалить строку 3 и экспорт в `__all__` из `src/evaluation/__init__.py` |
| 2–6 | `src/explain/{__init__,bank,faithfulness,h3,projection}.py` (5 файлов) | Импорт `write_h3_artifacts` / `collect_segment_bank` в `src/training/train.py:16,32` и вызов в `train.py:499,965` | Убрать вызовы/импорты `src.explain` из `src/training/train.py` |
| 7–8 | `src/models/timexer_dual.py`, `src/models/timexer_backbone.py` (2 файла) | `src/models/timexer_hierarchical.py:28-29` импортирует `n_patches`, `EnEmbeddingDual`, `FlattenHead`; также в `src/models/__init__.py:11` | Вынести `n_patches`, `EnEmbeddingDual`, `FlattenHead`, `PositionalEmbedding` в общий модуль слоёв |
| 9–10 | `src/models/prototypes.py`, `src/models/timexl_integration.py` (2 файла) | `timexer_hierarchical.py:27,30` и `outputs.py:10` импортируют `PrototypeLosses`, `PrototypeResidual`; `models/__init__.py:6,20` | Удалить ветку `use_prototypes` и `PrototypeLosses` из `timexer_hierarchical.py`, `outputs.py`, `models/__init__.py`, `train.py` |
| 11–21 | `src/models/{dlinear,timexl_a,timexer_b,timexer_c0,timexer_c1,timexer_c1_compact,timexer_selected,timexer_factored,timexer_inverted,timexer_late_fusion,timexer_plain}.py` (11 файлов) | Импорт на верхнем уровне в `src/models/__init__.py:3,7-10,12,15-19` и `src/training/train.py:17,19-22,24,27-31` (`build_model`); `timexer_selected` также в `tests/test_selected_pipeline.py:251` | Удалить ветки `build_model` и импорты из `src/models/__init__.py` и `src/training/train.py`; `dlinear.py` переписать под квантильный бейзлайн `DLinear-QR` |
| 22 | `src/models/head.py` | Импортируется 10 старыми моделями из пп. 11–21 (`ForecastHead`) | Отвязать/переместить сначала 10 старых моделей |
| 23 | `src/features/selection.py` | Устарел относительно 4-группового базиса + `SPY`/`VIX`, но импортируется в `src/data/selected_pipeline.py:25`, `scripts/prepare_selected_data.py:48` и 4 активных тестах | Заменить TreeSHAP-пайплайн на ортогональный 4-групповый базис + `SPY`/`VIX` |
| 24 | `configs/model/a.yaml` | Дефолт `- model: a` в `configs/config.yaml:5` | Обновить `configs/config.yaml:5` на `c1_hierarchical_mlp_quantile` |
| 25 | `configs/explain/default.yaml` | Дефолт `- explain: default` в `configs/config.yaml:7` и чтение `cfg.explain` в `train.py:502` | Удалить `explain: default` из `configs/config.yaml:7` и из `train.py` |
| 26–27 | `data/FNSPID/cache/selected_signatures/paper_fold1_signature.json`, `paper_fold1_signature_30ts.json` (2 игнорируемых файла) | `configs/data/fnspid_dual_ts.yaml:11` по умолчанию указывает на `paper_fold1_signature_30ts.json` (с fallback в `dataset.py:758-766` на `paper_fold1_signature.json`) | Исправить `configs/data/fnspid_dual_ts.yaml:11` на `data/signatures/paper_fold${data.fold}_signature_volatility_30ts.json` (или новый конфиг базиса) |
