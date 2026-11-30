# Техническая спецификация: Изолированный пайплайн и скиллы для написания научной статьи (`DecisionForecast`)

## 1. Назначение и изоляция от кодового пайплайна

Цель — выделить написание научной статьи (LaTeX / Markdown, таблицы экспериментов, схемы архитектур, Related Work) в **полностью изолированный контур**, который:
1. Не мешает кодовому пайплайну разработки (`00..04`, `/sprint-orchestrator`, `/worker-task`).
2. Не загружает весь манускрипт, MLflow-логи и PDF-статьи в контекст одновременно.
3. Гарантирует нулевые галлюцинации в цифрах, цитатах, формулах и библиографии.
4. Фильтрует шаблонную «LLM-прозу» на уровне дискурса (с учётом выводов `arXiv:2604.03136`, *StoryScope*).

### Разделение контуров (Namespace Isolation)

| Компонент | Кодовый пайплайн (текущий) | Пайплайн написания статьи (новый) |
| :--- | :--- | :--- |
| Скиллы | `.agent/skills/00..04-*` | `.agent/skills/10..14-*` |
| Воркфлоу | `/sprint-orchestrator`, `/worker-task` | `/paper-orchestrator`, `/paper-section` |
| Состояние | `docs/STATE.md` | `docs/PAPER_STATE.md` |
| План итерации | `docs/sprint-plan.json` | `docs/paper-plan.json` |
| Эстафета | `docs/NEXT_STEP.md` | `docs/PAPER_NEXT_STEP.md` |
| Отчёты воркеров | `docs/reports/sprint-<N>/` | `docs/reports/paper-sprint-<N>/` |
| Артефакты вывода | `src/`, `tests/` | `paper/sections/*.tex` (или `.md`), `paper/figures/`, `paper/refs.bib` |

> **Жёсткое правило:** писательские воркеры (`/paper-section`) имеют в `forbidden_paths` весь каталог `src/`, `tests/`, `configs/`, `docs/STATE.md` и `pyproject.toml`. Они могут только *читать* `src/` (для сверки формул/размерностей), `outputs/` / сохранённые eval-метрики и вызывать `pdf-rag` MCP.

---

## 2. Дерево скиллов с ленивой загрузкой (`.agent/skills/10..14-*`)

```text
.agent/
├── workflows/
│   ├── paper-orchestrator.md            # /paper-orchestrator (Outline/Split и Merge/Review)
│   └── paper-section.md                 # /paper-section (изолированный воркер на 1 раздел)
└── skills/
    ├── 10-paper-orchestration/
    │   ├── SKILL.md                     # Заморозка структуры, claim-matrix, нарезка секций и Handoff
    │   └── references/
    │       ├── section-dag.md           # Формат docs/paper-plan.json (allowed_paths, notation_table)
    │       └── claim-matrix.md          # Таблица "Утверждение -> Источник/Эксперимент -> Раздел"
    ├── 11-evidence-grounding/
    │   ├── SKILL.md                     # Запрет выдуманных чисел/ссылок (pdf-rag + eval-артефакты)
    │   └── references/
    │       ├── citation-audit.md        # Сверка BibTeX, авторов, года, страницы через pdf-rag
    │       └── results-tables.md        # Извлечение чисел из mlflow / eval JSON без округлений «на глаз»
    ├── 12-scientific-prose/
    │   ├── SKILL.md                     # Строгий академический стиль + Anti-LLM фильтр (arXiv:2604.03136)
    │   └── references/
    │       ├── anti-ai-slop.md          # Чек-лист против переобъяснений, штампов и однородного ритма
    │       └── notation-sync.md         # Единая таблица символов (L, H=7, C, B, X_num, X_txt) с src/
    ├── 13-figures-and-math/
    │   ├── SKILL.md                     # LaTeX-уравнения и векторные схемы (paper-diagrams / TikZ / SVG)
    │   └── references/
    │       ├── figure-spec.md           # Правила подписей, осей, цветовых палитр и воспроизводимости
    │       └── latex-math-check.md      # Проверка размерностей, скобок, индексов и сверка с src/models/
    └── 14-reviewer-gate/
        ├── SKILL.md                     # Обязательный adversarial-аудит "Reviewer #2" перед мёржем
        └── references/
            └── reviewer-checklist.md    # 5 проверок: Claim->Number, BibTeX, Notation, Build, Prose-Slop
```

---

## 3. Архитектура воркфлоу для Neon

```text
[Mode A: Plan & Split (/paper-orchestrator)]
   1. Audit: docs/PAPER_STATE.md + docs/PAPER_NEXT_STEP.md + проверка цифр в src/ & mlruns
   2. Freeze Contracts: утвердить docs/paper-plan.json:
      - claim_matrix (какие тезисы и цифры разрешены в каждом разделе)
      - notation_table (строгие обозначения из src/models/)
      - allowed_paths (1 файл секции на воркера: paper/sections/01_intro.tex и т.д.)
   3. Dispatch: параллельный запуск 2–4 воркеров в Neon
         │
         ├──▶ Worker 1 (/paper-section: related_work)  [pdf-rag + refs.bib]
         ├──▶ Worker 2 (/paper-section: methodology)   [src/models/ + 13-figures-and-math]
         └──▶ Worker 3 (/paper-section: experiments)   [eval metrics + 11-evidence-grounding]
         │
[Mode B: Merge & Reviewer Gate (/paper-orchestrator)]
   4. Reviewer Gate (14-reviewer-gate): сверка всех чисел, ссылок, нотации, анти-AI-фильтра и сборки LaTeX
   5. Sync & Handoff: обновить docs/PAPER_STATE.md (<= 150 строк) + сгенерировать docs/PAPER_NEXT_STEP.md
```

### Цикл одного воркера (`/paper-section`)
1. **Contract & Scope:** прочитать свой блок в `docs/paper-plan.json`, `claim_matrix` и `notation_table`. Работать строго в пределах `allowed_paths`.
2. **Evidence Grounding (`11-evidence-grounding`):**
   - Для *Related Work* и базовых методов — проверять каждую цитату через `pdf-rag` (`search_papers`, `read_paper_page`).
   - Для *Methodology* и *Experiments* — брать формулы напрямую из `src/models/*.py`, а метрики (MSE, MAE, coverage, CRPS, p-values) — только из реальных отчётов/MLflow/eval-скриптов, с указанием точного источника в комментарии `% [source: ...]`.
3. **Drafting (`12-scientific-prose` + `13-figures-and-math`):** писать плотный научный текст без воды, с единой нотацией.
4. **Local Self-Audit (`14-reviewer-gate`):** прогнать чек-лист секции (нет ли неподтверждённых утверждений, несинхронизированных символов, AI-штампов, сломанного LaTeX).
5. **Report & Commit:** записать краткий отчёт в `docs/reports/paper-sprint-<N>/section-<id>.md` и сделать коммит `docs(paper): ...` с полями `What:`, `Grounding:`, `Verified:`.

---

## 4. Защита памяти харнеса и защита от «LLM-прозы»

1. **Контекстная гигиена для текста:**
   - Воркер **никогда** не читает весь текст статьи целиком. В контекст подгружается только свой файл секции (`paper/sections/<name>.tex`), замороженная `notation_table` (≤ 40 строк) и фрагмент `claim_matrix`.
   - При наличии сгенерированных схем/графиков агент не читает бинарные файлы или огромные SVG целиком, а сверяется по спецификации скрипта генерации или краткому мета-описанию.
2. **Anti-LLM Discourse Filter (по мотивам `arXiv:2604.03136`):**
   - **Запрет переобъяснений:** не пересказывать очевидный вывод графика тремя предложениями подряд («As clearly shown in Table 1... This remarkable improvement demonstrates that...»).
   - **Разнообразие ритма и плотности:** чередовать короткие тезисные предложения, формальные определения и сравнительный разбор; запрещены шаблонные зачины абзацев (*"In recent years...", "It is worth noting that...", "Delving into..."*).
   - **Честные ограничения:** в *Discussion* / *Limitations* фиксировать реальные границы применимости (например, зависимость от режима волатильности или сдвига новостного потока FNSPID) вместо сглаженных общих фраз.
   - **Запрет непроверенных превосходных степеней:** слова *novel, state-of-the-art, groundbreaking, significant* допустимы только при прямой ссылке на числовой тест/таблицу из `claim_matrix`.

---

## 5. Критерии готовности к развёртыванию (когда пользователь подтвердит схему)

Развёртывание этой спецификации считается завершённым после:
1. Создания скиллов `.agent/skills/10..14-*` с валидными YAML-шапками (`name`, `description`) и изолированными `references/`.
2. Создания воркфлоу `.agent/workflows/paper-orchestrator.md` и `.agent/workflows/paper-section.md`.
3. Инициализации `docs/PAPER_STATE.md` (≤ 150 строк), `docs/PAPER_NEXT_STEP.md` и пустой директории `docs/reports/` (при необходимости также структуры `paper/sections/`).
4. Проверки YAML-валидности всех `SKILL.md` и отсутствия конфликтов с кодовым контуром `00..04`.
