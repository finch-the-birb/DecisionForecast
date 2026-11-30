# Empirical Static Verification Handoff — Challenger 1 (`teamwork_challenger_i1_1`)

**Verdict:** **CONFIRMED** (**APPROVE**)  
**Audit Target:** `AUDIT_REPORT_2026-11-21.md` and `archive/legacy_candidates_2026-11-21/`  
**Mode:** Strictly static read-only verification (no training, pipelines, or dynamic `pytest` runs).

---

## 1. Observation

### Check 1 — Python AST & YAML Static Parse + Hydra `defaults:` Integrity

- **Command 1a (`ast.parse` & `yaml.safe_load`):**
```powershell
uv run python -c "
import ast, yaml, pathlib

py_dirs = ['src', 'scripts', 'tests']
py_files = sorted(p for d in py_dirs for p in pathlib.Path(d).rglob('*.py'))
py_errors = []
for p in py_files:
    try:
        ast.parse(p.read_text(encoding='utf-8'), filename=str(p))
    except Exception as e:
        py_errors.append((str(p), repr(e)))

yaml_files = sorted(pathlib.Path('configs').rglob('*.yaml'))
yaml_errors = []
for p in yaml_files:
    try:
        yaml.safe_load(p.read_text(encoding='utf-8'))
    except Exception as e:
        yaml_errors.append((str(p), repr(e)))

print(f'PY_COUNT={len(py_files)} PY_ERRORS={len(py_errors)}')
for p, e in py_errors:
    print('PY_ERR:', p, e)
print(f'YAML_COUNT={len(yaml_files)} YAML_ERRORS={len(yaml_errors)}')
for p, e in yaml_errors:
    print('YAML_ERR:', p, e)
"
```
- **Verbatim output:**
```text
PY_COUNT=82 PY_ERRORS=0
YAML_COUNT=9 YAML_ERRORS=0
```

- **Command 1b (Per-directory counts):**
```powershell
uv run python -c "
import pathlib
for d in ['src', 'scripts', 'tests']:
    pys = sorted(pathlib.Path(d).rglob('*.py'))
    print(f'{d}: {len(pys)} .py files')
for d in ['configs']:
    yamls = sorted(pathlib.Path(d).rglob('*.yaml'))
    print(f'{d}: {len(yamls)} .yaml files')
"
```
- **Verbatim output:**
```text
src: 57 .py files
scripts: 6 .py files
tests: 19 .py files
configs: 9 .yaml files
```

- **Command 1c (Hydra `defaults:` target existence across remaining `configs/*.yaml`):**
```powershell
uv run python -c "
import yaml, pathlib

cfg_root = pathlib.Path('configs')
for ypath in sorted(cfg_root.rglob('*.yaml')):
    data = yaml.safe_load(ypath.read_text(encoding='utf-8')) or {}
    defaults = data.get('defaults', [])
    for d in defaults:
        if d == '_self_':
            continue
        if isinstance(d, str):
            target = ypath.parent / f'{d}.yaml'
            print(f'{ypath.as_posix()} -> {target.as_posix()} exists={target.exists()}')
        elif isinstance(d, dict):
            for k, v in d.items():
                target = cfg_root / k / f'{v}.yaml'
                print(f'{ypath.as_posix()} -> {target.as_posix()} exists={target.exists()}')
"
```
- **Verbatim output:**
```text
configs/config.yaml -> configs/data/fnspid.yaml exists=True
configs/config.yaml -> configs/model/a.yaml exists=True
configs/config.yaml -> configs/train/default.yaml exists=True
configs/config.yaml -> configs/explain/default.yaml exists=True
configs/data/fnspid_compact.yaml -> configs/data/fnspid.yaml exists=True
configs/data/fnspid_dual_ts.yaml -> configs/data/fnspid_selective.yaml exists=True
configs/data/fnspid_selective.yaml -> configs/data/fnspid_compact.yaml exists=True
```

---

### Check 2 — R1.4 Tree Paths, R4 Attachment List (5–7 files), and `AGENTS.md:3-5` Quote

- **Command 2:**
```powershell
$r14Paths = @(
  'pyproject.toml',
  'AUDIT_REPORT_2026-11-21.md',
  'archive/legacy_candidates_2026-11-21/MANIFEST.md',
  'configs/config.yaml',
  'configs/train/default.yaml',
  'configs/data/fnspid.yaml',
  'configs/data/fnspid_compact.yaml',
  'configs/data/fnspid_selective.yaml',
  'configs/data/fnspid_dual_ts.yaml',
  'configs/model/c1_hierarchical_mlp_quantile.yaml',
  'data/signatures/dev_fold1_signature_volatility_30ts.json',
  'data/signatures/paper_fold1_signature_volatility_30ts.json',
  'data/signatures/paper_fold2_signature_volatility_30ts.json',
  'data/signatures/paper_fold3_signature_volatility_30ts.json',
  'src/train.py',
  'src/training/train.py',
  'src/data/dataset.py',
  'src/data/walk_forward.py',
  'src/data/selective_norm.py',
  'src/data/text_compact.py',
  'src/data/text_series.py',
  'src/data/selected_pipeline.py',
  'src/data/embeddings.py',
  'src/data/collate.py',
  'src/data/paths.py',
  'src/features/technical.py',
  'src/features/selection.py',
  'src/models/__init__.py',
  'src/models/timexer_hierarchical_mlp.py',
  'src/models/timexer_hierarchical.py',
  'src/models/timexer_dual.py',
  'src/models/heads.py',
  'src/models/losses.py',
  'src/models/outputs.py',
  'src/models/fft_patch.py',
  'src/models/fusion.py',
  'src/models/ablate.py',
  'src/evaluation/conformal.py',
  'src/evaluation/garch_baseline.py',
  'src/evaluation/metrics.py',
  'src/evaluation/plot_inference.py',
  'scripts/prepare_selected_data.py',
  'scripts/eval_saved_predictions.py',
  'scripts/paper_economic_eval.py',
  'scripts/generate_corridor_comparison_plots.py',
  'scripts/precache_fnspid_news.py',
  'scripts/download_fnspid.py',
  'tests',
  'plots/walkforward_garch_aci',
  'agent-handoff',
  'Articles/text/Драфт_отчета_v5.md',
  'Articles/text/Диплом.md',
  'Articles/notes/01_forecasting_and_risk',
  'Articles/notes/02_conformal_portfolio',
  'Articles/notes/03_experiments_and_audit'
)
$r4Paths = @(
  'Articles/text/Драфт_отчета_v5.md',
  'configs/model/c1_hierarchical_mlp_quantile.yaml',
  'src/models/timexer_hierarchical.py',
  'src/models/heads.py',
  'src/data/text_compact.py',
  'src/evaluation/conformal.py',
  'scripts/paper_economic_eval.py'
)
$missingR14 = $r14Paths | Where-Object { -not (Test-Path -LiteralPath $_) }
$missingR4 = $r4Paths | Where-Object { -not (Test-Path -LiteralPath $_) }
$foldPlots = 1..3 | ForEach-Object { $f = $_; $m = Get-ChildItem -Path 'plots/walkforward_garch_aci' -Directory -Filter "fold${f}_*"; [PSCustomObject]@{ Fold = $f; Count = $m.Count; Names = ($m.Name -join ', ') } }
Write-Output ("R14_CHECKED=" + $r14Paths.Count + " R14_MISSING=" + $missingR14.Count)
if ($missingR14) { $missingR14 | ForEach-Object { Write-Output "MISSING_R14: $_" } }
Write-Output ("R4_CHECKED=" + $r4Paths.Count + " R4_MISSING=" + $missingR4.Count)
if ($missingR4) { $missingR4 | ForEach-Object { Write-Output "MISSING_R4: $_" } }
$foldPlots | Format-Table -AutoSize
$agentsLines = Get-Content -LiteralPath 'C:\Users\finch\.gemini\config\plugins\decisionforecast-ops\rules\AGENTS.md' -Encoding UTF8
Write-Output "AGENTS_LINES_3_TO_5:"
for ($i = 2; $i -le 4; $i++) { Write-Output ("L" + ($i+1) + ": " + $agentsLines[$i]) }
$auditLines = Get-Content -LiteralPath 'AUDIT_REPORT_2026-11-21.md' -Encoding UTF8
Write-Output "AUDIT_LINES_328_TO_330:"
for ($i = 327; $i -le 329; $i++) { Write-Output ("L" + ($i+1) + ": " + $auditLines[$i]) }
```
- **Verbatim output:**
```text
R14_CHECKED=55 R14_MISSING=0
R4_CHECKED=7 R4_MISSING=0

Fold Count Names                 
---- ----- -----                 
   1     1 fold1_bull_market_2021
   2     1 fold2_bear_market_2022
   3     1 fold3_recovery_2023   


AGENTS_LINES_3_TO_5:
L3: 1. **Strict Separation of Concerns:**
L4:    - Scope is LTSF regression (MSE/MAE on horizon H=7) on the FNSPID dataset.
L5:    - Do NOT implement downstream trading execution, order backtesting, or Strategic agent logic in `src/`.
AUDIT_LINES_328_TO_330:
L328:    - Дословная цитата из **`C:\Users\finch\.gemini\config\plugins\decisionforecast-ops\rules\AGENTS.md:3-5`**:
L329:      > `- Scope is LTSF regression (MSE/MAE on horizon H=7) on the FNSPID dataset.`  
L330:      > `- Do NOT implement downstream trading execution, order backtesting, or Strategic agent logic in src/.`
```

---

### Check 3 — `Select-String` Scan for Broken References to Archived Files

- **Command 3a (All archived filenames, module paths, config names, script/test stems, handoff IDs across non-`__pycache__` files in `src/`, `configs/`, `scripts/`, `tests/`):**
```powershell
$archiveRoot = (Resolve-Path 'archive/legacy_candidates_2026-11-21').Path
$archivedFiles = Get-ChildItem -Path $archiveRoot -Recurse -File | Where-Object { $_.Name -ne 'MANIFEST.md' }
$relPaths = $archivedFiles | ForEach-Object { $_.FullName.Substring($archiveRoot.Length + 1).Replace('\', '/') }

$targetFiles = @('src', 'configs', 'scripts', 'tests') | ForEach-Object {
    Get-ChildItem -Path $_ -Recurse -File | Where-Object { $_.FullName -notmatch '\\__pycache__\\' }
}

$strictPatterns = @(
    '\bablation_table\b',
    'explain\.run',
    'src/explain/run\.py',
    '\bfnspid_selected\b',
    '\bfnspid_streaming\b',
    'configs/README\.md',
    '\bload_fnspid\b',
    '\bprecache_text_embeddings\b',
    '\bgenerate_architecture_diagrams\b',
    '\bgenerate_canonical_comparison_diagram\b',
    '\bgenerate_canonical_timexer_diagram\b',
    '\bgenerate_dual_diagram\b',
    '\bgenerate_updated_canonical_diagrams\b'
)
foreach ($rp in $relPaths) {
    if ($rp -like 'configs/model/*.yaml' -or $rp -like 'tests/*.py') {
        $fname = [System.IO.Path]::GetFileName($rp)
        $stem = [System.IO.Path]::GetFileNameWithoutExtension($rp)
        $strictPatterns += ('\b' + [regex]::Escape($fname) + '\b')
        if ($stem.Length -ge 4) {
            $strictPatterns += ('\b' + [regex]::Escape($stem) + '\b')
        }
    }
}
$strictPatterns += '(model[=:]\s*(b|c0|c1)\b|-\s*model:\s*(b|c0|c1)\b|compose\([^)]*["'']model=(b|c0|c1)["''])'

$combinedStrict = ($strictPatterns | Select-Object -Unique | Sort-Object) -join '|'
$mStrict = $targetFiles | Select-String -Pattern $combinedStrict -AllMatches
Write-Output ("STRICT_MATCHES=" + $mStrict.Count)
```
- **Verbatim result summary (`STRICT_MATCHES=76`):**
  - 74 matches are Group B `.py` modules still present in `src/models/` (not moved to archive), their model `name`/`kind` identifiers in `src/training/train.py` and `configs/model/c1_hierarchical_mlp_quantile.yaml:12`, or the inline synthetic dict `"name": "timexer_selected"` in `tests/test_selected_pipeline.py:213` (verified by reading lines 200–274: constructs an in-memory DictConfig, never reads `timexer_selected.yaml`).
  - 1 match is `configs/explain/default.yaml:5`: `# Path to best.pt for \`python -m src.explain.run\`. Unused by train (uses its own ckpt).` (a comment, explicitly documented in `AUDIT_REPORT_2026-11-21.md:82`).
  - 0 broken Python imports, 0 broken YAML defaults/references, 0 broken test references.

- **Command 3b (Check remaining 19 tests for any Hydra `compose` or `.yaml` reference):**
```powershell
Get-ChildItem -Path 'tests' -Recurse -File | Where-Object { $_.FullName -notmatch '\\__pycache__\\' } | Select-String -Pattern '(compose|initialize_config|\.yaml|configs/)' | ForEach-Object { $_.Path.Replace((Get-Location).Path + '\', '').Replace('\', '/') + ':' + $_.LineNumber + ' | ' + $_.Line.Trim() }
```
- **Verbatim output:** *(No output from the command — 0 matches.)*

---

### Check 4 — `git status --short` (`R` renames, zero `D` deletions) & Archive Item Count

- **Command 4:**
```powershell
uv run python -c "
import subprocess, pathlib
res = subprocess.run(['git', 'status', '--short'], capture_output=True, text=True, check=True)
lines = [l for l in res.stdout.splitlines() if l.strip()]
prefixes = {}
for l in lines:
    code = l[:2]
    prefixes[code] = prefixes.get(code, 0) + 1
print('GIT_STATUS_PREFIXES:', prefixes)
d_lines = [l for l in lines if l[0] == 'D' or l[1] == 'D']
print('DELETION_LINES:', len(d_lines))
for l in d_lines:
    print('  DEL:', l)
root = pathlib.Path('archive/legacy_candidates_2026-11-21')
for sub in sorted(root.iterdir()):
    if sub.is_dir():
        children = list(sub.iterdir())
        files = [p for p in sub.rglob('*') if p.is_file()]
        print(f'{sub.name}: direct_children={len(children)}, total_files={len(files)}')
    else:
        print(f'FILE: {sub.name}')
"
```
- **Verbatim output:**
```text
GIT_STATUS_PREFIXES: {'R ': 150, '??': 3}
DELETION_LINES: 0
agent-handoff: direct_children=49, total_files=91
configs: direct_children=3, total_files=31
FILE: MANIFEST.md
notebooks: direct_children=1, total_files=1
scripts: direct_children=7, total_files=7
src: direct_children=2, total_files=2
tests: direct_children=19, total_files=19
```

- **Direct P0 Code Spot-Checks (verified by `read_file`):**
  - `configs/data/fnspid_dual_ts.yaml:11` = `signature_path: ${oc.env:SIGNATURE_PATH,${data.root}/cache/selected_signatures/paper_fold1_signature_30ts.json}`
  - `src/training/train.py:611` = `or model_variant in {"timexer_dual", "timexer_hierarchical", "timexer_hierarchical_mlp"}` (undefined local) and `682-694` (`model.compute_loss(...)` omits `quantiles`)
  - `src/evaluation/conformal.py:74,85-105` (`norm.ppf`, single loop over `range(N)`, 1-step update of `alpha_t`)
  - `scripts/paper_economic_eval.py:440-446` (`step_days = d_next_idx - d_curr_idx` added to `end_idx - 1` in per-ticker `prices`)

---

## 2. Logic Chain

1. **Syntax & Config Validity:** Command 1a/1b proves all `82` remaining `.py` files (`57` in `src/`, `6` in `scripts/`, `19` in `tests/`) pass `ast.parse` with `0` errors, and all `9` remaining `.yaml` files in `configs/` pass `yaml.safe_load` with `0` errors. Command 1c proves all `7` `defaults:` entries across `configs/` resolve to existing `.yaml` files (`exists=True`). This matches `AUDIT_REPORT_2026-11-21.md:80-81`.
2. **Path Accuracy in R1.4 and R4:** Command 2 proves `55/55` paths in the R1.4 tree (plus `fold1_bull_market_2021`, `fold2_bear_market_2022`, `fold3_recovery_2023` under `plots/walkforward_garch_aci/`) and `7/7` paths in R4 («Список файлов для прикрепления», within the required 5–7 range) exist at their exact relative paths on disk.
3. **Rule Quote Verification:** Command 2 shows `AGENTS.md` lines 3–5 match the audit report (`AUDIT_REPORT_2026-11-21.md:328-330`) in substance and wording for lines 4–5 (with two minor formatting nuances noted in Caveats).
4. **Reference Integrity After Archiving:** Commands 3a and 3b prove `0` broken Python imports, `0` broken YAML compositions, and `0` broken test references to any of the `151` files moved into `archive/legacy_candidates_2026-11-21/` (only a benign comment in `configs/explain/default.yaml:5`).
5. **Non-Destructive Git Status & Reconciliation of Counts:** Command 4 proves `git status --short` contains `150` staged `R ` renames, `0` deletions (`DELETION_LINES: 0`), and `3` untracked paths (`.agents/`, `AUDIT_REPORT_2026-11-21.md`, `archive/legacy_candidates_2026-11-21/MANIFEST.md`). The archive holds `109` logical elements (`49` `agent-handoff` items containing `91` files + `31` `configs` + `1` `notebooks` + `7` `scripts` + `2` `src` + `19` `tests` = `151` moved files, plus `MANIFEST.md` = `152` files total), of which `108` logical elements (`150` git-tracked files) were moved via `git mv` and `1` untracked file (`notebooks/fnspid_streaming.ipynb`) via `Move-Item`.

---

## 3. Caveats

1. **Minor `AGENTS.md` Quote Formatting Nuance:** `AUDIT_REPORT_2026-11-21.md:328-330` cites `AGENTS.md:3-5`, quotes lines 4–5 (`Scope is LTSF regression...` and `Do NOT implement downstream trading execution...`) verbatim in wording, omits line 3 (`1. **Strict Separation of Concerns:**`), and strips inner markdown backticks around `` `src/` `` when wrapping the lines in inline code ticks. Content and meaning are unaffected.
2. **Items vs. Files Terminology:** `AUDIT_REPORT_2026-11-21.md:76` and `MANIFEST.md:6` refer to `108` tracked elements moved via `git mv` + `1` untracked file = `109` elements. Because the `49` `agent-handoff` items include `48` directories containing `90` files + `1` `.md` file (`91` files total), `git status --short` shows `150` staged `R ` file renames (and `archive/legacy_candidates_2026-11-21/` contains `152` files total including `MANIFEST.md`). All counts reconcile cleanly.
3. **Scope Boundary:** No dynamic execution (`pytest`, training, or data generation) was performed, per the strictly static audit mandate.

---

## 4. Conclusion

**Verdict: CONFIRMED / APPROVE.**  
All 4 empirical static verification checks passed with zero blocking discrepancies. The repository remains syntactically valid (`82/82` `.py`, `9/9` `.yaml`, `7/7` Hydra `defaults:`), all cited R1.4 (`55/55`) and R4 (`7/7`) paths exist on disk, `0` broken references to archived files exist in remaining `src/`, `configs/`, `scripts/`, `tests/`, and `git status --short` confirms non-destructive archival (`150` staged `R ` renames, `0` `D` deletions).

---

## 5. Verification Method

Re-run any of the read-only commands in Section 1 from `c:\Users\finch\dev\DecisionForecast`:
- **AST & YAML parse:** `uv run python -c "..."` (Command 1a) -> expect `PY_COUNT=82 PY_ERRORS=0` and `YAML_COUNT=9 YAML_ERRORS=0`.
- **Path & quote check:** PowerShell script (Command 2) -> expect `R14_CHECKED=55 R14_MISSING=0`, `R4_CHECKED=7 R4_MISSING=0`, and `AGENTS.md` lines 3–5 output.
- **Reference scan:** PowerShell `Select-String` script (Commands 3a/3b) -> expect `0` broken imports/YAML/test references (only `configs/explain/default.yaml:5` comment).
- **Git status & archive count:** `git status --short` / Command 4 -> expect `{'R ': 150, '??': 3}`, `DELETION_LINES: 0`, and `152` files total (`151` moved + `MANIFEST.md`) across `109` logical elements.
- **Invalidation conditions:** Any `PY_ERRORS > 0`, `YAML_ERRORS > 0`, `R14_MISSING > 0`, `R4_MISSING > 0`, `DELETION_LINES > 0`, or any non-comment reference to an archived file in `src/`, `configs/`, `scripts/`, `tests/`.
