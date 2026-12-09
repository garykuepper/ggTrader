# Graph Claim Review Completion and Model Strategy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete the review of all 1,473 `_unverified_prior_extraction` graph claims across 357 source files, reconcile and stage verified graph updates without losing links or hyperedges, and publish synchronized graph outputs under a quota-safe, cross-vendor model strategy.

**Architecture:** Preserve the completed Task 1 frozen baseline (`7da8d89c...`), inventory (`1,473` nodes), and partition (`360` batches) in `graphify-out/claim-review/`. Replace the failed `deepseek-flash` Task 2 workflow with deterministic Python validation/reconciliation/staging/publishing tools plus a cross-vendor **Codex + Antigravity (`agy`)** execution strategy (both on the $100 subscription tier, avoiding direct Claude Pro monthly spend and OpenCode Go / OpenRouter fallback), including multimodal routing for the 4 `.png` figure batches and lossless `graphify` report/HTML regeneration.

**Tech Stack:** Python 3.12 (`.venv/bin/python` with `pytest 9.2.0` via `scripts/run_tests.sh`), Python 3.14 (`~/.local/share/uv/tools/graphifyy/bin/python` with `graphify 0.9.105` and `networkx`), JSON/JSONL. All generated review artifacts stay inside git-ignored `graphify-out/`.

**Spec:** [2026-12-07-graph-claim-review.md](2026-12-07-graph-claim-review.md) and [AGENTS.md](../../../AGENTS.md).

---

## Global Constraints

- Baseline on `2026-12-07` has `1,473` flagged nodes across `357` source files in `360` batches (`356` text batches across `.md`/`.txt`/`.rst`; `4` image batches across `.png`); frozen `baseline/graph.json` SHA-256 is `7da8d89c587bbf43437b263e72d91c0f08da93904943751ecaae6b3489270dae` (`32,794` nodes, `78,316` links, `131` hyperedges).
- Keep the production paper trader and its cron stopped; make zero broker, database, or network calls.
- Never edit `graphify-out/graph.json` or any source document during review; preserve all backups and historical pilot artifacts (`pilot-v1/` archive, `gpt-pilot-independent-review.md`, `amendments.jsonl`, `sonnet-pilot-review.json`).
- A changed or missing source pin forces `unresolved` (`source_sha256` recorded as `"missing"` or the new hash, `locator: null`); never silently review drifted content against an old pin.
- Record a specific locator (`L12-L34`, `page 3`, or figure panel/axes description for `.png` files) and verified `source_sha256` for every non-`unresolved` decision.
- Keep `2,265` unattributed nodes out of scope unless directly needed to resolve a flagged claim or incident link; never claim full-graph verification while any claim stays `unresolved` or unattributed nodes remain unreviewed.
- Run all unit tests through `scripts/run_tests.sh <targeted path>` (never bare `pytest`).
- Follow `~/docs/MODEL_STRATEGY.md` (`Last reviewed 2026-12-06`) and `AGENTS.md`: different-vendor independent reviews, stronger-model sampling on bulk batches, stronger-model verification of every report figure, Antigravity one task at a time, at most 3–4 concurrent agents, pause above system load ~6, and zero paid OpenRouter fallback without explicit owner approval.

## Roadblocks Encountered & Revisited Model Execution Strategy

### Roadblocks from the 2026-12-07 Run

1. **Judgment accuracy failure on `pi/litellm/deepseek-flash` (AA 32):** Independent `codex/gpt-6.2-sol` re-review ([gpt-pilot-independent-review.md](../../../graphify-out/claim-review/gpt-pilot-independent-review.md)) found **6/25 (24%)** original and **5/25 (20%)** amended disposition disagreements (exceeding the 15% pilot gate) plus **9/25 (36%)** / **8/25 (32%)** citation errors. Flash repeatedly dropped conditional clauses (dry-run vs order submission), labeled superseded rules/reports as `supported` instead of `historical`, mistook a regex scan output for proof of API incompatibility, and cited wrong line numbers.
2. **Prior quota exhaustion:** At the 2026-12-07 pause, Codex was at 16–17% weekly (`AHEAD OF PACE`), Antigravity Gemini at 5%, Antigravity Claude at 0%, and Claude monthly spend at 8%.
3. **OpenCode Go pace & OpenRouter fallback risk:** `~/docs/LITELLM_LANES.md` has no Go-only Flash alias without paid OpenRouter fallback, and OpenCode Go is currently **49.0% weekly (`AHEAD OF PACE`)** — running 350 batches on Flash risks exhausting Go mid-run and incurring unapproved OpenRouter charges.
4. **Multimodal `.png` batches:** Four batches (`batch-0183`..`batch-0186`, `26` claims) inspect `.png` figures (`research/audits/root-cause-2026-11-04/figures/*.png`) and require vision-capable models.
5. **Missing deterministic tooling for Tasks 2–4:** Task 1 succeeded largely because `build_inventory.py`, `make_batches.py`, and `selftest.py` enforced invariants mechanically. Task 2 relied on ad hoc per-worker checks, and Tasks 3–4 lack scripts for reconciliation, undirected multi-relation safety, scratch fixtures, and lossless `graphify` view regeneration without `cluster-only` dropping the two prompt nodes.

### Live Quota Snapshot (`agent-quota --summary`, 2026-12-08 20:17 PST)

| Pool | Binding window | % Left | Weekly % left | Pace | Resets at (UTC) | Status |
|---|---|---:|---:|---|---|---|
| Codex (personal) | Weekly | 99.0% | 99.0% | `on pace` | `2026-12-16T01:21:52Z` | **In scope ($100 sub)** — primary capacity |
| Antigravity Gemini | 5-hour | 98.8% | 99.7% | `on pace` | `2026-12-09T07:25:40Z` | **In scope ($100 sub)** — 1 task at a time |
| Antigravity Claude | 5-hour | 100.0% | 100.0% | `on pace` | — | **In scope ($100 sub)** — 1 task at a time (reviews non-Claude builds only) |
| Claude | Monthly spend | 30.8% | 39.0% | `on pace` | — | **Excluded by owner instruction** (use Codex / Antigravity only) |
| OpenCode Go | Go Weekly | 49.0% | 49.0% | `AHEAD OF PACE` | `2026-12-14T00:00:00Z` | **Excluded by owner instruction** (also risks OpenRouter fallback) |

### Revisited Model Execution Table (`sdd-routed` ready — Codex & Antigravity only)

Per owner direction (`2026-12-08`), all execution and review runs stay strictly on **Codex** and **Antigravity (`agy`)** ($100 subscription pools), excluding direct Claude (`claudeAgent`) and OpenCode Go / OpenRouter (`pi/deepseek-flash`). Per `~/docs/MODEL_STRATEGY.md`: `Plan, judgment` lists **Sonnet, Terra, Neon, Carbon**; `antigravity/claude-sonnet-5-5` counts as Anthropic and is in every Codex/Gemini builder's Reviewer row (`Terra`, `Sol`, `Neon`, `Carbon`) for non-Claude builds.

| Task | Class | Builder (runtime/model, effort, dispatch) | Pool | Reviewer (runtime/model, vendor, dispatch) | Fallback | Escalation | Basis |
|---|---|---|---|---|---|---|---|
| 0 Resume & pin check | — (deterministic) | Captain runs read-only check | — | — | — | — | Verify Task 1 artifacts and 360 pins |
| 1 Pin & inventory | everyday | **Done** (`pi/deepseek-flash`) | Go | **Done** (`claude-sonnet-5-5`) | — | — | Completed 2026-12-07; verified SHA `7da8d89c...` |
| 2A Validator & brief v2 | `everyday` | `codex/gpt-6.1-terra`, `max`, `delegate_task:codex` | Codex | `antigravity/gemini-4-neon`, `xhigh`, Google, `delegate_task:antigravity` (1 at a time) | `codex/gpt-6.2-sol` (`max`) reviewed by `antigravity/gemini-4-neon` | `antigravity/gemini-4-carbon` (`high`, 1 at a time) reviewed by `antigravity/claude-sonnet-5-5` | Deterministic Python CLI + tests on Codex; cross-vendor Neon review |
| 2B Re-pilot (10 text batches) + 4 PNG batches | `hard` (judgment + vision gate) | Text: `codex/gpt-6.1-terra`, `max`, `delegate_task:codex`; PNGs (`0183`–`0186`): `antigravity/gemini-4-neon`, `xhigh`, `delegate_task:antigravity` (1 at a time) | Codex / AGY Gemini | Text: `antigravity/gemini-4-neon`, `xhigh`, Google (100% of 25 claims); PNGs: `codex/gpt-6.2-sol`, `max`, OpenAI (100% of 26 claims) | Text: `codex/gpt-6.2-sol` (`max`) reviewed by `antigravity/gemini-4-neon`; PNGs: `antigravity/gemini-4-carbon` (`high`) reviewed by `codex/gpt-6.2-sol` | Text: `antigravity/gemini-4-carbon` (`high`, 1 at a time) reviewed by `codex/gpt-6.2-sol` or `antigravity/claude-sonnet-5-5`; PNGs: stop and ask | Re-pilot must clear `<=10%` disagreement (`<=2/25`) & `0` citation errors before 346-batch wave; Neon provides native vision |
| 2C Main wave (346 text batches, ~1,422 claims) | `everyday` / judgment-gated | `codex/gpt-6.1-terra`, `max`, `delegate_task:codex` (waves of ~10–15 batches, <=3–4 workers; escalate to `sol` if `2B` requires) | Codex | `antigravity/gemini-4-neon`, `xhigh`, Google, `delegate_task:antigravity` (1 at a time; >=20% per wave + 100% of numeric, `corrected`, `duplicate`, `unsupported`) | If Codex <40% (`AHEAD OF PACE`) or <15%: `antigravity/gemini-4-carbon`, `high` (1 at a time), reviewed by `antigravity/claude-sonnet-5-5` or `codex/gpt-6.2-sol` | Stop and ask | Keeps Codex well above 15%; independent stronger-model sampling (`Neon` 62 > `Terra` 51) per wave |
| 3 Reconcile, stage & scratch fixtures | `hard` | `codex/gpt-6.2-sol`, `max`, `delegate_task:codex` | Codex | `antigravity/gemini-4-neon`, `xhigh`, Google, `delegate_task:antigravity` (1 at a time) | `antigravity/gemini-4-carbon` (`high`, 1 at a time) reviewed by `codex/gpt-6.2-sol` | Stop and ask | Graph/hyperedge/multigraph preservation requires `strong` tier |
| 4 Verify, lossless rebuild & publish | `hard` | `codex/gpt-6.2-sol`, `max`, `delegate_task:codex` | Codex | `antigravity/gemini-4-neon`, `xhigh`, Google, `delegate_task:antigravity` (1 at a time; checks every figure in `final-report.md`) | `antigravity/gemini-4-carbon` (`high`, 1 at a time) reviewed by `codex/gpt-6.2-sol` | Stop and ask | Publication & lossless `graphify` output verification |

**Final whole-branch / final-report reviewer:** `antigravity/claude-sonnet-5-5` (`high`, Anthropic, `delegate_task:antigravity`, 1 at a time — built zero tasks across Tasks 2–4, runs on Antigravity Claude at `100.0%` left, and is in every Codex/Gemini builder's Reviewer row).
**Excluded pools:** Direct `Claude` (`claudeAgent`), `OpenCode Go` (`pi/deepseek-flash`), `Opus` (critical-only), `Astra` (backup only with separate per-use approval).
**Paid-fallback approval:** None (`$0` OpenRouter fallback).

---

## Review Focus

1. **Batch result schema, locator bounds, and pin integrity:** A worker writes a missing/duplicate `node_id`, wrong `source_sha256`, missing locator on a non-`unresolved` decision, or a line range exceeding the file's actual line count — pinned by `tests/test_validate_batch_results.py` in **Task 2A**.
2. **Conditional / historical / static-scan over-claiming:** A worker marks a conditional rule (`dry_run` exception), a superseded doc claim (`AGENTS.md` / `vbt 0.28.5`), or a regex scan heuristic as unqualified `supported` — pinned by `task2-brief-v2.md` mandatory checks, the 10-batch re-pilot gate in **Task 2B**, and 100% review of `corrected`/`duplicate`/`unsupported`/numeric rows in **Task 2C**.
3. **Multimodal `.png` figure batches:** A text-only worker guesses figure claims from filenames — pinned by explicit routing of `batch-0183`..`batch-0186` to vision-capable `antigravity/gemini-4-neon` with 100% `codex/gpt-6.2-sol` review in **Task 2B**.
4. **Undirected multi-relation collapse & hyperedge loss on `duplicate` redirects:** Redirecting a duplicate node into a target that already shares an edge with the same neighbor silently collapses distinct relations in `graph.json` — pinned by `tests/test_reconcile_and_stage.py` scratch fixtures in **Task 3**.
5. **Lossy `graphify cluster-only` node drops:** Running `graphify cluster-only` drops prompt/isolated nodes or rewrites unreviewed attributes — pinned by `verify_and_publish.py` rebuilding `GRAPH_REPORT.md`, `.graphify_analysis.json`, `.graphify_labels.json`, and `graph.html` from the exact staged graph without rewriting node/edge membership, verified by `tests/test_verify_and_publish.py` in **Task 4**.

---

## File Structure

- **Preserve untouched (Task 1 & pilot v1 history):**
  - `graphify-out/claim-review/baseline/` (`graph.json`, `manifest.json`, sidecars)
  - `graphify-out/claim-review/inventory.jsonl`, `inventory-summary.json`, `task1-selftest.md`, `task1-verification.json`
  - `graphify-out/claim-review/batches/batch-0000.json`..`batch-0359.json`, `INDEX.json`
  - `graphify-out/claim-review/gpt-pilot-independent-review.md`
  - `graphify-out/claim-review/pilot-v1/` (snapshot copy of original 10 Flash JSONLs, `amendments.jsonl`, and `sonnet-pilot-review.json` with SHA manifest before re-pilot overwrites `batches/results/batch-*.jsonl`)
- **Create:**
  - `graphify-out/claim-review/task2-brief-v2.md` — tightened review brief addressing all 5 pilot failure classes
  - `graphify-out/claim-review/tools/validate_batch_results.py` — deterministic per-batch & whole-directory JSONL validator (schema, IDs, SHA-256, locator syntax & line-count bounds)
  - `graphify-out/claim-review/tools/reconcile_decisions.py` — merges all 360 validated batch results into `decisions.jsonl` (exact 1,473 bijection, conflict rejection, disposition summary)
  - `graphify-out/claim-review/tools/stage_graph.py` — applies `decisions.jsonl` to `baseline/graph.json` into `staged/graph.json`, preserving all links/hyperedges and refusing lossy duplicate redirects
  - `graphify-out/claim-review/tools/verify_and_publish.py` — verifies baseline/ledger/staged invariants, regenerates report/analysis/labels/HTML losslessly via `graphify` Python APIs, writes `final-report.md`, backs up live `graphify-out/`, and atomically publishes & re-verifies
  - `graphify-out/claim-review/tools/tests/test_validate_batch_results.py`
  - `graphify-out/claim-review/tools/tests/test_reconcile_and_stage.py`
  - `graphify-out/claim-review/tools/tests/test_verify_and_publish.py`
- **Artifacts produced during execution:**
  - `graphify-out/claim-review/batches/results/batch-0000.jsonl`..`batch-0359.jsonl`
  - `graphify-out/claim-review/wave-reviews/wave-<NN>-review.md` (independent sampling logs + numeric checks)
  - `graphify-out/claim-review/decisions.jsonl`, `decisions-summary.json`
  - `graphify-out/claim-review/staged/` (`graph.json`, `GRAPH_REPORT.md`, `.graphify_analysis.json`, `.graphify_labels.json`, `.graphify_labels.json.sig`, `graph.html`)
  - `graphify-out/claim-review/final-report.md`
  - Published `graphify-out/{graph.json,GRAPH_REPORT.md,.graphify_analysis.json,.graphify_labels.json,.graphify_labels.json.sig,graph.html}`

---

### Task 0: Resume check and pilot-v1 preservation

**Files:**
- Inspect: `graphify-out/claim-review/baseline/manifest.json`, `graphify-out/claim-review/batches/batch-*.json`
- Create: `graphify-out/claim-review/pilot-v1/MANIFEST.json` (preserving original pilot artifacts)

**Interfaces:**
- Consumes: Task 1 `baseline/`, `inventory.jsonl`, `batches/batch-*.json`, `batches/results/*`.
- Produces: Verified pre-flight status and immutable `pilot-v1/` historical archive.

- [x] **Step 1: Verify Task 1 baseline and all 360 source pins**

Run:
```bash
/home/flynn/ggTrader/.venv/bin/python /home/flynn/ggTrader/graphify-out/claim-review/tools/verify_task1.py
```
Expected: Exit `0`, confirming `1,473` inventory nodes, `360` batches, and baseline SHA `7da8d89c587bbf43437b263e72d91c0f08da93904943751ecaae6b3489270dae`.

- [x] **Step 2: Archive original pilot-v1 outputs cleanly before re-pilot**

Copy the 10 original Flash pilot JSONLs (`batch-0094.jsonl`, `0097`, `0231`, `0238`, `0243`, `0260`, `0262`, `0286`, `0300`, `0322`), `amendments.jsonl`, and `sonnet-pilot-review.json` into `graphify-out/claim-review/pilot-v1/` and write `pilot-v1/MANIFEST.json` with their SHA-256 hashes (do not alter `gpt-pilot-independent-review.md`).

- [x] **Step 3: Check current `pilot-v1` archive completeness**

Run:
```bash
/home/flynn/ggTrader/.venv/bin/python -c "import json, pathlib; m=json.loads(pathlib.Path('graphify-out/claim-review/pilot-v1/MANIFEST.json').read_text()); assert len(m['files'])==12; print('pilot-v1 archived:', len(m['files']))"
```
Expected: `pilot-v1 archived: 12`.

---

### Task 2A: Deterministic batch-result validator and tightened brief (`task2-brief-v2.md`)

**Files:**
- Create: `graphify-out/claim-review/tools/validate_batch_results.py`
- Create: `graphify-out/claim-review/tools/tests/test_validate_batch_results.py`
- Create: `graphify-out/claim-review/task2-brief-v2.md`

**Interfaces:**
- Consumes: `graphify-out/claim-review/batches/batch-*.json`, `inventory.jsonl`, `claim_review_lib.py`.
- Produces:
  - `validate_batch_file(batch_path: Path, result_path: Path, *, max_line_checks: bool = True) -> BatchValidationResult`
  - `validate_results_dir(batches_dir: Path, results_dir: Path) -> DirectoryValidationReport`
  - CLI: `validate_batch_results.py --batches-dir ... --results-dir ... [--batch batch-0094] [--json]` (exit `0` on pass, `2` on validation failures).

- [x] **Step 1: Write the failing unit tests in `graphify-out/claim-review/tools/tests/test_validate_batch_results.py`**

```python
from pathlib import Path
import json
import hashlib

from validate_batch_results import validate_batch_file


def _write_batch_fixture(tmp_path: Path, body: str, rows: list[dict]) -> tuple[Path, Path]:
    src = tmp_path / "doc.md"
    src.write_text(body, encoding="utf-8")
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    batch = {
        "batch_id": "batch-0000",
        "source_file": "doc.md",
        "source_pin": {"resolved_path": str(src), "sha256": sha, "status": "present"},
        "source_sha256": sha,
        "node_ids": [r["node_id"] for r in rows],
    }
    bpath = tmp_path / "batch-0000.json"
    rpath = tmp_path / "batch-0000.jsonl"
    bpath.write_text(json.dumps(batch), encoding="utf-8")
    rpath.write_text("\n".join(json.dumps({**r, "source_sha256": r.get("source_sha256", sha)}) for r in rows) + "\n", encoding="utf-8")
    return bpath, rpath


def test_valid_batch_passes(tmp_path: Path) -> None:
    row = {"node_id": "n1", "disposition": "supported", "source_file": "doc.md", "locator": "L1-L2", "explanation": "Matches line 1-2.", "replacement_label": None, "replacement_node_id": None, "edge_mapping": None, "reviewer": "codex/gpt-6.1-terra", "review_model": "codex/gpt-6.1-terra"}
    bpath, rpath = _write_batch_fixture(tmp_path, "line1\nline2\nline3\n", [row])
    res = validate_batch_file(bpath, rpath)
    assert res.ok is True
    assert res.errors == []


def test_rejects_out_of_range_line_locator(tmp_path: Path) -> None:
    row = {"node_id": "n1", "disposition": "supported", "source_file": "doc.md", "locator": "L1-L99", "explanation": "Too far.", "replacement_label": None, "replacement_node_id": None, "edge_mapping": None, "reviewer": "codex/gpt-6.1-terra", "review_model": "codex/gpt-6.1-terra"}
    bpath, rpath = _write_batch_fixture(tmp_path, "line1\nline2\nline3\n", [row])
    res = validate_batch_file(bpath, rpath)
    assert res.ok is False
    assert any("line range" in e for e in res.errors)


def test_rejects_missing_or_extra_node_ids(tmp_path: Path) -> None:
    row = {"node_id": "wrong", "disposition": "unresolved", "source_file": "doc.md", "locator": None, "explanation": "Gap.", "replacement_label": None, "replacement_node_id": None, "edge_mapping": None, "reviewer": "codex/gpt-6.1-terra", "review_model": "codex/gpt-6.1-terra"}
    bpath, rpath = _write_batch_fixture(tmp_path, "line1\n", [row])
    bdata = json.loads(bpath.read_text())
    bdata["node_ids"] = ["n1"]
    bpath.write_text(json.dumps(bdata), encoding="utf-8")
    res = validate_batch_file(bpath, rpath)
    assert res.ok is False


def test_rejects_hash_mismatch_unless_marked_unresolved(tmp_path: Path) -> None:
    row = {"node_id": "n1", "disposition": "supported", "source_file": "doc.md", "locator": "L1", "explanation": "Claim.", "replacement_label": None, "replacement_node_id": None, "edge_mapping": None, "reviewer": "codex/gpt-6.1-terra", "review_model": "codex/gpt-6.1-terra"}
    bpath, rpath = _write_batch_fixture(tmp_path, "line1\n", [row])
    (tmp_path / "doc.md").write_text("changed\n", encoding="utf-8")
    assert validate_batch_file(bpath, rpath).ok is False
    new_sha = hashlib.sha256(b"changed\n").hexdigest()
    rpath.write_text(json.dumps({**row, "disposition": "unresolved", "locator": None, "source_sha256": new_sha, "explanation": "source changed/missing"}) + "\n", encoding="utf-8")
    assert validate_batch_file(bpath, rpath).ok is True


def test_accepts_panel_locator_for_png(tmp_path: Path) -> None:
    png = tmp_path / "fig.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n")
    sha = hashlib.sha256(png.read_bytes()).hexdigest()
    batch = {"batch_id": "batch-0183", "source_file": "fig.png", "source_pin": {"resolved_path": str(png), "sha256": sha, "status": "present"}, "source_sha256": sha, "node_ids": ["p1"]}
    bpath = tmp_path / "batch-0183.json"
    rpath = tmp_path / "batch-0183.jsonl"
    bpath.write_text(json.dumps(batch), encoding="utf-8")
    rpath.write_text(json.dumps({"node_id": "p1", "disposition": "supported", "source_file": "fig.png", "source_sha256": sha, "locator": "panel: top-left bar chart", "explanation": "Matches plotted bar.", "replacement_label": None, "replacement_node_id": None, "edge_mapping": None, "reviewer": "antigravity/gemini-4-neon", "review_model": "antigravity/gemini-4-neon"}) + "\n", encoding="utf-8")
    assert validate_batch_file(bpath, rpath).ok is True
```

- [x] **Step 2: Run the test to verify it fails**

Run:
```bash
/home/flynn/ggTrader/scripts/run_tests.sh graphify-out/claim-review/tools/tests/test_validate_batch_results.py -v
```
Expected: FAIL (`ModuleNotFoundError: No module named 'validate_batch_results'`).

- [x] **Step 3: Implement `validate_batch_results.py`**

Implement `validate_batch_file(...)` and `validate_results_dir(...)` reusing `claim_review_lib.py` (`read_json`, `read_jsonl`, `sha256_file`):
- Allowed dispositions: `{"supported", "corrected", "historical", "duplicate", "unsupported", "unresolved"}`.
- Verify `node_ids` in result JSONL are an exact bijection with `batch["node_ids"]`.
- Verify `source_file` matches manifest and `source_sha256` equals live disk SHA-256 (or `"missing"` if file absent); if disk SHA-256 differs from `batch["source_sha256"]` or file is missing, require every row to have `disposition == "unresolved"` and `locator is None`.
- For non-`unresolved` rows on text files (`.md`, `.txt`, `.rst`, `.py`): require `locator` matching line-number tokens (`L<n>` or `L<a>-L<b>`), parse all line integers, and assert `1 <= line <= file_line_count`.
- For `.png` files: require a non-empty descriptive `locator` string naming chart/panel/text region.
- For `corrected`: require non-empty `replacement_label` without `"[Earlier extraction; unverified]"`.
- For `duplicate`: require non-empty `replacement_node_id` and non-empty `edge_mapping` covering every incident edge/hyperedge ID in the node's `inventory.jsonl` row.
- Require non-empty `explanation`, `reviewer`, and `review_model`.

- [x] **Step 4: Run tests to verify they pass**

Run:
```bash
/home/flynn/ggTrader/scripts/run_tests.sh graphify-out/claim-review/tools/tests/test_validate_batch_results.py -v
```
Expected: PASS (`5 passed`).

- [x] **Step 5: Write `graphify-out/claim-review/task2-brief-v2.md`**

Author the revised brief adding mandatory rules from the pilot audit:
1. Check `source_sha256` first; changed/missing forces `unresolved`.
2. Preserve conditional qualifiers (`dry_run` vs live/order-submitting paths, flagged vs unguarded runs) — if the node label omits a material condition, use `corrected`.
3. Check current authority vs dated history: claims describing superseded rules (`AGENTS.md`, `MODEL_STRATEGY.md`), renamed packages (`wfo_v2` -> `ggTrader.lab.wfo`), or superseded engine plans (`vbt 0.28.5` before `1.2.0` rebuild) must be `historical` with replacement reference and date.
4. Distinguish static/regex probes from runtime API proofs (`batch-0300` rule): never claim an API incompatibility beyond what the cited file directly proves.
5. Verify every `L<start>-L<end>` against exact `nl -ba` / `read_file` line numbers and run `validate_batch_results.py --batch <id>` before replying.
6. For `.png` batches (`batch-0183`..`batch-0186`), inspect the image directly with vision, transcribe plotted values/labels verbatim, and cite panel/axis locations.

---

### Task 2B: Re-pilot gate (10 text batches on `codex/gpt-6.1-terra`) and 4 `.png` batches (`antigravity/gemini-4-neon`)

**Files:**
- Read: `graphify-out/claim-review/task2-brief-v2.md`, `graphify-out/claim-review/inventory.jsonl`, `batches/batch-{0094,0097,0231,0238,0243,0260,0262,0286,0300,0322}.json`, `batches/batch-0183..0186.json`
- Write: `graphify-out/claim-review/batches/results/batch-{0094,0097,0231,0238,0243,0260,0262,0286,0300,0322}.jsonl`, `batches/results/batch-0183..0186.jsonl`
- Create: `graphify-out/claim-review/wave-reviews/repilot-gate.md`, `graphify-out/claim-review/wave-reviews/png-batches-review.md`

**Interfaces:**
- Consumes: `task2-brief-v2.md`, `validate_batch_results.py`.
- Produces: Validated v2 pilot results (25 claims) + PNG results (26 claims) + independent review verdicts.

- [x] **Step 1: Dispatch the 10-batch text re-pilot to `codex/gpt-6.1-terra` (`max`)**

Split the 10 pilot batches (`0094`, `0097`, `0231`, `0238`, `0243`, `0260`, `0262`, `0286`, `0300`, `0322` — 25 claims) across 2 `codex/gpt-6.1-terra` (`max`) subagents using `task2-brief-v2.md`, outputting fresh `batches/results/batch-*.jsonl`.

- [x] **Step 2: Run `validate_batch_results.py` on the 10 re-pilot batches**

Run:
```bash
/home/flynn/ggTrader/.venv/bin/python graphify-out/claim-review/tools/validate_batch_results.py \
  --batches-dir graphify-out/claim-review/batches \
  --results-dir graphify-out/claim-review/batches/results \
  --batch batch-0094 batch-0097 batch-0231 batch-0238 batch-0243 batch-0260 batch-0262 batch-0286 batch-0300 batch-0322
```
Expected: Exit `0` (0 schema/hash/line-range errors).

- [x] **Step 3: Independent review of 100% of re-pilot claims by `antigravity/gemini-4-neon` (`xhigh`, 1 at a time)**

Dispatch one `antigravity/gemini-4-neon` (`xhigh`) reviewer with the 10 pinned sources, the 25 v2 results, and `gpt-pilot-independent-review.md` (after independent assessment, cross-check against Sol's 25 findings). Write verdict to `graphify-out/claim-review/wave-reviews/repilot-gate.md`.
**Gate rule:** Pass requires **<= 10% disposition disagreements (`<= 2/25`)** and **0 citation/locator errors**.
- If **PASS**: unlock Task 2C on `codex/gpt-6.1-terra`.
- If **FAIL**: stop and escalate Task 2C builder to `codex/gpt-6.2-sol` (`max`) or `antigravity/gemini-4-carbon` (`high`, 1 at a time) before running the 346 remaining batches.

- [x] **Step 4: Dispatch the 4 `.png` figure batches (`batch-0183`..`batch-0186`, 26 claims) to `antigravity/gemini-4-neon` (`xhigh`, 1 at a time)**

Run sequentially (or 1 Antigravity task at a time per Rule 5) against `research/audits/root-cause-2026-11-04/figures/{gap-vs-measured,options-at-a-glance,paper-shortfall,verdict-trust}.png`, validate with `validate_batch_results.py`, and dispatch 100% independent review to `codex/gpt-6.2-sol` (`max`) -> save to `graphify-out/claim-review/wave-reviews/png-batches-review.md`.

---

### Task 2C: Main Task 2 wave execution (346 remaining text batches, ~1,422 claims)

**Files:**
- Read: `graphify-out/claim-review/task2-brief-v2.md`, remaining `batches/batch-*.json`
- Write: `graphify-out/claim-review/batches/results/batch-*.jsonl`
- Create: `graphify-out/claim-review/wave-reviews/wave-<NN>-review.md`

**Interfaces:**
- Consumes: Remaining 346 batches not in `{pilot-10} U {png-4}`.
- Produces: Complete validated `batches/results/batch-*.jsonl` for all `360` batches (`1,473` claims).

- [x] **Step 1: Partition the 346 remaining text batches into waves (~35–45 batches per wave across 3–4 concurrent `codex/gpt-6.1-terra` workers, ~10–15 batches per worker)**

Check `agent-quota --summary` before each wave:
- Keep `Codex (personal)` above 15% (and if `AHEAD OF PACE` drops below 40%, switch new waves to `antigravity/gemini-4-carbon` `high`, 1 at a time).
- Enforce `MODEL_STRATEGY.md` Rule 5: max 3–4 concurrent agents, pause new dispatches if host load exceeds ~6.

- [x] **Step 2: Run deterministic validation after every wave**

Run:
```bash
/home/flynn/ggTrader/.venv/bin/python graphify-out/claim-review/tools/validate_batch_results.py \
  --batches-dir graphify-out/claim-review/batches \
  --results-dir graphify-out/claim-review/batches/results
```
Fix any failed batch with the builder (or mark `unresolved` if evidence is genuinely insufficient) before advancing to wave review.

- [x] **Step 3: Run independent stronger-model sampling on every wave**

Dispatch `antigravity/gemini-4-neon` (`xhigh`, 1 at a time) — or `antigravity/claude-sonnet-5-5` (`high`, 1 at a time) / `codex/gpt-6.2-sol` (`max`) if Codex was swapped to Carbon — to independently verify:
- **>= 20% of claims** in the wave, sampled across files;
- **100% of `corrected`, `duplicate`, and `unsupported` claims**;
- **100% of numeric claims** highlighted for audit reporting.
Save wave findings to `graphify-out/claim-review/wave-reviews/wave-<NN>-review.md`. Any wave exceeding `10%` disposition disagreement triggers full re-review of that wave's batches and stops further waves until resolved.

- [x] **Step 4: Verify all 360/360 batches pass `validate_batch_results.py`**

Run:
```bash
/home/flynn/ggTrader/.venv/bin/python graphify-out/claim-review/tools/validate_batch_results.py \
  --batches-dir graphify-out/claim-review/batches \
  --results-dir graphify-out/claim-review/batches/results --require-complete
```
Expected: Exit `0`, `360/360` batches valid, `1,473/1,473` unique `node_id`s present.

---

### Task 3: Reconcile decisions, stage candidate graph, and verify scratch fixtures

**Files:**
- Create: `graphify-out/claim-review/tools/reconcile_decisions.py`
- Create: `graphify-out/claim-review/tools/stage_graph.py`
- Create: `graphify-out/claim-review/tools/tests/test_reconcile_and_stage.py`
- Output: `graphify-out/claim-review/decisions.jsonl`, `decisions-summary.json`, `staged/graph.json`, `staged/redirect-map.json`

**Interfaces:**
- `reconcile_decisions(batches_dir: Path, results_dir: Path, inventory_path: Path, out_jsonl: Path, out_summary: Path) -> dict[str, Any]`
- `stage_graph(baseline_graph_path: Path, decisions_path: Path, out_graph_path: Path, out_redirect_map_path: Path) -> dict[str, Any]`

- [x] **Step 1: Write failing tests in `graphify-out/claim-review/tools/tests/test_reconcile_and_stage.py`**

Cover all 5 required scratch-fixture scenarios from the spec plus bijection invariants:
1. `test_supported_claim_clears_flag_and_attaches_locator`: clears `_unverified_prior_extraction` and sets `source_location` + `source_sha256` without touching unflagged nodes.
2. `test_changed_source_stays_flagged_unresolved`: keeps `_unverified_prior_extraction: true` and appends visible `review_disposition: "unresolved"` + explanation.
3. `test_historical_rule_clears_unverified_and_preserves_dated_label`: retains dated context (`historical_authority: true` / `review_disposition: "historical"`).
4. `test_duplicate_redirect_refuses_when_collapsing_distinct_relations`: when node `A` (`duplicate` -> `B`) and `B` both link to `C` with different `relation` values in an undirected graph (`multigraph: false`), refuses redirect and downgrades `A` to `unresolved` with explanation instead of collapsing distinct relations.
5. `test_duplicate_redirect_preserves_hyperedges_when_safe`: rewrites `A` -> `B` in `links` and `hyperedges` cleanly and records `redirect-map.json` when no relation collision exists.
6. `test_reconcile_rejects_missing_or_duplicate_ids`: raises `ClaimReviewError` if count != inventory count or any ID repeats.

- [x] **Step 2: Run tests to verify they fail**

Run:
```bash
/home/flynn/ggTrader/scripts/run_tests.sh graphify-out/claim-review/tools/tests/test_reconcile_and_stage.py -v
```
Expected: FAIL (`ModuleNotFoundError`).

- [x] **Step 3: Implement `reconcile_decisions.py` and `stage_graph.py`**

Implement both modules preserving all untouched attributes, links, and hyperedges from `baseline/graph.json`. Never delete `unsupported` or `unresolved` nodes; keep `_unverified_prior_extraction: true` and attach `review_disposition`, `review_explanation`, `review_source_sha256`, `reviewer`, `review_model`.

- [x] **Step 4: Run tests to verify they pass**

Run:
```bash
/home/flynn/ggTrader/scripts/run_tests.sh graphify-out/claim-review/tools/tests/test_reconcile_and_stage.py -v
```
Expected: PASS (`6 passed`).

- [x] **Step 5: Run reconciliation and staging on the real `1,473`-node inventory**

Run:
```bash
/home/flynn/ggTrader/.venv/bin/python graphify-out/claim-review/tools/reconcile_decisions.py \
  --batches-dir graphify-out/claim-review/batches \
  --results-dir graphify-out/claim-review/batches/results \
  --inventory graphify-out/claim-review/inventory.jsonl \
  --out-jsonl graphify-out/claim-review/decisions.jsonl \
  --out-summary graphify-out/claim-review/decisions-summary.json && \
/home/flynn/ggTrader/.venv/bin/python graphify-out/claim-review/tools/stage_graph.py \
  --baseline-graph graphify-out/claim-review/baseline/graph.json \
  --decisions graphify-out/claim-review/decisions.jsonl \
  --out-graph graphify-out/claim-review/staged/graph.json \
  --out-redirect-map graphify-out/claim-review/staged/redirect-map.json
```
Expected: `decisions.jsonl` has exactly `1,473` rows summing to `1,473`, `staged/graph.json` has `0` dangling links or hyperedge refs.

---

### Task 4: Integrity verification, lossless view rebuild, final report, and atomic publication

**Files:**
- Create: `graphify-out/claim-review/tools/verify_and_publish.py`
- Create: `graphify-out/claim-review/tools/tests/test_verify_and_publish.py`
- Output: `graphify-out/claim-review/staged/{GRAPH_REPORT.md,.graphify_analysis.json,.graphify_labels.json,.graphify_labels.json.sig,graph.html}`, `graphify-out/claim-review/final-report.md`, and published `graphify-out/*`

**Interfaces:**
- `verify_staged(baseline_dir: Path, decisions_path: Path, staged_graph_path: Path, redirect_map_path: Path) -> VerificationReport`
- `rebuild_views_lossless(staged_graph_path: Path, baseline_dir: Path, staged_dir: Path) -> dict[str, Any]`
- `publish_staged(staged_dir: Path, live_out_dir: Path, backup_dir: Path) -> dict[str, str]`

- [x] **Step 1: Write failing tests in `graphify-out/claim-review/tools/tests/test_verify_and_publish.py`**

Test:
1. `test_verify_blocks_when_source_pin_drifted`: modifies a fixture source file on disk -> `verify_staged` raises `VerificationError`.
2. `test_verify_blocks_unexplained_missing_edge`: drops a link from staged graph without redirect-map entry -> `verify_staged` raises `VerificationError`.
3. `test_lossless_rebuild_preserves_isolated_and_prompt_nodes`: builds a mini graph with isolated prompt nodes (the exact `cluster-only` hazard), runs `rebuild_views_lossless`, and asserts `staged/graph.json` node IDs and edge count are 100% identical before and after report/analysis/HTML generation.
4. `test_publish_creates_backup_and_verifies_live_hashes`: publishes staged files into a temp `graphify-out/`, verifies backup exists and SHA-256 matches staged files byte for byte.

- [x] **Step 2: Run tests to verify they fail**

Run:
```bash
/home/flynn/ggTrader/scripts/run_tests.sh graphify-out/claim-review/tools/tests/test_verify_and_publish.py -v
```
Expected: FAIL (`ModuleNotFoundError`).

- [x] **Step 3: Implement `verify_and_publish.py`**

Key design for `rebuild_views_lossless(...)` (avoiding `graphify cluster-only`'s node-drop hazard):
- Do **not** shell out to `graphify cluster-only` to overwrite `staged/graph.json`.
- Load `staged/graph.json` read-only with `graphify.build.build_from_json` (using `/home/flynn/.local/share/uv/tools/graphifyy/bin/python` subprocess or direct import when run under that venv), extract `communities` directly from the existing node `"community"` attributes in `staged/graph.json` (remapping only redirected nodes if needed), copy/update `.graphify_labels.json` & `.graphify_labels.json.sig` via `graphify.cluster.community_member_sigs`, compute `score_all`, `god_nodes`, `surprising_connections`, `suggest_questions`, call `graphify.report.generate(...)` (preserving `built_at_commit` and reporting unknown extraction token usage as unknown), write `.graphify_analysis.json` and `GRAPH_REPORT.md`, and call `graphify.export.to_html(..., node_limit=...)` to generate `staged/graph.html`.
- Assert `staged/graph.json` SHA-256 is unchanged after view generation.
- Generate `graphify-out/claim-review/final-report.md` including Task 1 `task1-selftest.md` command outputs, baseline/staged hashes, disposition counts, still-flagged count and examples, link/hyperedge accounting, wave sampling coverage, reviewer/model limitations, unattributed-node scope (`2,265` nodes out of scope), and all backup paths.

- [x] **Step 4: Run tests to verify they pass**

Run:
```bash
/home/flynn/ggTrader/scripts/run_tests.sh graphify-out/claim-review/tools/tests/test_verify_and_publish.py -v
```
Expected: PASS (`4 passed`).

- [x] **Step 5: Run staged verification, lossless view rebuild, and `final-report.md` generation**

Run:
```bash
/home/flynn/.local/share/uv/tools/graphifyy/bin/python graphify-out/claim-review/tools/verify_and_publish.py \
  --mode stage-only \
  --claim-review-dir graphify-out/claim-review \
  --out-dir graphify-out
```
Have `antigravity/gemini-4-neon` (`xhigh`, Task 4 reviewer, stronger-model check on every figure) and `antigravity/claude-sonnet-5-5` (`high`, final whole-branch reviewer, Anthropic built zero tasks) verify every figure in `final-report.md` against `inventory.jsonl`, `decisions-summary.json`, `staged/graph.json`, and `wave-reviews/*.md` before publishing.

- [x] **Step 6: Publish atomically with dated backup and re-verify live `graphify-out/`**

Run:
```bash
/home/flynn/.local/share/uv/tools/graphifyy/bin/python graphify-out/claim-review/tools/verify_and_publish.py \
  --mode publish \
  --claim-review-dir graphify-out/claim-review \
  --out-dir graphify-out
```
Expected: Dated backup created under `graphify-out/claim-review-publish-backup-<timestamp>/`, all 6 published artifacts (`graph.json`, `GRAPH_REPORT.md`, `.graphify_analysis.json`, `.graphify_labels.json`, `.graphify_labels.json.sig`, `graph.html`) match `staged/` SHA-256 byte for byte, and `graphify check-update .` / node-and-edge validation reports zero dangling links.
