# Candidate Entry Cards Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. The owner chose Codex builders and Opus reviewers.

**Goal:** Give each of the 67 numbered entries in `research/WEB_RESEARCH_CANDIDATES.md` a short status card, split the rest into plain bullets under "Details", and finish the contents list, with no fact lost.

**Architecture:** A checking script compares the rewritten file with the original pinned at commit `e56205f7`. The contents generator reads each entry's card. A pilot on the ENSO-conditioned soft-commodity allocation entry, the Month-end Treasury duration sleeve entry, the QuantEvolve-style automated strategy discovery entry and the boundary before the Parked hypotheses section is checked and reviewed before six Codex builders convert six parts in scratch copies. The parts are stitched, checked, reviewed and committed locally.

**Tech Stack:** Python 3 (`scripts/`, `tests/`), `scripts/run_tests.sh`, Codex builders (GPT-6.1 Terra), Opus reviewers, the `humanizer:humanizer` skill for prose.

**Spec:** `docs/superpowers/specs/2026-11-30-candidate-entry-cards-design.md` (approved 2026-11-30).

## Global Constraints

- Headings are byte-identical to the original; cards go only on the 67 numbered entry headings (every `### ` heading that starts with a number or a letter and number).
- Card first line grammar: `- [x| ] Status: <label>[ <date>][; <note>]`. Labels: `untriaged`, `queued`, `testing`, `resolved`, `resolved, infeasible`, `infeasible, checked`, `built, blocked on live data`, `parked`. Box ticked only for `resolved` and `resolved, infeasible`.
- Card lines Idea, Evidence, Data, Next: one line each, only from the entry's own text, only its own numerals, "none stated" where the entry gives no basis. Evidence reads "Our result: ... Paper: ..." (or one of the two).
- No bold, no dashes as connectors, no verdict-label wording in new text. Old Status lines, result passages and batch notes stay word for word under Details.
- The contents list shows a note only when it is 32 characters or fewer, except Form 144 vs. Form 4 and DeFi/tokenized-equity 24/7 arbitrage (notes from their headings). Regenerated list must equal today's list except for edits the owner has seen.
- Builders run only targeted paths through `scripts/run_tests.sh`; never bare pytest; no push, no merge; nothing leaves the repo without the owner's yes. Private account details never go in a brief.
- Pinned closed-study code stays unchanged. Reports that quote this file verbatim are not edited.

## Review Focus

- An entry whose heading names a status (resolved, infeasible, built) but whose card says untriaged: the card must follow the heading for the 14 entries of the 2026-07-16 batch.
- A nested or stray "Status:" line (the D sections, the bullet near line 2400) picked up as an entry status: no entry may take a status from outside its own card.
- A note longer than 32 characters appearing in the contents list (Bitcoin/equity shared-risk budget, Commodity basis-momentum rotation, Spot-coin tax-loss harvesting) or the DeFi/tokenized-equity 24/7 arbitrage note disappearing.
- A card line that reads better than its entry: an Evidence line without "Our result" or "Paper", a lost caveat (the Month-end Treasury duration sleeve's 5/17 halt, the ENSO-conditioned soft-commodity allocation's "price features, not climate").
- A number on a card or in Details that the original entry does not contain, or an original number missing from Details.

## File Structure

- Create `scripts/check_candidate_rewrite.py`: compares a rewritten backlog with the pinned original.
- Create `tests/test_candidate_rewrite_check.py`: tests for that script.
- Modify `scripts/candidate_contents.py`: read cards, add `queued` and `testing`, fix count order.
- Modify `tests/test_candidate_contents.py`: pin 67 IDs, boxes and counts; card lines.
- Modify `research/WEB_RESEARCH_CANDIDATES.md`: cards, Details, steps, legend.
- Modify `.claude/skills/research-prompts/SKILL.md` and `.claude/skills/research-snapshot/SKILL.md`: card upkeep.

### Task 1: Checking script

**Files:**
- Create: `scripts/check_candidate_rewrite.py`
- Test: `tests/test_candidate_rewrite_check.py`

**Interfaces:**
- Produces: `check(original: str, new: str) -> list[str]` returning problems (empty means pass); `main() -> int` with `--original-rev REV` (default `e56205f7`) and `--new PATH`; exit 1 on problems.

- [ ] **Step 1: Write failing tests** `test_flags_changed_heading`, `test_flags_missing_number_in_details`, `test_ignores_numbers_repeated_on_card`, `test_flags_number_not_in_original`, `test_flags_edited_status_line`, `test_passes_a_faithful_card_rewrite`, built from a three-line fake entry.
- [ ] **Step 2: Run** `scripts/run_tests.sh tests/test_candidate_rewrite_check.py -q`. Expect FAIL (module missing).
- [ ] **Step 3: Implement `check()`** in `scripts/check_candidate_rewrite.py`. Split both texts into entries at `### ` headings (and keep non-entry text as its own block). Per entry: headings equal; every number, date, URL, link target and code span of the original appears at least as often in the new entry's Details (text after the line `Details`, or the whole body for entries without a card); no number in the new entry (card included) that the original entry lacks; every original `Status:` paragraph and every paragraph with a link or a measured figure appears word for word. Non-entry blocks (tables, batch notes) are compared for numbers, links and code spans only. Argparse with `--help`.
- [ ] **Step 4: Run tests.** Expect PASS. `ruff check` and `ruff format` clean.
- [ ] **Step 5: Commit** `Add check script for the candidate rewrite`.

### Task 2: Contents generator reads cards

**Files:**
- Modify: `scripts/candidate_contents.py`
- Modify: `tests/test_candidate_contents.py`

**Interfaces:**
- Consumes: Task 1 nothing. Produces: `classify(head, status)` unchanged signature, now with `queued` and `testing` branches (unticked), and `parse()` that takes an entry's status from its card's first line (`- [ ] Status:` or `- [x] Status:`) when present, otherwise the existing legacy path.

- [ ] **Step 1: Write failing tests** `test_card_status_line_is_read`, `test_queued_and_testing_are_counted_unticked`, `test_count_order_is_resolved_queued_testing_untriaged_infeasible_built_parked`, `test_nested_status_is_ignored`, and `test_sixty_seven_ids_boxes_and_counts` pinning today's counts (16 resolved, 47 untriaged, 2 infeasible, 1 built, 1 parked) and the IDs.
- [ ] **Step 2: Run** the new tests. Expect FAIL.
- [ ] **Step 3: Implement** in `candidate_contents.py` the card branch, the `queued` and `testing` labels, and the count order. Keep the legacy path until Task 5 so the file still builds before cards exist.
- [ ] **Step 4: Run** `scripts/run_tests.sh tests/test_candidate_contents.py tests/scripts/test_scripts_have_help.py -q -k candidate_contents`. Expect PASS and the regenerated list unchanged (`--check` exits 0).
- [ ] **Step 5: Commit** `Contents generator: read card status, add queued and testing`.

### Task 3: Pilot conversion

**Files:**
- Modify (scratch copy only until checked): ENSO-conditioned soft-commodity allocation, Month-end Treasury duration sleeve, QuantEvolve-style automated strategy discovery and the start of the Parked hypotheses section in `research/WEB_RESEARCH_CANDIDATES.md`

**Interfaces:**
- Consumes: Task 1 `check()`, Task 2 generator. Produces: an accepted card style (the ENSO-conditioned soft-commodity allocation and Month-end Treasury duration sleeve cards) that the six builders copy.

- [ ] **Step 1: Dispatch one Codex builder** with the spec's card section, ENSO-conditioned soft-commodity allocation, Month-end Treasury duration sleeve, QuantEvolve-style automated strategy discovery and the first lines of D, and the Global Constraints. It invokes `humanizer:humanizer`, edits only a scratch copy, and returns the converted text.
- [ ] **Step 2: Run** `scripts/check_candidate_rewrite.py` on the pilot against the original. Expect no problems.
- [ ] **Step 3: Apply the pilot** to the repo file, run `python scripts/candidate_contents.py --check`. Expect exit 0 (the list matches today's).
- [ ] **Step 4: Opus reads** the pilot against the original (signs, units, negations, caveats, "Our result / Paper"). Fix and repeat until approved.
- [ ] **Step 5: Commit** `Pilot: cards for ENSO-conditioned soft-commodity allocation, Month-end Treasury duration sleeve and QuantEvolve-style automated strategy discovery`.

### Task 4: Six-way conversion

**Files:**
- Modify: the six parts split at batch and section boundaries, in the scratchpad (not the repo)

**Interfaces:**
- Consumes: the approved pilot style. Produces: six converted parts.

- [ ] **Step 1: Split** the repo file into six parts at batch boundaries; confirm `cat parts == file`.
- [ ] **Step 2: Dispatch six Codex builders**, one per part, each told: invoke `humanizer:humanizer`; follow the pilot cards as the model; add a card to every numbered heading in its part; keep every other block, table and heading in place; edit only its scratch file.
- [ ] **Step 3: Collect** the six parts; do not edit the repo yet.

### Task 5: Stitch, check, regenerate

**Files:**
- Modify: `research/WEB_RESEARCH_CANDIDATES.md`, `scripts/candidate_contents.py` (remove the legacy path)

- [ ] **Step 1: Stitch** the parts; run `scripts/check_candidate_rewrite.py`. Expect no problems; fix each reported one by hand or by sending the part back.
- [ ] **Step 2: Remove the legacy path** from `candidate_contents.py` so a missing card raises a clear error; add `test_every_numbered_entry_has_a_card_with_four_lines_and_matching_box`.
- [ ] **Step 3: Regenerate** with `python scripts/candidate_contents.py --write` and diff against today's list. Expect no difference apart from the legend and intro edits.
- [ ] **Step 4: Run** `scripts/run_tests.sh tests/test_candidate_contents.py tests/test_candidate_rewrite_check.py tests/scripts/test_scripts_have_help.py -q -k "candidate"`. Expect PASS.
- [ ] **Step 5: Commit** `Candidate backlog: cards and tidied detail for all 67 entries`.

### Task 6: Instructions, legend and skills

**Files:**
- Modify: `research/WEB_RESEARCH_CANDIDATES.md` ("How this file gets updated", "Status legend"), `.claude/skills/research-prompts/SKILL.md`, `.claude/skills/research-snapshot/SKILL.md`

- [ ] **Step 1: Rewrite** the "How this file gets updated" steps in second person, present tense, active voice (`writing-skills:google-dev-docs`), steps 5 and 6 editing the card's first line; run `de-ai` last.
- [ ] **Step 2: Update** the "Status legend" to quote the eight exact labels; no second legend.
- [ ] **Step 3: Update** the research-prompts entry template (about lines 153 to 162) to the card format and add the one-time-exception note under its "never rewrite earlier batches" rule; update research-snapshot to read status from the card and the result from Details.
- [ ] **Step 4: Run** `scripts/run_tests.sh tests/test_candidate_contents.py tests/test_runner_docs.py -q`. Expect PASS.
- [ ] **Step 5: Commit** `Candidate backlog: how-to steps, legend and skill upkeep`.

### Task 7: Review and hand-off

- [ ] **Step 1: List inbound links** to the file's headings (`grep` across the repo) and confirm every target heading is unchanged.
- [ ] **Step 2: Opus reads** every changed passage against the pinned original, plus a second reader if the owner names one. Fix and repeat until approved.
- [ ] **Step 3: Run** `scripts/run_tests.sh -q` (fast tier) once. Expect PASS.
- [ ] **Step 4: Report** to the owner with the inbound-link list. Do not push without the owner's yes.
