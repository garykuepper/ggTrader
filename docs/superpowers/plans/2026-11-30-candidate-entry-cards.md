# Candidate Entry Cards Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to run this plan task by task. The owner chose Codex builders and Opus reviewers. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Give each of the 67 numbered entries in `research/WEB_RESEARCH_CANDIDATES.md` a short status card, split the rest into plain bullets under "Details", and finish the contents list. The rewrite is lossless.

**Spec:** `docs/superpowers/specs/2026-11-30-candidate-entry-cards-design.md` (approved 2026-11-30). The spec's "The card" section is the one source for the card grammar, the eight status labels and the card-line rules. This plan points to it and does not restate it.

**Architecture:** A checking script compares the rewritten file with the original pinned at commit `e56205f7`. The contents generator reads each entry's card. A pilot is checked and reviewed before six Codex builders convert six parts in scratch copies. The parts are stitched, checked, reviewed and committed locally.

## Lossless

Lossless is the leading word for this plan. After the rewrite every heading, number, date, link, caveat, warning, status line and result passage of the original is still present, and no result reads stronger or weaker than before. When a tidier sentence would drop a fact, the fact wins. The checking script tests this mechanically and the reviewers test it by reading.

## Builder brief

Each builder gets this section plus its task. It is the single place for builder rules.

- Invoke `humanizer:humanizer` first and write in file mode: plain bullets, commas, colons and periods, each technical term defined where it first appears.
- Work in your scratch file. The repo file changes only in the tasks that say so.
- Add a card to each numbered entry heading in your part, following the spec's "The card" section and the pilot cards as the model. Leave every other heading, table, batch note and group heading where it is.
- Copy each Status line and each result passage word for word into Details.
- Write each card line from the entry's own text and its own numerals; write "none stated" where the entry gives no basis.
- Run tests only through `scripts/run_tests.sh`, on the paths your task names. Commit locally. The owner approves any push.

## Review focus

Reviewers and the checking script look hardest at these five places:

- The 14 entries of the 2026-07-16 batch: the card follows the status in the heading.
- Status lines outside an entry (the Parked hypotheses sections and the bullet near line 2400): no entry takes its status from them.
- Contents notes: Bitcoin/equity shared-risk budget, Commodity basis-momentum rotation and Spot-coin tax-loss harvesting show no note; DeFi/tokenized-equity 24/7 arbitrage keeps its note.
- Evidence lines: each says "Our result" or "Paper" and keeps the caveat that changes its meaning (the Month-end Treasury duration sleeve's halt at winner stability 5/17; the ENSO-conditioned soft-commodity allocation's "price features, not climate").
- Numbers: every number on a card appears in its entry; every original number appears in Details.

## File structure

- Create `scripts/check_candidate_rewrite.py` and `tests/test_candidate_rewrite_check.py`: compare a rewritten backlog with the pinned original.
- Modify `scripts/candidate_contents.py` and `tests/test_candidate_contents.py`: read cards, add `queued` and `testing`, fix the count order.
- Modify `research/WEB_RESEARCH_CANDIDATES.md`: cards, Details, how-to steps, legend.
- Modify `.claude/skills/research-prompts/SKILL.md` and `.claude/skills/research-snapshot/SKILL.md`: card upkeep.

### Task 1: Checking script

**Files:** create `scripts/check_candidate_rewrite.py`; test `tests/test_candidate_rewrite_check.py`.

**Produces:** `check(original: str, new: str) -> list[str]` returns the problems found (empty means pass). `main() -> int` takes `--original-rev REV` (default `e56205f7`) and `--new PATH`, and exits 1 when there are problems.

- [ ] **Step 1: Write failing tests** `test_flags_changed_heading`, `test_flags_missing_number_in_details`, `test_ignores_numbers_repeated_on_card`, `test_flags_number_not_in_original`, `test_flags_edited_status_line`, `test_passes_a_faithful_card_rewrite`, built from a three-line fake entry. Run `scripts/run_tests.sh tests/test_candidate_rewrite_check.py -q` and see them fail.
- [ ] **Step 2: Implement `check()`.** Split both texts at `### ` headings, keeping non-entry text as its own block. Per entry, the headings are equal; every number, date, URL, link target and code span of the original appears at least as often in the new Details (the text after the line `Details`, or the whole body when there is no card); no number in the new entry, card included, is missing from the original entry; every original `Status:` paragraph and every paragraph holding a link or a measured figure appears word for word. Non-entry blocks are compared for numbers, links and code spans.
- [ ] **Step 3: Run the tests and `ruff check` and `ruff format`.**
- [ ] **Step 4: Commit** `Add check script for the candidate rewrite`.

**Done when:** all six tests pass, `--help` works, and the script returns no problems when run on the unchanged file against itself.

### Task 2: Contents generator reads cards

**Files:** modify `scripts/candidate_contents.py` and `tests/test_candidate_contents.py`.

**Produces:** `classify(head, status)` keeps its signature and gains `queued` and `testing` branches (unticked). `parse()` takes an entry's status from its card's first line (`- [ ] Status:` or `- [x] Status:`) when it exists and uses the existing path otherwise.

- [ ] **Step 1: Write failing tests** `test_card_status_line_is_read`, `test_queued_and_testing_are_counted_unticked`, `test_count_order_is_resolved_queued_testing_untriaged_infeasible_built_parked`, `test_nested_status_is_ignored`, `test_sixty_seven_ids_boxes_and_counts` (16 resolved, 47 untriaged, 2 infeasible, 1 built, 1 parked, plus the IDs). See them fail.
- [ ] **Step 2: Implement** the card branch, the two labels and the count order; keep the existing path until Task 5.
- [ ] **Step 3: Run** `scripts/run_tests.sh tests/test_candidate_contents.py tests/scripts/test_scripts_have_help.py -q -k candidate_contents` and `python scripts/candidate_contents.py --check`.
- [ ] **Step 4: Commit** `Contents generator: read card status, add queued and testing`.

**Done when:** the tests pass and `--check` exits 0, which means today's list regenerates unchanged.

### Task 3: Pilot conversion

**Files:** a scratch copy of the ENSO-conditioned soft-commodity allocation entry, the Month-end Treasury duration sleeve entry, the QuantEvolve-style automated strategy discovery entry and the start of the Parked hypotheses section. The repo file changes after the checks pass.

**Produces:** the accepted card style that the six builders copy.

- [ ] **Step 1: Dispatch one Codex builder** with the Builder brief, the spec's "The card" section and the four places. It returns the converted text.
- [ ] **Step 2: Run** `scripts/check_candidate_rewrite.py` on the pilot against the original and fix every problem it reports.
- [ ] **Step 3: Apply the pilot** to the repo file and run `python scripts/candidate_contents.py --check`.
- [ ] **Step 4: Opus reads** the pilot against the original for signs, units, negations and caveats, and checks the "Our result" and "Paper" lines. Repeat until it approves.
- [ ] **Step 5: Commit** `Pilot: cards for three entries and the parked-hypotheses boundary`.

**Done when:** the checking script reports no problems, `--check` exits 0, and Opus approves in writing.

### Task 4: Six-way conversion

**Files:** six parts of the file in the scratchpad; the repo stays as it is.

- [ ] **Step 1: Split** the repo file into six parts at batch boundaries and confirm the parts joined equal the file.
- [ ] **Step 2: Dispatch six Codex builders**, one per part, each with the Builder brief and the pilot cards as the model.
- [ ] **Step 3: Collect** the six parts.

**Done when:** every part has a card on each of its numbered entries.

### Task 5: Stitch, check and regenerate

**Files:** modify `research/WEB_RESEARCH_CANDIDATES.md` and `scripts/candidate_contents.py`.

- [ ] **Step 1: Stitch** the parts and run `scripts/check_candidate_rewrite.py`. Send each problem back to its part or fix it by hand until the list is empty.
- [ ] **Step 2: Remove the existing path** from `candidate_contents.py` so a missing card raises a clear error. Add `test_every_numbered_entry_has_a_card_with_four_lines_and_matching_box`.
- [ ] **Step 3: Regenerate** with `python scripts/candidate_contents.py --write` and compare with today's list.
- [ ] **Step 4: Run** `scripts/run_tests.sh tests/test_candidate_contents.py tests/test_candidate_rewrite_check.py tests/scripts/test_scripts_have_help.py -q -k candidate`.
- [ ] **Step 5: Commit** `Candidate backlog: cards and tidied detail for all 67 entries`.

**Done when:** the checking script reports no problems, the regenerated list matches today's line for line, and the tests pass.

### Task 6: Instructions, legend and skills

**Files:** modify the "How this file gets updated" and "Status legend" sections of `research/WEB_RESEARCH_CANDIDATES.md`, `.claude/skills/research-prompts/SKILL.md` and `.claude/skills/research-snapshot/SKILL.md`.

- [ ] **Step 1: Rewrite** the how-to steps in second person, present tense and active voice (`writing-skills:google-dev-docs`), with the steps that mark a candidate queued and then resolved editing the card's first line. Run `de-ai` last.
- [ ] **Step 2: Quote the eight exact labels** in the existing "Status legend" section and add no second legend.
- [ ] **Step 3: Update** the research-prompts entry template (about lines 153 to 162) to the card format and add the one-time exception under its rule about earlier batches. Update research-snapshot to read status from the card and the result from Details.
- [ ] **Step 4: Run** `scripts/run_tests.sh tests/test_candidate_contents.py tests/test_runner_docs.py -q`.
- [ ] **Step 5: Commit** `Candidate backlog: how-to steps, legend and skill upkeep`.

**Done when:** the tests pass and the template, the how-to and the legend all show the same card format.

### Task 7: Review and hand-off

- [ ] **Step 1: List inbound links** to the file's headings with `grep` across the repo and confirm each target heading is unchanged.
- [ ] **Step 2: Opus reads** every changed passage against the pinned original. Add a second reader if the owner names one. Repeat until each approves.
- [ ] **Step 3: Run** `scripts/run_tests.sh -q` (fast tier) once.
- [ ] **Step 4: Report** to the owner with the inbound-link list and wait for the owner's yes before any push.

**Done when:** every reviewer has approved in writing, the fast tier passes, and the owner has the report.
