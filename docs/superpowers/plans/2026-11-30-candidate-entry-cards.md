# Candidate Entry Cards Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to run this plan task by task. The owner chose Codex builders and Opus reviewers. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Give each of the 67 numbered entries in `research/WEB_RESEARCH_CANDIDATES.md` a short status card that links to its own file under `research/candidates/`, move the rest of each entry into that file as plain bullets under "Details", and finish the contents list. The rewrite is lossless. (Amended 2026-11-30 at the owner's request: one file per idea.)

**Spec:** `docs/superpowers/specs/2026-11-30-candidate-entry-cards-design.md` (approved 2026-11-30). The spec's "The card" section is the one source for the card grammar, the eight status labels and the card-line rules. This plan points to it and does not restate it.

**Architecture:** A checking script compares the rewritten main file and the idea files with the original pinned at commit `e56205f7`. The contents generator reads each entry's card. A pilot is checked and reviewed before six Codex builders convert six parts in scratch copies. The parts are stitched, checked, reviewed and committed locally.

## Lossless

Lossless is the leading word for this plan. After the rewrite every heading, number, date, link, caveat, warning, status line and result passage of the original is still present, and no result reads stronger or weaker than before. When a tidier sentence would drop a fact, the fact wins. The checking script tests this mechanically and the reviewers test it by reading.

## Builder brief

Each builder gets this section plus its task. It is the single place for builder rules.

- Apply the humanizer rules and write plain bullets, commas, colons and periods, each technical term defined where it first appears. Codex has no access to the Claude skill, so the orchestrator pastes the condensed rules (no dashes as connectors, no bold, no staged contrasts or closers, no inflated or sales wording, no -ing riders, is, are and has) into every Codex brief; Claude reviewers check for leftover tells.
- Work in your scratch file. The repo file changes only in the tasks that say so.
- Add a card to each numbered entry heading in your part and write one idea file per entry in your scratch folder, following the spec's "The card" section and the pilot as the model. The main file keeps each heading and its card; the idea file holds the Details and the original Status line. Leave every other heading, table, batch note and group heading in the main file.
- Copy each Status line word for word into the idea file's "Original status" and each result passage into its Details.
- Name each file with `idea_file_name(heading)` from `scripts/candidate_contents.py` and write the back link with `make_slug()` from the same script; never build either by hand.
- Rewrite every relative link you move into an idea file: a link relative to `research/` gets `../` in front, and a same-file `#` link becomes `../WEB_RESEARCH_CANDIDATES.md#...`.
- Write each card line from the entry's own text and its own numerals; write "none stated" where the entry gives no basis.
- Run tests only through `scripts/run_tests.sh`, on the paths your task names. Commit locally. The owner approves any push.

## Style rules from the pilot

Every builder brief includes these ten rules, learned from the pilot review.

1. Each result or Status passage appears word for word exactly once per idea file. If the entry has a Status line, that copy is "Original status". Otherwise it goes in a "Result as recorded:" bullet. No definitions or parentheses go inside it. "Result as recorded" is only for a result or status passage; a description of the idea, its sources or its data is split into labelled bullets (Mechanism, Sources, Data) even when it sits next to the result.
2. Definitions go only in a "Terms:" bullet right after the passage, or in their own sentence. Never inside a list, a quote or a figure.
3. Fixed definitions: Sharpe is return relative to volatility; OOS is out of sample; WFO is walk-forward optimization; WFE is walk-forward efficiency; MaxDD is maximum drawdown, the largest peak-to-trough loss; bp is basis point, 0.01%.
4. The Evidence line always has both parts, in this order: "Our result: ... or none stated" first, then "Paper (author, year): ... or none stated".
5. Every failed gate, regime halt and floor named in the entry appears in Our result, with its number.
6. Every caveat that limits who a result applies to (size, sample, proxy) stays in the Paper part.
7. Replace each "above" or "below" that pointed into the main file with a `../WEB_RESEARCH_CANDIDATES.md#anchor` link.
8. Every multi-sentence note, dated or not, gets one top-level bullet for its claim and indented sub-bullets for its caveats. A sentence that points to "those", "these" or "above" stays in the same group as what it points to. No bullet starts with "This", "That", "It" or "Its": name the actual subject, and do not swap in a generic noun such as "The finding" when that changes who or what the sentence is about.
9. Spell out slashes and shorthand ("1-3mo", "bps/mo", "long/short", "names"). Every unlabelled opening sentence gets "Mechanism:".
10. Model files: copy the ENSO-conditioned soft-commodity allocation idea file for the label layout, the Month-end Treasury duration sleeve card for Evidence, and the Hard-to-borrow "Result as recorded" bullet.

11. Rule 2 relaxed: a short definition inside an ordinary sentence is allowed. It stays banned inside a protected result or Status passage, a figure list and a quotation.
12. A definition must come from the entry or one of its links. If it does not, cite the source in the same bullet or leave the term undefined.
13. Rule 7 does not apply inside a protected passage that must stay word for word. If its "above" or "below" no longer points anywhere true, add a link in the Terms bullet that follows.
14. Keep qualifiers that record a check ("is real but narrower than often summarized"); do not drop them when tidying.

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
- Create 67 files under `research/candidates/`, one per numbered entry, named for the entry's title.
- Modify `research/WEB_RESEARCH_CANDIDATES.md`: cards, Details, how-to steps, legend.
- Modify `.claude/skills/research-prompts/SKILL.md` and `.claude/skills/research-snapshot/SKILL.md`: card upkeep.

### Task 1: Checking script

**Files:** create `scripts/check_candidate_rewrite.py`; test `tests/test_candidate_rewrite_check.py`.

**Produces:** `check(original: str, new: str) -> list[str]` returns the problems found (empty means pass). `main() -> int` takes `--original-rev REV` (default `e56205f7`) and `--new PATH`, and exits 1 when there are problems.

- [ ] **Step 1: Write failing tests**, built from small fake files with repeated headings: `test_flags_changed_heading`, `test_flags_missing_number_in_details`, `test_ignores_numbers_repeated_on_card`, `test_flags_number_not_in_original`, `test_flags_edited_status_line`, `test_flags_number_moved_between_same_title_entries`, `test_flags_swapped_table_cells`, `test_flags_duplicated_group_heading`, `test_flags_changed_stray_batch_status_bullet`, `test_flags_dropped_negation_with_numbers_intact`, `test_passes_a_faithful_card_rewrite`. Run `scripts/run_tests.sh tests/test_candidate_rewrite_check.py -q` and see them fail.
- [ ] **Step 2: Implement `check()`.** Split both texts at every heading level (`#`, `##`, `###`), so a Parked hypotheses section is never attached to the entry before it. Match blocks in order by batch and by occurrence of the heading, and match numbered entries by their ID, so a repeated group heading or a repeated title cannot absorb another block's facts. Per entry, the headings are equal; every number, date, URL, link target and code span of the original appears at least as often in the new Details (the text after the line `Details`, or the whole body when there is no card); no number in the new entry, card included, is missing from the original entry; every protected passage appears word for word after whitespace is normalized. A protected passage is the text of each `Status:` line up to the next blank line or the next old run-in label (`Evidence status:`, `Mechanism.`, and so on, because the labeled passages run together without blank lines), the result paragraph of a resolved entry, the introduction paragraphs of each dated batch, and each table row. Before comparing, the script strips bold markers, leading list markers and the difference between `Label.` and `Label:`. Other prose is checked by number, link and code-span counts and by a per-entry count of negation words (not, no, nothing, never, without, n't, none) that must not fall, so the humanizer pass and the bullet split stay allowed. Within an entry or a table row, each signed figure, date, link and code span must stay in its own entry or row. Non-entry blocks are compared for numbers, links and code spans.
- [ ] **Step 3: Run the tests and `ruff check` and `ruff format`.**
- [ ] **Step 4: Commit** `Add check script for the candidate rewrite`.

**Done when:** all eleven tests pass, `--help` works, and the script returns no problems when run on the unchanged file against itself. Both reviewers also read the remaining prose caveats and the accuracy of the new cards, which a count cannot settle.

### Task 2: Contents generator reads cards

**Files:** modify `scripts/candidate_contents.py` and `tests/test_candidate_contents.py`.

**Produces:** `classify(head, status)` keeps its signature and gains `queued` and `testing` branches (unticked). `parse()` takes an entry's status from its card's first line (`- [ ] Status:` or `- [x] Status:`) when it exists and uses the existing path otherwise.

- [ ] **Step 1: Write failing tests** `test_all_eight_labels_and_boxes`, `test_heading_note_exceptions_for_form_144_and_defi_arbitrage`, `test_long_notes_stay_hidden`, `test_card_status_line_is_read`, `test_queued_and_testing_are_counted_unticked`, `test_count_order_is_resolved_queued_testing_untriaged_infeasible_built_parked`, `test_nested_status_is_ignored`, `test_sixty_seven_ids_boxes_and_counts` (16 resolved, 47 untriaged, 2 infeasible, 1 built, 1 parked, plus the IDs). See them fail.
- [ ] **Step 2: Implement** the card branch (`parse()` keeps the checkbox and the card's own label, note and date; `classify()` uses them ahead of the heading), the two labels and the count order. Keep the existing path for cardless entries through the pilot.
- [ ] **Step 3: Run** `scripts/run_tests.sh tests/test_candidate_contents.py tests/scripts/test_scripts_have_help.py -q -k candidate_contents` and `python scripts/candidate_contents.py --check`.
- [ ] **Step 4: Commit** `Contents generator: read card status, add queued and testing`.

**Done when:** the tests pass and `--check` exits 0. A new test also compares the generated block with the list pinned at `e56205f7`, so the check does not depend on the same `build()` that wrote the file.

### Task 2b: Checker and generator tests for idea files

**Files:** modify `scripts/check_candidate_rewrite.py` and `tests/test_candidate_rewrite_check.py`; modify `tests/test_candidate_contents.py`.

**Produces:** `idea_file_name(heading: str) -> str` in `scripts/candidate_contents.py`; `check(original, new, details=None)` where `details` maps an entry's code (for example `A17`, or `1` for the July batch) to the text of its idea file; the "Details" side of every comparison then reads the idea file, and the card side reads the main file. `main()` gains `--details-dir PATH`. New contents tests: every card has one `Full entry:` link to a file that exists in `research/candidates/`; every file in that folder is linked from exactly one card; file names are the lower-case hyphenated title with `-2`, `-3` for repeats and contain no entry code.

- [ ] **Step 1: Write failing tests** for the new behaviour: a number present only in the idea file passes; a number missing from the idea file fails; a card-only main body with the whole entry in the idea file passes the negation and protected-passage checks; a relative link rewritten with `../` compares equal after resolving to a repository path, and an unrewritten broken link fails; every relative link in an idea file points to an existing file; a missing or doubly linked file fails; every back link resolves to a real heading in the main file; `idea_file_name` gives the documented names for headings with a status tail, parentheses, slashes and quotes, and `-2` for a repeated name (tested with a fake file). See them fail.
- [ ] **Step 2: Implement** the `details` parameter and `--details-dir`, the link and name checks and `idea_file_name`. The checker never runs its heading splitter over an idea file; the `Details` line split applies only when `details` is None. The idea file's title line, back link and the card's `Full entry:` line are excluded from the no-new-number check, which also runs on the idea file.
- [ ] **Step 3: Run** `scripts/run_tests.sh tests/test_candidate_rewrite_check.py tests/test_candidate_contents.py -q`.
- [ ] **Step 4: Commit** `Checker and contents tests: read idea files`.

**Done when:** the new tests pass and the unchanged file (no cards, no files) still checks clean.

### Task 3: Pilot conversion

**Files:** a full scratch copy of the whole file plus a scratch `research/candidates/` folder, in which the builder converts the ENSO-conditioned soft-commodity allocation entry, the Month-end Treasury duration sleeve entry, the QuantEvolve-style automated strategy discovery entry and the start of the Parked hypotheses section, and writes the three idea files, so both whole-file checks can run. The repo file and the three idea files are added after the checks pass.

**Produces:** the accepted card style that the six builders copy.

- [ ] **Step 1: Dispatch one Codex builder** with the Builder brief, the spec's "The card" section and the four places, plus the Analyst estimate-revision momentum entry, whose body holds relative links to `stock-signals/feasibility/` files, so the `../` link rewrite is proven before the six-way split. It returns the converted text and the idea files.
- [ ] **Step 2: Run** `scripts/check_candidate_rewrite.py` on the pilot against the original and fix every problem it reports.
- [ ] **Step 3: Apply the pilot** to the repo file and run `python scripts/candidate_contents.py --check`.
- [ ] **Step 4: Opus reads** the pilot against the original for signs, units, negations and caveats, and checks the "Our result" and "Paper" lines. Repeat until it approves.
- [ ] **Step 5: Commit** `Pilot: cards for three entries and the parked-hypotheses boundary`.

**Done when:** the checking script reports no problems, `--check` exits 0, and Opus accepts in writing the Treasury halt, the ENSO caveat and the parked boundary. The approved pilot stays in place for Tasks 4 and 5.

### Task 4: Six-way conversion

**Files:** six parts of the file in the scratchpad; the repo stays as it is.

- [ ] **Step 1: Split** the repo file into six ordered, non-overlapping parts at batch boundaries, record the line boundaries in the scratchpad, and prove that joining the parts reproduces the file byte for byte with LF line endings.
- [ ] **Step 2: Dispatch six Codex builders**, one per part, each with the Builder brief and the pilot cards and files as the model. Each writes its part's idea files in its own scratch folder.
- [ ] **Step 3: Collect** the six parts and six scratch folders. Only the orchestrator stitches, copies the 67 idea files into `research/candidates/` and commits.

**Done when:** every part has a card on each of its numbered entries, one idea file per entry, and its recorded boundaries still match.

### Task 5: Stitch, check and regenerate

**Files:** modify `research/WEB_RESEARCH_CANDIDATES.md` and `scripts/candidate_contents.py`.

- [ ] **Step 1: Stitch** the parts, copy the idea files into `research/candidates/`, and run `scripts/check_candidate_rewrite.py --details-dir research/candidates`. Send each problem back to its part or fix it by hand until the list is empty.
- [ ] **Step 2: Remove the existing path** from `candidate_contents.py` so a missing card raises a clear error. Add `test_every_numbered_entry_has_a_card_with_four_lines_a_full_entry_link_and_matching_box` (the Status line plus Idea, Evidence, Data, Next and Full entry). Make `--write` stable, so a second run changes nothing.
- [ ] **Step 3: Regenerate** with `python scripts/candidate_contents.py --write`, run it again to confirm no change, and compare the full block with the list pinned at `e56205f7`.
- [ ] **Step 4: Run** `scripts/run_tests.sh tests/test_candidate_contents.py tests/test_candidate_rewrite_check.py tests/scripts/test_scripts_have_help.py -q -k candidate`, and confirm every link in `research/candidates/*.md` resolves.
- [ ] **Step 5: Commit** `Candidate backlog: cards and tidied detail for all 67 entries`.

**Done when:** the checking script reports no problems, the regenerated list matches today's line for line, and the tests pass.

### Task 6: Instructions, legend and skills

**Files:** modify the "How this file gets updated" and "Status legend" sections of `research/WEB_RESEARCH_CANDIDATES.md`, `.claude/skills/research-prompts/SKILL.md` and `.claude/skills/research-snapshot/SKILL.md`.

- [ ] **Step 1: Rewrite** the how-to steps in second person, present tense and active voice (`writing-skills:google-dev-docs`), with the steps that mark a candidate queued and then resolved editing the card's first line. Run `de-ai` last.
- [ ] **Step 2: Quote the eight exact labels** in the existing "Status legend" section and add no second legend.
- [ ] **Step 3: Update the skills.** In research-prompts, fill briefs from the card plus the idea file's Details and Original status, read status for the duplicate check from the card, and create the new idea file. In research-snapshot, read status from the card and the result from the idea file, and name `research/candidates/` in its list of folders in the research root. Add a line to `research/README.md` saying `candidates/` is not a study category. Update the research-prompts entry template (about lines 153 to 162) to the card format plus a new idea file under `research/candidates/`, and add the one-time exception under its rule about earlier batches. Update research-snapshot to read status from the card and the result from Details.
- [ ] **Step 4: Check the skills as they run.** Read the research-prompts template, its later instruction that queues an entry, how it copies a full entry into a local brief, and the research-snapshot reading of status and result. Include the tables, batch prose and generated intro in the style review. Rerun the checking script and the contents comparison after these edits, and run `scripts/run_tests.sh tests/test_candidate_contents.py tests/test_runner_docs.py -q`. Give delegates file references or screened excerpts and keep private account records out of every brief.
- [ ] **Step 5: Commit** `Candidate backlog: how-to steps, legend and skill upkeep`.

**Done when:** the tests pass and the template, the how-to and the legend all show the same card format.

### Task 7: Review and hand-off

- [ ] **Step 1: List inbound links** to the file's headings with `grep` across the repo and verify each against the actual anchors, including the numeric suffixes on repeated headings.
- [ ] **Step 2: Two readers from different vendors approve.** Opus is one. The second comes from a vendor other than Codex, the vendor of the builders, so the owner names it (Gemini's Neon again once its quota returns, or an owner-approved exception). Each reads the final diff against the pinned original. Repeat until both approve in writing.
- [ ] **Step 3: Run** `scripts/run_tests.sh -q` (fast tier) once.
- [ ] **Step 4: Report** to the owner with the inbound-link list and wait for the owner's yes before any push.

**Done when:** both reviewers have approved in writing, the fast tier passes, and the owner has the report.
