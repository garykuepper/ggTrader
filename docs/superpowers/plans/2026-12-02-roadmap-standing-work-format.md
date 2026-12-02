# Roadmap standing-work format Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give the roadmap and all six phase plans one scannable format, split finished work from never-ending work, and show Phase 1 and Phase 4 truthfully.

**Architecture:** A new doc-format test (written first, failing) pins the shared format. Then one task per group of files makes the test pass without losing a fact. A throwaway link script in the scratchpad checks that no link breaks and lists any link or number that disappears.

**Tech Stack:** Markdown docs, pytest through `scripts/run_tests.sh`, one scratchpad Python script. No product code changes.

**Spec:** [2026-12-02-phase1-standing-work-design.md](../specs/2026-12-02-phase1-standing-work-design.md). Read its "Calls I made after the builder check" section before starting.

## Global Constraints

- Tests run only through `scripts/run_tests.sh` on targeted paths. Never bare pytest.
- Status cells and item status words come from: Done, Running, Waiting, Planned, Parked, Conditional. A roadmap status cell is one word from Done, Running, Waiting, Planned.
- A phase is Running if any milestone is Running. Otherwise it is Done if all milestones are Done, and Waiting if every milestone that is not Done is Waiting. In every other case it is Planned. A standing-work line is not a milestone and does not count.
- Every numbered item in `docs/phases/*.md` has a checkbox, ticked exactly when its status word is Done. A numbered headline stays at or under 140 characters.
- Phase names always carry number and name together, as in "Phase 4: Fresh test".
- Prose rules for every sentence written or edited: say the point directly, no "not X but Y", no one-line closers, no stacked qualifiers, no decorative bold, no em dash or en dash, straight quotes, a technical term defined where it first appears.
- Keep every fact, date, number, link and result. Trim and reformat only. Create no new report files. Keep existing anchors stable except the ones this plan names.
- Do not commit, push, deploy or restart anything without the owner's word. The commit steps below run only once the owner has said to commit.
- Do not touch `data/`, the database, the paper trader or its timers.

## Review Focus

- A roadmap Plan link points to a heading that was renamed or removed. Expected: every Plan link resolves to a heading in its file (Task 1 test, Task 8 sweep).
- A Running item converted to Done leaves a ticked box on a non-Done item, or the reverse. Expected: `test_phase_checkboxes.py` passes after every task.
- A rewritten headline grows past 140 characters. Expected: `test_headlines_stay_short` passes.
- A phase's status disagrees between the roadmap heading, the roadmap rows and the phase file's `Phase status:` line, especially Phase 4. Expected: the Task 1 consistency test passes.
- A trim silently drops a number, date or link. Expected: the link inventory diff lists each removal and the implementer justifies it, or restores it.

---

### Task 1: Write the failing format test

**Files:**
- Create: `tests/test_phase_format.py`
- Create (scratchpad, not committed): `/tmp/claude-1000/-home-flynn-ggTrader/0c188b62-7337-4425-b92f-b5942b6cabe0/scratchpad/doclinks.py`

**Interfaces:**
- Consumes: `docs/roadmap.md`, `docs/phases/*.md` as they stand.
- Produces: `parse_roadmap() -> list[RoadmapPhase]` with fields `number: int`, `name: str`, `heading_status: str`, `rows: list[tuple[str, str, str]]` (milestone, status, plan link target). `derive_status(statuses: list[str]) -> str` implements the Global Constraints rule. `slug(heading: str) -> str` is GitHub style: lowercase, spaces to hyphens, punctuation dropped. Later tasks only run the test.

- [ ] **Step 1: Write the tests** in `tests/test_phase_format.py`, with a one-line module docstring and the module-level constants `ROADMAP`, `PHASES`. Parse phase headings with `^### Phase (\d): (.+) \((Done|Running|Waiting|Planned)\)$`. Test names and assertions:
  - `test_roadmap_has_six_phases`: six phases numbered 1 to 6.
  - `test_every_row_has_one_word_status_and_a_plan_link`: each row's status is in the four words and its plan cell holds one relative link into `phases/`.
  - `test_plan_links_resolve_to_a_heading`: each link's file exists and `slug(anchor)` matches the slug of a `##` or `###` heading in that file.
  - `test_heading_status_follows_the_rule`: `derive_status` over the phase's row statuses equals `heading_status`.
  - `test_phase_file_status_matches_roadmap`: the `Phase status: X` line in the phase's main file (`check-the-data`, `fast-screen`, `fresh-test`, `paper-trade`, `real-money`, `find-ideas` for phases 2, 3, 4, 5, 6, 1) equals `heading_status`.
  - `test_every_section_has_a_status_line`: in each main phase file, every `## ` section other than `Contents` has a line `Status: <word>` within its first 6 lines, and the word is one of the four.
  - `test_contents_table_lists_every_section`: each main phase file has a `## Contents` table, and its linked anchors equal the file's other `##` sections in order.
  - `test_no_dashes_in_roadmap_and_phase_prose`: no `—` or `–` in `docs/roadmap.md` or `docs/phases/*.md` outside code spans.
- [ ] **Step 2: Run to verify it fails**

Run: `scripts/run_tests.sh tests/test_phase_format.py -q`
Expected: FAIL on the heading regex, contents, status-line and dash tests. Note which tests fail. Then run `scripts/run_tests.sh tests/test_phase_checkboxes.py -q`, expected PASS (baseline).
- [ ] **Step 3: Write `doclinks.py`** in the scratchpad. `python -I doclinks.py inventory <file...>` prints every Markdown link target, every date `YYYY-MM-DD` and every number with a `%`, `$` or 3+ digits in the files, one per line, sorted. `python -I doclinks.py check <file...>` exits nonzero if any relative link's file or `#anchor` does not resolve (anchor compared by `slug`).
- [ ] **Step 4: Save the baseline.** Run `inventory` on `docs/roadmap.md docs/phases/*.md docs/next_steps.md` and write the output to `scratchpad/baseline-inventory.txt`. Run `check` on the same files, expected exit 0.
- [ ] **Step 5: Commit** `tests/test_phase_format.py` with message "Docs: format test for the roadmap and phase plans (fails until the rewrite)".

---

### Task 2: Status rule and Phase 1 (Find ideas)

**Files:**
- Modify: `docs/roadmap.md` (How a status is read, Phase 1 block), `docs/phases/find-ideas.md`, `docs/phases/check-the-data.md` (choice 7 sub-bullet under `gaps-still-open` item 2), `docs/next_steps.md` (decision 6, Running list), `docs/history.md`

**Interfaces:**
- Consumes: Task 1 test and scripts.
- Produces: the exact roadmap block shape that Tasks 3 to 7 copy, and the anchors `#idea-workflow`, `#november-agenda`, `#candidates-from-the-new-data`.

- [ ] **Step 1: Edit "How a status is read" in `docs/roadmap.md`.** Change the Running line to "**Running:** work is under way now." Add one sentence after the phase rule: "A standing-work line below a table is not a milestone and does not count, so a phase whose finite milestones are all Done reads Done even while its standing work continues."
- [ ] **Step 2: Rewrite the Phase 1 block** in the shared order. Heading `### Phase 1: Find ideas (Planned)`. One purpose sentence kept from today's text. Table rows, status in one word:
  - `Set up the idea workflow` | Done | `phases/find-ideas.md#idea-workflow`
  - `Run agenda choices 1 to 4 (November 2026 shortlist)` | Done | `phases/find-ideas.md#november-agenda`
  - `List candidates from the new predictors and spread data` | Planned | `phases/find-ideas.md#candidates-from-the-new-data`

  Below the table, one unnumbered line: "Standing work: keep finding and triaging candidates. Run the research prompt when the owner asks, merge the results into the backlog, and give each new idea a status. This never finishes and blocks nothing."
- [ ] **Step 3: Restructure `find-ideas.md`.** Set `Phase status: Planned`. Add `## Contents` after the intro (table: section, status, one line on what it covers). Sections in order: `## idea-workflow` (Done; old items 1 and 9 text on the prompt, merge steps, status labels, contents script and window-use ledger, as Done numbered items with ticked boxes), `## november-agenda` (Done; old items 2 and 3, plus plain pointer bullets, not numbered, for choice 5 to [registered-rule](fresh-test.md#registered-rule) and choice 6 to the [spread-cost test](fast-screen.md#spread-cost-test), and a pointer for choice 7 to the Phase 2 gap), `## candidates-from-the-new-data` (Planned; its four items unchanged), `## standing-work` (plain bullets: the research-prompt run that waits on the owner's request, the backlog upkeep command `python scripts/candidate_contents.py --write`, and the expected-growth candidate with all four input checks, every link and the approval condition kept word for word, and one line saying a chosen candidate is added here as a numbered item).
- [ ] **Step 4: Add choice 7** as one sub-bullet under item 2 of `## gaps-still-open` in `check-the-data.md`: merger documents (DEFM14A, SC 14D9, Form 15) as a possible payout source, ranked last, with a link to the early-filings report already cited in that section. Reword no existing sentence.
- [ ] **Step 5: Edit `next_steps.md`.** Decision 6 becomes: "The second-vendor review of the candidate backlog is done (Neon, see the 2026-12-02 changelog). Which candidate to test first is still open." Replace the Running phases bullets with "None. No phase has a milestone under work right now. Standing work, such as finding ideas and collecting prices, continues and is listed in the [roadmap](roadmap.md)." This line also covers Phase 4 for Task 3. Set "Last updated" to 2026-12-02. Add one dated line to `docs/history.md` for the completed Neon review, matching that file's existing entry style (read it first).
- [ ] **Step 6: Verify.** Run `scripts/run_tests.sh tests/test_phase_checkboxes.py tests/test_candidate_contents.py -q`, expected PASS. Run `python scripts/candidate_contents.py --check`, expected exit 0. Run `python -I scratchpad/doclinks.py check docs/roadmap.md docs/phases/*.md docs/next_steps.md`, expected exit 0. Run `inventory` again and diff against the baseline; every removed line must be justified in the commit message or restored. Run `grep -nP '[—–]' docs/roadmap.md docs/phases/find-ideas.md`, expected no output for the Phase 1 block and find-ideas.md. Run `scripts/run_tests.sh tests/test_phase_format.py -q` and confirm the Phase 1 rows now pass.
- [ ] **Step 7: Commit** with message "Docs: Phase 1 splits finished work from standing work; status rule counts only milestones".

---

### Task 3: Phase 4 (Fresh test) and forward collection

**Files:**
- Modify: `docs/roadmap.md` (Phase 4 block), `docs/phases/fresh-test.md`, `docs/phases/forward-collection.md`

**Interfaces:**
- Consumes: Task 2 block shape and the "None" Running line.
- Produces: anchors `#collector` (now "Set up forward collection", Done) and `#registered-rule` (Planned).

- [ ] **Step 1: Rewrite the Phase 4 block.** Heading `### Phase 4: Fresh test (Planned)`. Rows: `Set up forward collection` | Done | `phases/forward-collection.md#collector`; `Register a rule for forward scoring` | Planned | `phases/fresh-test.md#registered-rule`. Below the table the standing line: "Standing work: keep collecting prices. The daily price and listing timer, the weekly share-count timer and the Saturday health report are active (schedules in [next steps](next_steps.md#timers-that-run-on-their-own)). The health report writes to the system journal only and sends no alert, so check the journal (`journalctl`) for failures." Read the timer unit names in `docs/next_steps.md` and `forward-collection.md` first, and name the real units if they are documented there.
- [ ] **Step 2: Convert `forward-collection.md`.** Section `## Collector` becomes Status: Done. Item 1 stays Done. Items 2 to 4 become Done setup items ("script written and timer installed") with ticked boxes and the existing script and schema links, and their ongoing behaviour moves to a final `## Standing work` bullet list. Delete item 5 (the counting-rule compare), the same rule is `fresh-test.md` items 4 and 5. Keep the `#collector` anchor and the "Collecting prices is not testing a rule" paragraph.
- [ ] **Step 3: Update `fresh-test.md`.** `Phase status: Planned`. Rewrite the intro paragraph that says one milestone is Running, to say the phase waits on a registered rule and the collector's setup is Done. Add `## Contents`. Keep `## Registered rule` (the roadmap link target). If item 4 loses the "compare collected sessions with the counting rule" meaning, add it as one sub-bullet. Keep the counting rule and Links sections unchanged.
- [ ] **Step 4: Verify** as in Task 2 Step 6, adding `scripts/run_tests.sh tests/test_phase_format.py -q` and expecting the Phase 4 rows and contents tests to pass.
- [ ] **Step 5: Commit** with message "Docs: Phase 4 reads Planned until a rule is registered; collector setup is Done and collection is standing work".

---

### Task 4: Phase 2 (Check the data)

**Files:**
- Modify: `docs/roadmap.md` (Phase 2 block), `docs/phases/check-the-data.md`

- [ ] **Step 1:** Rewrite the Phase 2 roadmap block in the shared order: heading `### Phase 2: Check the data (Planned)`, the purpose sentence, a three-row table with plain verb-phrase milestones and the same three plan links (`#stock-histories`, `#loaded-in-november`, `#gaps-still-open`), and the explanatory paragraph on spread costs, predictors and SEC filings kept below the table.
- [ ] **Step 2:** In `check-the-data.md`, add `## Contents`, give each section a one-sentence cover line under its `Status:`, rewrite the one "Open" item (`loaded-in-november` item 6) as Planned with an unticked box, and trim any item longer than about five sub-bullets only if its detail already lives in a linked report. Leave `## gaps-still-open` item 5 ("Parked") as it is.
- [ ] **Step 3: Verify** as in Task 3 Step 4.
- [ ] **Step 4: Commit** "Docs: Phase 2 plan uses the shared format".

---

### Task 5: Phase 3 (Fast screen)

**Files:**
- Modify: `docs/roadmap.md` (Phase 3 block), `docs/phases/fast-screen.md`

- [ ] **Step 1:** Rewrite the Phase 3 block the same way. Keep the three rows and their anchors (`#engine-and-earlier-screens`, `#spread-cost-test`, `#predictors-screen`), phrased as verb phrases (for example "Run the engine and earlier screens"). The two outline rows stay Planned and keep the words "outline, not registered".
- [ ] **Step 2:** In `fast-screen.md`, add `## Contents` and a cover sentence under each `Status:`. Keep the nine Done items of `#engine-and-earlier-screens` and all their pin-file links. Trim only wording.
- [ ] **Step 3: Verify** as in Task 3 Step 4. **Step 4: Commit** "Docs: Phase 3 plan uses the shared format".

---

### Task 6: Phases 5 and 6, then the final sweep

**Files:**
- Modify: `docs/roadmap.md` (Phase 5 and 6 blocks, the "Two things that are not phases" section), `docs/phases/paper-trade.md`, `docs/phases/real-money.md`, `docs/next_steps.md`, `docs/changelog.md`

- [ ] **Step 1:** Rewrite the Phase 5 and 6 blocks in the shared order. Keep their rows and anchors (`#before-a-restart`, `#restart`, `#funding`), phrased as verb phrases. "Restart the trader (owner decision)" keeps Waiting.
- [ ] **Step 2:** In `paper-trade.md` add `## Contents`. Rewrite the Open item (`Before a restart` item 1) to Planned, unticked, with the same sub-bullets. Replace the two bold sub-headings with plain `###` headings if no link points at them. Check each box by hand, since this file is not covered for the "Open" and "Parked" words by the old test. In `real-money.md` add `## Contents` only if the file still has two or more sections, otherwise leave a one-row table.
- [ ] **Step 3:** Add a `docs/changelog.md` entry for 2026-12-02 describing the format change in plain words, in the existing entry style. Re-read `docs/roadmap.md` and `docs/next_steps.md` once and fix any line that no longer matches (Running list, phase counts, anchors).
- [ ] **Step 4: Final verify.** Run `scripts/run_tests.sh tests/test_phase_format.py tests/test_phase_checkboxes.py tests/test_candidate_contents.py -q`, expected all PASS. Run `python -I scratchpad/doclinks.py check` on every changed file, expected exit 0. Diff `inventory` against the baseline and list every removal in the commit message. Run `grep -nP '[—–]' docs/roadmap.md docs/phases/*.md`, expected no output. Run `ruff check .` only if any `.py` file changed (only the new test should).
- [ ] **Step 5: Reviews.** Before merge, request two independent reviews of the full diff from different vendors (the project rule), and read the diff yourself. Give each reviewer the spec, this plan and the diff only.
- [ ] **Step 6: Commit** "Docs: Phases 5 and 6 use the shared format; changelog and next steps match".
