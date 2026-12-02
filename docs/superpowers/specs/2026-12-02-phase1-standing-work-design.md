# Phase 1 (Find ideas): finite milestones plus standing work

Date: 2026-12-02. Size: docs rewrite across the roadmap and six phase plans (widened from a one-phase change). Status: Phase 1 part reviewed by Neon and Astra, widened scope awaiting owner approval.

## Intent and why

Phase 1 (Find ideas) never ends. Finding and triaging candidates is continuous improvement, but parts of it, such as the workflow, are finished and will not be revisited. The roadmap's status rule says a phase is Done when all its milestones are Done, so a never-ending activity pinned inside a milestone cannot be shown honestly. Today's first milestone is Running forever, which hides real progress.

## Approaches considered

1. Leave it. Costs nothing, but Running then means both "stuck" and "standing".
2. Add a fifth status word, "Ongoing". Exact, but it changes the roadmap's status rule.
3. Split the milestone (chosen by the owner, 2026-12-02). Finished work becomes ordinary milestones that can show Done. The permanent work becomes one standing line with no status word and no checkbox.
4. Raised by a reviewer: park the standing work under the roadmap's "Two things that are not phases". Cleaner for the phase tables, but it moves the work away from the phase it belongs to. Not chosen.

## Design

### Roadmap table for Phase 1 (`docs/roadmap.md`)

Each status cell holds exactly one of Done, Running, Waiting or Planned, and every row keeps its Plan link.

| Milestone | Status | Plan |
|---|---|---|
| Set up the idea workflow | Done | find-ideas.md#idea-workflow |
| Agenda choices 1 to 4 (November 2026 shortlist) | Done | find-ideas.md#november-agenda |
| Candidates from the new predictors and spread data | Planned | find-ideas.md#candidates-from-the-new-data |

Below the table, one unnumbered sentence with no status word:

> Standing work: keep finding and triaging candidates. Run the research prompt when the owner asks, merge the results into the backlog, and give each new idea a status. This never finishes and blocks nothing.

### Status rule (one added sentence in "How a status is read")

A standing-work line is not a milestone and does not count toward a phase's status. A phase whose finite milestones are all Done reads Done even while its standing work continues.

Phase 1 changes status in the same commit: with no Running milestone it becomes Planned, in both the roadmap heading and `find-ideas.md`, and it leaves the Running phases list in next steps. It reads Done once the new-data milestone is finished.

### Phase plan (`docs/phases/find-ideas.md`)

- Section "idea-workflow" (Done): the research prompt, merge procedure, status labels, contents list and window-use ledger exist and work.
- Section "november-agenda" (Done): choices 1 to 4 ran or closed. Choices 5 and 6 are cross-referenced, not copied, so each is tracked once: choice 5 in [registered-rule](../../phases/fresh-test.md#registered-rule), choice 6 in the [spread-cost test](../../phases/fast-screen.md#spread-cost-test). Choice 5's brief applies only to survivors of choices 1 to 4.
- Choice 7 (merger documents) is tracked once, in Phase 2's [delisting payouts gap](../../phases/check-the-data.md#gaps-still-open), noted as ranked last. Phase 1 keeps one pointer line.
- Section "candidates-from-the-new-data" (Planned): keep all four existing steps unchanged. The third step, a plain reason each candidate could beat SPY after costs and tax, stays required before any candidate goes to a screen.
- Section "standing-work": bullets, not numbered items, so no status word or checkbox is forced. It holds the research-prompt step and the expected-growth candidate with its four input checks and approval condition kept as written. When a candidate is chosen to build, the concrete step is added here as a numbered item, as the backlog and the research-prompts skill already direct.

### Next steps (`docs/next_steps.md`)

- Running phases list: drop Phase 1 (it is Planned).
- Decision 6: the second-vendor review is complete (the 2026-12-02 changelog records Neon). Move that part to history and keep only the open question of which candidate to test first.

## Scope widened to every phase (owner, 2026-12-02)

The owner asked for the same format across the whole roadmap, readable and easy to scan. The size is now a docs rewrite of eight files, so it gets the full design treatment: a builder check on this document, then the plan, then two vendor reviews of the diff before merge.

Files in scope: `docs/roadmap.md`, `docs/phases/find-ideas.md`, `check-the-data.md`, `fast-screen.md`, `fresh-test.md`, `forward-collection.md`, `paper-trade.md`, `real-money.md`.

### Shared format

Roadmap, one block per phase, always in this order:

1. Phase heading with its number, name and status word.
2. One sentence on what the phase is for.
3. Milestone table with three columns: Milestone, Status, Plan. The milestone is a plain verb phrase. The status is one word. The plan cell is a link to a section anchor.
4. A standing-work line, only where the phase has permanent work. No status word, no checkbox.
5. A short plain note under the table only where a term needs defining.

Phase plan file, always in this order:

1. Title with phase number and name.
2. Purpose in one sentence, then `Phase status:`.
3. A contents table at the top that lists each section with its status, so a reader sees the whole phase without scrolling.
4. Sections with a kebab-case anchor, a `Status:` line and one sentence on what the section covers.
5. Numbered items, each with a checkbox ticked exactly when its status word is Done. Sub-bullets run to about five lines. Longer detail moves to the linked report.
6. Standing work last, as plain bullets.

Item status words are limited to Done, Running, Waiting, Planned, Parked and Conditional. Phase 5's "Open" is rewritten as Planned or Waiting, whichever is true.

### Writing rules for every sentence touched

- Apply the humanizer rules to any prose I write or edit: say the point directly, no "not X but Y", no one-line closers, no stacked qualifiers, no decorative bold, no em dashes or en dashes, and straight quotes.
- Plain words. Define a technical term in the sentence where it first appears. Phase names always carry their number.
- Keep every fact, date, number, link and result as it is. Prose edits change wording only.
- Existing heading and table symbols, such as the dash before a phase status in roadmap headings, stay if a test or the status rule reads them. The builder checks before changing any.
- Items are about one idea each, so a reader can scan the first line and skip the rest.

### Phase 4 collector (decided by the owner, 2026-12-02)

The daily price collector runs forever, which is the same problem as Phase 1. It splits. "Set up forward collection" (tables, scripts, timers) is Done. "Keep collecting and reporting" becomes a standing line. Phase 4 (Fresh test) then reads Planned until a rule is registered, and leaves next steps' Running list. Neon, Claude and the owner all chose this over keeping a Running collector row.

Covering the risk that Planned reads as "collection is off":

- Phase 4's standing line says the daily price, weekly share-count and weekly health timers are active, links the timers table in next steps, and names `journalctl` as the place to check for failures. The health report writes only to the system journal and sends no alert, so the line says that plainly.
- The roadmap's definition of Running drops "or collection".
- The Planned counting-rule item in `forward-collection.md` repeats an item in `fresh-test.md`. Fold it into `fresh-test.md` so the setup milestone can read Done.
- `fresh-test.md` hard-codes its phase status as Running. Change it to Planned in the same commit.
- With Phases 1 and 4 both off the list, next steps shows an explicit "None" under Running phases and keeps the "no forward rule registered" note.
- No test reads roadmap or next-steps status words. Only `tests/test_phase_checkboxes.py` reads numbered items in `docs/phases/*.md`.

## Goals, non-goals, anti-goals

- Goal: the roadmap shows what is finished, what is next, and what is permanent, each as itself.
- Non-goal: no study, no run, no change to any result or any decision of the owner.
- Anti-goal: nothing that makes Phase 1 look like a gate, or that makes finished work look unfinished.

## Constraints

- `tests/test_phase_checkboxes.py` checks numbered items in `docs/phases/*.md` only. Every numbered item needs a checkbox ticked exactly when its status word is Done. It does not read `docs/roadmap.md`.
- Every Done milestone stays a visible row on the roadmap.
- Phases are named with number and name together.

## Files to change, and how the commits are staged

Eight phase files plus next steps, history and changelog. The tests must pass at every commit, and each commit updates the roadmap row and the phase plan together, as the project rules require.

1. Structure commit: `docs/roadmap.md` (status-rule sentence, Running definition, Phase 1 and Phase 4 blocks), `find-ideas.md`, `fresh-test.md`, `forward-collection.md`, the choice 7 line in `check-the-data.md`, `next_steps.md`, `history.md`, `changelog.md`.
2. One format commit per remaining phase file: `check-the-data.md`, `fast-screen.md`, `paper-trade.md`, `real-money.md`, each with its roadmap block.
3. Final commit: refresh the changelog and re-read the roadmap and next steps once for stale statements.

## Calls I made after the builder check (owner can overrule)

1. `tests/test_phase_checkboxes.py` stays unchanged. It recognises Done, Running, Waiting, Planned and Conditional but not Parked or Open. I record that Parked items are unenforced. Rewriting "Open" items to Planned or Waiting puts them under the test, so the builder checks each box by hand.
2. In `forward-collection.md`, items 2 to 4 (daily collection, weekly shares, weekly health report) become Done setup items ("script and timer installed"). The ongoing behaviour moves to standing bullets. The `#collector` anchor stays and carries the "Set up forward collection" row.
3. The duplicate counting-rule item (item 5) is deleted from `forward-collection.md`. `fresh-test.md` items 4 and 5 already cover it, and the builder rewords item 4 only if it loses a fact.
4. Old `idea-backlog` items 2 and 3 move under the new "november-agenda" section. Items 5, 6 and 7 become plain pointer bullets (not numbered, so no checkbox applies). Items 8 and 10 become standing bullets.
5. Choice 7 becomes a sub-bullet under item 2 of "gaps-still-open" in `check-the-data.md` (delisting payouts), noted as ranked last. No existing sentence is reworded. Choices 5 and 6 are already carried by `fresh-test.md#registered-rule` and `fast-screen.md#spread-cost-test`, so only links are added.
6. The format pass trims and reformats. It creates no new reports. Existing anchors stay stable. Detail longer than about five lines stays in place, linked to a report that already exists.
7. Roadmap headings change from "— Running" to "(Running)" so no dash remains. The builder greps for links to the old heading anchors first.
8. The expected-growth candidate stays a plain bullet under standing work with its text and links unchanged, and becomes a numbered item only when a study is chosen.
9. Decision 6 in next steps currently reads: "A review of the candidate backlog by a different vendor... Wait for Neon or accept the Sol review. Which candidate to test first is also still open." It becomes: "The second-vendor review is done (Neon, 2026-12-02 changelog). Which candidate to test first is still open."

## Left to the builder

- Exact wording of the standing line and the added status-rule sentence.
- Anchor names, kept stable for existing links. Check every changed link.
- Run only targeted doc tests through `scripts/run_tests.sh`.

## Next after this

Start the new-data milestone, "Candidates from the new predictors and spread data". Its four steps are desk work: group the 209 measures, flag the ones already screened, list the cost-driven rules, and check each against the research snapshot. They run no test and use no held-out dates.

## Review record

- Neon (Gemini 4 Neon, Antigravity) and Astra (GPT-6.2 Astra, Codex), both read-only, 2026-12-02. Both: approve with changes.
- Adopted: one-word status cells and kept Plan column; added the status-rule sentence; kept all four new-data steps; renamed the shortlist row to what it covers; standing section as bullets; corrected the test claim; stale next-steps item closed.
- My call where they differed: Astra kept choice 7 in Phase 1, Neon moved it to Phase 2. I track it once in Phase 2 with a pointer from Phase 1.
