# Roadmap and planning-documents reconciliation: design

Date: 2026-11-29. Status: awaiting the owner's approval. Kind: documentation only; no code, no database.

## Why

The owner has lost track of where the project stands. Since the paper trader stopped on 2026-11-06 the
work changed shape: the code was rebuilt around vectorbt (fast backtests), a parallel study found that
missing data (above all stocks that later died) was the top reason earlier tries went wrong, a lot of
data was added, trading books and papers were gathered, and four fresh studies came out weak or mixed.
The planning documents never caught up. They disagree with each other, and the roadmap still states
evidence rules the owner retired.

What the owner wants: one high-level roadmap that shows which phase we are in, built around finding
candidate ideas and testing them by fast backtesting. Phases get plain names, not numbers. The roadmap
links to detail instead of holding it. The history since the freeze is kept somewhere short and
readable.

## What is wrong today (checked 2026-11-29)

- `docs/roadmap.md` (2026-11-20) lists Part A, the Holm and Newey–West bars, B0/B1 and the six-month
  paper wait as the standard, and says research is paused.
- `docs/next_steps.md` and `docs/working_task_list.md` hold near-copies of one status table and have
  drifted (for example, the listing-data request shows as waiting on the owner; it was parked on
  2026-11-28).
- `README.md` carries a dated "Where things stand (2026-11-20)" block.
- `docs/changelog.md` (3,938 lines) top entry says no live gap-data load has happened; loads 10 to 12
  were done on 2026-11-29.
- `research/programme/next-research-agenda-2026-11-26.md` reads as current but two of its four
  candidates are finished.
- 132 files link to the three planning documents, so filenames must not change.

## Goals

1. After reading one short page the owner can say which phase we are in and what happens next.
2. Each fact has one home. Dated status lives in one place only.
3. The history since 2026-11-06 is easy to read and links to the detail.
4. Wording is plain and human; each technical term is defined in the sentence where it first appears.

## Non-goals and anti-goals

- No deleting of old reports, scores or verdicts (they stay as history, including NO-GO findings).
- No new research, scoring or code. No change to the paper trader, which stays stopped.
- The roadmap must not turn into a second changelog, and `history.md` must not either.
- No retired rule (Part A, Holm, Newey–West, B0/B1, six-month wait, historical excess-return
  threshold) appears as a requirement anywhere in the new pages.
- No GO/NO-GO labels on new text. Old verdicts keep their words as history.

## Approaches considered

1. **New one-page roadmap plus a short history page; shrink the others.** Chosen.
2. Everything, history included, in the roadmap. Rejected: the history is what made the old roadmap
   rot, and the page stops being high level.
3. Update only the roadmap. Rejected: the duplicate status tables and stale README remain.

Independent opinions from Fable, Astra and Gemini 4 Neon (2026-11-29) all picked option 1. Points taken
from them are marked below.

## The design

### Documents and what each holds

| File | Holds | Does not hold |
|---|---|---|
| `docs/roadmap.md` (rewritten in place) | Goal, the owner's plain rules, the six phases, and a pointer to next steps for where we are now; links out | Dates, results, status tables |
| `docs/next_steps.md` (rewritten in place, under about 50 lines) | Three-sentence "Where are we?", current phase, active work, owner decisions, running timers | Finished milestones |
| `docs/history.md` (new) | One short paragraph per period since 2026-11-06, with links; finished milestones moved from next steps | Detail copied from the changelog |
| `docs/working_task_list.md` | A three-line pointer to next steps and its archive copy, after any unique open items are moved | Anything else |
| `README.md` | What the lab is, quick start, pointers; stale status block removed | Dated status |
| `docs/changelog.md` | Unchanged except the stale top entry corrected | |
| `CLAUDE.md`, `AGENTS.md` | One line each: status lives in next steps; keep it short; prune finished rows to history | Status |
| `docs/archive/` | Dated copies of the old roadmap, next steps and task list, each with a "superseded, kept for the record" banner | |
| Unchanged | `research/WEB_RESEARCH_CANDIDATES.md` (idea backlog), the 2026-11-26 agenda (marked as a dated shortlist), `window-use-ledger.md`, `RESEARCH_SNAPSHOT.md` | |

Filenames stay, because 132 files link to them. Headings that other files link to by anchor are
checked and either kept or the links updated (Astra).

### The phases (plain names, no numbers)

1. **Find ideas.** Gather candidate rules from books, papers and the backlog, each with a plain reason
   it could beat SPY after costs and tax.
2. **Check the data.** Confirm free, date-accurate data exists for the idea, dead stocks included.
3. **Fast screen.** Fix the rule, dates, costs and tax first, then run the quick vectorbt backtest
   against SPY on identical dates. Report every version tried.
4. **Fresh test.** Score survivors once on dates or data they never saw, including newly collected
   forward data.
5. **Paper trade.** Only when the owner says so.
6. **Real money.** The owner's decision alone.

Writing the test down first is a rule running through phase 3, not a phase (Gemini). Independent review
by a different vendor is a requirement on phases 3 and 4, as `CLAUDE.md` already says. The roadmap shows
"collection scheduled" and "strategy under test" as separate things, because forward collection runs
but no rule is registered (Astra).

### Content rules for the new text

- Written fresh, not copied forward. Plain words; each term defined in the same sentence; phases
  named by what they do. Drafted with the writing skills (plain-language, then a human-voice pass).
- Roadmap carries no dated status. Next steps is the only live status page (Fable).
- After writing, search the new pages for the retired terms and the label words; none may appear as a
  requirement.

### Where the history lives

`docs/history.md` tells, in short paragraphs: the freeze (2026-11-06); the engine rebuild and refactor;
the "where did we go wrong" study that put missing data first; the data additions (CRSP with dead
stocks, SEC filings, McGill measures, spread, predictors, 1994–98 SEC index, forward collection);
the reading library; the four studies and their mixed results. Each links to the report or changelog
entry.

## Constraints

- Owner's standing rules in `CLAUDE.md` apply (plain words, never cite retired rules, keep old reports).
- Nothing merged or pushed without the owner's say; two independent reviews from different vendors
  before merge (`CLAUDE.md`), plus a link check, plus the owner's own read.
- The paper trader stays stopped; state that once, as a fact, not as an open item.

## Left to the builder

Exact wording; which unique open items in `working_task_list.md` move to next steps; the link and
anchor check script or commands; the one-line rule wording in `CLAUDE.md` and `AGENTS.md`; a note on
the 2026-11-26 agenda that it is a dated shortlist; keeping the research-snapshot skill's references
true.

## Calls made after the builder check (the owner can overrule any of these)

1. **Order of work:** archive first (dated copies of the old roadmap, next steps and task list, each
   with a banner), then move unique open items out of the task list, then rewrite. The task-list
   pointer names its own archive copy.
2. **Anchors:** the one known anchor link (`next_steps.md#current-research-decision-2026-10-23`) is
   repointed to the archived copy. Next steps keeps no dated sections. The builder greps for any other
   anchors before rewriting.
3. **What counts as an open item:** only something that needs an owner decision or has a pending
   action. Closed studies and finished milestones go to history. Nothing is carried as a "pending
   decision" to retire the sleeve, paper trading or the project (owner rule).
4. **Facts for the history and the study list:** taken from the closed study reports under
   `research/` and the changelog, using the window-use ledger to enumerate studies, not from memory
   notes. The "four studies" are a loose phrase: the builder lists the real set (the dead-stock
   reports, early decades, company measures) from those files.
5. **Roadmap carries no per-study status.** It shows the phases and says where to look for the current
   one.
6. **Reviews:** two vendors (Sol and Gemini), per `CLAUDE.md`.
7. **`AGENTS.md` and the research-snapshot skill:** each gets the one-line pointer; any stale status
   or retired rule found there is also removed or corrected, so the final search passes.
8. **Changelog:** the stale 2026-11-29 entry stays as written and a new dated entry records the
   correction (history is never rewritten).

## Risks

- Retired rules leaking back in: search before merge.
- Next steps growing back: the pruning rule in `CLAUDE.md` and `AGENTS.md`.
- Broken links: check filenames and anchors across the repo.
- Meaning lost in archiving: banners say "superseded, kept for the record"; NO-GO findings stay as
  history, not as open decisions.
