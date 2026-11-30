# Roadmap and planning documents: design

Date: 2026-11-29. Status: waiting for the owner's approval. This is a documentation job only. It changes no code and no database.

## Why

The owner has lost track of where the project stands. Since the paper trader stopped on 2026-11-06, the work has changed a lot:

- The code was rebuilt around vectorbt (the open-source library that runs the backtests), so backtests are now fast.
- A parallel study looked at why earlier tries went wrong. The owner reads the later work as saying that missing data, above all stocks that later died, mattered most.
- Much more data was loaded, and trading books and papers were added to the library.
- Fresh studies (the dead-stock tests, early decades and company measures) came out weak or mixed.

The planning documents did not keep up. They disagree with each other, and the roadmap still lists evidence rules the owner has retired.

The owner wants one high-level roadmap, built around finding candidate ideas and testing them by fast backtesting. Phases are numbered 1 to 6 and are always written with their name ("Phase 3: Fast screen", never "phase 3" alone). The roadmap shows the status of each phase and milestone and links to a detailed plan for each, instead of holding the detail. The history since the freeze lives in a short, readable page.

The reader gets three levels:
1. **The roadmap:** one page listing the phases and the milestones under each, with one single-word status per row (Done, Running, Waiting or Planned) and a link to that milestone's section in a plan.
2. **Phase and milestone plans** in `docs/phases/`: each has an outline of its steps with detailed status and dates, and links to the reports and code behind it.
3. **Next steps:** a thin page with the owner decisions, the running timers and a link to the active plan, so one page answers "what do I need to do today?".

## What is wrong today (checked 2026-11-29)

- `docs/roadmap.md` (dated 2026-11-20) lists Part A, the Holm and Newey–West bars, the six-month paper wait and a draft proposal called B0/B1 as the standard. It also says research is paused. The history must keep the distinction: B0/B1 was only ever a draft.
- `docs/next_steps.md` and `docs/working_task_list.md` hold near-copies of one status table, and the copies have drifted apart. One example: the listing-data request shows as waiting on the owner, but the owner parked it on 2026-11-28.
- `docs/next_steps.md` still shows company measures as running and early decades as unmerged.
- `README.md` has a dated "Where things stand (2026-11-20)" block.
- The top entry in `docs/changelog.md` (3,938 lines) says no live gap-data load has happened. Loads 10 to 12 ran on 2026-11-29.
- `research/programme/next-research-agenda-2026-11-26.md` reads as current. It lists seven choices:
  - Choices 1 to 3 (early decades, slower trading, skipping jumpers) ran together as arms A to C of the early-decades study.
  - Choice 4 (company measures) closed on 2026-11-29.
  - Choice 5 (a forward check) needs a rule that survived, and none has.
  - Choices 6 and 7 are conditional.
- More than 130 files mention the three planning documents by name (144 by one count). About 39 of them contain an inline link. Either way, the filenames must not change. The builder checks link destinations separately from plain mentions.

## Goals

1. After reading the roadmap and next steps (a short page each), the owner can say which phase we are in and what happens next.
2. Each fact has one home. Dated status lives in one place only.
3. The history since 2026-11-06 is easy to read and links to the detail.
4. The wording is plain. Each technical term is defined in the sentence where it first appears.

## Non-goals

- Do not delete old reports, scores or verdicts. They stay as history.
- Do no new research, scoring or coding. Leave the paper trader stopped.
- Do not let the roadmap or `history.md` turn into a second changelog.
- Do not list any retired rule as a requirement in the new pages. The retired rules are Part A, Holm, Newey–West, B0/B1, the six-month wait and the old excess-return threshold.
- Do not use pass/fail verdict labels in new text. Old reports keep their original words as history.

## Approaches considered

1. **A new one-page roadmap, a short history page, and shrunken versions of the other pages.** Chosen.
2. Put everything, history included, in the roadmap. Rejected. The history is what made the old roadmap go stale, and the page would stop being high level.
3. Update only the roadmap. Rejected. The duplicate status tables and the stale README would remain.

Fable, Astra and Gemini 4 Neon each gave an independent opinion on 2026-11-29. All three picked option 1. The points taken from them are marked below.

## The design

### What each file holds

| File | Holds | Does not hold |
|---|---|---|
| `docs/roadmap.md` (rewritten in place) | The goal, the owner's plain rules, the six phases and their milestones, one single-word status per milestone (Done, Running, Waiting or Planned; "Waiting" means waiting on the owner), and a link to the milestone's section in its plan. Finished milestones stay visible as Done | Dates, result numbers, steps, qualifiers |
| `docs/phases/` (new, one file per phase; a milestone big enough to need an outline, such as forward collection, gets its own file) | An outline of steps with detailed status and dates, the decisions, links to reports and code | Anything that belongs in a report |
| `docs/next_steps.md` (rewritten in place, thin) | A three-sentence "Where are we?", the owner decisions (restarting the trader and deploying new code are separate decisions), the running timers with dates, the intraday observer checkpoint and the A23 review date, and a link to the active plan. Open engineering follow-ups live in a plan and next steps only links to them | Detailed status, finished milestones |
| `docs/history.md` (new) | One short paragraph per period since 2026-11-06, with links. Finished milestones from next steps move here | Detail copied from the changelog |
| `docs/working_task_list.md` | A three-line pointer to next steps and to its own archive copy, once unique open items have moved | Anything else |
| `README.md` | What the lab is, a quick start and pointers. The dated "Where things stand" block (about lines 14 to 27), the dated parts of the Documentation section (about lines 145 to 163) and the old roadmap blurb go | Dated status |
| `docs/changelog.md` | Left as it is. One new dated entry corrects the stale one | |
| `AGENTS.md` | Two lines: whoever finishes a step updates that plan's outline and the milestone's roadmap status word in the same commit, and also the phase status in the plan, on the roadmap and in next steps' list of Running phases whenever the phase rule's result changes; the roadmap keeps a finished milestone as a visible Done row, and only its dated completion note moves from next steps to `docs/history.md`. Its other lines are rewritten only where they use verdict labels | Status |
| `docs/archive/` | Dated copies of the old roadmap, next steps and task list, each with a "superseded, kept for the record" banner | |
| Kept in place | See below | |

`CLAUDE.md` is a symlink to `AGENTS.md`. Edit `AGENTS.md` once and keep the link.

Kept in place:
- `research/WEB_RESEARCH_CANDIDATES.md`, the idea backlog. Its step 5 tells builders to assign verdict labels, and its Status legend near line 30 uses them, so both are reworded. Its note near line 20 that treats next steps as a queue is pointed at `docs/phases/find-ideas.md`. Old entries stay untouched.
- `research/programme/window-use-ledger.md` and `research/RESEARCH_SNAPSHOT.md`.
- The 2026-11-26 agenda. It gets a banner saying it is a dated shortlist and which choices are done.

Filenames stay, because so many files link to them. The builder checks every link that points at a heading, and either keeps the heading or updates the link (Astra). Archive copies sit one folder deeper, so their relative links are rewritten. The three archived copies link to one another where they used to refer to each other, so "see the detail" in the archived next steps does not lead to the three-line live pointer.

### The milestones and their plans

Each phase also has a status, shown beside its name on the roadmap and written in the phase's main plan file, right after the title and the one-line purpose (`Phase status: ...`). Phase 4: Fresh test has two plan files, and `docs/phases/fresh-test.md` is its main file. The status of Phase 4 is derived from the milestones in both files, including the collector. `docs/phases/forward-collection.md` is a milestone file and has no phase status line. A phase is Running if any of its milestones is Running. Otherwise it is Done if all its milestones are Done, Waiting if every milestone that is not Done is Waiting, and Planned in every other case. Planned on a phase means nothing in it is running; its finished milestones still show Done in their own rows. The phase status lives in the main plan file only, and the roadmap shows a copy. Whenever a milestone change alters the rule's result, the same commit updates both the plan's phase status and the roadmap's. Each roadmap row is a milestone. Its link points to a section in a plan file, and the roadmap's status word must match that section's status line. Plan files may hold several milestones, each under its own heading.

| Phase | Milestone | Plan file and section |
|---|---|---|
| Phase 1: Find ideas | Idea backlog and agenda shortlist | `docs/phases/find-ideas.md#idea-backlog` |
| Phase 1: Find ideas | Candidates from the new predictors and spread data | `docs/phases/find-ideas.md#candidates-from-the-new-data` |
| Phase 2: Check the data | Stock histories including dead stocks | `docs/phases/check-the-data.md#stock-histories` |
| Phase 2: Check the data | Spread costs, predictors and historical SEC filings | `docs/phases/check-the-data.md#loaded-in-november` |
| Phase 2: Check the data | Gaps still open (recent prices, delisting payouts, corporate actions) | `docs/phases/check-the-data.md#gaps-still-open` |
| Phase 3: Fast screen | Backtest engine and earlier screens | `docs/phases/fast-screen.md#engine-and-earlier-screens` |
| Phase 3: Fast screen | Spread-cost test (outline, not registered) | `docs/phases/fast-screen.md#spread-cost-test` |
| Phase 3: Fast screen | Predictors screen (outline, not registered) | `docs/phases/fast-screen.md#predictors-screen` |
| Phase 4: Fresh test | A rule registered for forward scoring | `docs/phases/fresh-test.md#registered-rule` |
| Phase 4: Fresh test | Forward collection of new prices | `docs/phases/forward-collection.md#collector` |
| Phase 5: Paper trade | Before a restart: open engineering follow-ups | `docs/phases/paper-trade.md#before-a-restart` |
| Phase 5: Paper trade | Restart the trader (owner decision) | `docs/phases/paper-trade.md#restart` |
| Phase 6: Real money | Fund the account (owner decision) | `docs/phases/real-money.md#funding` |

The roadmap names a milestone like "historical SEC filings" without date ranges. The date ranges sit in the plan.

### The phases

The phases are numbered and always written with their name, for example "Phase 3: Fast screen". A number never appears without its name.

1. **Phase 1: Find ideas.** Gather candidate rules from books, papers and the backlog. Give each a plain reason it could beat SPY after costs and tax.
2. **Phase 2: Check the data.** Confirm that free data exists for the idea and is correct for each date. It must include stocks that later died.
3. **Phase 3: Fast screen.** Fix the rule, dates, costs and tax first. Then run the quick backtest against SPY on identical dates.
   - The backtest engine in `src/ggTrader/engine/` has no tax ledger (a record of each purchase and sale, used to work out the tax). Recent after-tax screens ran on each study's own code in its `code/` folder, using the `TaxLotBook` tax-ledger library. The builder states which tools each study used by reading its pin file.
   - A screen does not go through the before-tax `ggt lab`.
   - Report every version tried.
4. **Phase 4: Fresh test.** Score each survivor once, on dates or data it has never seen.
   - Read the window-use ledger first. Almost no untouched historical window remains.
   - Fresh data therefore mostly means newly collected forward data.
   - Forward scoring starts only after a rule is registered. Fix both evaluation dates at registration. The first trading session that counts is one that begins after the registration time. A price for an earlier session does not count, even if the collector fetched it after registration (it could fetch Monday's prices on Wednesday). At each simulated decision, the rule may use only inputs that were available at that time.
5. **Phase 5: Paper trade.** Only when the owner says so.
6. **Phase 6: Real money.** The owner's decision alone.

Two things are not phases:
- Writing the test down first is a rule that runs through the fast screen (Gemini).
- Independent review is a requirement. Before anything is merged, two reviews from different vendors are required (`AGENTS.md`), and every figure that reaches a report is checked. An exploratory screen is not held up by it.

The roadmap explains the difference between collecting prices and testing a rule (Astra). The dated facts (timer dates, the first scheduled run, and whether a forward rule is registered) live in next steps only. The forward-collection and fresh-test plans link there instead of repeating them, so they cannot disagree after a rule is registered.

### Rules for the new text

- Write it fresh. Do not copy old text forward.
- Use plain words. Define each term in the sentence where it first appears. Name phases by what they do, and never write a phase number without its name.
- Draft with the writing skills: plain language first, then a human-voice pass.
- The roadmap carries status words only, with no dates or result numbers. Dated detail lives in one place per item: its plan in `docs/phases/`. Next steps carries only decisions, timers and the pointer (Fable's one-fact-one-home rule).
- Before merging, search all newly written prose for the verdict-label words, including banners and changelog additions. None may appear. The search covers prose that is newly written or edited, so untouched historical lines are not flagged. It scans `AGENTS.md` and the research-snapshot skill in full, because their label wording is being rewritten, and it checks each new archive banner but not the preserved body of an archived copy. It skips preserved quotations, archived copies, link destinations, the `git log` search in the research-snapshot skill (line 90) and the `scripts/study.py` filename rule in `AGENTS.md` (line 74). Those are old words that tools still match.
- Search the roadmap, next steps, README and `AGENTS.md` for the retired rules. They may not appear there as requirements. `docs/history.md` may name them as retired, because it has to say what changed. The one line in `AGENTS.md` that names them in order to ban them stays.

### Where the history lives

`docs/history.md` tells the story in short paragraphs:
- the freeze on 2026-11-06;
- the engine rebuild and refactor;
- the "where did we go wrong" work. The 2026-11-05 audit ranked six causes by judgment, without measuring each one's share. Target size came first, the 85% and 9% exposure second, and leaks third. Missing dead stocks did not come first there. The owner reads the later dead-stock and data-gap work as showing that data mattered most. The history reports both and credits each report only with what it says;
- the data additions: CRSP with dead stocks, SEC filings, McGill measures, spread, predictors, the 1994–98 SEC index and forward collection;
- the reading library;
- the studies and their mixed results. The builder names each report. The ledger also lists reruns and investigations that produced no return score, so "four studies" is not a count to repeat.

Each paragraph links to its report or changelog entry.

## Constraints

- The owner's standing rules in `AGENTS.md` apply: plain words, no retired rules, keep old reports.
- Nothing is merged or pushed without the owner's say.
- Before merge: two independent reviews from different vendors, a link check, and the owner's own read.
- Say once, as a plain fact, that the paper trader stays stopped. Do not list it as an open item.

## Left to the builder

- The exact wording.
- Which unique open items in `working_task_list.md` move to next steps and which to a plan.
- The commands for the link and heading check.
- The wording of the two-line rule in `AGENTS.md`.
- The banner on the 2026-11-26 agenda.
- The exact outline format inside each phase plan, as long as it has steps, a status per step, and links.
- Keeping the research-snapshot skill's references true.

## Calls made after the builder check

The owner can overrule any of these.

1. **Order of work.** Archive first: make dated copies of the old roadmap, next steps and task list, each with a banner. Next, write the phase plans, so each roadmap link has a target and each status comes from a finished plan. Then write the roadmap and history. Then rewrite next steps. Unique open items move out of the task list and the old roadmap: owner decisions go to next steps, and the engineering follow-ups (the disposable-database persist test, the whole-job broker review and the three code defects) go to `docs/phases/paper-trade.md#before-a-restart`. The task-list pointer names its own archive copy.
2. **Heading links.** One known link points at a heading that no longer exists: `next_steps.md#current-research-decision-2026-10-23`, in `research/programme/evidence-standard/2026-10-23-forward-paper-standard.md`. Repoint it to `docs/archive/next-steps-history-2026-11-03.md#current-research-decision-2026-10-23`, where that heading already lives. Next steps keeps no dated sections. The builder searches for other heading links before rewriting.
3. **What counts as an open item.** Only something that needs an owner decision or has a pending action. Closed studies and finished milestones go to history. Nothing is carried as a "pending decision" to retire the sleeve, paper trading or the project.
4. **Facts for the history and the study list.** Take them from the closed study reports under `research/` and from the changelog. Use the window-use ledger to list the studies. Do not take them from memory notes. "Four studies" is a loose phrase, so the builder lists the real set from those files: the dead-stock reports, early decades and company measures.
5. **Status in the roadmap, detail in the plans.** The owner asked for the roadmap to show the status of each phase and milestone, with each having its own plan and a detailed status outline. The roadmap shows one single-word status per milestone and no dates or result numbers. Each row links to a section in its plan in `docs/phases/`, per the milestone table above.
6. **Reviews.** Sol and Gemini review the finished pages, as `AGENTS.md` requires. The review packet is built from the final text only: the new and rewritten pages and the plan files, with no diffs of the next-steps or task-list pages (their deleted lines hold paper-account details) and no archived bodies. Private account details are replaced by placeholders, and the orchestrator reads the whole packet before sending it. The orchestrator reviews the original diffs and the archive bodies and their links locally. The rewritten next steps names the paper-account decision in general words only.
7. **`AGENTS.md` and the research-snapshot skill.**
   - `AGENTS.md` gets the two-line rule from the file table above.
   - Its line that names the retired rules in order to ban them stays. The final search skips that line.
   - Stale status in either file is corrected.
   - The owner has said to stop using verdict labels. The builder rewrites the label wording in `AGENTS.md` and the skill into plain description, such as "did not beat SPY after costs and taxes, by this much, on these dates". Old reports keep their original words.
8. **Changelog.** The stale 2026-11-29 entry stays as written. A new dated entry records the correction. History is never rewritten.
9. **Which phase plans have real content now.** Phase 2: Check the data (what is loaded and what is still missing), Phase 3: Fast screen (the outlines of the spread-cost test and the predictors screen, marked as outlines and not as registered tests), Phase 4: Fresh test (forward collection and the counting rule) and Phase 1: Find ideas (the backlog and candidates from the new data). Phase 5: Paper trade holds the open engineering follow-ups under "before a restart" and the owner's restart decision; Phase 6: Real money is a short placeholder because it waits on the owner. Nothing in these plans registers a test or scores anything.

## Terms used in this document

- **SPY**: an exchange-traded fund that tracks the S&P 500 index. It is the comparison for every test.
- **CRSP**: a university stock-price database that includes stocks that later stopped trading.
- **McGill measures**: company measures taken from a McGill University data set that we loaded.
- **Arms A to C**: three variants of the early-decades study that ran in one go.
- **Symlink**: a file that is only a pointer to another file.

## Risks

- Retired rules could creep back in. Search before merge, skipping the banning line in `AGENTS.md`.
- Next steps could grow back. The two-line rule in `AGENTS.md` tells agents to move finished rows to history and to update the plan and roadmap together.
- Links could break. Check filenames and headings across the repo.
- Meaning could be lost in archiving. The banners say "superseded, kept for the record". Old findings stay as history, not as open decisions.
