# Roadmap and planning documents: design

Date: 2026-11-29. Status: waiting for the owner's approval. This is a documentation job only. It changes no code and no database.

## Why

The owner has lost track of where the project stands. Since the paper trader stopped on 2026-11-06, the work has changed a lot:

- The code was rebuilt around vectorbt (the open-source library that runs the backtests), so backtests are now fast.
- A parallel study looked at why earlier tries went wrong. The owner reads the later work as saying that missing data, above all stocks that later died, mattered most.
- Much more data was loaded, and trading books and papers were added to the library.
- Fresh studies (the dead-stock tests, early decades and company measures) came out weak or mixed.

The planning documents did not keep up. They disagree with each other, and the roadmap still lists evidence rules the owner has retired.

The owner wants one high-level roadmap, built around finding candidate ideas and testing them by fast backtesting. Phases get plain names, not numbers. The roadmap links to detail instead of holding it. The history since the freeze lives in a short, readable page.

The reader gets two short pages. The roadmap is the timeless map of the phases. Next steps is the live page that says which phase we are in and what happens next.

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
| `docs/roadmap.md` (rewritten in place) | The goal, the owner's plain rules, the six phases, a pointer to next steps for where we are now, and links out | Dates, results, status tables |
| `docs/next_steps.md` (rewritten in place, as short as it can be, aiming for about 50 lines, without cutting open defects or owner decisions) | A three-sentence "Where are we?", the current phase, active work, owner decisions, running timers | Finished milestones |
| `docs/history.md` (new) | One short paragraph per period since 2026-11-06, with links. Finished milestones from next steps move here | Detail copied from the changelog |
| `docs/working_task_list.md` | A three-line pointer to next steps and to its own archive copy, once unique open items have moved | Anything else |
| `README.md` | What the lab is, a quick start and pointers. The dated "Where things stand" block (about lines 14 to 27), the dated parts of the Documentation section (about lines 145 to 163) and the old roadmap blurb go | Dated status |
| `docs/changelog.md` | Left as it is. One new dated entry corrects the stale one | |
| `AGENTS.md` | One line: status lives in next steps, keep it short, move finished rows to history | Status |
| `docs/archive/` | Dated copies of the old roadmap, next steps and task list, each with a "superseded, kept for the record" banner | |
| Kept in place | See below | |

`CLAUDE.md` is a symlink to `AGENTS.md`. Edit `AGENTS.md` once and keep the link.

Kept in place:
- `research/WEB_RESEARCH_CANDIDATES.md`, the idea backlog. Its step 5 tells builders to assign verdict labels, and its Status legend near line 30 uses them, so both are reworded. Old entries stay untouched.
- `research/programme/window-use-ledger.md` and `research/RESEARCH_SNAPSHOT.md`.
- The 2026-11-26 agenda. It gets a banner saying it is a dated shortlist and which choices are done.

Filenames stay, because so many files link to them. The builder checks every link that points at a heading, and either keeps the heading or updates the link (Astra). Archive copies sit one folder deeper, so their relative links are rewritten. The three archived copies link to one another where they used to refer to each other, so "see the detail" in the archived next steps does not lead to the three-line live pointer.

### The phases

The phases have plain names and no numbers.

1. **Find ideas.** Gather candidate rules from books, papers and the backlog. Give each a plain reason it could beat SPY after costs and tax.
2. **Check the data.** Confirm that free data exists for the idea and is correct for each date. It must include stocks that later died.
3. **Fast screen.** Fix the rule, dates, costs and tax first. Then run the quick backtest against SPY on identical dates.
   - The backtest engine in `src/ggTrader/engine/` has no tax ledger (a record of each purchase and sale, used to work out the tax). Recent after-tax screens ran on each study's own code in its `code/` folder, using the `TaxLotBook` tax-ledger library. The builder states which tools each study used by reading its pin file.
   - A screen does not go through the before-tax `ggt lab`.
   - Report every version tried.
4. **Fresh test.** Score each survivor once, on dates or data it has never seen.
   - Read the window-use ledger first. Almost no untouched historical window remains.
   - Fresh data therefore mostly means newly collected forward data.
   - Forward scoring starts only after a rule is registered. Fix both evaluation dates at registration. The first trading session that counts is one that begins after the registration time. A price for an earlier session does not count, even if the collector fetched it after registration (it could fetch Monday's prices on Wednesday). At each simulated decision, the rule may use only inputs that were available at that time.
5. **Paper trade.** Only when the owner says so.
6. **Real money.** The owner's decision alone.

Two things are not phases:
- Writing the test down first is a rule that runs through the fast screen (Gemini).
- Independent review is a requirement. Before anything is merged, two reviews from different vendors are required (`AGENTS.md`), and every figure that reaches a report is checked. An exploratory screen is not held up by it.

The roadmap explains the difference between collecting prices and testing a rule (Astra). The dated facts stay in next steps: the collection timers were enabled on 2026-11-28, the first scheduled run is 2026-11-30, and no rule is registered yet.

### Rules for the new text

- Write it fresh. Do not copy old text forward.
- Use plain words. Define each term in the sentence where it first appears. Name phases by what they do.
- Draft with the writing skills: plain language first, then a human-voice pass.
- The roadmap carries no dated status. Next steps is the only live status page (Fable).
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
- Which unique open items in `working_task_list.md` move to next steps.
- The commands for the link and heading check.
- The wording of the one-line rule in `AGENTS.md`.
- The banner on the 2026-11-26 agenda.
- Keeping the research-snapshot skill's references true.

## Calls made after the builder check

The owner can overrule any of these.

1. **Order of work.** Archive first: make dated copies of the old roadmap, next steps and task list, each with a banner. Next, move the unique open items into next steps. They come from the task list and from the old roadmap's engineering follow-ups: the disposable-database persist test, the whole-job broker review and three code defects. Then rewrite. The task-list pointer names its own archive copy.
2. **Heading links.** One known link points at a heading that no longer exists: `next_steps.md#current-research-decision-2026-10-23`, in `research/programme/evidence-standard/2026-10-23-forward-paper-standard.md`. Repoint it to `docs/archive/next-steps-history-2026-11-03.md#current-research-decision-2026-10-23`, where that heading already lives. Next steps keeps no dated sections. The builder searches for other heading links before rewriting.
3. **What counts as an open item.** Only something that needs an owner decision or has a pending action. Closed studies and finished milestones go to history. Nothing is carried as a "pending decision" to retire the sleeve, paper trading or the project.
4. **Facts for the history and the study list.** Take them from the closed study reports under `research/` and from the changelog. Use the window-use ledger to list the studies. Do not take them from memory notes. "Four studies" is a loose phrase, so the builder lists the real set from those files: the dead-stock reports, early decades and company measures.
5. **No per-study status in the roadmap.** It shows the phases and says where to look for the current one.
6. **Reviews.** Sol and Gemini review the finished pages, as `AGENTS.md` requires.
7. **`AGENTS.md` and the research-snapshot skill.**
   - `AGENTS.md` gets the one-line pointer.
   - Its line that names the retired rules in order to ban them stays. The final search skips that line.
   - Stale status in either file is corrected.
   - The owner has said to stop using verdict labels. The builder rewrites the label wording in `AGENTS.md` and the skill into plain description, such as "did not beat SPY after costs and taxes, by this much, on these dates". Old reports keep their original words.
8. **Changelog.** The stale 2026-11-29 entry stays as written. A new dated entry records the correction. History is never rewritten.

## Terms used in this document

- **SPY**: an exchange-traded fund that tracks the S&P 500 index. It is the comparison for every test.
- **CRSP**: a university stock-price database that includes stocks that later stopped trading.
- **McGill measures**: company measures taken from a McGill University data set that we loaded.
- **Arms A to C**: three variants of the early-decades study that ran in one go.
- **Symlink**: a file that is only a pointer to another file.

## Risks

- Retired rules could creep back in. Search before merge, skipping the banning line in `AGENTS.md`.
- Next steps could grow back. The one-line rule in `AGENTS.md` tells agents to move finished rows to history.
- Links could break. Check filenames and headings across the repo.
- Meaning could be lost in archiving. The banners say "superseded, kept for the record". Old findings stay as history, not as open decisions.
