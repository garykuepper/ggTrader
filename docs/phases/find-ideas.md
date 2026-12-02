# Phase 1: Find ideas

Purpose: gather candidate rules from books, papers and the backlog, and give each a plain reason it could beat SPY after costs and tax.

Phase status: Planned

SPY is the fund that tracks the S&P 500. A candidate here is an idea, not a registered test. Nothing on this page scores a rule.

Finding new ideas never ends, so this phase has two kinds of content. The finite milestones can finish and show a status. The standing work at the bottom has no status and blocks nothing.

## Contents

| Section | Status | What it covers |
|---|---|---|
| [Idea workflow](#idea-workflow) | Done | The backlog, its cards, the contents script, the prompt and the window-use ledger |
| [November agenda](#november-agenda) | Done | The seven choices of 2026-11-26 and where each one went |
| [Candidates from the new data](#candidates-from-the-new-data) | Done | Ideas the spread, predictor and filing files could support |
| [Triage the backlog](#triage-the-backlog) | Planned | Give each untriaged backlog card a status and a plain reason it could beat SPY |
| [Standing work](#standing-work) | | New research runs, backlog upkeep and candidates waiting for inputs |

## idea-workflow

**The idea workflow**

Status: Done

The tools for collecting and triaging ideas exist and work.

1. [x] Done: the candidate backlog holds ideas from web research
   - The [candidate backlog](../../research/WEB_RESEARCH_CANDIDATES.md) takes new ideas from web research runs.
   - Each entry's card carries one of the eight status labels in the backlog's status legend.
   - Each entry also has an idea file under `research/candidates/` that holds the full detail.
   - The backlog never loses entries when it is refreshed. Older entries keep their results and statuses as history.
2. [x] Done: a script generates the backlog's contents list
   - The list at the top of the backlog is written by `scripts/candidate_contents.py`.
   - A test fails if the list is stale.
3. [x] Done: the research prompt and the research snapshot say what has been tried
   - The [prompt](../../research/prompts/web-strategy-research-prompt.md) and the [research snapshot](../../research/RESEARCH_SNAPSHOT.md) are the starting points for a new run.
4. [x] Done: the window-use ledger records dates read by earlier studies
   - The [window-use ledger](../../research/programme/window-use-ledger.md) records which dates earlier studies already read.
   - Read it before picking dates for any new idea.

## november-agenda

**The agenda of 2026-11-26**

Status: Done

The [agenda](../../research/programme/next-research-agenda-2026-11-26.md) is a dated shortlist drawn from the backlog and from the finished studies. It listed seven choices and authorized no study. Choices 1 to 4 have finished. Choices 5 to 7 are tracked in later phases, listed after the items.

1. [x] Done, 2026-11-26: the agenda listed seven choices without authorizing a study
   - A choice needed a registered rule, dates, costs and tax first.
2. [x] Done, 2026-11-28: choices 1 to 3 ran in the early-decades study
   - Choices 1 to 3 (early decades, slower trading, skipping jumpers) ran together as arms A to C of the [early-decades study](../../research/stock-signals/early-decades/2026-11-28-early-decades.md).
3. [x] Done, 2026-11-29: choice 4 closed with the company-measures report
   - Choice 4 (company measures) closed with the [company-measures report](../../research/stock-signals/company-measures/2026-11-29-company-measures.md).

Where the other choices live:

- Choice 5 (a forward check) needs a rule that is still standing. It is tracked in [registered-rule](fresh-test.md#registered-rule), and [next steps](../next_steps.md) says whether a rule is registered.
- Choice 6 (costs that match each stock) waits for a rule worth costing. It is tracked in the [spread-cost test](fast-screen.md#spread-cost-test).
- Choice 7 (merger documents) ranks last. It is tracked under delisting payouts in [gaps-still-open](check-the-data.md#gaps-still-open), and the [early-filings report](../../research/stock-signals/dead-stock-early-filings/2026-11-25-dead-stock-early-filings.md) found little in those years.

## candidates-from-the-new-data

**Ideas the new data could support**

Status: Done

The spread, predictor and early filing-list files (filings from the SEC, the US Securities and Exchange Commission) loaded on 2026-11-29 can suggest ideas the older data could not support (see [loaded-in-november](check-the-data.md#loaded-in-november)). None of these is chosen or tested. Steps 2 to 4 are in the [cost-driven list](../../research/programme/cost-driven-candidates-2026-12-02.md).

1. [x] Done, 2026-12-02: list and group the 209 predictor measures
   - The [desk list](../../research/programme/predictor-candidates-2026-12-02.md) groups the 209 measures by what they claim to capture, such as value, profits or trading activity.
   - It marks the 22 measures that the [company-measures screen](../../research/stock-signals/company-measures/2026-11-29-company-measures.md) and earlier screens already touched, so repeats are not presented as new.
   - It found two problems to settle before any screen: month labels in the future, and thin coverage for many measures.
2. [x] Done, 2026-12-02: list rules where trading cost is the main question
   - The [cost-driven list](../../research/programme/cost-driven-candidates-2026-12-02.md) names five items: four rules (least traded stocks held a year or longer, short-term reversal, the 52-week high, slow value and quality with a spread cap) and one check on the two 2001 to 2002 leads from the company-measures screen.
   - It reads the spread file's monthly estimates of effective spreads (the cost of a round trip, estimated from prices, not observed quotes). The median fell from 1.08% in 2001 to about 0.26% in 2015.
   - These estimates do not show how many shares could actually be traded, so any conclusion about executable trade size needs separate evidence.
3. [x] Done, 2026-12-02: give each candidate a reason it could beat SPY after costs and tax
   - Each item in the list has a plain reason, and the list labels every reason a hypothesis.
   - Only the least-traded-stocks rule goes forward, to the [predictors screen](fast-screen.md#predictors-screen) and the [spread-cost test](fast-screen.md#spread-cost-test) outlines.
4. [x] Done, 2026-12-02: check each candidate against the research snapshot
   - Each item was checked against the verdict roster in the [research snapshot](../../research/RESEARCH_SNAPSHOT.md). The least-traded-stocks rule is untested. Cost realism alone cannot close the gap for short-term reversal, and shrinks it to about 0.2 points a year before tax for the 52-week high. Slow value and quality repeats tested ideas.

## triage-the-backlog

**Triage the backlog**

Status: Planned

The [candidate backlog](../../research/WEB_RESEARCH_CANDIDATES.md) counted 67 candidates on 2026-12-02: 16 resolved, 47 untriaged, 2 infeasible, 1 built and 1 parked. An untriaged card has no plain reason yet for why it could beat SPY after costs and tax. This milestone ends when no card is untriaged. It is not started, and the owner asked on 2026-12-02 to clean up the work first.

A separate [candidate backlog audit](../superpowers/plans/2026-12-02-candidate-backlog-audit.md) started on 2026-12-02. Its [inventory](../../research/audits/candidate-backlog/2026-12-02-inventory.md) lists all 67 candidates with their cards and detail pages, with no duplicate ID and no broken link, and its [template](../../research/audits/candidate-backlog/TEMPLATE-candidate-audit-section.md) fixes how a dated audit record is written. The audit recommends a priority, a disposition and a next action for each candidate. It changes no card's status and queues nothing, so this milestone stays Planned until the owner decides what to act on.

1. [ ] Planned: give each untriaged card a status and a plain reason
   - Use the eight status labels in the backlog's status legend.
   - Write the reason as a hypothesis, the way the [cost-driven list](../../research/programme/cost-driven-candidates-2026-12-02.md) does.
2. [ ] Planned: check each card against the research snapshot
   - Check each card against the verdict roster in the [research snapshot](../../research/RESEARCH_SNAPSHOT.md) so a repeat of a tested idea is marked as one.
3. [ ] Planned: refresh the backlog's contents list
   - Run `python scripts/candidate_contents.py --write` after the card changes.

## standing-work

**Standing work**

This work has no status word. Triaging the cards already in the backlog is finite and has its own milestone above. When a candidate is chosen to build, add its concrete step here as a numbered item with a checkbox.

- Run the research prompt when the owner asks, then merge the results into the backlog. Give each new idea a status label.
- After every card change, run `python scripts/candidate_contents.py --write` to refresh the backlog's contents list.
- The expected-growth candidate needs its stock inputs checked.
  - A published portfolio-level result of this idea looked interesting, but it names no stocks, and no stock picker exists.
  - The [input pilot](../../research/stock-signals/feasibility/2026-11-11-expected-growth-stock-input-pilot.md) and the [portfolio results](../../research/stock-signals/feasibility/2026-11-11-expected-growth-results.md) are the starting points.
  - A return study can be proposed only after these inputs are checked together at the same decision times:
    - Stock identity: dated security identities, exchange and share classes, delisted stocks included.
    - Market equity (company size by share price times shares) and accounting inputs, with the date each became available from filings checked.
    - Enough training history. The pilot asks for at least 30 earlier monthly refits of the forecast, each built only from information known then. None has been verified.
    - Source rights: whether the data may be kept and shared.
  - A new return study needs its own registered question and the owner's approval.
  - See also the [research guide](../../research/programme/RESEARCH_GUIDE.md#stock-selection-research).
