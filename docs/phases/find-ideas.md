# Phase 1: Find ideas

Purpose: gather candidate rules from books, papers and the backlog, and give each a plain reason it could beat SPY after costs and tax.

Phase status: Running

SPY is the fund that tracks the S&P 500. A candidate here is an idea, not a registered test. Nothing on this page scores a rule.

## idea-backlog

**The idea backlog**

Status: Running

The backlog is the running list of ideas found outside our own work. It never loses entries when it is refreshed. The 2026-11-26 agenda is a dated shortlist drawn from it and from the finished studies.

1. [ ] Running: the candidate backlog keeps ideas from web research
   - The [candidate backlog](../../research/WEB_RESEARCH_CANDIDATES.md) takes new ideas from web research runs.
   - Each entry's card carries one of the eight status labels in the backlog's status legend.
   - Each entry also has an idea file under `research/candidates/` that holds the full detail.
   - The backlog opens with a contents list that a script generates. After every card change, run `python scripts/candidate_contents.py --write` to refresh it.
   - Older entries keep their results and statuses as history.
2. [x] Done, 2026-11-26: the agenda listed seven choices without authorizing a study
   - The [agenda](../../research/programme/next-research-agenda-2026-11-26.md) listed seven choices.
   - It authorized no study.
   - A choice needed a registered rule, dates, costs and tax first.
3. [x] Done, 2026-11-28: choices 1 to 3 ran in the early-decades study
   - Choices 1 to 3 (early decades, slower trading, skipping jumpers) ran together as arms A to C of the [early-decades study](../../research/stock-signals/early-decades/2026-11-28-early-decades.md).
4. [x] Done, 2026-11-29: choice 4 closed with the company-measures report
   - Choice 4 (company measures) closed with the [company-measures report](../../research/stock-signals/company-measures/2026-11-29-company-measures.md).
5. [ ] Waiting on a rule: choice 5 needs a rule for a forward check
   - Choice 5 (a forward check) needs a rule that is still standing.
   - See [registered-rule](fresh-test.md#registered-rule) and [Next steps](../next_steps.md) for whether one is registered.
6. [ ] Conditional: choice 6 waits for a rule worth costing
   - Choice 6 (costs that match each stock) waits for a rule worth costing.
   - Its outline is in the [spread-cost test](fast-screen.md#spread-cost-test).
7. [ ] Conditional: choice 7 remains behind the other choices
   - Choice 7 (merger documents) is possible but ranked behind the others.
   - The [early-filings report](../../research/stock-signals/dead-stock-early-filings/2026-11-25-dead-stock-early-filings.md) found little in those years.
8. [ ] Planned: a new research prompt run awaits the owner's request
   - Run the research prompt when the owner asks, and merge the results into the backlog.
   - The [prompt](../../research/prompts/web-strategy-research-prompt.md) and the [research snapshot](../../research/RESEARCH_SNAPSHOT.md) say what has been tried.
9. [x] Done: the window-use ledger records dates read by earlier studies
   - The [window-use ledger](../../research/programme/window-use-ledger.md) records which dates earlier studies already read.
   - Read it before picking dates for any new idea.
10. [ ] Planned: the expected-growth candidate needs its stock inputs checked
    - A published portfolio-level result of this idea looked interesting, but it names no stocks, and no stock picker exists.
    - The [input pilot](../../research/stock-signals/feasibility/2026-11-11-expected-growth-stock-input-pilot.md) and the [portfolio results](../../research/stock-signals/feasibility/2026-11-11-expected-growth-results.md) are the starting points.
    - A return study can be proposed only after these inputs are checked together at the same decision times:
       - Stock identity: dated security identities, exchange and share classes, delisted stocks included.
       - Market equity (company size by share price times shares) and accounting inputs, with the date each became available from filings checked.
       - Enough training history. The pilot asks for at least 30 earlier monthly refits of the forecast, each built only from information known then. None has been verified.
       - Source rights: whether the data may be kept and shared.
    - A new return study needs its own registered question and the owner's approval.
    - See also the [research guide](../../research/programme/RESEARCH_GUIDE.md#stock-selection-research).

## candidates-from-the-new-data

**Ideas the new data could support**

Status: Planned

The spread, predictor and early filing-list files (filings from the SEC, the US Securities and Exchange Commission) loaded on 2026-11-29 can suggest ideas the older data could not support (see [loaded-in-november](check-the-data.md#loaded-in-november)). None of these is chosen or tested.

1. [ ] Planned: list and group the 209 predictor measures
   - List what the 209 predictor measures cover.
   - Group them by what they claim to capture, such as value, profits or trading activity.
   - Mark which ones the [company-measures screen](../../research/stock-signals/company-measures/2026-11-29-company-measures.md) and earlier screens already covered, so repeats are not presented as new.
2. [ ] Planned: list rules where trading cost is the main question
   - List rules where trading cost is the main question, such as stocks that trade rarely.
   - Use the spread file's monthly estimates of effective spreads (the cost of a round trip, estimated from prices, not observed quotes) to estimate trading costs.
   - These estimates do not show how many shares could actually be traded, so require separate evidence before drawing any conclusion about executable trade size.
3. [ ] Planned: give each candidate a reason it could beat SPY after costs and tax
   - Give each candidate a plain reason it could beat SPY after costs and tax.
   - Send the ones with a reason to the [predictors screen](fast-screen.md#predictors-screen) or the [spread-cost test](fast-screen.md#spread-cost-test) outlines.
4. [ ] Planned: check each candidate against the research snapshot
   - Check each candidate against the verdict roster in the [research snapshot](../../research/RESEARCH_SNAPSHOT.md) before spending any effort.
