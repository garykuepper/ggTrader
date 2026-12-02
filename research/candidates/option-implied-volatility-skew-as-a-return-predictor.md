# 14. Option-implied volatility skew as a return predictor — RESOLVED, INFEASIBLE (2026-07-19)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#14-option-implied-volatility-skew-as-a-return-predictor--resolved-infeasible-2026-07-19).

## Details

- Result as recorded: Checked and confirmed infeasible for an honest historical WFO, same
class of blocker as #2 (analyst revisions) and #7 (Anomaly-Driven Demand):
no free or already-integrated source has the historical depth this
project's WFO methodology needs (many folds, each 12mo train + 3mo test,
spanning back to ~2015-2018 across other strategies in this lab).
Concretely checked two sources: (1) `yfinance`'s `option_chain()`; its
signature (`date=None, tz=None`) takes only a *future* expiry selector, no
historical/as-of parameter; it is current-snapshot-only, identical to the
`eps_trend`/`eps_revisions` problem found for #2. (2) Alpaca's option-bars
API (already integrated in this project for equities/paper trading),
queried a real contract (`AAPL260116C00200000`) for both 2022-01 and
2024-01 date ranges and got zero bars both times; Alpaca's options market
data only started in 2024, and even then a historical panel needs to know
*which contracts were listed* on each past date, which Alpaca's contract
endpoints don't expose historically either. Deep historical options-chain
data with clean bid/ask across strikes remains a paid-vendor problem
(OptionMetrics IvyDB is the academic standard) exactly as the original
candidate write-up flagged. Combined with the pre-existing note that this
signal may just be re-deriving #3's already-NO-GO'd borrow-cost signal
through a noisier instrument, this is not worth pursuing further without a
paid-data decision. Deprioritized alongside #2/#7/#4, no code built.
- Terms: WFO is walk-forward optimization.
- Overlap: Options-derived conditioning and the covered-call overlay are internal Rank 3 in [`RESEARCH_SNAPSHOT.md` §6](../RESEARCH_SNAPSHOT.md#6-internally-derived-candidate-ideas). This entry has more detail and citations.
  - The internal item does not flag possible redundancy with the borrow-cost signal in [candidate #3](../WEB_RESEARCH_CANDIDATES.md#3-hard-to-borrow--short-interest-signal--resolved-no-go-2026-07-17-free-data-cut). Check this entry first.
- Mechanism: For each stock, compute implied volatility (IV) skew as the implied volatility of an out-of-the-money put minus that of an at-the-money call.
  - An alternative signal is the volatility spread, call implied volatility minus put implied volatility.
  - Compare the signals across stocks. Steep negative skew or high put-implied volatility historically preceded weaker subsequent returns.
- Sources: Xing, Zhang and Zhao (2010) and Cremers and Weinbaum (2010) are the foundational papers.
  - A 2025 ScienceDirect paper finds that most of the predictive power of the skew or spread disappears after accounting for the borrowing fee implied by option prices. The signal may be a noisier version of the stock-borrow-cost signal in #3 and may add no independent information.
- Data requirements: Option data were the clearest feasibility risk on the list. A proper backtest needs a long history of option chains with clean bid and ask prices across strike prices.
  - Free or cheap current-day chains exist. Sufficient historical coverage usually requires a paid vendor. OptionMetrics IvyDB is the academic standard.
- Next: Do not commit engineering time before resolving data cost. Keep this candidate below #3 in priority because the signals are likely redundant.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: blocked
- Next action: Check for a free dated historical chain and contract-listing source before any implementation effort.

**Priority rationale.** The proposed data are difficult to obtain historically and the signal may overlap borrow-cost information.

**1. What it is and what it is for.** Rank stocks by put/call implied volatility skew, potentially overlapping #3 borrow cost; [detail](option-implied-volatility-skew-as-a-return-predictor.md#details) records no local performance study. A 2026-07-19 check found Yahoo chains current-only and Alpaca checks lacking adequate history and historic contract listings; the tested contract/date choices do not establish all possible coverage. A later paper suggests borrow-cost confounding, not demonstrated equivalence.

**2. Original claim and local evidence.** The card attributes to foundational papers the claim that steep negative put skew or high put implied volatility precedes weaker stock returns; the local record supplies no effect size or sample window, so those details remain unknown. No local performance study was run. A 2026-07-19 data check found Yahoo chains current-only and Alpaca checks without adequate historical bars or past contract listings for the tested choices; that does not establish that all possible free data are unavailable. [Detail](option-implied-volatility-skew-as-a-return-predictor.md#details).

**3. What has changed.** No verified replacement data identified locally; a paid vendor is not mandatory if suitable free history is found. **4. Test and use feasibility.** Need time-valid contract identities and historical listings, bid/ask, strike/expiry availability, corporate actions, dead-stock coverage, executable prices, costs and taxes. **5. Windows and prior attempts.** Source paper samples and endpoints unknown, retrieve originals; no local strategy window established. Historical screens are exploratory; forward sessions must begin after registration. **6. Open questions.** Define moneyness, expiry, skew convention and underlying holding or options execution; verify data rights and point-in-time coverage first.

**Evidence.**

- [detail](option-implied-volatility-skew-as-a-return-predictor.md#details)

**Unknowns.** Exact day-level end dates and cost/tax provenance are unresolved where stated above; resolve them from original run artifacts. Source-paper samples and data availability are unknown where stated; retrieve the cited source papers and provider metadata before any new test.
