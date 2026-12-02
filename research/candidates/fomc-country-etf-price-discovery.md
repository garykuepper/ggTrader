# B2. FOMC country-ETF price discovery

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b2-fomc-country-etf-price-discovery).

## Details

- Prior draft: Item 3, Tier 1, "High" confidence for a standalone spillover trade.
  - The magnitude was corrected. The trading rule is unproven and needs its own test.
- Mechanism: The original spillover trade enters after a country ETF's early reaction and holds for the gap when the local market opens.
- Sources: Fatih Kansoy (Oxford), "The Immediate Global Impact of US Monetary Policy" (SSRN 5871422). The working paper was verified and the draft used here is current.
- Result as recorded: the current draft reports approximately $150–300
  billion in non-U.S. equity repricing for a one-standard-deviation shock
  (a range), not a single fixed "$280 billion" figure as previously stated.
  An earlier abstract/version may have used a different point estimate;
  use the range from the current draft. The paper also notes announcement
  effects do not fully reverse.
- Price discovery: The evidence is strong that U.S.-listed country ETFs quickly and accurately reflect FOMC shocks while local markets are closed.
  - The evidence alone does not show that a trader can observe the ETF's first 15–30 minute reaction (1), enter after it (2) and earn abnormal returns while waiting for the local market to reopen (3).
  - By the time a trader sees the ETF's reaction and acts, the ETF already reflects the news. A gap at the local market's open shows that the ETF's early price move was right. The local market gap does not automatically yield additional profit in the ETF. It does not show an opportunity for another ETF trade.
- Proposed name and tests: "FOMC country-ETF price discovery and residual continuation test."
  - One proposed trade enters immediately on an independently measured rate surprise.
  - The other enters after observing the ETF's reaction. Measure the return directly from entry to exit before calling it a strategy.
- Data requirements: FOMC calendar and intraday country-ETF data are free or cheap.
- How it differs from what's already been tried: Markets outside the U.S. trade at different hours. The difference in hours lets U.S.-listed ETFs reflect news from scheduled macroeconomic events before local markets open.
- Evidence status: Oxford working paper rated peer-reviewed quality.
- Rule correspondence: High for price discovery. Low to medium for the originally proposed retail rule, which needs a direct test.
- Implementation class: Retail or professional.
- Validation stage: Literature only for the mechanism. The proposed rule has no test yet.

## Original status

Status: untriaged; rename applied, treat the two entry variants (trade
the surprise directly vs. trade after the ETF's reaction) as two separate
hypotheses to test.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: needs investigation
- Next action: Establish free historical surprise timestamps and intraday ETF coverage before framing two separate entry hypotheses.

**Priority rationale.** Interesting event mechanism, but the observed ETF reaction can occur before a trader enters and intraday data and execution are unproven.

**1. Purpose (fact):** Separately study immediate entry on an independently measured rate surprise and entry after 15–30 minutes for residual ETF returns. [B2 detail, Proposed name and tests](../candidates/fomc-country-etf-price-discovery.md#details).

**2. Evidence (recorded claim):** Kansoy's working paper estimates $150–300 billion foreign-equity repricing for a one-standard-deviation shock; US-listed ETFs quickly reflect news. This does not prove returns after the observed move. The corrected-harness A7 FOMC drift no-go concerns pre-announcement Treasury entries, a different market and timing; it is not a test of B2. [Verdict roster](../RESEARCH_SNAPSHOT.md), [A7 report](../allocation/fomc-drift/2026-07-20-fomc-drift-nogo.md). Card reports literature only; independent prior-test search remains necessary. [B2 detail, Price discovery](../candidates/fomc-country-etf-price-discovery.md#details).

**3. Change (inference):** Corrected interpretation makes the post-reaction return itself the question; no verified new evidence changes a prior verdict.

**4. Feasibility (unknown):** Event timestamp, surprise availability, ETF minute history, stale quotes, trade spread and latency, closures, fund continuity, delistings, taxes and SPY-matched performance are unverified. Document free sources and historical instrument universe before proceeding.

**5. Windows (unknown):** Paper sample and any prior local event windows require source and ledger review; do not call overlapping observations held out.

**6. Open:** Specify surprise source and threshold, countries, entry and exit timestamps and execution assumptions. Compare the two separately with costs and taxes; investigate data first.
