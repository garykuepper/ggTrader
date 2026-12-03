# A26. Crypto value tilt: active addresses to market cap (long-only, large coins) *(crypto)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a26-crypto-value-tilt-active-addresses-to-market-cap-long-only-large-coins-crypto).

## Details

- Mechanism: Each month, rank the 10 to 20 most liquid coins by active addresses divided by market cap and hold the top third.
- Compare with the same universe held statically and with BTC alone.
- Result as recorded: The source is a long-short
  factor on more than 4,000 assets. A long-only, large-coin, monthly
  version is untested.
- Terms: A long-short factor buys one group of coins and shorts another. The proposed long-only rule buys coins without short positions.
- Sources: Cong, Karolyi, Tang and Zhao, "Crypto Value, Factor Pricing, and Market Segmentation," *Management Science* (2026). The abstract was verified via search.
- Result as recorded: Additional source: Liebi (St. Gallen), with a value premium
  on the same ratio, about 2.1 pp/week across 652 assets.
- Terms: pp/week means percentage points per week.
- Context: Borri, Liu, Tsyvinski and Wu, *ARFE*, 2026, discuss liquidity, costs and survivorship. The citation was unchecked.
- Why it's plausible: On-chain usage is the nearest thing to a fundamental measure. The authors frame the premium as compensation for activity risk.
- Data requirements: Coin Metrics community active addresses are revisable.
  - Community history was cut back in late 2025, according to an unchecked report claim.
  - Save snapshots now and treat backfilled values as data unavailable at the time.
  - C11 fixes the revision problem for BTC only. It does not cover other chains.
  - Coin selection needs the list of coins that qualified on each date so that coins that did not survive stay in the test when eligible.
  - Alpaca supports few coins, which shrinks the universe further.
- How it differs from what's already been tried: The rule ranks coins against each other by a fundamental measure.
- Result as recorded: The nearest arcs are the 2026-06 per-coin
  technical WFO (wider universes surfaced more borderline coins, never a
  strong one) and A22.
- Terms: WFO is walk-forward optimization.
- Result as recorded: The equity factor-screen NO-GO (2026-10-21) is the
  prior that long-only versions of long-short factors lose most of the
  premium.
- Evidence status: Peer reviewed.
- Rule correspondence: Close adaptation from a broad factor that buys and shorts to a rule that buys only the top-ranked coins.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: untriaged; low; data revision plus survivorship plus the
long-only haircut.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: blocked
- Next action: Keep crypto parked and assess dated multi-chain snapshots and delisted-coin coverage if that scope changes.

**Priority rationale.** The long-only large-coin adaptation differs substantially from the broad long-short factor, and reconstructing unrevised data and survivors is difficult.

**1. What it is and what it is for.** Monthly rank 10–20 liquid coins by active addresses divided by market capitalization and hold the top third; compare A22 and C11, the latter covers BTC snapshots only. [Detail](#details).
**2. Original claim and local evidence.** Page records Cong et al. (2026) studied a long-short factor over 4,000-plus assets, and attributes about 2.1 percentage points weekly to Liebi across 652 assets; the latter source/year, sample and cost/tax assumptions need original-paper verification. The proposed rule has no local result or matched SPY comparison. The [2026-06-08 per-coin edge search](../../docs/archive/edge_search_report_2026-06-08.md), [2026-05-12 fee-sweep closure](../../docs/superpowers/closures/2026-05-12-wfo-textbook-reset-and-venue-migration.md) and [2026-10-21 equity factor-screen NO-GO](../stock-signals/factor-screen/2026-10-21-factor-screen-nogo.md) are related attempts, not proof this rule was tested. The reports identify run directories and snapshots, but the underlying artifacts and exact per-coin test endpoints remain unverified. The May sweep found 0 of 231 combinations passed all checks at Kraken taker cost; the June report found no robust edge and all passing portfolios lagged buy-and-hold BTC.
**3. What has changed.** The owner has paused crypto research ([next steps](../../docs/next_steps.md#later)). Revisable Coin Metrics data and C11's BTC-only scope limit reproducibility; neither automatically invalidates the factor or establishes this rule's failure.
**4. Test and use feasibility.** Need dated publication and archived revisions for each chain, market-cap supply histories and timestamps, a historical liquid universe including delistings, cross-venue identifiers and pricing, executable supported assets, costs and tax lots. The detail's claim of a 2025 cutback in community history is unchecked; verify with provider records.
**5. Windows and prior attempts.** Source paper sample endpoints and exact prior local test windows are unknown; obtain papers and raw records, using the dated reports linked above. No fresh holdout identified. Backfilled revised data cannot simply be treated as known at the time; post-registration sessions alone count prospectively.
**6. Open questions.** Define chain-comparable address measure, adjusted supply, liquidity screen, rebalance and trade rules; audit data and compare static same-universe holdings, BTC and SPY on matched dates after costs and taxes.

**Evidence and unknowns.** [Owner crypto pause](../../docs/next_steps.md#later). The links above identify the local evidence; source-paper details, missing dates, data availability and other unresolved facts are identified with ways to verify them in the numbered answers.
