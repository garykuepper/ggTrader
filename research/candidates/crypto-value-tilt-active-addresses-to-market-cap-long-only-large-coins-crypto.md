# A26. Crypto value tilt: active addresses to market cap (long-only, large coins) *(crypto)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a26-crypto-value-tilt-active-addresses-to-market-cap-long-only-large-coins-crypto).

## Details

- Mechanism: Each month, rank the 10 to 20 most liquid coins by active addresses divided by market cap and hold the top third.
- Compare with the same universe held statically and with BTC alone.
- Result as recorded: The source is a long-short
  factor on more than 4,000 assets. A long-only, large-coin, monthly
  version is untested.
- Terms: A long-short factor buys one group of coins and shorts another. The proposed long-only rule buys coins without short positions.
- Sources: Cong, Karolyi, Tang and Zhao, “Crypto Value, Factor Pricing, and Market Segmentation,” *Management Science* (2026). The abstract was verified via search.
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
- How it differs from what's already been tried: The rule ranks coins against each other by a fundamental measure. The nearest prior work is the per-coin technical study and A22.
- Result as recorded: The entry cites the 2026-06 per-coin
  technical WFO (wider universes surfaced more borderline coins, never a
  strong one).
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
