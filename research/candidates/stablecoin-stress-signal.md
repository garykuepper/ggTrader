# B1. Stablecoin stress signal

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b1-stablecoin-stress-signal).

## Details

- Prior draft: Item 8, Tier 2, "High" confidence. The venue and the claim about price direction were corrected.
- Mechanism: Use a stablecoin depeg, a departure from its target exchange rate, to detect stress in the systems that provide collateral and settle crypto trades.
- Sources: Perez Riaza & Gnabo, "From depegs to jumps," Journal of International Money and Finance 155 (2025), verified.
- Result as recorded: a Tether depeg
  raises BTC/USD jump probability nearly fivefold within 5 minutes.
- Sources: Ma, Zeng & Zhang, "Stablecoin Runs and the Centralization of Arbitrage," NBER WP 33882 (2025), verified.
- Venue correction: The Ma, Zeng and Zhang paper was accepted at the Review of Financial Studies. The prior draft's Journal of Finance attribution was not correct.
  - The lead author's own faculty page (yimingma.com) confirms the correction and lists the venue as "Review of Financial Studies, Accepted," specifically.
  - The faculty page also mentions the IMF Global Financial Stability Report and coverage from the Financial Times, Forbes and NPR.
- Result as recorded: the depeg paper documents a sharp increase in
  the *probability and magnitude* of BTC price jumps; it does not
  establish that the expected jump is reliably negative.
- Mechanism correction: Price jumps can go in either direction. A depeg does not guarantee a short opportunity.
  - The paper on stablecoin runs and concentrated arbitrage explains why pegs are structurally fragile. It doesn't make every depeg an automatic short signal.
- Recommended use: Reduce leverage, reduce position size or tighten risk limits. Where options are liquid, the signal can prompt the purchase of convexity.
  - Do not short unconditionally. Take a directional short only if an independently validated signal agrees on the direction of the price move.
- Data requirements: Recent exchange-level minute bars are free through exchange APIs or tools such as CCXT.
  - Data quality across exchanges is the main practical risk, particularly around delistings.
- How it differs from what's already been tried: The signal tracks stress in crypto collateral and settlement from the way those markets operate.
- Evidence status: Peer-reviewed for both papers. One is now at a leading journal.
- Rule correspondence: For price direction, the papers support only the mechanism. Price jumps can go either way.
- Implementation class: Professional.
- Validation stage: Literature only.

## Original status

Status: untriaged; scope as a risk overlay, not a standalone
directional strategy, per the correction above.
