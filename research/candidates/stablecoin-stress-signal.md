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

## Candidate audit 2026-12-02

- Type: overlay
- Priority: medium
- Disposition: blocked
- Next action: Revisit historical depeg coverage and a fixed risk rule only if the owner reopens parked crypto research.

**Priority rationale.** Relevant to crypto risk and plausible mechanism, but crypto is parked by the owner; minute-level execution and coverage are unresolved and there is no local return result. [Next steps](../../docs/next_steps.md).

**1. Purpose (fact):** Stablecoin departure from its target price triggers lower crypto exposure or tighter limits; related to B11/B15 liquidity overlays and B14 crash trim. A directional short needs an independent directional signal. [B1 detail, Mechanism and Recommended use](../candidates/stablecoin-stress-signal.md#details).

**2. Evidence (recorded claim):** Perez Riaza and Gnabo report near-fivefold BTC/USD jump probability within five minutes; jumps can go either way. Ma et al. describe concentrated arbitrage and peg fragility. This is not evidence of profitable shorts or a validated overlay. Card calls it literature only; independently check prior tests. [B1 detail](../candidates/stablecoin-stress-signal.md#details).

**3. Change (inference):** Corrected direction claim narrows this to risk control; it does not erase any past result. No newly verified dataset identified.

**4. Feasibility (unknown):** Free exchange bars are asserted, but historical venue coverage, delistings, stablecoin price quality, signal-to-order latency, spreads, liquid options, taxes and after-tax return/drawdown versus SPY over matching dates are unverified. Check venue archives and timestamped sample data, and specify exposure plus benchmark; delisted crypto instruments and exchange failure matter.

**5. Windows (unknown):** Both paper samples and locally used windows remain to be located; investigate the papers and ledger. Reserve genuinely unused history for held-out evidence, and separately label used-date exploration.

**6. Open:** Define peg, venue, threshold, persistence, response, restoration and risk costs; inspect source data before proposing a test. No test is queued.
