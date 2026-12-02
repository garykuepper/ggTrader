# B7. Excess Bond Premium (EBP) intermediary-risk overlay

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b7-excess-bond-premium-ebp-intermediary-risk-overlay).

## Details

- Mechanism: Cut SPY exposure when the Excess Bond Premium (EBP) widens sharply. The EBP is the credit spread, or yield difference, after allowance for expected default.
  - A sharp widening can signal strain on dealers' balance sheets.
- Sources: Simon Gilchrist and Egon Zakrajšek, "Credit Spreads and Business Cycle Fluctuations," AER 102(4), 1692–1720 (2012), verified. Favara et al., FEDS Notes (2016).
- Why it's plausible: Credit supply shocks precede downturns and forced reductions in borrowed exposure.
- Data requirements: Point-in-time data, the observations available as of each decision date, are the obstacle. The Federal Reserve publishes a monthly CSV and says "the entire history of the EBP may revise each month."
  - A historical test on the current file has lookahead because it uses revisions unavailable at the time.
  - A clean test needs archived monthly versions that are not known to exist publicly.
  - At minimum, use a lag and state the limitation explicitly.
- How it differs from what's already been tried: The driver comes from the credit market. It does not use equity prices.
- Evidence status: Peer-reviewed.
- Rule correspondence: Mechanism only.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: untriaged; blocked on point-in-time data.

## Candidate audit 2026-12-02

- Type: overlay
- Priority: medium
- Disposition: blocked
- Next action: Locate free dated historical EBP vintages and their publication times; current revised history alone cannot establish point-in-time signals.

**Priority rationale.** Credit stress is relevant to equity risk, but revision history blocks a clean signal reconstruction; priority does not imply readiness.

**1. Purpose (fact):** Reduce SPY as the excess bond premium, a credit spread adjusted for expected defaults, widens; related to B12 credit scaler and B5 equity-risk overlay. [B7 detail](../candidates/excess-bond-premium-ebp-intermediary-risk-overlay.md#details).

**2. Evidence (recorded claim):** Gilchrist and Zakrajšek provide credit-market mechanism evidence, not the proposed SPY sizing outcome. Card states literature only; confirm whether related tests exist. [B7 detail](../candidates/excess-bond-premium-ebp-intermediary-risk-overlay.md#details).

**3. Change (fact/inference):** The detail reports the Federal Reserve warns that all historical observations can revise each month. A lag on today's revised values does not recover vintages, so it cannot resolve revision lookahead; label any such exploration accordingly. No result is overturned.

**4. Feasibility (unknown):** Availability of free archived vintages, release schedule, coverage and identifiers needs direct verification. Without vintages, prospective collection is a possible separate proposal. Specify spreads, cash yield, taxes and after-tax return/drawdown versus same-date SPY; fund continuity and closure treatment remain relevant.

**5. Windows (unknown):** Paper sample and used local dates need paper and ledger review; revised recent history is not automatically fresh. Only post-registration sessions count prospectively.

**6. Open:** Define a widening threshold, signal publication lag, trim and restore rules, and seek vintages. A fixed lag alone does not correct revision bias.
