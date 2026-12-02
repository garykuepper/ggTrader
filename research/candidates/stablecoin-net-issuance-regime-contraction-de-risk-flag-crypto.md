# B15. Stablecoin net-issuance regime / contraction de-risk flag *(crypto)*

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b15-stablecoin-net-issuance-regime--contraction-de-risk-flag-crypto).

## Details

- Mechanism: Measure the net change in combined USDT and USDC supply over the prior 7 to 28 days.
  - In the exposure rule, the report's better-supported B2, cut BTC weight when supply contracts past a threshold. Never increase exposure.
  - The report's A4 entry rule sets full weight on expansion. The case for A4 is weaker because the evidence disputes the direction of causality.
- Sources: Griffin and Shams, *JF* 75(4), 2020, used hourly data from 2017–18. The source was not re-checked.
  - Ante, Fiedler and Strehle, *FRL* 41, 2021, studied issuance events. The source was unchecked.
  - Saggu, *FRL* 49, 2022, studied the minutes after mints. The source was unchecked.
  - Counterevidence: Kristoufek, *FRL* 43, 2021, was verified. The study found no support for stablecoins boosting prices. Issuance reacts to prices.
  - All of the published evidence is intraday or event-based. The daily rule has a proposed mechanism only.
- Why it's plausible: Stablecoins provide the cash side of offshore crypto trades. Net issuance can stand in for new dollar capital.
  - If Kristoufek is right, the signal reflects earlier price momentum. The rule must beat A16 to rule out that explanation.
- Data requirements: The chain records mint and burn events, when coins are created and removed. The records are available from the time of each event and do not change.
  - Rebuild supply from the chain from about 2019. Aggregator series may be revised.
- How it differs from what's already been tried: The prior ideas also use stablecoins. B1 uses events when a stablecoin moves away from its target price. B11 uses stablecoin trading volume to forecast volatility. The new input is supply growth as an estimate of flows.
  - Consider testing B1, B11 and B14 together as one overlay family with one pre-registered winner in place of three separate studies.
- Evidence status: Peer reviewed for intraday effects. Direction disputed.
- Rule correspondence: Mechanism only.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: untriaged; low.

## Candidate audit 2026-12-02

- Type: overlay
- Priority: low
- Disposition: blocked
- Next action: If crypto is reopened, inventory point-in-time USDT/USDC chain coverage and verify the competing issuance studies before designing the flag.

**Priority rationale.** The directional mechanism is disputed and constructing complete supply across chains is substantial work for an untested daily rule.

**1. What it is and what it is for.** Trim BTC only when combined USDT/USDC supply contracts over 7–28 days; B1 tracks depegs, B11 uses volume, B14 uses carry, and A16 is the momentum comparison.
**2. Original claim and local evidence.** Card records Griffin and Shams (2017–18 hourly sample), Ante et al. and Saggu as unchecked, and Kristoufek (2021) as counterevidence: no support for stablecoins pushing prices up. Event/intraday evidence does not establish the daily rule. Local same-date after-tax BTC/SPY returns, drawdown, failed checks and halts are not stated.
**3. What has changed.** Issuance data may enable inquiry but cannot settle causation, overturn any historic verdict, or justify reopening the parked area by itself.
**4. Test and use feasibility.** Card proposes reconstruction from mint/burn events from about 2019; complete chains, migrations, bridges, revisions, mint timestamps and availability need verification, including avoiding double counting. Compare after-tax return and drawdown against static BTC, A16 and SPY on common dates with realistic fills. No equity dead-stock selection universe applies.
**5. Windows and prior attempts.** Griffin–Shams sample 2017–18 is recorded, exact endpoints unknown; remaining papers' dates and related local windows require source review. No fresh interval is established. Only sessions after registration count prospectively.
**6. Open questions.** Verify competing studies and complete source coverage; set observation window, contraction threshold, trim, restore logic and execution in a brief.
**Evidence.** [stablecoin-net-issuance-regime-contraction-de-risk-flag-crypto.md](stablecoin-net-issuance-regime-contraction-de-risk-flag-crypto.md), Details and Original status; [WEB_RESEARCH_CANDIDATES.md](../WEB_RESEARCH_CANDIDATES.md), 2026-10-25 citation checks and B15 card; [next_steps.md](../../docs/next_steps.md), owner decisions.

**Unknowns.** The missing source, data, rule and prior-result facts and the steps to resolve them are identified in questions 2 and 4–6 above.
