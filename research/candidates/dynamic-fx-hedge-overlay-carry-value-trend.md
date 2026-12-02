# A1. Dynamic FX hedge overlay (carry + value + trend) — RESOLVED, NO-GO (2026-07-20)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a1-dynamic-fx-hedge-overlay-carry--value--trend--resolved-no-go-2026-07-20).

## Details

- Result as recorded: *(Prior draft: item 4, Tier 1, "High" confidence.)*
- Result as recorded: Built and tested, clean NO-GO. Retail-proxy implementation (EWJ/DXJ +
EZU/HEZU hedged/unhedged pairs, carry via FRED short rates, PPP-value via
FRED CPI+spot, trend via price-ratio momentum). SPY is not the right
benchmark for this candidate, the decisive test compares the dynamic
strategy against static hedge-ratio baselines on the same instruments
(the paper's actual claim): dynamic OOS Sharpe 0.41 vs static 50/50's
0.66 and static 100%-hedged's 0.73; the dynamic strategy underperforms
every static alternative tested, not an eval-window or overfitting
rejection (WFE 1.10, healthy). Full report:
`research/allocation/fx-hedge/2026-07-20-fx-hedge-overlay-nogo.md`.
- Terms: FX means foreign exchange. PPP is purchasing power parity. CPI refers to the consumer price index. OOS is out of sample. Sharpe is return relative to volatility. WFE is walk-forward efficiency, how much of the tuning result survives on held-out data. See the [study report](../allocation/fx-hedge/2026-07-20-fx-hedge-overlay-nogo.md).
- Mechanism: Vary the hedge ratio, the share of international equity and bond exposure protected against currency moves. Use carry, the interest-rate difference between currencies, alongside purchasing power parity as a value signal and recent price trends.
- Sources: Castro, Hamill, Harber, Harvey & Van Hemert, *"The Best Strategies for FX Hedging,"* *Journal of Portfolio Management* 51(9) (2025). The publication was verified, and the review rated the source highly.
- Why it's plausible: Currency exposure isn't random noise.
  - Carry earns the difference between interest rates.
  - The value signal relies on exchange rates moving back toward purchasing power parity.
  - The trend signal reflects changes in prices as economic expectations shift.
- Data requirements: Spot exchange rates, interest-rate differences and consumer price data are free or cheap.
  - Specify the home currency and which assets have currency exposure.
  - Specify whether the hedge can take any intermediate ratio or only two settings. Set how often it is adjusted.
  - Specify how to replace expiring forwards and how to account for costs. A forward is an agreement to exchange currencies on a future date.
  - Switching between hedged and unhedged ETFs only approximates the paper's use of forwards.
- How it differs from what's already been tried: A separate currency hedge for international holdings. The hedge does not change equity entry rules.
- Evidence status: Peer-reviewed and published.
- Rule correspondence: Direct to close.
- Implementation class: Professional with forwards. Hedged and unhedged ETF pairs offer a retail approximation.
- Validation stage: Walk-forward OOS, rejected. Walk-forward testing uses successive periods of tuning and testing.
  - The source had the closest match to its proposed rule in the register, so the project tested it first.
  - The strong citation and plausible mechanism did not yield a viable rule against the paper's own static hedge benchmark. The "Rule correspondence" rating flags the risk that a rule can closely match the source and still fail in a test. A close match does not guarantee viability.

## Original status

Status: resolved, NO-GO. See `research/allocation/fx-hedge/2026-07-20-fx-hedge-overlay-nogo.md`.

## Candidate audit 2026-12-02

- Type: overlay
- Priority: low
- Disposition: retain existing conclusion
- Next action: Document point-in-time vintage and after-tax limits before reconsidering the ETF hedge approximation.

**Priority rationale and 1. What it is and what it is for.** Dynamic currency hedge for international exposure, related to A6's hedge sizing. Low because its two-pair ETF implementation lost to simpler same-asset baselines, and generalizing needs additional historical instruments. [Card and detail](../candidates/dynamic-fx-hedge-overlay-carry-value-trend.md#details).

**2. Original claim and local evidence.** Castro et al. claim dynamic hedges can outperform static hedges. The [July report §§1–2](../allocation/fx-hedge/2026-07-20-fx-hedge-overlay-nogo.md) tests EWJ/DXJ and EZU/HEZU: 2017-01-02–2026-06-30 dynamic Sharpe 0.41, CAGR 6.0%, drawdown -36.7%; static 50/50 0.66, 12.4%, -34.8%; static hedged 0.73, 14.7%, -35.9%; SPY 0.74, 15.2%, -33.7%. Dynamic lagged SPY by 9.2 percentage points/year; tax treatment and after-tax gap are unknown. Report says standard fees/slippage modeled but doesn't specify tax in the comparison. WFE 1.10. This is evidence about this proxy, not the paper's forward rule.

**3–4. What has changed and feasibility.** The [November verdict register](../VERDICT_REGISTER.md#study-fx-hedge-overlay) marks protocol and evidence UNRESOLVED, citing missing raw artifacts, anchor leak, duplicate-SPY contamination and unknown deflated-Sharpe units. It preserves the historical no-go and closes this specification, without proving no edge. Two pairs omit delisted HEWG/HEWU, causing selection limitations; monthly macro inputs had a conservative 45-day lag but actual historical release vintages and revisions need verification. ETF switching incurs spread, slippage and taxable gains, unlike forwards; verify distributions and execution. [Report §§1, 4, 6](../allocation/fx-hedge/2026-07-20-fx-hedge-overlay-nogo.md).

**5–6. Windows, prior attempts and open questions.** WFO began 2016-01; exact evaluation end flag unknown, recover raw provenance. Paper abstract's history reaches 1973, end unknown. Resolve vintage availability, full ticker closure history, precise signal weights and after-tax accounting before specifying a new test; the used 2017–2026 window is exploratory for future work.

**Evidence and unknowns.** The linked sources above identify the evidence and its locators. Missing dates, tax treatment, source details and data availability are unknown where stated; resolve each through the cited source, raw provenance or a dated data inventory before proposing a test.
