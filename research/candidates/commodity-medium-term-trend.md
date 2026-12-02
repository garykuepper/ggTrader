# A3. Commodity medium-term trend — RESOLVED, NO-GO (2026-07-20)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a3-commodity-medium-term-trend--resolved-no-go-2026-07-20).

## Details

- Result as recorded: *(Prior draft: part of item 2/3, Tier 1, split, see A2.)*
- Terms: A2 is the Commodity carry (standalone) entry, see [its page](commodity-carry-standalone.md).
- Result as recorded: Built and tested, clean NO-GO. 14-ETF single-commodity universe
(metals/energy/ags), 12-1 cross-sectional momentum + market-wide vol-
regime filter. 50-fold WFO: OOS Sharpe 0.13 vs SPY 0.74, MaxDD -37.0%
(worse than SPY's -33.7%), gate pass 54%, aggregate WFE undefined, regime
halt active despite 82% fold-stability for the recommended combo, the
vol-regime filter did not prevent a deeper-than-equity drawdown. Full
report: `research/allocation/commodity-trend/2026-07-20-commodity-trend-nogo.md`.
- Terms: WFO is walk-forward optimization. OOS is out of sample. Sharpe is return relative to volatility. MaxDD is maximum drawdown, the largest peak-to-trough loss. WFE is walk-forward efficiency, how much of the tuning result survives on held-out data. The regime halt overrides the recommended settings with a fallback. See the [study report](../allocation/commodity-trend/2026-07-20-commodity-trend-nogo.md).
- Mechanism: Rank liquid commodity futures or exchange-traded funds (ETFs) by 12-1 month momentum, which skips the most recent month. Use a rule based on the market's level of volatility to try to avoid crashes.
- Sources: Bloomberg Professional Services, *"Capturing curve, carry and trend premia in commodity markets"* (Feb 2026). The review verified that it exists. It is practitioner commentary on Bloomberg's BERY index and is not independent research.
- Why it's plausible: Prices can adjust slowly to shocks in supply or demand.
- Data requirements: Broad commodity ETFs can approximate directional trend reasonably well.
- How it differs from what's already been tried: The register gives the same comparison as [A2, Commodity carry](../WEB_RESEARCH_CANDIDATES.md#a2-commodity-carry-standalone).
- Evidence status: Practitioner.
- Rule correspondence: Close adaptation.
- Implementation class: Retail with ETFs.
- Validation stage: Walk-forward OOS, rejected.

## Original status

Status: resolved, NO-GO. See `research/allocation/commodity-trend/2026-07-20-commodity-trend-nogo.md`.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: retain existing conclusion
- Next action: Preserve the 14-fund result and check closed-fund coverage before any materially different commodity trend proposal.

**Priority rationale.** Low priority because the tested proxy lagged SPY and further work needs better fund coverage.

**1–2. What it is, original claim and local evidence.** Cross-sectional 12-minus-1-month commodity ETF momentum and volatility cash filter, related but distinct from A2 and A4. [July report §§1–2](../allocation/commodity-trend/2026-07-20-commodity-trend-nogo.md) records WFO evaluation start 2013-01-01, end unspecified, 50 folds: Sharpe 0.13 versus SPY 0.74, CAGR 1.0% versus 13.8% (12.8 percentage points/year behind), drawdown -37.0% versus -33.7%; 27/50 gate passes, undefined aggregate WFE and active regime halt despite 41/50 selection stability. Fees, taxes and exact OOS dates unknown; recover raw run before calling it an after-tax comparison. The Bloomberg source is practitioner product commentary, not independent research.

**3–4. What has changed and feasibility.** The [November verdict register](../VERDICT_REGISTER.md#study-commodity-trend) marks protocol and evidence UNRESOLVED: missing raw artifact and brief, anchor leak, duplicate-SPY contamination and unknown deflated-Sharpe units prevent validation. It preserves the no-go and closes this specification. The [implementation audit §2.3](../audits/implementation/2026-07-25-strategy-implementation-audit.md) separately measured approximately 2014-01–2026-06 buy-and-hold DBC Sharpe 0.24, CAGR 2.6%, drawdown -59.9%; PDBC 0.31, 4.0%, -49.5%; GSG 0.11, 0.1%, -76.9%; SPY 0.85, 14.0%, -33.7%. These independently measured SPY figures are distinct from the original report figures above, and exact dates, costs and tax are unknown. Against those commodity benchmarks the reported strategy drawdown was shallower, while Sharpe trailed DBC and PDBC. 14 active funds were selected; BAL and JJC were excluded as delisted, so survivorship and actual tradability need review. Historical fund distributions, roll exposure, trading spreads and taxable events require explicit accounting. The proxy is not a direct futures-index replication. [Report §§4, 6](../allocation/commodity-trend/2026-07-20-commodity-trend-nogo.md).

**5–6. Windows, prior attempts and open questions.** OOS endpoints and source sample are unknown; locate raw provenance. Define universe as known on each date, exact filter and costs, and compare with passive commodity funds plus SPY; use new forward sessions after registration for fresh evidence.

**Evidence and unknowns.** The linked sources above identify the evidence and its locators. Missing dates, tax treatment, source details and data availability are unknown where stated; resolve each through the cited source, raw provenance or a dated data inventory before proposing a test.
