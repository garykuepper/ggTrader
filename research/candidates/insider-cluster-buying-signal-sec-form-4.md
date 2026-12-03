# 1. Insider cluster-buying signal (SEC Form 4) — RESOLVED, NO-GO (2026-07-19)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#1-insider-cluster-buying-signal-sec-form-4--resolved-no-go-2026-07-19).

## Details

- Result as recorded: `research/stock-signals/insider-cluster/2026-07-19-insider-cluster-buy-nogo.md`. The highest-effort
candidate built this session, full SEC EDGAR Form 4 pipeline
(`form4_data.py`), 833,158 transaction rows across 764 SP500 symbols since
2015, ~24-hour rate-limited backfill. Initial long-window SP500 test
looked distinctive (Sharpe 0.76 near-tied SPY, shallowest drawdown and
lowest core-correlation of any candidate this session at 0.382), but
following the process lesson from PEAD's closure, a matched-window retest
against the deployed blend's own 2021-2026 validation window showed real
underperformance (Sharpe 0.39 vs SPY 0.58), and a 4-sleeve blend test
confirmed no improvement (Sharpe 1.14→1.12, MaxDD -5.39%→-5.45%). Third
diversification-sleeve candidate rejected this way this session (after
`idio_vol` and `pead`), moderate-to-low core-correlation alone hasn't
been sufficient in any case tested so far. `form4_data.py` and the
833,158-row backfill remain reusable for any future insider-transaction
work (e.g. parked candidate #6).
- Terms: Sharpe is return relative to volatility. MaxDD is maximum drawdown, the largest peak-to-trough loss.
- Mechanism: Buy a basket when 3+ distinct insiders make open-market purchases, reported under code "P", within about 2 weeks. Eligible insiders are officers, directors and holders of 10%+.
  - Exclude 10b5-1 transactions, option exercises and grants.
  - Hold the basket for 6 months to a year.
- Sources: Cohen, Malloy and Pomorski, "Decoding Inside Information" (JF 2012). The authors distinguish routine and opportunistic trades. The excess return is concentrated in opportunistic trades.
- Data requirements: Free EDGAR Form 4 XML is available since about 2003. OpenInsider or secform4.com can support prototyping.
- How it differs from what's already been tried: The signal tracks corporate-insider intent. It does not use stock prices or volume and would be an independent component of the existing ensemble.
- Study report: [Insider cluster-buying test](../stock-signals/insider-cluster/2026-07-19-insider-cluster-buy-nogo.md).

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: retain existing conclusion
- Next action: Keep this study parked under the owner direction; any later separately specified variant needs verified dates, costs, taxes and filing availability.

**Priority rationale.** A failed matched comparison and the existing pipeline make a repeat low value without a specific new hypothesis.

**1. What it is and what it is for.** Multiple insiders' open-market purchases may signal information; related to #6's insider records but a different event. Original rule uses at least three distinct purchasers within about two weeks and excludes scheduled trades. [Detail](insider-cluster-buying-signal-sec-form-4.md#details).

**2. Original claim and local evidence.** Cohen, Malloy and Pomorski distinguish routine from opportunistic insider trades and report that the signal is concentrated in opportunistic trades; the local rule uses clustered open-market purchases, not that complete classification. The [study, sections 1–2](../stock-signals/insider-cluster/2026-07-19-insider-cluster-buy-nogo.md#2-quantitative-performance-context) reports long window 2015-06 to 2026-07, Sharpe 0.76 vs 0.77 SPY, strategy CAGR 13.7% (SPY CAGR not reported), 29/40 gate passes and drawdown −21.0% vs SPY −33.7%. On 2021-01 to 2026-04, Sharpe was 0.39 vs 0.58, CAGR 7.6% vs 13.0%, drawdown −24.9% vs −22.1%; matched walk-forward efficiency was 0.82. At 1.0 maximum leverage the blend Sharpe fell 1.14 to 1.12, CAGR 9.92% to 9.83%, drawdown −5.39% to −5.45%. These are month labels, not exact endpoints; after-tax status unknown.

**3. What has changed.** No evidence located that changes the conclusion; better combined data alone does not overturn it. **4. Test and use feasibility.** SEC filing timestamps and identity matching must prevent use before disclosure; point-in-time membership, dead stocks, execution, turnover, costs and taxes require verification; reported backfill spans 2015 onward. **5. Windows and prior attempts.** Both reported windows used; source-paper sample unknown, retrieve paper; fresh scoring requires post-registration sessions. **6. Open questions.** Exact windows/settings, filing delays, identity and historical coverage require source/provenance checks before a new specification.

**Verdict reconciliation.** The [verdict register](../VERDICT_REGISTER.md#study-stocks-insider-cluster-buy) preserves the historical NO-GO and closure of this specification, while marking protocol and affected performance inference **UNRESOLVED**. It identifies duplicate SPY rows, anchor leakage and deflated-Sharpe unit issues, missing registration and raw evidence, and incomplete code verification; these limitations prevent validating or retrospectively rescoring the reported outcome. The register also flags a day shift of unknown impact. The [event-timing audit](../audits/event-timing/2026-10-21-event-timing-audit.md#insider-cluster-buying-form-4) found that the original signal used transaction dates before disclosure and recorded impossible transaction-after-filing dates; date anomalies require quarantine, not assumed correction. The [dated database inventory](../../docs/archive/database-inventory-2026-11-23.md) records impossible years in Form 4 data; filter impossible dates before calculating date minima or maxima. The register leaves statistical power unknown. Its [decision](../audits/event-timing/2026-10-23-event-timing-audit-decision.md) leaves insider feasibility unresolved; the [timestamp amendment](../audits/event-timing/2026-10-23-insider-acceptance-time-amendment.md) remains draft. The owner has parked this work in [next steps](../../docs/next_steps.md#later).

**Evidence.**

- [Detail](insider-cluster-buying-signal-sec-form-4.md#details)
- [study, sections 1–2](../stock-signals/insider-cluster/2026-07-19-insider-cluster-buy-nogo.md#2-quantitative-performance-context)
- [verdict register](../VERDICT_REGISTER.md#study-stocks-insider-cluster-buy)
- [event-timing audit](../audits/event-timing/2026-10-21-event-timing-audit.md#insider-cluster-buying-form-4)
- [dated database inventory](../../docs/archive/database-inventory-2026-11-23.md)
- [decision](../audits/event-timing/2026-10-23-event-timing-audit-decision.md)
- [timestamp amendment](../audits/event-timing/2026-10-23-insider-acceptance-time-amendment.md)
- [next steps](../../docs/next_steps.md#later)

**Unknowns.** Exact day-level end dates and cost/tax provenance are unresolved where stated above; resolve them from original run artifacts. Source-paper samples and data availability are unknown where stated; retrieve the cited source papers and provider metadata before any new test.
