# A7. Pre-FOMC long-Treasury drift — RESOLVED, NO-GO (2026-07-20)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a7-pre-fomc-long-treasury-drift--resolved-no-go-2026-07-20).

## Details

- Result as recorded: *(Prior draft: item 11, Tier 3, "Medium" confidence, sourced to an
unverified "AEA 2026 draft." Citation now replaced with a verified,
current, directly-on-point paper, upgraded from parked/Tier-3 status.)*
- Result as recorded: Built and tested, clean NO-GO. New `fomc_calendar.py` (free Fed
calendar scraper, 122 scheduled meeting dates 2011-2026) + `fomc_drift`
strategy (long TLT/IEF/EDV the day before, exit at/after). Full 54-fold
WFO: OOS total return 0.45% over 13.5 years (essentially flat),
Sharpe 0.10, WFE 0.44 (below this project's 0.50 overfitting floor),
regime halt active (winning combo unstable, selected in only 14/54
folds). Not an eval-window or data-quality artifact, a genuine "no
exploitable drift in this implementation" result. Full report:
`research/allocation/fomc-drift/2026-07-20-fomc-drift-nogo.md`.
- Terms: FOMC is the Federal Open Market Committee. WFO is walk-forward optimization, which tunes and tests settings in successive periods. OOS is out of sample. Sharpe is return relative to volatility. WFE is walk-forward efficiency, how much of the tuning result survives on held-out data. The regime halt responds to unstable settings. See the [study report](../allocation/fomc-drift/2026-07-20-fomc-drift-nogo.md).
- Mechanism: Buy TLT, IEF or EDV on the day before scheduled FOMC meetings. Exit at or around the announcement.
- Sources: The register replaced the unverified "AEA 2026 draft" with Jun Pan & Qing Peng, *"The Pre-FOMC Drift in Long-Term Treasury Bonds"* (current draft June 2, 2026). The review verified the paper. It also circulated as *"The Pre-FOMC Drift and the Secular Decline in Long-Term Interest Rates"* in the AEA 2026 conference program.
  - The authors report positive, statistically significant long-Treasury returns on the day *before* scheduled announcements, earlier than the equity pre-FOMC drift. The returns are concentrated at longer maturities.
  - The authors attribute the drift mainly to the term premium and to uncertainty resolving, as measured by a pre-announcement drop in the MOVE index.
  - The authors explicitly compare their finding with Lucca & Moench (2015)'s original 24-hour window for equities.
  - Neuhierl & Weber's "Monetary Momentum" (NBER WP 24748) was verified separately. It is a valid related reference. Do not use the related reference as the principal citation for this Treasury timing rule. The Pan and Peng paper directly addresses the rule.
- Why it's plausible: The proposed explanation is an uncertainty premium. Higher labor-market uncertainty predicts a larger drift. A fall in the MOVE index before the announcement indicates that uncertainty is easing.
- Data requirements: Daily TLT, IEF and EDV prices and the FOMC calendar are free.
  - Define the event window precisely before testing. It can run from the previous close to the announcement open or use another interval.
- How it differs from what's already been tried: The rule follows the calendar of a specific event and has a direct, current (2026) academic source.
- Evidence status: Current working paper from a credible institution, SAIF at Shanghai Jiao Tong (June 2026).
- Rule correspondence: Direct.
- Implementation class: Retail or Professional.
- Validation stage in the initial literature review: Literature only. The result was recent and had not seen broad independent replication outside the paper. The register does not treat the rule as an established production anomaly. Treat it as a candidate for replication.
- Additional source (batch 2026-09-23): The batch proposed the rule again with Sebastian Hillenbrand, *"The Fed and the Secular Decline in Interest Rates,"* *Review of Financial Studies* 38(4), 981–1013 (2025). The review verified the source.
  - The paper finds that the three-day FOMC window captures the secular decline in Treasury yields. That is peer-reviewed support for the mechanism.
  - The batch corrected the Pan and Peng reference to SSRN 4764451.
  - Result as recorded: The day-before 10-year yield drop is 0.79 bp
    (t = -2.39) in the June 2026 draft, but 0.68–0.71 bp in the February 2025
    draft, so cite the draft date alongside the number.
  - Terms: A bp is a basis point, one hundredth of a percentage point.
  - Result as recorded: Quick sanity check,
    not a WFO result (`artifacts-2026-09-23-web-batch/`): holding TLT only
    on the trading day before each scheduled FOMC announcement gave Sharpe
    0.18 over 2021-02 → 2026-04 (41 events) and 0.39 over 2011-03 → 2026-04
    (120 events). IEF came out at -0.08 and 0.25. This is the corrected day
    -1 that the 2026-07-20 run missed, and it is still weak.
  - The note expected the queued `fomc_drift` retest to confirm the rejection. A reversal was not considered likely.
  - Result as recorded: Sizing caveat on the original report: the signals path sized each
    entry at `SIGNAL_POSITION_SIZE` = 3% of cash, so its "0.45% total return,
    essentially flat" is mostly a sizing artifact. Its Sharpe (0.10) is the
    number to compare. Set the size to 1.0 in the retest.

## Original status

Status: resolved, NO-GO. See `research/allocation/fomc-drift/2026-07-20-fomc-drift-nogo.md`.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: medium
- Disposition: needs investigation
- Next action: Reconcile the corrected event-day timing, cost assumptions and exact provenance before proposing any new event window.

**Priority rationale.** Medium priority because the corrected timing is informative, but the corrected results failed historical checks.

**1–2. What it is, original claim and local evidence.** Buy long-duration Treasury funds around scheduled FOMC announcements; Pan and Peng's June 2026 draft claims positive pre-announcement returns. The [July report §§1–2, 7](../allocation/fomc-drift/2026-07-20-fomc-drift-nogo.md) shows 54 folds from evaluation start 2012-01-01, end unknown, OOS total 0.45%, CAGR 0.03%, Sharpe 0.10, drawdown -1.2%, WFE 0.44 under the then floor, active halt and only 14/54 selection stability. The report gives SPY CAGR 14.8% as a historical reference, but matching dates and tax treatment are unverified. The later [candidate detail](../candidates/pre-fomc-long-treasury-drift.md#details) says original missed intended day and sized entries at 3%; thus flat return is substantially a sizing artifact, and the report's earlier assurance is superseded. The [September sanity output](../allocation/artifacts-2026-09-23-web-batch/sanity_checks_output.txt) gives these preliminary corrected day -1 results. For 2021-02-01–2026-04-30, SPY CAGR was 15.1%, Sharpe 0.91 and drawdown -24.5%; TLT was 0.4%, 0.18 and -3.8%; IEF was -0.1%, -0.08 and -2.1%. For 2011-03-01–2026-04-30, SPY was 13.8%, 0.84 and -33.7%; TLT was 0.9%, 0.39 and -3.8%; IEF was 0.3%, 0.25 and -2.2%. After modeled costs and before any unverified tax effect, TLT and IEF trailed SPY by 14.7 and 15.2 percentage points a year in the first window, and 12.9 and 13.5 points in the second. It assumes one basis point per side on switches and zero cash yield; tax is unknown. The [backlog](../WEB_RESEARCH_CANDIDATES.md#2026-09-28-batch--commodity-positioning-the-dollar-factor-credit-stress-sizing-crypto-trend) folds Hillenbrand’s ±1-day FOMC-window Treasury variant into A7; it is distinct from these day -1 checks.

**3. What has changed.** July addendum's unclustered gross mean difference was 0.113% per day, falling to 0.013% after 10 bp round-trip cost; it is superseded by the [corrected production-replica audit §§2, 4](../audits/production-replica/2026-10-19-production-replica-audit-nogo.md): WFE 0.244, unclustered gross/net t 3.619/1.572, then clustering by meeting date gives gross/net t 2.258/0.981 across 113 dates, net p 0.3288. The [timing amendment](../audits/production-replica/2026-10-19-production-replica-fomc-timing-amendment.md) excludes returns before entry. The [clustered artifact](../audits/production-replica/_fomc_clustered_event_study_20261020.json), evaluation 2012-01-01–2026-04-30, records mean daily event-minus-nonevent difference 0.17678% gross and 0.07678% net after 10 bp round-trip cost, with unknown tax. The net t 0.981 failed its then-registered 3.0 check and WFE 0.244 failed its then-registered 0.50 check; these are historical, not current requirements. Repeated ETF observations on the same date were correlated. The [November verdict register](../VERDICT_REGISTER.md#study-fomc-drift) classifies the corrected run INCONCLUSIVE and closes this specification, while the original WFO evidence and protocol are UNRESOLVED due to day shift, duplicate SPY data, anchor leak, uncertain deflated-Sharpe units and pre-entry event returns. The corrected WFO over evaluation 2012-01-01–2026-04-30 recorded 53 folds, 11/53 combined passes, 12/53 deflated-Sharpe passes, fallback in 47/53 and an active regime halt. OOS total return was +2.0823%, CAGR +0.15574%, Sharpe 0.6194 and drawdown -0.426%. The harness reported SPY CAGR 13.9%, Sharpe 0.86 and drawdown −33.7%, the historical harness aligned SPY to stitched strategy dates with forward-filling and dropped missing values; exact realized bar boundaries and tax are unknown. The raw nominal fold bounds are 2013-01-01–2026-04-01; realized bar dates are unknown and require reconstruction; see [raw rerun](../audits/production-replica/_audit_reruns_20261019.json) and [fold attribution](../programme/wfo-methods/2026-11-02-wfo-fold-attribution.md).

**4–6. Feasibility, windows and open questions.** Fed scheduled calendars and ETF prices are available but verify historical announcement publication and prices as known then; closed funds, execution time, spreads, idle cash interest, distributions and taxes must be accounted for. Corrected evaluation dates are 2012-01-01–2026-04-30; realized stitched OOS bar dates and the source paper sample remain unknown and require artifact and source inspection. Predefine close/open trade timing and size before a new test, with same-date SPY and a suitable cash comparison. Used dates are exploratory.

**Evidence and unknowns.** The linked sources above identify the evidence and its locators. Missing dates, tax treatment, source details and data availability are unknown where stated; resolve each through the cited source, raw provenance or a dated data inventory before proposing a test.
