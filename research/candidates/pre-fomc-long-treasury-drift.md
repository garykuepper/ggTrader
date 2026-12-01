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
