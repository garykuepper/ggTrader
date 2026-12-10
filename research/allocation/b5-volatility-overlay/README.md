# B5 volatility overlay

**Question:** Can a capped volatility-scaled SPY holding reduce drawdown enough to justify its after-tax growth trade-off against SPY and a fixed SPY/bill mix?

**Kind:** prospective. **Status:** registered and collecting. Daily capture of SPY and BIL began for scoring from 2026-12-11 and runs to 2027-09-30; tax settlement runs to 2028-06-30. No performance result exists yet. **Category:** allocation (placement row 7).

The version 26 journal reconciled three arms over the same constructed NYSE sessions
from 2027-07-29 through 2027-09-30. The overlay finished $147.17721870 below SPY
buy-and-hold at the pre-sale mark and $84.641081735 below after settling costs and
tax. The exposure difference made the comparison with the monthly 75/25 mix
descriptive. The two Treasury-bill rate proxy cases remain deferred and unrun.
[Fixture report and results](2026-12-09-b5-volatility-overlay.md).

- [Fixture accounting acceptance](../../audits/b5-c8-accounting/evidence/2026-12-09-b5-task-5-acceptance-v2.md)
- [Raw three-arm fixture JSON](_b5_volatility_overlay_results.json)
- [Prospective registration proposal](2026-12-09-prospective-registration-proposal.md)
- [Registration record (2026-12-10)](_b5_volatility_overlay_prospective_registration.json) and [live source pilot](_b5_volatility_overlay_option_a_pilot.json)
- [Close-out plan](../../../docs/superpowers/plans/2026-12-10-b5-close-out.md)
- [Evidence and triage](2026-12-03-b5-volatility-overlay.md)
- [Proposed brief and offline fixture dates](2026-12-03-b5-volatility-overlay-brief.md)
- [Bill-rate proxy and synthetic checks](2026-12-03-b5-volatility-overlay-amendment.md)
- [Synthetic opening execution cases](evidence/2026-12-03-b5-opening-hand-cases.md)
- [Synthetic volatility signal cases](evidence/2026-12-03-b5-signal-hand-cases.md)
- [Synthetic signal-to-open case](evidence/2026-12-03-b5-signal-to-open.md)
- [Study card](study.toml)

The replay driver runs the constructed fixture without credentials or external
data. The authenticated SPY/BIL collector is read-only and sends no orders. The
production paper trader and cron stay stopped. [Source decision](../../audits/b5-c8-programme/2026-12-09-b5-spy-bil-source-decision.md).
