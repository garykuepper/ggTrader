# B5 and C8 interim programme evidence, 2026-12-03

2026-12-03 verification: The full local test tier passed at `7ea33415` using the worktree-local editable interpreter and the shared 4 GiB/no-swap runner. The study tier reported 2,621 passed; the core tier passed with documented skips and expected failures. This verifies tests, not real data coverage, accounting acceptance or a forward result.


Task 8 is open. B5 has synthetic signal and fill evidence. C8 has synthetic accounting
evidence. The proposed 30% versus 15% SSO comparison is blocked. Each study still lacks
a registered forward run and a new after-tax return and drawdown comparison against SPY
on common dates. The historical evidence below is carried forward without rescoring.

## B5 volatility overlay

The old inverse-variance overlay gave up annualized return for smaller peak-to-trough losses
in both exploratory windows. These bounds are the requested dates. The actual first and last
scored dates, original rows and common SPY coverage are unknown. The printed output survives
without raw JSON. The return series began at the signal close, cash earned zero, taxes were
omitted, and the only cost was one basis point per absolute change in equity weight, excluding
the first in-window change after slicing. The stored close adjustment basis is unknown. The output documents no gate or halt. [Printed output](../../allocation/artifacts-2026-09-23-web-batch/sanity_checks_output.txt)
and [provenance audit](../b5-c8-triage/2026-12-02-b5-evidence.md).

| Requested dates | Inverse variance, annualized return / drawdown | Inverse volatility, separate variant | SPY, annualized return / drawdown |
| --- | --- | --- | --- |
| 2011-03-01–2026-04-30 | 9.3% / −13.8% | 11.0% / −15.9% | 13.8% / −33.7% |
| 2021-02-01–2026-04-30 | 10.2% / −10.1% | 12.1% / −14.9% | 15.1% / −24.5% |

In the invented 2024-01-01–2025-01-16 signal-to-open case, the 2025-01-15 signal
fixed a 25% SPY target and ceilings of 2 SPY and 14 BIL shares. The 2025-01-16 open filled
2 SPY and 9 BIL and left $74.07476875 after modeled fees and slippage of five basis points
each. An earlier decision with only 251 estimates was rejected. Missing or mistimed input
and unsupported splits stopped the relevant stage. This tests mechanics with stipulated
prices, availability, cash and sale-proceeds eligibility. Settlement, distributions, taxes and
whole-account returns remain unmeasured. [Dated hand case and checks](../../allocation/b5-volatility-overlay/evidence/2026-12-03-b5-signal-to-open.md).

The two proposed cash cases use BIL and a Treasury-bill rate proxy separately. Each proposes a
75/25 fixed reference mix. Verify source coverage and release timing, validate executable opening
fills and accounting, and fix the accepted cash, cost, tax and exposure rules before scoring.
Actual exposure mismatch is unknown. [Proposed brief](../../allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay-brief.md).

## C8 taxable accounting

C8 remains a research method. Six synthetic arithmetic checks matched in the base audit.
Later journal fixtures use different paths and precommitted inputs. The v9 fractional
wash fixture shifted the modeled loss to replacement-lot basis, assessed zero tax on
2024-12-31 and paid $0.24 in 2024 tax from a $1 receipt on 2025-01-02, leaving $0.86 cash
and $100.30 basis over 2024-11-01–2025-01-02. The separate combined v8 fixture over
2024-11-01–2025-12-31 finished with $398.70 cash, $36.30 tax paid, and zero basis. Its
$18 funding attempt preserved the prior journal. In the original January scenario, the
dividend entitlement was rejected before any continuation, leaving events and $0 cash
unchanged. That scenario was intended to end on 2025-12-31. A separate scenario with
stipulated RIC facts does not supply the original scenario's missing evidence. A separate non-RIC synthetic case, also not evidence of the original issuer, recognized the January dividend in 2025 and finished on 2025-12-31 with $14.40 tax paid and $145.60 cash. A separate v10 RIC terminal-loss fixture for 2024-11-01–2025-12-31 netted mixed-term gains and losses and ended with $9.60 tax paid and $230.40 cash. [Ordinary January fixture](../b5-c8-accounting/evidence/2026-12-03-synthetic-accounting-acceptance-v3.md), [terminal-loss fixture](../b5-c8-accounting/evidence/2026-12-03-synthetic-accounting-acceptance-v2.md). The facade insolvency case over 2024-11-01–2024-12-03 rejected liquidation with $0 cash and preserved the prior state; a $100-mark retry left $76. The v7 journal case over 2024-11-01–2025-12-31 rejected zero-mark liquidation with $0 cash and $357.60 basis unchanged; its funded retry paid $55.50 tax and left $402.10. The v9 fractional case also recorded an earlier rejected December close before the corrected replay. The failures
are accounting stops inside fixtures. Portfolio return, SPY drawdown and market regime
halts are outside these fixtures. [Base results](../b5-c8-accounting/_b5_c8_accounting_results.json),
[acceptance scope and failed cases](../b5-c8-accounting/evidence/2026-12-03-synthetic-accounting-acceptance-v1.md),
[v8 journal](../b5-c8-accounting/evidence/_wash_funding_journal_results.json)
and [v9 journal](../b5-c8-accounting/evidence/_fractional_wash_journal_results.json).

Accounting acceptance remains blocked pending verified sources and opening histories,
durable caller state and replay evidence, broader end-to-end cases and independent review.

## Proposed SSO allocation comparison and preserved history

Task 5 remains blocked on accepted accounting and point-in-time data. It will compare
70/30 and 85/15 SPY/SSO from equal fresh starting amounts and, separately, an illustrative
existing 70/30 book transitioning to 85/15 with explicit lots and tax funding. The latter
needs a no-transition control. Both need SPY on identical dates. Costs, taxes and
transition outcomes for these new scenarios remain unknown. [Task 5 requirements](../../../docs/superpowers/plans/2026-12-03-b5-c8-full-triage-testing.md#task-5-compare-30-and-15-sso).

| Historical diagnostic dates | SPY, after-tax annualized return / drawdown | A23 70/30, about 1.3× exposure | A24 timing rider |
| --- | --- | --- | --- |
| 2006-06-21–2026-09-29, real SSO | 10.40% / −55.34% | 12.00% / −66.39% | 11.73% / −58.04% |
| 1993-02-01–2006-06-20, synthetic SSO | 8.89% / −47.78% | 9.53% / −60.12% | 10.70% / −53.38% |

The old model used 1 basis point per side and 24%/15% tax rates for these rows. Drawdown
used account values after annual portfolio-funded tax payments and before terminal liquidation.
The historical book can put first-new-year trades or distributions into the previous year's
assessment. The size of that effect remains unknown. The synthetic SSO period embeds all
returns in price and uses calibration from later real SSO. A23's roughly 1.3× exposure exceeds
production's 1.0×. On the real SSO window, its financing sensitivity with bill funding raised by 2.5 percentage points returned
11.20% after tax with −66.49% drawdown, compared with 10.40% and −55.34% for SPY. That
0.80-point gain used the historical all-long-term/qualified distribution assumption and missed the old study's 1.00-point financing-stress hurdle. A mixed-character distribution sensitivity gave 11.17% versus 10.40%, a 0.77-point gain that also missed that historical hurdle. Historical A24
remains NO-GO for improving returns: it trailed the static mix by 0.27 points per year in
the real window and 0.53 points in the higher 40.8%/23.8% tax case. An exact exposure match
remains unresolved. Decide on a separate A24 test after Task 5. [Original report](../../allocation/static-leverage/2026-09-30-static-fractional-leverage.md),
[base JSON](../../allocation/static-leverage/_static_leverage_aftertax_results.json),
[financing-stress JSON](../../allocation/static-leverage/_static_leverage_aftertax_rf_plus0.025.json)
and [C8 historical audit](../b5-c8-triage/2026-12-02-c8-evidence.md).

The historical A23 report also cites a separate leveraged/inverse breadth rotation NO-GO.
Its own closure report preserves the regime halts, failed gates and drawdowns reaching
−98.6% in the longer SP500 ablation. Those belong to that study. The closure summary gives
only year labels for these runs, so they supply no exact-date programme comparison.
[Rotation closure and measured failures](../../allocation/leveraged-index-rotation/2026-07-16-leveraged-index-rotation-nogo.md#2-quantitative-performance-context).

## Source gaps and forward decisions

The issuer's 2017 Form 8937 identifies a BIL 1-for-2 reverse split effective 2017-11-30.
The contemporaneous announcement lists $45.74 pre-split for 2017-10-30 and a $91.48
post-split equivalent. The old A23 file records $91.480003 for that date, consistent with
split normalization. The file lacks as-traded opens, action identifiers and records showing
when data first became available. The issuer files establish specific events and distribution
rows. Complete coverage and point-in-time availability for SPY, SSO and BIL remain
unverified. [Issuer evidence, hashes and reconciliation](2026-12-03-etf-data-feasibility.md#bil-split-and-saved-price-check-2026-12-03).

The owner selected 2027-09-30 as the proposed end for both B5 and the allocation comparison
and will weigh after-tax return and drawdown without a numerical pass bar. Each study still
needs separate approval after its gates pass and a dated registration fixing a prospective
start, end and timestamp. A short or calm forward period may leave long-run and severe-drawdown
claims inconclusive. The historical windows cannot count as fresh. The interim synthesis is
self-reviewed and the production freeze remains in force. [Plan and owner decisions](../../../docs/superpowers/plans/2026-12-03-b5-c8-full-triage-testing.md).
