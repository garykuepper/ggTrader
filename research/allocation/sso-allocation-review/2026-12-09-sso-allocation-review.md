# SPY and SSO allocation review — Offline accounting verification

**Classification** — Internal Quantitative Research & Engineering Strategy

**Date** — 2026-12-09

**Audience** — Allocation decision owner and research engineering

## 1. Executive Summary & Core Engine Audit

The 68 offline portfolio cases reconciled terminal cash after execution costs
and taxes. The largest absolute residual between calculated and journal
terminal profit was $0.0000000000032. The 70/30-to-85/15 transition reserved
$67.4325 from a profitable SSO sale and paid that exact modeled prior-year
tax from portfolio cash in January. The inherited 70/30 control paid $0 for
that year. The main fixture ran from 2025-12-29 through 2026-01-08.
[Raw results, `comparisons` and `stress`](_sso_allocation_fixture_results.json).

The clean rerun at Git `8b8a45d94fc722eb28420c3a62c92dee614de61e` reproduced all
68 cases. The raw results file has SHA-256
`1c633c0f81ef24b062af4b277292947d9f1712cbf4d49a0b77ca857a72e8b639`.

The driver checks the NYSE calendar and reads fictional, timestamped raw
open and close records through the verified SPY/SSO adapter. Orders use the
prior session's close and fill at the next open. The version 25 journal
tracks lots, fills, realized gains and taxes. Every terminal book reopened
at the same journal head. Production's leverage setting is 1.0x. All
higher target exposures in the ladder are research scenarios.
[Frozen method](2026-12-09-sso-allocation-review-brief.md).

Real historical execution opens for 2006-06-21 through 2026-09-29 are
unverified under Option A. Real performance claims await authorized Option A
capture and prospective scoring through the proposed 2027-09-30 end.
The allocation decision remains scheduled for the annual review. A24's
historical NO-GO stands.
[Source decision](../../audits/b5-c8-programme/2026-12-09-c8-spy-sso-source-decision.md)
and [A23/A24 historical report](../static-leverage/2026-09-30-static-fractional-leverage.md).

## 2. Quantitative Performance Context

The table reports the eight base cases on a $10,000 fictional starting value
from **2025-12-29 through 2026-01-08**, at $0.03/share per side, 24%/15% federal
rates and same-symbol wash matching. Return includes costs and taxes. Maximum
drawdown measures the largest fall from a prior high in marked wealth.
The short fixture supplies no out-of-sample performance, CAGR or gate pass
rate. [Raw results, `comparisons.base`](_sso_allocation_fixture_results.json).

| Arm | Target exposure | Terminal cash | Net return | Gap vs SPY | Max drawdown |
|---|---:|---:|---:|---:|---:|
| SPY | 1.00x | $10,906.90 | 9.07% | 0.00 pp | −21.57% |
| 70/30 | 1.30x | $12,653.30 | 26.53% | +17.46 pp | −36.24% |
| 85/15 | 1.15x | $11,953.67 | 19.54% | +10.47 pp | −28.93% |
| Static 1.25x | 1.25x | $12,458.50 | 24.59% | +15.52 pp | −33.81% |
| Static 1.50x | 1.50x | $13,048.35 | 30.48% | +21.41 pp | −45.89% |
| SSO | 2.00x | $11,346.96 | 13.47% | +4.40 pp | −69.54% |
| Existing 70/30 control | 1.30x | $12,398.08 | 23.98% | +14.91 pp | −36.25% |
| Existing 70/30 → 85/15 | 1.15x | $11,689.37 | 16.89% | +7.82 pp | −28.99% |

In the fixture, the fresh-cash 85/15 case ended $699.64 below the fresh-cash
70/30 case and fell 7.31 percentage points less at its deepest drawdown.
The inherited-lot transition ended $708.71 below its no-transition control
and fell 7.26 percentage points less. The transition paid $67.43 in
January at 24%/15%, or $106.99 at 40.8%/23.8%. Its terminal cash fell to
$11,138.80 at the higher rates. Pairing SPY and SSO wash matching deferred
$240.43 of loss in the 70/30 arm versus $0.00 under same-symbol matching.
Both modes produced the same terminal cash to the cent after closing all
lots in that fixture. Doubling per-share costs reduced 70/30 terminal cash
by $7.65 and SPY terminal cash by $4.83.
[Raw results, `comparisons`](_sso_allocation_fixture_results.json).

For fresh-cash 70/30, gross profit of $3,511.21 minus $2.13 of modeled fund
expense, $10.09 of financing, $7.80 of execution costs and $837.88 of taxes
gave $2,653.30 of terminal profit. The JSON retains unrounded calculations,
the after-accrual interim marks, and the scoring and settled close values
as separate fields. There were no distributions in these paths, so each
scoring mark was final on its last day.
[Raw results, `comparisons.base.70_30`](_sso_allocation_fixture_results.json).

The stress rows show short invented paths, using the pinned dates shown.
Within each cell pair, the first figure is 70/30 and the second is 85/15.
Recovery measures calendar days from the deepest trough to the prior
high-water value. Signed short-term gains exclude the terminal sale.
The static gap is the after-cost, after-tax return difference versus the
1.25x arm. The JSON records all six arms and their same-date SPY differences.
[Raw results, `stress`](_sso_allocation_fixture_results.json).

| Fictional panel | Fixture dates, inclusive | Drawdown | Band resets | Short-term gains | Recovery days | Gap vs static 1.25x |
|---|---|---:|---:|---:|---:|---:|
| 2000–02 synthetic | 2000-03-29 to 2000-04-05 | −35.08% / −28.18% | 1 / 0 | −$225.63 / $0 | 4 / 5 | +1.63 / −12.51 pp |
| 2008 | 2008-09-26 to 2008-10-03 | −38.62% / −31.05% | 1 / 1 | −$282.43 / −$171.57 | 2 / 2 | +2.47 / −6.45 pp |
| 2011 | 2011-07-27 to 2011-08-03 | −25.37% / −20.36% | 1 / 0 | −$108.67 / $0 | 5 / 5 | +4.36 / −0.25 pp |
| 2015–16 | 2015-08-27 to 2015-09-03 | −26.82% / −21.53% | 1 / 0 | −$122.91 / $0 | 3 / 3 | +0.67 / −4.78 pp |
| 2020 | 2020-03-26 to 2020-04-02 | −47.37% / −38.12% | 1 / 1 | −$341.95 / −$207.69 | 2 / 2 | +4.46 / −11.72 pp |
| 2022 | 2022-09-28 to 2022-10-05 | −31.15% / −25.01% | 1 / 0 | −$171.90 / $0 | 4 / 5 | +1.06 / −7.90 pp |

The deepest fictional loss was **−89.24%** for 100% SSO in the 2020 fixture,
versus −28.78% for SPY on those same dates. Every leveraged arm had a deeper
drawdown than SPY on each fictional stress path. The 85/15 arm trailed the
static 1.25x comparator in all six paths by the amounts shown. These paths
exercise the calculations. Historical stress measurements remain blocked.
[Raw results, `stress`](_sso_allocation_fixture_results.json).

## 3. Actionable Research Directions

The fixed-allocation comparison is prepared for a prospective registration
proposal. The fixture uses six fresh-cash arms and a separate inherited-lot
pair, with one-at-a-time cost, bracket and wash-policy sensitivities. It
tests month-end band orders and a precommitted terminal sale, with no tuning
or walk-forward selection. The 85/15 mix and the one-time transition are
illustrative scenarios for the annual decision.
[Frozen parameters and execution rules](2026-12-09-sso-allocation-review-brief.md).

## 4. Completed & Closed Research Arcs (Do NOT Re-Propose)

**A24 timing overlay — historical NO-GO as a return improvement.** The archived
2006-06-21 to 2026-09-29 run reported 11.73% after-tax CAGR for the A24 timing
rider and 12.00% for the static 70/30 arm. Those are the earlier study's
reported figures. This fixture leaves that verdict and its evidence intact.
[A23/A24 historical report, §§1–2 and 6–7](../static-leverage/2026-09-30-static-fractional-leverage.md).

## 5. Operational Roadmap: Recommended First Action

The prospective proposal is drafted for owner review. The scoring end is
2027-09-30. The first scored session depends on explicit registration approval
and verified forward capture, and 2028-06-30 is the proposed terminal
accounting cutoff. The paper-trading freeze applies throughout.
[Prospective registration proposal](2026-12-09-prospective-registration-proposal.md).

## 6. Contrarian Evaluation & Parked Research

A short or calm forward window may leave long-run and severe-drawdown claims
inconclusive. The fixture leaves the historical execution-open check, matched
market-on-close check and real synthetic-versus-SSO covariance check blocked.
The Bianchi–Goldberg calculator, which measures how daily deviations from
target leverage move with index returns, returned −0.000202719 for the daily
reset proxy and +0.013805854 for the fictional observation series on eight
matched fixture observations from 2025-12-29 through 2026-01-08. The resulting
daily covariance gap was +0.014008572. Real covariance needs aligned,
verified SSO and index returns.
[Raw results, `covariance` and `checks`](_sso_allocation_fixture_results.json)
and [Goldberg and Bianchi, “The impact of timing”](https://doi.org/10.1057/s41260-026-00473-z).
