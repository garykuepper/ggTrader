# Insider accounting preflight blocked scoring

The price check still verifies **120 of 146 entries** for
`--eval-start 2015-01-02 --eval-end 2024-12-31`. The accounting preflight
cleared **30 of those 120 holdings**. Accounting remains unresolved for
90 holdings, so the study remains unscored.

| Check | Result |
|---|---|
| Registered execution prices | 120 verified pairs, 26 cancelled because the open could not be independently verified, and zero verified opens with unresolved exits |
| Stock cash distributions | 62 of 213 retained observations corroborated by amount, ex-date and payable date. The other 151 remain unverified |
| Stock holding actions | One spin-off during a verified holding and zero actual share splits during the verified holding periods |
| SPY | 40 distributions from the pinned State Street workbook. All 2,515 independent closes matched within one cent. The largest difference was $0.0044 |
| Historical performance | Zero scoring runs |

The [action bundle](stock_accounting_actions.json) binds the stock checks to
the price evidence and gives each source locator. The
[accounting preflight JSON](../_stock_accounting_preflight.json) records
the exact validation results for every price-verified holding. The earlier
combined-tape-only diagnostic remains in the output alongside the retained
quote checks.

## Cash payment checks

The ex-date determines whose holding earns a distribution. The payable
date determines when cash is available. Ten corroborated amounts had
payment dates after the holding's exit. For example, Quanta's June 28,
2019 distribution was payable July 15, after its July 3 exit. The
retained Yahoo chart also supplied Quanta's July 1, 2025 distribution
beyond the registered capture cutoff. The parser now ignores those
out-of-capture action dates and checks both 2019 payments. The first
valid preflight cleared 29 holdings. Adding Quanta's independently
documented dates brought the final total to 30.
[Quanta 2019 Q2 Form 10-Q](https://www.sec.gov/Archives/edgar/data/1050915/000105091519000074/pwr6-30x201910xq.htm),
[Quanta ex-date history](https://www.streetinsider.com/dividend_history.php?q=PWR&sort=ex_dividend_date).

The cash amount check accepts the documented historical amount in the
basis in which it was paid. AT&T's prices required a later spin-off
correction, while its four verified historical dividends were already in
as-traded units. NextEra's 2023 amounts were $0.4675 in the issuer record
and $0.468 in the provider file. The checker records that rounding and
retains the exact issuer amount.
[AT&T common dividends](https://investors.att.com/stock-information/historical-stock-information/historical-common-dividends/att-inc),
[NextEra dividend information](https://www.investor.nexteraenergy.com/stock-information/dividend-history).

The registered comparison treats every cash distribution at the
illustrative 20% rate. The TransDigm $75 special distribution has its
amount and dates verified. Its issuer reported $21.39 per share as a
taxable dividend in Form 8937. The study's treatment remains the
owner-approved simplifying assumption.
[TransDigm Form 8937](https://transdigmgroupinc.gcs-web.com/static-files/2501c6a3-05a4-499d-af7d-becfad4c07f0).

## GE holding blocker

The position opened November 15, 2018 and ran through May 20, 2019.
NYSE set February 26, 2019 as the ex-date of the transaction. Shareholders
were entitled to 0.005371 Wabtec shares for each GE share, with cash in
place of fractional Wabtec shares. The quote correction verified earlier
restores GE's trading prices. The score book still lacks a way to track
the Wabtec holding, allocate its original cost for tax, and handle
fractional-share settlement. The GE holding therefore fails accounting
even though both of its ordinary dividends were independently checked.
[GE completion filing](https://www.sec.gov/Archives/edgar/data/40545/000120677419000569/ge3551581-ex991.htm),
[OCC distribution notice](https://infomemo.theocc.com/infomemos?number=44621#page=2).

## Reproducibility

The read-only preflight used clean revision
`12210892`, combined release 1, membership `db:4`, and
`--dead-stock-loss 1.0`. The issuer evidence contains both retained
source documents and explicitly labelled extracts of dated public facts.
The lead rehashed the 15 source files and reconciled all 120 entry keys.
The raw preflight SHA-256 is
`92fefd8020742d9d5dca3ca3e08560b00fa13def5a3bbb7cb1f310bc8ec47906`.

One Codex delegate implemented the gate. The lead reviewed the changes,
reproduced the measured counts and reran 76 study tests and 20 plan and
driver checks. Ruff and study layout validation passed. The full suite
and a cross-vendor review were outside this local preflight.
