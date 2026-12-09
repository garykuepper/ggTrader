# C8 SPY and SSO accounting hand cases

These cases fix the expected results before implementation. The November 20,
2025 SSO 2-for-1 split uses the issuer's date and ratio. The account lots,
execution prices, costs, distribution, receipt, and classification are
constructed. The fixtures exercise the provider and issuer record shapes with
a fixed decision clock, independent of licensed market observations.

## What the source audit establishes

The issuer records four SSO 2-for-1 splits. None falls between an ex-date and
a payable date among the distribution rows returned for the years checked.
Several occurred during the 60 days after an ex-date, so the v24 exclusion
could still block qualification. In particular, the January 13, 2022 split
followed the December 23, 2021 ex-date and December 31 payment. The November
20, 2025 split followed the September 24 ex-date and September 30 payment.
The tests also cover the stricter case of a split while the cash is still
outstanding. Historical availability and completeness remain unverified.
[Issuer split and source audit](../../b5-c8-programme/2026-12-09-c8-spy-sso-source-decision.md),
[2015 distributions](https://www.proshares.com/api/distributionsummary/?fund=SSO&year=2015),
[2020 distributions](https://www.proshares.com/api/distributionsummary/?fund=SSO&year=2020),
[2021 distributions](https://www.proshares.com/api/distributionsummary/?fund=SSO&year=2021),
[2022 distributions](https://www.proshares.com/api/distributionsummary/?fund=SSO&year=2022),
[2025 distributions](https://www.proshares.com/api/distributionsummary/?fund=SSO&year=2025).

Price drawdowns such as 2008 and 2022 can produce a loss when shares are
sold below basis. A drawdown alone establishes neither a realized loss nor a
carry into the next tax year. The case below realizes both short- and long-term
losses and runs a later gain against them. The other cases also require
explicit costs and complete opening-lot attestations.

## Split, cross-year loss, and terminal cash

Evaluation window **2025-11-18 through 2026-01-21**. Open on November 13 with
$1,000 cash, 4 SPY shares at $100 basis and 8 SSO shares at $80 basis, both
acquired October 1, 2024, plus 2 SSO shares at $100 basis acquired November
12, 2025. The November 18 SSO distribution entitles 10 shares to $2 each, or
$20. Cash is received November 21.

- November 19 sells 1 of the higher-basis SSO shares at $80, with $1 cost.
  Net proceeds are $79 and the short-term loss is $21.
- November 20 doubles the remaining SSO shares and halves per-share basis.
  Selling 4 at $40 with $4 cost produces $156. The 2 newer shares lose $22
  short term. The 2 older shares lose $2 long term. The remaining 14 SSO
  shares have $560 total basis. Cash is $1,235 and the receivable is $20.
  With SPY at $100 and SSO at $40 the gross and after-tax mark is $2,215.
- December 31 closes the year with short- and long-term loss carryforwards of
  $43 and $2 respectively. The wash windows for those sales have expired.
  The distribution's tax character is pending, so the initial tax is $0.
  January 2 funds that assessment and cash remains $1,255.
- January 20 classification assigns 50% of the distribution on qualifying
  shares to the qualified tax rate. The 8 old entitlement shares qualify,
  including the old share equivalent sold after the split. The 2 newer
  entitlement shares sold before and after the split fail the holding test.
  Qualified income is $20 × 8/10 × 50% = $8. Ordinary income is $12.
  At 15% and 24% the prior-year tax increases by $4.08. Cash is $1,250.92.
  With SPY at $140 and SSO at $45 the after-tax mark is $2,440.92.
- January 21 sells SSO at $39 and SPY at $120, with $1 cost per instrument.
  SSO produces $545 cash and a $15 long-term loss. SPY produces $479 cash
  and a $79 long-term gain. After both carryforwards, $19 remains taxable
  long term, at $2.85. The terminal scoring value and cash are **$2,272.07**.
  If SPY instead sells at $115, its $59 gain leaves a $1 short-term loss
  after netting. There is no capital tax and the unused loss has no cash
  value. The terminal scoring value and cash are **$2,254.92**.

## Wash scope

Evaluation window **2026-01-05 through 2026-02-06**. Open with $100 cash and
2 SPY shares at $100 basis bought October 1, 2024. Sell both for $80 each
with $2 cost, and buy 2 SSO at $20 with $2 cost on January 5. Test both
chronological fill orders in the same session. Cash is $216. Sell SSO
February 6 at $50 with $2 cost for $98 net.

- Same symbol leaves a $42 SPY long-term loss and a $56 SSO short-term gain.
  Only $14 of short-term gain is taxable, at $3.36. Final cash is **$310.64**.
- Paired matches one SPY share to one SSO share in the traded share units.
  The $42 loss adds to SSO basis, and SSO inherits the SPY holding period.
  The later $14 gain is long-term, with $2.10 tax. Final cash is **$311.90**.
  The pairing is a sensitivity assumption for research.

## Existing-lot 70/30 to 85/15 transition and cost requirements

Evaluation window **2026-01-05 through 2026-01-05**. Attest $2 cash and
prior-dated lots of 7 SPY at $80 basis and 6 SSO at $30 basis, bought
October 1, 2024. At prices of $100 and $50, the $1,000 invested allocation
is 70/30. Sell 3 SSO for $149 net after $1 cost, realizing $59 long term.
Buy 1.5 SPY for $151 including $1 cost. Cash is **$0**, holdings are worth
**$850 SPY and $150 SSO**, and the after-tax mark is **$991.15** after
deducting the $8.85 accrued tax. Missing cost, missing lot attestation,
unsupported wash scope, and missing manifest cost policy fail closed.

## Terminal sale before an ordinary cash receipt

Evaluation window **2025-11-18 through 2025-11-21**. Open with $10 cash and
one SSO share at $100 basis acquired October 1, 2024. Register a $2 ordinary
distribution, then sell at $80 with $1 cost on November 19. The $21 capital
loss cannot offset ordinary income in this model. The scoring mark is $91
and stays provisional while the payment and classification are pending.
Upon receipt and classification on November 21, pay $0.48 and settle
**$90.52**. The terminal sale seals trading, so a later purchase cannot
create a replacement wash sale inside this account.

A terminal year-boundary regression uses the same $10 cash and $100 basis
with one SPY share, a December 23, 2025 ex-date, a December 30 sale, and a
January 5, 2026 receipt and classification. The December 31 assessment has
zero tax and a $21 long-term capital loss. January's receipt is prior-year
ordinary income in this case. The scoring mark and final cash are again
$91 and $90.52. An otherwise identical December loss while the book remains
open still prevents closing the year until its replacement window is resolved.
