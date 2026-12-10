# Task 5 v2 decision for B5 SPY and BIL

**Accepted on pinned offline fixtures.** Version 26 of the accounting journal, the
replayable record of trades and tax events, reconciled the precommitted B5 cases.
This decision supersedes the B5 fixture-accounting portion of the December 4 blocked
decision. Verified SPY/BIL source coverage, real-input reconciliation and independent
whole-path review remain open. C8 retains its separate v25 SPY/SSO fixture acceptance.
[December 4 decision](2026-12-04-task-5-blocked-decision-v1.md),
[C8 v25 acceptance](2026-12-09-c8-task-5-acceptance-v2.md).

## Pinned evidence

| Evidence | Pin |
| --- | --- |
| Executed commit | Git `eded6ed053169eca4a1cbbd2906249e6c0107e5e` |
| [Precommitted hand cases](2026-12-09-b5-v26-hand-cases.md) at the executed commit | SHA-256 `95af3cc49701e595d6e4de172e4ed35294918d204f1590de18473672f3af8890` |
| [v26 journal tests](../../../paper-system/tax-lots/code/tests/test_b5_v26_accounting.py) | SHA-256 `3c0b5d07633af1da84bd1dca72cacc21aabd18f93663c2a078ae74234b768e1b` |
| [Cases (a)–(h), journal results and replay heads](_b5_v26_fixture_results.json) | SHA-256 `314682f28e513b694e331b359bd4f90e09c0534707d176f97518f61041b665ee` |
| [Three-arm runner output](../../../allocation/b5-volatility-overlay/_b5_volatility_overlay_results.json) | SHA-256 `71fc9b10c876ebe86593517ee8bd84466f26be3fbb15eacba5f934e48ef3d03e` |

SHA-256 is a fingerprint of the recorded bytes. A journal head is the final
fingerprint in the chained record of transactions. The session ran the tax-lot and
B5 allocation study test directories with `scripts/run_tests.sh --studies`.
All 709 tests passed, including 17 B5 v26 journal tests, 12 B5 runner tests and 19 C8
v25 acceptance and parity tests, alongside the existing earlier-version journal
checks. From those runs, the accounting JSON records
the replay-verified heads, transaction checkpoints and audit events for cases
(a)–(g). The capped command-line run provides case (h), and the runner tests
compare it with the precommitted arithmetic. Expected rejections verified that the
record stayed at its prior state. [Accounting fixture JSON](_b5_v26_fixture_results.json).

## Reconciliation

The scoring mark is the value at the evaluation-end close before final sales, after
deducting known accrued tax. Settled terminal cash is the balance after final
sales, fees, late receipts and tax payments. Amounts below match the hand
arithmetic to the fixture's $0.000000001 absolute tolerance.
[Hand cases and exact checkpoints](2026-12-09-b5-v26-hand-cases.md).

| Case | Evaluation dates, inclusive | Observed result |
| --- | --- | --- |
| (a) January sequence | 2026-12-23 to 2027-01-04 | Morning entitlement, 2-for-1 BIL split and SPY receipt precede $11.06300925 in tax settlement and a SPY buy. The mark is $498.65701075. Cash settles to $478.14508725 on 2027-02-01. |
| (b) Provisional December loss | 2026-12-22 to 2027-01-05 | The January replacement purchase defers the December loss and raises prior-year tax by $7.42959260, paid at the following open. Mark $160.17701575, settled $160.08703825. |
| (c) BIL-funded prior-year tax | 2026-12-18 to 2027-01-04 | The $60 ordinary distribution adds $22.20 in 2026 tax. A sale at the January open funds payment and defers its $60.08997750 loss into the remaining BIL purchase cost. Mark $262.46500125, settled $262.27504875. |
| (d) BIL ordinary and SPY controls | 2026-12-03 to 2027-01-04 for BIL, through 2027-02-01 for SPY | The $2 entirely ordinary BIL payment incurs $0.74 tax, with mark $191.17002250 and settled cash $191.07004750. The washed, potentially qualified SPY payment is rejected and preserves the $191.91002250 December mark with no terminal result. The clean SPY control waits for eligibility, pays $0.40 on $2 qualified, and settles $201.40005 after a $201.60 mark. |
| (e) Opening price gap | 2027-01-04 only | At $101 BIL the frozen sales fund tax and allow the SPY buy, with mark $194.8993384525 and settled cash $190.7990196975. At $50.25 BIL, tax is paid and all buys are canceled, with mark $101.499525125 and settled cash $101.398550375. At $49.95, projected proceeds are $0.099875025 short of tax and all trades are blocked. The prior $99.90 tax balance and $203.10 mark survive. |
| (f) Early close and fallback | 2027-11-29 only | Both valid price timings set a 25% SPY target. Each buys 2 SPY and 14 BIL, marks $999.099775 and settles $998.20. A release one second after the 09:00 Eastern cutoff and a release one second before the prior 13:00 close both stop before trading. |
| (g) Separate mark and settlement | 2027-09-28 to 2027-09-30 | The provisional mark stays at $481.899975. After $0.42989250 in final sale costs and $18.298316925 in tax, cash settles to $463.171765575 on 2028-01-10. The late $2 receipt had already been included in the mark. |
| (h) Three-arm reconciliation | 2027-07-29 to 2027-09-30 | The overlay marks $1,139.92255630 and settles $1,097.02486079. The monthly 75/25 mix marks $1,238.04976250 and settles $1,150.42443465. SPY buy-and-hold marks $1,287.099775 and settles $1,181.665942525. Cash settles on 2028-01-10 in all three arms, before the 2028-06-30 cutoff. |

Case (a) checks the ordered commands and their accounting. Case (e) separately
checks that the runner freezes the funding quantities before using opening prices.
[Three-arm fixture report](../../../allocation/b5-volatility-overlay/2026-12-09-b5-volatility-overlay.md).

## Accepted boundaries

- The manifest, which fixes the journal rules, pins `version=26`,
  `dynamic_actions=True` and `cost_required=True`. Verified session bundles
  admit `entitle` and `split` without listing future events at account opening.
  Entitlement records the cash a position earns from shares held before the
  ex-date open, the first session on which a buyer no longer earns that payment.
  Separate source-qualified event IDs can share a symbol and ex-date. Verified
  entitlement evidence binds the symbol, issuer, ex-date, pay date, amount per
  share and tax year. Bare actions, duplicate identities or receipts,
  conflicting terms and missing action coverage are rejected before changing
  the confirmed journal.
- A split changes share count and per-share purchase cost while preserving total
  purchase cost and acquisition dates. Every affected lot, or group of shares
  bought together, must yield whole shares. A fractional result or a cash payment
  in place of the fraction is rejected before the journal changes.
- State Street's Investment Company Institute (ICI) tax worksheets govern
  BIL's ordinary-income fraction. The all-ordinary path requires
  `ordinary=True`, `eligible_fraction=0.0`, an identified source and revision,
  and classification availability on or after declaration. It records $0 of
  qualified dividends, which would otherwise receive the lower modeled tax rate.
  The classification takes effect at the later of the observed receipt or tax
  evidence availability. The zero fraction skips the 60-day wait after ex-date,
  post-entitlement wash and related holding-history checks. A positive fraction
  keeps those checks. The journal rejects nonzero
  `nondividend_distribution` or `capital_gain_distribution`; the State Street
  BIL distribution parser rejects nonzero short- or long-term capital-gain fields
  and recognized nondividend or return-of-capital fields. Cash is spendable only
  after a confirmed receipt, even if a receivable already counts in marked wealth.
  A late ordinary receipt keeps its payable date and posts on the observed date,
  which must be on or after both the payable date and the latest saved mark.
  [B5 source decision](../../b5-c8-programme/2026-12-09-b5-spy-bil-source-decision.md).
- `assess_year` records the December 31 liability before the closing mark,
  preserves holdings and allows a provisional balance while a December wash
  window is open. A wash defers a capital loss when the same security is bought
  within the modeled 30-day window. Prior-year classification can revise an
  assessment but carries an empty sale list. At the next open, `settle_tax`
  pays the recorded liability and can execute frozen funding sales, with any
  gain, loss or wash booked in the funding trade's year. A wash or classification
  after opening settlement can add tax for the next open or terminal settlement.
- The pre-sale `scoring_mark` is preserved even when provisional, meaning tax
  evidence is still pending. Later sales, receipts and tax revisions update
  `settled_terminal_cash` through the cutoff and leave the historical mark intact.

## Remaining gates

Option A-B5 uses Massive Stocks Basic and State Street. The authenticated SPY/BIL
pilot, complete dated source coverage including BIL splits and tax character,
and the frozen 273-close SPY calibration still require verification. The owner
must separately authorize capture, collector deployment and the timestamped
registration before prospective scoring. The production paper trader and cron
stay stopped. [B5 prospective registration proposal](../../../allocation/b5-volatility-overlay/2026-12-09-prospective-registration-proposal.md).
