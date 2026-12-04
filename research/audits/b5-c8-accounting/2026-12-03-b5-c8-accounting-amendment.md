# January sale and dividend through the owned journal

This synthetic extension of the [pre-execution case](evidence/2026-12-03-preexecution-full-path-cases.md)
supplies hypothetical issuer and payment facts. The original case's issuer and recognition facts
are unknown, so its rejection and unexecuted continuation remain part of the audit.

- Start with no cash and one share of X bought June 1, 2024 with $100 basis. Open the journal
  with October 1 history start and November 1 window start, no prior taxable activity or pending
  washes, no unrepresented cash movements, and no unpaid pre-window receivables.
- Assert a RIC declared a $10 nonqualified dividend on November 15, 2024, with that classification
  available at declaration. The ex-date is December 2, record date December 3, and earliest
  possible and scheduled payment January 2, 2025. Register the one owned share on December 2.
- Assess and pay $0 for 2024 on December 31. No actual receipt is available then.
- On January 2, observe the $10 payment before the sale, and record receipt and pay the $2.40
  assessment increase from that cash in one journal transaction. Recognition belongs to December
  31, 2024 under the January rule. Available cash after the receipt and tax payment is $7.60.
- After that transaction on January 2, sell the owned share at $150 with zero costs. The $50
  short-term gain is 2025 income. Cash is $157.60 and unsold basis is $0.
- On December 31, 2025 assess and pay $12, giving $145.60 ending cash. The year split differs
  from the original hypothetical $0 and $14.40. The fully paid total is $14.40 in both hand
  calculations, and the final date is December 31, 2025.
- Before receipt, a January 2 sale must fail. Also reject an incomplete receipt, observation after
  the same-day payment, a same-day compound funding sale, and another issuer class under this
  specific manifest. Each ordinary rejection should preserve journal bytes and the caller-held head.

This case uses explicit simulated transaction order within January 2 and assumes immediate
observation and prior characterization. It does not model actual intraday broker timestamps,
delayed observation, qualified dividends, tax-funded sales inside receipt, or verified issuer
or brokerage sources. See [IRS Publication 550, Dividends received in January](https://www.irs.gov/publications/p550).

## Observed outcome

The owned journal replay matched the prior calculation. The original assessment was $0 on
December 31. The January 2 evidence produced $10 cash and a $2.40 revision for 2024, with $7.60
cash remaining after payment. The journal then sold lot L000001 for $150, realizing a $50
short-term gain on $100 basis. At the December 31, 2025 close it paid $12, sealed the flat
book and returned $145.60 cash. Receipt, income revision and sale retained their event order.
The original case's $0 and $14.40 tax-year split remains untested and is unsupported by these
hypothetical RIC facts.

The case was committed at `bd8f5495` before tests. Manifest v6 enables the case with a zero
initial assessment on December 31, an atomic scheduled same-day receipt/revision/payment with
no funding sales, and a sealed flat-book close at the end of the actual receipt year. Earlier
manifest contracts retain their existing behavior. The synthetic sources and ordering are
caller assertions. Source verification, complete case coverage and independent review remain
open, and Task 2 acceptance remains blocked.

## Prospective version 7 journal calculations

The original independent cases stay as written. This continuation changes the synthetic opening
to retain one Y share bought January 2, 2023 for $100 alongside the original X share. Use the
same October 1, 2024 opening history, November 1, 2024 evaluation start, RIC evidence and tax
rates as the January journal continuation. Register on December 2, assess $0 on December 31,
then on January 2, 2025 receive and settle $10, pay $2.40 for 2024 and sell X for $150.
The X sale realizes a $50 short-term gain. Buy one Y share for $100 on January 2 after
the X sale. Cash is now $57.60 and Y has $200 total basis across two distinct lots.

On December 31, 2025, liquidate both open Y shares at $150 each with zero transaction cost.
The old Y contributes $50 long-term gain and the new Y contributes $50 short-term gain.
Together with the X sale, 2025 tax is $100 × 24% + $50 × 15% = $31.50. Cash goes from $57.60
to $357.60 before payment and $326.10 after payment. Cumulative tax paid is $33.90, with
zero remaining basis. Stipulate unadjusted terminal prices from one named synthetic source,
all effective and known on the action date, and retain the journal head independently.

An independent retry case starts from the same $57.60 cash and $200 Y basis. On December 30,
2025 receive $100 interest and buy one Z share for $157.60, leaving zero cash and $357.60
total basis. At zero December 31 marks the capital losses offset the January gain under
the modeled rules, while the $100 ordinary interest still incurs $24. With no cash the
terminal operation must fail before publication, preserving both the journal and its head.
A solvent zero-loss retry uses Y at $150 and Z at $157.60. It brings in $457.60 and pays
$55.50 tax for 2025, leaving $402.10 and zero basis. A loss with enough cash to pay tax is
still unsupported. Missing or adjusted marks, incomplete symbol coverage, an unsettled
receipt, an out-of-order close or the wrong caller-held head must fail without publication.

## Version 7 journal results

The precommitted figures in `b2c3c280` matched the observed results from November 1, 2024
through December 31, 2025. The journal recorded a $2.40 assessment revision and payment for
2024 before the January sale. It held two Y lots with $200 total basis until year-end. The
Y sales realized $50 long-term and $50 short-term gain and left $326.10 cash after $31.50
in 2025 tax, with zero basis. The separate insolvent attempt raised an insufficient-cash
error and preserved the preceding bytes, head and $357.60 basis. A solvent retry from the
same head paid $55.50 in 2025 tax, leaving $402.10 cash and zero basis. Both successful
histories were replayed against their caller-held heads. The raw journals retain the
accepted inputs and replay results, including the pre-insolvency state and successful retry.
The rejected attempt has no committed entry. The separate [insolvency diagnostic](evidence/_mixed_term_insolvency_attempt.json) records the attempted marks, exception, and unchanged head, cash, basis and journal bytes. [Raw journal results](evidence/_mixed_term_journal_results.json).

The same entry point handles the dividend, sales, receipt-year assessment and terminal
liquidation in this synthetic case. It requires exact held-symbol coverage and a named
source for caller-asserted raw marks for the terminal date. Source authenticity, coverage
and as-of availability still need independent verification. The price path uses zero
transaction costs. Losses in successful transactions, wash adjustments, compound funding
sales and additional RIC events remain unsupported by this version. Task 2 remains open.
The tests and result interpretation were self-reviewed.

## Version 8 journal results

The combined synthetic case covered November 1, 2024 through December 31, 2025.
The [hand calculations](evidence/2026-12-03-wash-funding-journal-cases.md) were committed at
`ce7bb13e` before the tests and implementation.

- The November 5 sale disallowed a $30 loss and attached it to the October 20
  replacement share. Its basis rose from $80 to $110. The journal recorded the
  sale and replacement lot identifiers.
- The December 31 assessment produced $24 of 2024 tax. The January 1 funding
  sale netted $135 after a 10% cost, leaving $111 after the tax payment. Its
  $35 short-term gain entered 2025.
- January 2 receipt and settlement increased 2024 tax to $26.40 and left
  $118.60 cash. Terminal sales recognized $10 long-term gain on the replacement
  share and zero gain on Z. The journal paid $9.90 for 2025 and finished with
  $398.70 cash, $36.30 total paid, and zero basis.

The version requires losses observed during the window to be fully matched by
the time the sale is recorded. It rejects losses in opening replay, unresolved
or partial washes, funding and terminal loss sales, prior tax amendments, and
funding that runs into the pending dividend receipt. It accepts explicit dated
funding fills for the pre-receipt recognition-year close. The January receipt
still requires same-day observation and payment and supports one nonqualified
synthetic distribution.

With $18 proceeds available for a $24 payment, the close failed and kept the
prior bytes and head. The $135 funded retry succeeded. A late payment date,
overpayment, sale-limit breach, funding sale at a loss, partial wash, and
unsupported versions were rejected. The pinned version 7 journal replayed to
the same snapshot under both readers, and the version 7 reader rejected the
version 8 journal with its bytes intact. The
[raw journal and failures](evidence/_wash_funding_journal_results.json) retain requested
inputs, results, errors and verification attempts.

The first focused run failed two tests because version 8 was unsupported. The
first complete study-local run failed an assertion that used the wrong error
message for an overpayment. After correcting the assertion, all 375 tests in
`research/paper-system/tax-lots/code/tests` passed with
`scripts/run_tests.sh --studies` under the shared 4 GiB limit. Ruff checks and
format verification passed. These cases were self-reviewed. Accounting
acceptance, source verification, an independently durable caller head and
independent reviews remain open. The synthetic case supplies no strategy result.

## Version 9 fractional wash journal results

The failing-first test sold 0.1 share for $0.10 against $0.20 basis on
November 5, 2024. The existing proportional adjustment recorded
$0.10000000000000002 of disallowed loss. Version 8 rejected the wash. A
guard-only test accepted the sale but left a tiny taxable gain, so the
December 31 close failed with “Close must be fully paid.”

Version 9 keeps the sale and wash adjustment in the event chain and treats
the matched sale as zero in the annual tax calculation. Both the unmatched share
quantity and dollar residue must be within four floating-point steps of the
amounts being compared. A floating-point step is the gap between adjacent
representable numbers at that magnitude. Larger residuals still fail the loss
guard, and a rejected sale leaves the caller head and journal bytes intact.
The two-lot test also replays a matched 0.4-share sale against 0.1 and 0.3
replacement shares.

From November 1, 2024 through January 2, 2025, the first case closed 2024
with zero assessed and paid tax. January receipt of a $1.00 nonqualified
distribution revised 2024 tax to $0.24. The journal paid $0.24 and held
$0.86 cash. Replay against the caller-retained head recovered the same
result. The accepted version 8 whole-share journal replays against its
recorded terminal head under the new reader. The separately pinned
six-example accounting audit reproduced its saved results and hashes.
[Raw journal results](evidence/_fractional_wash_journal_results.json).

The capped targeted run passed 189 tests. Ruff lint and formatting passed.
The tests and results were self-reviewed. Source verification, an
independently durable caller head, independent review and accounting
acceptance remain open. This synthetic case supplies no strategy result.
