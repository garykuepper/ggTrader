# January sale and dividend through the owned journal

This synthetic extension of the [pre-execution case](2026-12-03-preexecution-full-path-cases.md)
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
