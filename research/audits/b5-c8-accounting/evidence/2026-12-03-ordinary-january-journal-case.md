# Prospective synthetic ordinary January distribution

The evaluation dates are 2024-11-01 through 2025-12-31. These are invented
model facts for manifest v11. X is a synthetic corporation outside the RIC
and REIT categories. The fixture stipulates a fully ordinary distribution
recognized on receipt. Its source label, `synthetic-ordinary-january-v1`,
identifies only this case. The original January case still lacks issuer and
recognition evidence.

| Date | Hand calculation |
|---|---|
| 2024-11-01 | Open with $0 cash and one X share bought 2024-06-01 at $100 basis. Tax rates are 24% ordinary and short-term and 15% long-term. |
| 2024-11-29 | The synthetic evidence records a $10 per-share declaration with a 2024-12-02 ex-date, 2024-12-03 record date and 2025-01-02 scheduled and earliest cash date. |
| 2024-12-02 | Capture the one already-owned X share and its lot ID at ex-date. Cash and taxable income remain $0. |
| 2024-12-31 | Assess $0 for 2024 and pay $0. Cash is $0 and basis is $100. |
| 2025-01-02, receipt first | Observe exactly $10 of cash from the pinned entitlement. Cash and 2025 ordinary income each increase by $10 once. Prior-year tax stays $0. |
| 2025-01-02, sale second | Sell the one owned X share for $150 with no costs. Cash rises to $160, basis falls to $0 and the short-term gain is $50. |
| 2025-12-31 | Close the flat book. Tax is ($10 + $50) × 24% = $14.40. Total tax paid is $14.40. Cash is $160 − $14.40 = $145.60 and remaining basis is $0. |

A premature sale, incorrect observed receipt amount, duplicate receipt
and stale journal head must preserve ledger state and head. A valid
receipt must reopen and replay with exactly one cash event and one income
event. A failed atomic file replacement must leave the receipt retryable.
