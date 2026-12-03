# Synthetic RIC/REIT dividend timeline: precommitted examples

Written before tests or execution. This isolated model uses caller-asserted facts, not verified records. It does not enter a ledger, calculate tax, or establish qualified-dividend status. IRS [Publication 550, Dividends received in January](https://www.irs.gov/publications/p550) describes the special year-end rule for a regulated investment company (RIC) or real estate investment trust (REIT): a dividend declared in October, November or December, payable to shareholders of record on a specified date in one of those months, and actually paid in January is treated as received on December 31 of the declaration year. A scheduled date alone does not establish payment.

- RIC declares 2024-11-15, ex-date 2024-12-02, record date 2024-12-03; 10 shares at 125 cents each yield an entitlement of 1,250 cents. Scheduled payment is 2025-01-10. On 2024-12-31 cash received is 0 and final recognition is unknown. On 2025-01-10 with actual payment that day, cash received is 1,250 cents and recognition is 2024-12-31, with recognition established only on 2025-01-10.
- REIT with the same dates and 2 shares at 50 cents yields 100 cents; actual payment 2025-01-31 establishes recognition on 2024-12-31 and cash payment on 2025-01-31. Before actual payment the recognition date remains unknown even if January was scheduled.
- An actual 2025-02-01 payment, a non-RIC/REIT issuer, a record date outside October–December 2024, missing actual payment, an unsupported character, and invalid dates must never produce a final special-rule recognition. Missing payment stays pending; unsupported facts fail closed. A caller assertion of qualified status is unsupported without lot-level holding evidence.

No assumptions are made about refund, tax amendments, investor holding periods, distribution classification, or integration with year-end assessment. The existing January ledger guards remain in place.

## Implementation result

The isolated calculation matched both precommitted examples and rejects the listed unsupported facts. Before payment, including when a later payment date is supplied, it does not report confirmed recognition or cash. It requires whole synthetic shares and integer cents per share, an asserted source, a January scheduled date and declaration no later than ex-date; these conservative restrictions exclude some valid cases. The source is not verified. It does not model assessments, cash funding, refunds, amendments, distribution character or investor lot holding periods. Existing ledger January guards are unchanged; this is not accounting acceptance. Self-reviewed; independent review remains outstanding.

The synthetic calculation assumes actual payment is observed on the payment date. A later-observed payment is not modeled and must not be used as point-in-time evidence. A future payment outcome, including a February payment, does not affect an earlier snapshot.
