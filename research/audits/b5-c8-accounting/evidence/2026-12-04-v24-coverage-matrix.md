# Selected shared-accounting path coverage

The selected synthetic path is manifest version 24 through `DurableCaller` and
`ggTrader.lab.research_accounting_journal`. These are study fixtures, not
verified real issuer records or a strategy comparison. At exact code and test
revision `220b58be66bb07aec865e1a60ff4f163a47c418c`, the targeted shared suite
passed 145 tests; 12 import-boundary and study-surface tests, the accounting
study layout and all 28 evidence pins passed. The shared capped runner and
command paths are recorded in the [verification log](2026-12-03-shared-owner-verification.md).

| Precommitted requirement | Version 24 durable public-path evidence |
| --- | --- |
| Fictional January ordinary receipt and tax | `test_non_ric_january_case_replays_through_durable_owner` checks $0 of 2024 tax, $14.40 of 2025 tax, receipt before sale, $100 basis, $50 gain and $145.60 final cash; issuer facts are fictional. The original issuer-unknown example remains unsupported. |
| Pre-window replacement and incomplete history | `test_v24_pre_window_replacement_and_incomplete_history` checks rejection of incomplete history, $110 adjusted basis and $187.60 cash. |
| Day-30 and day-31 wash boundaries | `test_shared_journal_forward_wash_boundary` checks $900 versus $700 replacement basis. |
| Mixed-term lot identity | `test_v8_mixed_term_terminal_audit_and_incomplete_opening` checks original long and short lot IDs, terms and $280.50 terminal cash. |
| Tax-funded sale and failed funding | `test_shared_journal_funding_gain_tax_year` checks dated assessment, sale and payment order, $35 next-year gain and $202.60 final cash; `test_shared_journal_funding_shortfall_rolls_back_and_retries` checks rollback and retry. |
| Insolvency and terminal wealth | `test_v8_terminal_insolvency_retry_and_source_pin` checks failed terminal payment, unchanged journal and earlier-date retry; `test_v9_costed_buy_and_terminal_fill` checks costs and $136.20 terminal cash. |
| Delayed, qualified January RIC | `test_continuous_qualified_ric_funds_tax_with_a_later_sale` checks lot-level classification, funded sale, rollback and $31.395 after-tax mark. |
| Paid-December in-year RIC | `test_v21_late_in_year_ric_classification_revises_prior_tax` and `test_v23_terminal_late_in_year_ric_classification` check provisional close, later revision and $108.05 final cash, including retained scoring mark after terminal sale. |
| Cross-year January RIC and scoring | `test_v17_cross_year_ric_terminal_settlement` checks sealed trading, original $107.60 provisional mark and $105.20 final cash. |
| Repeated years and distributions | `test_v24_composes_ric_classifications_across_prior_years` checks a funded 2023 assessment and three successive 2024 RIC classifications, ending at $323.70. |
| Input, recovery and identity stops | `test_uncertain_commit_retries_only_exact_request`, `test_v18_distinct_same_day_distributions` and `test_v22_post_entitlement_wash_blocks_qualification` check uncertain retry, asserted event uniqueness and stale wash-adjusted holding-period rejection. |

These tests establish only their stated synthetic cases. Actual source coverage,
raw-price and cost provenance, issuer and investor qualification facts, general
losses/refunds and unsupported cross-year opening histories are not verified.
Transaction costs remain optional caller assertions. The scoped independent
whole-path audit remains open, and real accounting acceptance and dependent
comparisons remain blocked. No backtest, broker or production activity occurred.

The tax-year and event-order assertions were strengthened after the matrix
revision above. Focused review and independent whole-path acceptance remain open.
