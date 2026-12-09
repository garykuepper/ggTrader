# Task 5 v2 decision for C8 SPY and SSO

**ACCEPTED for C8 SPY/SSO accounting mechanics on pinned fixtures.** Manifest
v25 passed the split, capital-loss, cost, paired wash, and existing-lot cases
through the Task 2 adapter and durable journal. This decision covers the
tested accounting mechanics. Independent whole-path review remains with the
controller.

## Pinned evidence

| Evidence | Pin |
| --- | --- |
| Final verified accounting and adapter source with configurable v25 tax rates | Git `8b8a45d94fc722eb28420c3a62c92dee614de61e` |
| Original v25 accounting acceptance run | Git `38fb8960aff9b4230e2a61f32d8da73b03779aa1` |
| [Precommitted hand cases](2026-12-09-c8-real-action-hand-cases.md), original version | Git `e23c8008`, SHA-256 `65c50f1ad3726d6cb3f6d738b7a6d0c47b856a3fa9d2dc4e47c2a7eade243022` |
| [Reconciled hand cases](2026-12-09-c8-real-action-hand-cases.md), as of Task 4 | Git `5089a215`, SHA-256 `2fc5f31492e780f5222fcf234305055be523631f6db7de090b7fc3aaf49268f4` |
| [Real-shape fixture inputs](../../../paper-system/tax-lots/code/tests/fixtures/c8_v25_sessions.json) | SHA-256 `27dc6ae4b7cc7fa13142b0af1160aa769ece39b6b1ff65c7a92716be5840a9af` |
| [Fixture construction and checks at the original acceptance revision](../../../paper-system/tax-lots/code/tests/test_c8_real_path_acceptance.py) | Git `38fb8960`, SHA-256 `45d47ce6ccb8d74fc1aac5320dc2ce39a7b13a52eb20b9d4cc81c42c2323fce4` |
| [Raw fixture journal results and per-session capture heads](_c8_v25_fixture_results.json) | SHA-256 `d2727912e39a673b8d231238b4626a3f8ab17a1c5232ec98daab31bb5a0512be` |

After `5089a215`, commit `8b8a45d9` added a guard against multiple split events
for one instrument in a session. The regression test confirms the adapter
rejects the session and preserves the durable caller's head.

The November 20, 2025 SSO split uses the issuer's date and 2-for-1 ratio.
The remaining account and session inputs are constructed. The issuer audit
found examples of splits during the dividend qualification window after
payment, including January 13, 2022 following a December 23, 2021 ex-date.
The stricter fixture places the split before payment so the tests also
check that the original cash receivable survives the share conversion.
[Hand cases and issuer evidence](2026-12-09-c8-real-action-hand-cases.md).

## Reconciliation

| Case | Inclusive dates | Result |
| --- | --- | --- |
| Split, carried losses and taxable terminal gain | 2025-11-18 to 2026-01-21 | Of the $20 dividend, $8 qualified and $12 was ordinary. The year carried $43 short-term and $2 long-term losses. After-tax values were $2,215 at the split and $2,440.92 after classification. Terminal cash and scoring value were $2,272.07. |
| Same split case with a smaller terminal gain | 2025-11-18 to 2026-01-21 | Terminal cash and scoring value were $2,254.92. Capital tax was $0, with a $1 loss left unused. |
| Same-symbol versus paired wash sensitivity | 2026-01-05 to 2026-02-06 | Both fill orders produced $310.64 with same-symbol matching and $311.90 with paired matching. The paired case added the $42 disallowed loss to the replacement basis and carried over the holding period. |
| Existing lots, 70/30 to 85/15 | 2026-01-05 to 2026-01-05 | $0 cash and $1,000 in holdings after costs. The realized $59 gain accrued $8.85 tax. The after-tax mark was $991.15. |
| Terminal loss and outstanding receipt | 2025-11-18 to 2025-11-21 and 2025-12-23 to 2026-01-05 | Both settlements preserved the $91 provisional scoring value and paid $0.48 tax on the distribution, leaving $90.52 cash. |

A v25 manifest pins `cost_required=True` and `wash_scope` equal to
`same_symbol` or `spy_sso_paired`. Pass positive finite execution costs
through the adapter for each fill, funding sale and terminal instrument.
Pass attested prior lots through the existing `kind="lots"` opening with
original dates and per-share basis. The fixtures prove the input contract
using modeled lots. Authentication of an actual account opening requires
its own evidence.

Post-entitlement splits change share units and per-share basis while
preserving acquisition dates. For qualification, each disposition is
converted to the units at the entitlement date using only splits that
precede the disposition. The wash sensitivity prioritizes same-symbol
matches, then pairs SPY and SSO one share for one share in traded units.
That equivalence is a research assumption.

Annual netting keeps short- and long-term losses in their own buckets and
uses them to offset gains. Ordinary income keeps its own liability. Unused
terminal losses have zero cash value. The year close still stops on an
unresolved 30-day wash window while trading continues. A full terminal sale
seals the account against replacement buys. Gain-only tax-funding rules,
wash-adjusted dividend qualification, and opening-history replay are
outside this v25 fixture acceptance. Settlement and cash checks still
apply. The frozen v1 lot-book file and the v1–v24 replay cases passed
their existing checks.

## Open data gate

**Option A live ledger binding remains open.** Massive Stocks Basic and
the issuer supplements are the prospective source selection through
2027-09-30. This task made no authenticated Massive API capture. The
[prospective proposal](../../../allocation/sso-allocation-review/2026-12-09-prospective-registration-proposal.md)
requires an authorized pilot to authenticate and pin a forward ledger with raw
opens and closes, source revision times and complete issuer actions. The historical
2006-06-21 through 2026-09-29 execution window stays outside Option A.
BIL, DTB3 and the B5 warm-up stay on the separate B5 track. The prior
[blocked decision](2026-12-04-task-5-blocked-decision-v1.md) remains as
history. No strategy comparison or registration was evaluated here.
