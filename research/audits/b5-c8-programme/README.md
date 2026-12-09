# B5 and C8 programme audit

The [2026-12-03 interim evidence note](2026-12-03-interim-evidence.md) connects the synthetic checks, blocked comparisons, historical results and source gaps. Task 8 remains open.

2026-12-03 Task 2: the versioned evidence record accepts arithmetic for the specified synthetic fixtures. Both v9 fractional journals replayed against fixed heads and matched a separate decimal calculation. The original January continuation remains unexecuted. Task 2 stays open pending broader supported cases, verified sources, durable caller state and two independent reviews. Self-reviewed. [Evidence record](../b5-c8-accounting/evidence/2026-12-03-synthetic-accounting-acceptance-v1.md).

2026-12-03 fractional wash check. Synthetic manifest v9 closes a matched fractional sale with zero tax and replays the January receipt and $0.24 payment for 2024. Version 8 whole-share records replay against their original heads. Task 2 remains open pending verified sources, an independently durable caller head, independent review and accounting acceptance. [Version 9 results](../b5-c8-accounting/2026-12-03-b5-c8-accounting-amendment.md#version-9-fractional-wash-journal-results).

2026-12-03 earlier January journal check. Synthetic manifest v6 settled a $10 nonqualified RIC dividend on January 2 before the same-day owned sale. It revised 2024 tax to $2.40, assessed $12 for 2025, and closed the flat book with $145.60 cash and zero basis. The original January case lacked issuer evidence and its continuation remains unexecuted. Task 2 remains open pending verified sources, broader coverage and independent review. This check was self-reviewed. [Hand calculation and scope](../b5-c8-accounting/2026-12-03-b5-c8-accounting-amendment.md).

The synthetic receivable interface now requires each earlier modeled year to have an assessment dated December 31 before recording an entitlement or payment. A focused regression first failed because a 2025 entitlement was accepted without a 2024 close; after the guard, 84 targeted receivable, integrated accounting and funding checks passed. Rejected actions leave the ledger unchanged. This guard does not cover ordinary trades or prove that an assessment followed every same-day action. Source records, dividend qualification, January recognition, complete opening history, comprehensive chronology and independent review remain unresolved; accounting acceptance remains blocked. This is self-reviewed synthetic work.

Status: Running. This is a documentary index, not a registered study. The
[approved design](../../../docs/superpowers/specs/2026-12-03-b5-c8-full-triage-testing-design.md)
and [implementation plan](../../../docs/superpowers/plans/2026-12-03-b5-c8-full-triage-testing.md) govern the work.

## Evidence and base

The starting checkout is `189d7688772795186c203e3d1f38143e0901fac2`; the investigation
commit `da673921527702d78838fdfc895f64d847ee4a49` is its ancestor. Local `main` was
`55fa57c7` and has no commits absent from this checkout. Three subsequent commits add the
approved design, its clarification and implementation plan. The worktree was clean at start;
other local branches exist and are not incorporated or represented as reconciled. Shared tracking
and Git index changes belong to the lead and must be serialized.

The [investigation](../b5-c8-triage/2026-12-02-b5-c8-investigation.md),
[B5 evidence](../b5-c8-triage/2026-12-02-b5-evidence.md),
[C8 evidence](../b5-c8-triage/2026-12-02-c8-evidence.md) and
[window-use ledger](../../programme/window-use-ledger.md) retain the evidence. B5's requested
2011-03-01–2026-04-30 and 2021-02-01–2026-04-30 windows are diagnostic; exact scored
dates and original rows remain unknown. A23's real and synthetic windows and A24's examined
2007–2012 window are diagnostic. The single chronological TaxLotBook example does not accept
either complete accounting engine. Preserve A24's historical NO-GO and the unresolved matched
exposure comparison. No historical result is rescored here.

## Work and phase mapping

This separate programme milestone tracks cross-phase work. B5 preparation is Running; the
offline C8 package and two-vendor reviews are Done (awaiting separate owner approvals for
live capture and registration).

- C8 SPY/SSO: The [offline fixture](../../allocation/sso-allocation-review/2026-12-09-sso-allocation-review.md),
  [registration proposal](../../allocation/sso-allocation-review/2026-12-09-prospective-registration-proposal.md),
  and two-vendor reviews are complete. Capture verification, forward readiness and separate owner approval are needed before
  scoring. Task 7 separately considers A24 after the allocation comparison.
- B5: Task 4 has documented a [proposed rule and blocked triage](../../allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay.md); Task 6 depends on Tasks 3 and 4 and
  accounting acceptance where needed.
  The [synthetic signal-to-open case](../../allocation/b5-volatility-overlay/evidence/2026-12-03-b5-signal-to-open.md) connects the prior-close SPY/BIL signal and orders to cash-limited next-open fills. Task 4 remains open.
- Task 8 integrates the evidence. Shared documents, tests and commits are serialized by the lead.

Triage corresponds to Phase 1, data feasibility to Phase 2, screening to Phase 3 and registered
forward scoring to Phase 4. Existing phase milestones do not capture this cross-cutting programme;
their statuses do not change merely because preparation has started. A phase becomes Running
only when one of its own milestones is Running. No rule is registered or queued.

Task 3 has a separate file-backed capture contract and isolated synthetic fixtures; see the
[implementation report](../../../.superpowers/sdd/2026-12-03-b5-c8-full-triage-testing/task-3-implementation-report.md).
The ETF capture manifest covers SPY, SSO and BIL. The [issuer-source audit](2026-12-03-etf-data-feasibility.md#issuer-source-verification-2026-12-03)
now verifies hashed current files, including SPY and BIL distribution row coverage and four SSO
split events. This establishes accessible issuer evidence, not complete event coverage or
historical point-in-time availability. SPY and BIL split coverage remains unresolved. The owner selected BIL and a Treasury-bill rate proxy as separate B5 research cases. The proposed forward end is 2027-09-30, with drawdown and after-tax return reviewed together without a numerical pass bar. Registration stays blocked.

## Registration and review obligations

The [forward form](../../stock-signals/forward-check/2026-MM-DD-forward-check-registration-TEMPLATE.md)
and [Phase 4 rules](../../../docs/phases/fresh-test.md) require a surviving fast screen, owner
approval to register, coverage checks, fixed dates, a time-stamped registration and one scoring
run. The form and phase text assume eligible stocks and coverage by the existing stock collector.
That collector excludes ETFs and lacks the actions and yields required here: its coverage cannot
be assumed for SPY, SSO or bills. Resolve the applicable registration wording and prove an
appropriate complete ETF data path before relying on the form or registering; design approval is
not registration approval. Count all rules and variants jointly considered in each study's family
size, including inverse-volatility for B5 if considered. Do not reinstate retired gates.

Independent reviews from two vendors and full checks are required before merge. Figure checks
are required for reports; self-review is not independent. No merge, push, deployment, broker order
or production state change is authorized by this programme.

Accounting review corrections: terminal results are sealed, and the atomic close can include dated caller-supplied dividends before funding sales. Input verification, direct-action bypass and full accounting acceptance remain open; see the accounting audit.
