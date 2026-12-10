# B5 SPY and BIL data source decision

**Owner selection, 2026-12-09.** Option A-B5 uses Massive Stocks Basic at $0/month and
State Street supplements for a prospective SPY/BIL comparison with proposed scoring end
2027-09-30. The approval covers the offline completion build. Live Massive ingestion,
collector deployment and scoring registration each require separate owner approval.
[Approved B5 completion design](../../../docs/superpowers/specs/2026-12-09-b5-completion-design.md)

| Option | Disposition |
|---|---|
| A-B5. Massive Basic and State Street for SPY/BIL | Selected. Free prospective source path with a verified pre-registration SPY warm-up still to obtain. |
| BIL plus an ALFRED/DTB3 rate-proxy case | Deferred. The proxy is synthetic and would add a separate source, accrual and accounting path. Keep both DTB3 constructions in the five-construction ledger as deferred and unrun. |
| EODHD historical coverage | Deferred. The $19.99/month option in the design exceeds the approved $0/month budget. |

## Source and evidence to pin

| Stream | Contract |
|---|---|
| Prices | `source="massive"`, USD, exactly `("SPY", "BIL")`. Massive Stocks Basic provides a rolling two-year window. Pin the request, `adjusted=false`, and finite positive as-traded `o` and `c`. Bind each row to the requested exchange session. Verify that the fields match the intended regular-session open and close for each symbol. |
| Distributions | Massive dividend rows supply the ex-date, payable date and unadjusted cash amount. Use `source="state_street"` for both symbols to reconcile original per-share amounts and payable dates. Bind entitlement, observed cash receipt and tax classification to the same source-qualified event. For a January-paid RIC distribution assigned to the ex-date year, require separately attested declaration and record dates that satisfy the journal's year-end recognition rule. |
| Splits | Massive split rows supply the effective session and new-to-old share ratio. Verify action coverage and independently timed split terms. Require whole shares on every affected open lot. A fractional entitlement or a cash-in-lieu disposition fails before any journal or output changes. |
| Tax character | State Street ICI (Investment Company Institute) primary and secondary workbooks supply the dated classification revisions. Verify the ordinary component and eligible fraction for each event. A verified 100% ordinary, zero-eligible distribution has zero qualified income and is effective on the later of the cash observation or classification availability. Require the holding-period and wash checks when the eligible fraction is positive. Stop on an unmodeled component such as a capital-gain or nondividend distribution. |
| Provenance | Retain exact permitted bytes, SHA-256, source, endpoint, requested dates, revision and completed observation time, plus independently evidenced publication time where available. Verify the retained ledger head, all blobs and complete per-symbol action coverage, including explicit covered intervals with no events. |

The [C8 source decision](2026-12-09-c8-spy-sso-source-decision.md) records Massive Basic's
documented 20:15 ET REST delivery and a SPY/SSO pilot. BIL has its own source and action
coverage gate. The [December 3 issuer audit](2026-12-03-etf-data-feasibility.md#retrieval-provenance)
pins the State Street distributions snapshot containing both SPY and BIL, the 2025 ICI
workbooks and the issuer's 2017 BIL reverse-split notice. Complete BIL split coverage and
live SPY/BIL price construction, delivery and issuer reconciliation remain open. The prior
Tiingo comparison also found unresolved differences in BIL distribution amounts.
[December 5 in-memory comparison](2026-12-04-etf-price-provider-follow-up.md#in-memory-api-feasibility-check--2026-12-05)

Before live capture, verify current retention terms and pin the approved
endpoint settings and source revisions.

## Two decision cutoffs

- **Prior close, 20:30 ET on session `t-1`.** Use the scheduled NYSE close, including
  early closes, and the available split- and distribution-aware SPY return. If that
  evening's evidence arrives late, use the same session's reference at the precommitted
  **09:00 ET fallback on session `t`**. Both routes lead to the next regular open.
- **`open_decision_at = 09:00 ET` on `t`.** Freeze share ceilings and funding
  sales against the raw `close_{t-1}` in the units effective at the open. Use only
  morning entitlement, split, receipt and classification evidence available by this cutoff.
  Reject missing or late evidence required for the decision before changing the ledger.
- **`close_decision_at = 20:30 ET` on `t`.** Verify raw `open_t` as the
  execution price for the pre-frozen orders at 09:30. Verify raw `close_t` for the
  daily mark and next decision. Post after-open receipts and classifications available
  by 20:30 after the opening fills. Carry newly unpaid tax to the next regular open.
  Convert both local cutoffs using `America/New_York`.

## Two-mode SPY warm-up

1. **Before registration**, freeze one verified 273-close SPY prefix on the NYSE
   calendar with split- and distribution-aware returns. Pin its first and last dates,
   calendar, data SHA-256 and ledger head. Verify that the exact prefix and its action
   evidence were available before registration.
2. **From registration forward**, require each scored session's scheduled close,
   verified release and applicable decision cutoff to satisfy
   `close <= released <= cutoff`. Apply the actual NYSE close on early-close days
   and invoke the 09:00 fallback only for the immediately preceding session. The
   historical prefix supplies initial calibration. Later captures cannot rewrite past decisions.

[B5DataSpec v1](2026-12-03-prospective-capture-contract.md#b5-spy-and-bil-source-contract),
[Precommitted v26 hand cases](../b5-c8-accounting/evidence/2026-12-09-b5-v26-hand-cases.md)
