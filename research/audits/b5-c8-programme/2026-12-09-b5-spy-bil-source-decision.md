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

## Authenticated Option A-B5 pilot verification — 2026-12-10

**Owner authorization (`2026-12-10T07:06:33+00:00` / `2026-12-09 23:06:33 PST`, session message
`"10k and I approve"`).** The owner explicitly authorized `$10,000` opening cash per arm,
authenticated Option A-B5 capture (`$0/month`; `DTB3` proxy kept deferred), daily collector
deployment, and prospective scoring (`--eval-end 2027-09-30`, terminal cutoff `2028-06-30`).
Authenticated live verification ran over `2024-12-10`–`2026-12-09` (`501` NYSE sessions):

1. **State Street BIL historical rows (2008–2009 only).** Live inspection of the State Street
   `spdr-etf-historical-distributions.xlsx` workbook (`234` `BIL` rows total) found `2`
   pre-window rows carrying short-term capital gains: `2008-12-29` (dividend `$0.017152`, STCG
   `$0.011056`) and `2009-12-29` (dividend `$0.000000`, STCG `$0.003815`). All `BIL` rows from
   `2010` through `2026-12-01` (all `35` rows in `2024–2026`) have zero STCG, zero LTCG, and zero
   non-dividend distributions. `parse_ssga_distributions_xlsx(..., start=..., end=...)` supports
   windowed checks while keeping full-workbook validation as the default and still failing closed
   on any in-window unmodeled distribution.
2. **Full `501`-session price and action alignment (`2024-12-10`–`2026-12-09`).** Captured `3,070`
   verified records into `.gitignore`d `data/b5_option_a/pilot-2024-12-10-2026-12-09` (ledger pin
   `record_count = 3070`, `final_record_sha256 =
   0d6c9bc2d3ec50975d7069872c277494b5560d38fd28e373801be46b11e48a8a`): `missing_days = 0`,
   `extra_days = 0`, `price_errors = 0`, `split_mismatches = {}`, and `dividend_mismatches = {}`
   across `8` `SPY` quarterly dividends and `24` `BIL` monthly dividends (`0` splits in window).
   The exact fetched State Street workbook SHA-256 is pinned in the reconciliation report and
   retained locally under `issuer/ssga-*.xlsx` inside the ledger directory. Live `Massive`
   distribution payloads supply `declaration_date` and `record_date` across all checked `SPY` and
   `BIL` distributions; mid-December Q4 `SPY` and `BIL` declarations remain monitored.
3. **`273`-close `SPY` warm-up prefix verified.** Both the early pilot prefix (`2024-12-10`–
   `2026-01-13`, SHA-256 `362cc3134cf9d118d234a5d781ad8227a9bef4371b876920fd5a73aefc017716`) and
   the trailing live baseline prefix (`2025-11-07`–`2026-12-09`, `273` closes / `272` returns,
   SHA-256 `57830b2df3929acb4d8996853e42a01c8976907da172767e9ef698907e5691d4`) passed exact NYSE
   calendar, causal cutoff, and action-coverage validation. The trailing prefix file
   (`prospective-b5-2026-12-11-frozen-prefix.json`, named for the proposed `--eval-start 2026-12-11`
   first scored open following the `2026-12-10 20:30 ET` baseline cutoff) is stored in
   `.gitignore`d `data/b5_option_a/` so vendor-derived return series stay outside git.
4. **`$10,000` clean smoke dry-run passed (`clock_mode = reclocked_historical_pilot`).** Using an
   explicitly flagged temporary historical-market-clock copy (`--historical-market-clock`: `09:00 ET`
   actions, `20:15 ET` prices) over `2026-12-02`–`2026-12-09` (`6` distribution-free NYSE sessions
   after costs, `v26` journal), all three `$10,000` arms completed (`overlay` `$9,968.47` scoring
   mark / `$9,959.34` settled, `monthly_75_25` `$9,860.31` / `$9,850.60`, `spy_buy_hold` `$9,818.80`
   / `$9,809.38`). This 6-session smoke test checks execution and settlement plumbing only, not
   strategy performance.
5. **Two-phase read-only collector schedule and unautomated settlement gates.** Mon–Fri in
   `America/New_York`: **`08:40 ET`** (`--phase morning`, pre-open `action_coverage` /
   `distribution` / `split` / `payable` through day `t` before `09:00 ET` plus `t - 1` price
   backfill) and **`20:20 ET`** (`--phase evening --allow-pending-today`, capturing day `t` raw
   bars before `20:30 ET` once Massive posts `20:15 ET` aggregates). Observed cash receipts
   (`brokerage_cash_receipts`) and dated State Street tax-character workbooks
   (`state_street_ici_tax_classifications`) remain separate follow-up supplements required before
   settling across distribution payout dates.

[B5 Option A pilot summary](../../allocation/b5-volatility-overlay/_b5_volatility_overlay_option_a_pilot.json)
