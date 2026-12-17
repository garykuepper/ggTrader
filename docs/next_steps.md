# Next Steps

**2026-12-17 free historical B5 + C8 audit Done (seen dates only; collectors untouched):** Zero-dollar historical replays across Massive 2y, Alpaca 10y raw SIP (`0.0` overlap diff vs Massive), and A23 20y (`close_to_close_split_normalized`) finished in `research/allocation/b5-c8-historical-backtests/`. C8 `85_15` (`1.15x`) beat `SPY` and `70_30` on 20y Sharpe (`0.599` vs `0.576` SPY) and recovery speed (`1,106` vs `1,397` days); daily B5 halved drawdown (`-10.96%` vs `-33.21%` SPY on 8y Alpaca; `-22.40%` vs `-50.53%` on 19y A23) yet trailed `monthly_75_25` and `SPY` on CAGR and wealth in every dataset due to `91x-268x` turnover and forced `qdi=0.0` tax rules. Owner check: confirm keeping both free prospective collectors running (and whether to consider a future B5 rebalance deadband amendment or optional `$19.99` EODHD check). [Historical report](../research/allocation/b5-c8-historical-backtests/2026-12-17-b5-c8-historical-backtests.md), [plain-English reading summary](../research/allocation/b5-c8-historical-backtests/evidence/2026-12-17-b5-c8-historical-backtests-reading.md).

C8 SPY/SSO prospective Option A tracking is **registered and running** (`--eval-start 2026-12-10`, `--eval-end 2027-09-30`, terminal accounting through `2028-06-30`, `$10,000` fresh cash across the 6 arms; baseline initialized through `2026-12-09` with pin `a175f114...`). Keep capturing daily sessions into `data/c8_option_a/prospective-c8-2026-12-10` and attach an attested October-to-December issuer `declaration` record for upcoming December Q4 `SPY` `ric` payouts (~`2026-12-18`).
[Forward operations plan](superpowers/plans/2026-12-15-b5-c8-forward-operations.md) (C8 health check, backups, receipts, shared calendar), [Prospective registration](../research/allocation/sso-allocation-review/_sso_allocation_prospective_registration.json), [Prospective proposal](../research/allocation/sso-allocation-review/2026-12-09-prospective-registration-proposal.md), [Option A pilot verification](../research/allocation/sso-allocation-review/_sso_allocation_option_a_pilot.json).

B5 SPY/BIL prospective Option A-B5 tracking is **registered and running** (`2026-12-10T07:06:33+00:00` owner authorization `"10k and I approve"`; registered `2026-12-10T08:50:48Z`, `--eval-start 2026-12-11`, baseline cutoff `2026-12-10 20:30 ET`, `--eval-end 2027-09-30`, terminal accounting through `2028-06-30`, `$10,000` per arm across 3 arms; `DTB3` / ALFRED proxy explicitly deferred). Initialized `data/b5_option_a/prospective-b5-2026-12-11` through `2026-12-09` (`6` records, pin `19071fa9...`), pinned the trailing `273`-close `SPY` warm-up (`2025-11-07`–`2026-12-09`, SHA-256 `57830b2d...`), and enabled Mon–Fri `08:40 ET` / `20:20 ET` read-only systemd collector timers (`ggtrader-b5-morning-capture.timer`, `ggtrader-b5-evening-capture.timer`); brokerage cash receipts and State Street ICI tax-character workbooks remain separate follow-up supplements before payout-date settlement, alongside December Q4 `SPY`/`BIL` declaration monitoring.
[B5 registration record](../research/allocation/b5-volatility-overlay/_b5_volatility_overlay_prospective_registration.json), [B5 Option A-B5 pilot summary](../research/allocation/b5-volatility-overlay/_b5_volatility_overlay_option_a_pilot.json), [B5 source decision](../research/audits/b5-c8-programme/2026-12-09-b5-spy-bil-source-decision.md), [B5 prospective proposal](../research/allocation/b5-volatility-overlay/2026-12-09-prospective-registration-proposal.md).

2026-12-05 merge preparation: the owner authorized a local merge after the full tier passes
without the two-vendor review unavailable in this session. This does not clear the source,
accounting or research registration gates.

2026-12-05: An in-memory Tiingo API check returned calendar-matching SPY/BIL and SPY/SSO historical
rows and both 273-session SPY warm-ups. The current responses do not prove historical publication
times, action completeness or price construction, and were not retained. They include the known
BIL and four SSO splits but lack payable-date and tax-character fields. The owner directed the
technical assessment to proceed despite the documented terms. See the
[provider follow-up](../research/audits/b5-c8-programme/2026-12-04-etf-price-provider-follow-up.md#in-memory-api-feasibility-check--2026-12-05).

The current issuer workbook and Tiingo response agree on all 61 nonzero SPY dividend dates and
amounts within $0.000005 for the 2011-03-01–2026-04-30 diagnostic. BIL has one extra Tiingo
nonzero date and 12 amount differences beyond that tolerance; reconcile them before using BIL.

2026-12-04: The [provider follow-up](../research/audits/b5-c8-programme/2026-12-04-etf-price-provider-follow-up.md) found that Tiingo Starter prohibits the durable capture required for reproducible research. Paid Power also has retention and reconciliation restrictions; no purchase is authorized or made. A suitable free, cutoff-verified 273-close source remains unverified. The proposed September 30, 2027 end is unchanged.

2026-12-03. The owner approved the [blocker-resolution implementation plan](superpowers/plans/2026-12-03-b5-c8-blocker-resolution.md). Task 1 is Done. The [historical source audit](../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md#historical-source-audit-for-the-blocker-resolution-plan-2026-12-03-eastern) found no complete as-traded price and publication history for any case. Registration and scoring remain blocked.


2026-12-03: The synthetic ETF coverage reader rejects duplicate event IDs in a claim and tests source-specific claim selection and blob integrity after ledger verification. Verified provider completeness and historical availability remain open; registration stays blocked.


2026-12-03 Task 3. The version 1 synthetic action-coverage read records the requested dates and UTC decision cutoff, the selected source-qualified coverage claim for every instrument and stream, and its in-interval action records. Empty action lists retain the claim pin. All 47 targeted tests passed. Provider completeness, historical availability, ETF registration and accounting acceptance remain open. Self-reviewed.

2026-12-03 Task 2. From November 1, 2024 through December 31, 2025, the separate synthetic ordinary January fixture matched the owned journal with $0 tax for 2024, $14.40 for 2025 and $145.60 terminal cash. The original January case still lacks issuer and recognition evidence. Task 2 remains open. Self-reviewed. [Evidence record](../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-accounting-acceptance-v3.md).

2026-12-03 Task 2: Synthetic manifest v10 netted mixed-term terminal losses through the owned journal. From November 1, 2024 through December 31, 2025, it closed with $230.40 cash, $9.60 total tax paid and zero basis. A recent same-symbol purchase preserved the prior journal and head. The v10 funding and insolvency cases also passed. Task 2 remains open pending verified sources, durable caller state and independent review. Self-reviewed. [Evidence record](../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-accounting-acceptance-v2.md).

2026-12-03 Task 2: Prospective hand calculations cover a terminal netting case and rollback when the loss symbol has a purchase within 30 days. Accounting acceptance remains open. [Prospective cases](../research/audits/b5-c8-accounting/evidence/2026-12-03-terminal-loss-hand-cases.md).

2026-12-03 verification: The full local test tier passed at `7ea33415` using the worktree-local editable interpreter and the shared 4 GiB/no-swap runner. The study tier reported 2,621 passed; the core tier passed with documented skips and expected failures. This verifies tests, not real data coverage, accounting acceptance or a forward result.


2026-12-03 Task 2 test maintenance. The tax-lot study now loads shared fixtures and its spawned journal worker by importable module name in the full tier. The pinned v8 journal replay locates its evidence through the shared repository-root helper. The importlib study run passed 381 tests. Accounting acceptance and independent review remain open. Self-reviewed.

2026-12-03: Synthetic split sizing now checks action timing at the low-level entry point, and a split order requires matching confirmation at the open. These remain caller assertions; verified action sources and ledger integration are open.


2026-12-03 Task 4: The synthetic B5 split fixture matched forward and reverse split cases with whole-share entitlements. It preserves total lot basis and computes share ceilings from the split-adjusted close before the opening price is known. Fractional entitlements, unknown or cash-in-lieu dispositions, and conflicting or late action evidence stop the fixture. Task 4 remains open for verified sources, fractional settlement policy, accounting integration and owner acceptance. Registration and scoring remain blocked. Self-reviewed. [Split hand cases and results](../research/allocation/b5-volatility-overlay/evidence/2026-12-03-b5-split-hand-cases.md).

2026-12-03: The synthetic signal-to-open path now requires an event timestamp as well as availability: the declared close and open must match their respective session events. This is caller-asserted fixture evidence; real source identity and coverage remain open.


2026-12-03 Task 4: The synthetic B5 signal set the SPY/BIL share ceilings at the prior close. The next open reduced the BIL fill to preserve the cash reserve. At that stage, the test rejected missing or late inputs and all splits; a later fixture supports explicitly evidenced whole-share splits. Task 4 remains open for verified source coverage, settlement, accounting and owner acceptance. Registration and scoring remain blocked. Self-reviewed. [Hand case and results](../research/allocation/b5-volatility-overlay/evidence/2026-12-03-b5-signal-to-open.md).

2026-12-03: The synthetic B5 signal validates session ordering across the supplied calendar and return suffix, while ignoring future return values and availability times. Malformed or out-of-order session identities fail closed. Real calendar and source validation remain open.


2026-12-03 Task 4: A study-local B5 fixture matched the proposed inverse-variance calculation on synthetic dated returns. It checked the 252-estimate minimum, expanding median, 100% cap and 20:00 Eastern availability. Task 4 remains open for verified inputs, execution, accounting integration and acceptance. Registration and scoring remain blocked. Self-reviewed. [Signal hand cases and results](../research/allocation/b5-volatility-overlay/evidence/2026-12-03-b5-signal-hand-cases.md).

2026-12-03: The synthetic B5 opening checker accepts its bounded exact cash result on a subsequent call; values outside its explicit cash bounds fail closed. Full ledger integration and registration remain open.


2026-12-03 Task 4: Synthetic SPY/BIL checks matched the dated order sizing, next-open sales and buy priority, cash reserve, and canceled quantities. The dated weight and sale-proceeds eligibility were supplied as fixture inputs. A review correction makes the synthetic reserve and fill calculation exact within explicit decimal and share bounds. The reserve boundary and buy prices and fees now have direct regression checks. Task 4 remains open pending verified inputs, settlement policy, split handling, accounting integration and owner acceptance. Self-reviewed. [Opening hand cases and results](../research/allocation/b5-volatility-overlay/evidence/2026-12-03-b5-opening-hand-cases.md).

2026-12-03 Task 2 evidence layout: the supporting cases and byte-preserved journal artifacts now live in the audit evidence folder. The study card records provenance for the v7 through v9 artifacts. Task 2 remains open. [Audit evidence guide](../research/audits/b5-c8-accounting/README.md).

2026-12-03 Task 2: the versioned evidence record accepts arithmetic for the specified synthetic fixtures. Both v9 fractional journals replayed against fixed heads and matched a separate decimal calculation. The original January continuation remains unexecuted. Task 2 stays open pending broader supported cases, verified sources, durable caller state and two independent reviews. Self-reviewed. [Evidence record](../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-accounting-acceptance-v1.md).

2026-12-03 B5 transfer sensitivity: a study-local calculation matched the precommitted $5, $1 and $4 charges for initial, tax-funding and terminal transfers at 5 basis points of gross principal. Task 4 remains open pending source coverage, execution feasibility, accounting integration and acceptance. Registration and scoring remain blocked. Self-reviewed. [Synthetic transfer results](../research/allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay-amendment.md#transfer-friction-check-results).

2026-12-03 source follow-up: The issuer documents a 1-for-2 BIL reverse split effective 2017-11-30. The saved A23 BIL close matches the post-split equivalent rather than the contemporaneous pre-split price, so it is not proven usable as an as-traded execution price. Complete point-in-time action and raw-price coverage remains unverified; registration stays blocked. See the ETF feasibility audit.


2026-12-03: Synthetic manifest v9 completed a fractional wash, a zero-tax December 31 close and a January 2 receipt. From November 1, 2024 through January 2, 2025, the $1 distribution resulted in $0.24 paid for 2024 and $0.86 cash. The pinned v8 journal still replays. Task 2 remains open pending accounting acceptance, verified sources and independent review. Self-reviewed. [Fractional wash results](../research/audits/b5-c8-accounting/2026-12-03-b5-c8-accounting-amendment.md#version-9-fractional-wash-journal-results).

2026-12-03: Synthetic manifest v8 ran a pre-window replacement wash, a tax-funded January sale, the January dividend receipt and terminal liquidation in one owned journal. From November 1, 2024 through December 31, 2025, it finished with $398.70 cash, $36.30 tax paid and zero basis. A funding shortfall preserved the prior journal and head. Task 2 remains open pending accounting acceptance, verified sources and independent review. Self-reviewed. [Hand cases and results](../research/audits/b5-c8-accounting/2026-12-03-b5-c8-accounting-amendment.md#version-8-journal-results).

2026-12-03: Synthetic manifest v7 used one owned journal for January RIC dividend settlement, the same-day sale and year-end liquidation of open short- and long-term lots. From November 1, 2024 through December 31, 2025, it finished with $326.10 cash, $31.50 in 2025 tax and zero basis. An insolvent close preserved the journal and its head; the solvent retry finished with $402.10 cash. Version 7 lacked wash and tax-funded sale coverage. Task 2 remains open pending source verification and independent review. Self-reviewed. [Synthetic cases and results](../research/audits/b5-c8-accounting/2026-12-03-b5-c8-accounting-amendment.md#version-7-journal-results).

2026-12-03: The synthetic version 6 journal rejects a separate receipt-year close that would strand terminal liquidation. A focused test checks the tax adjustment and payment dates and order. Earlier version 6 journals that recorded the now-rejected close need the reader pinned to `45d6c8d7` for inspection; preserve their bytes. Accounting acceptance remains open.


2026-12-03 January journal check. Synthetic manifest v6 settled a $10 nonqualified RIC dividend on January 2 before the same-day owned sale. It revised 2024 tax to $2.40, assessed $12 for 2025, and closed the flat book with $145.60 cash and zero basis. The original January case lacked issuer evidence and its continuation remains unexecuted. Task 2 remains open pending verified sources, broader coverage and independent review. This check was self-reviewed. [Hand calculation and scope](../research/audits/b5-c8-accounting/2026-12-03-b5-c8-accounting-amendment.md).

2026-12-03: Earlier synthetic version 5 journals can fail replay under corrected rules because their known date predates declaration, a close assessment precedes the receipt cutoff, or floating-point allocation changes a saved snapshot. Preserve their bytes and audit them with the reader pinned to commit `95009ba1`; no migration or stable-format compatibility is claimed. A fixture created and read by the pre-fix reader verifies that an incompatible opening fails closed without changing its bytes; independent review remains open. Accounting acceptance remains blocked.


2026-12-03 qualified RIC review corrections: Version 5 now retains the receipt observation and issuer classification dates separately, dates the revision at the latest of those dates and the holding-window end, and requires manifest facts between declaration and ex-date. Its compound close rejects a December 31 assessment before the accepted receipt as-of date. Lot and entitlement shares must reconcile within 1e-12 absolute or relative tolerance; qualified and ordinary income share the same gross. Version 4 replay and its existing close guard are unchanged. Some version 5 journals written by the earlier prototype may fail replay if corrected arithmetic changes a recorded result; their bytes are not migrated. This is self-reviewed synthetic work; source verification, independent review and accounting acceptance remain open. No comparison is authorized.

2026-12-03: Synthetic manifest v5 records ex-date lot quantities and later partial sales, then applies separately dated issuer eligibility and lot-specific common-share holding periods after the 121-day window ends. The issuer fraction is not shareholder qualification. The path requires caller-attested complete, unhedged history and ordinary character; unknown character, unsupported history, refunds and prior amendments remain rejected. Trading is blocked from the earliest possible cash date through settlement. This is self-reviewed synthetic work, not accepted accounting; verified source completeness and independent review remain open. See the [hand cases and limits](../research/audits/b5-c8-accounting/evidence/2026-12-03-qualified-ric-hand-cases.md).

2026-12-03: Additional RIC hand cases pinned acquisition and window-end boundaries and required explicit ordinary character and end-of-window risk evidence before testing.

2026-12-03: Synthetic qualified RIC holding-period and delayed-character hand cases were recorded before testing. Accounting acceptance remains open; no research comparison is authorized.

The legacy unbound-stop checks now use a synthetic journal generated by the pre-binding 59599859 reader and a separately recorded head, and verify byte preservation. Tampered-origin tests require the semantic origin error. The test corrections are self-reviewed; real caller pin durability, source verification and accounting acceptance remain open.

2026-12-03 independent-head implementation: the synthetic journal now requires a caller-retained head for creation, reads and transactions and returns the next head, including with a durable blocked outcome. Explicit uncertain retries accept only the matching immediate successor and re-sync the directory; bound receipt conflicts require the original caller ID. The caller must durably and independently retain and serialize the head and pending request. Versions 1, 2 and 4 keep their existing supported replay; version 3 remains rejected. Source authenticity, completeness, independent review and accounting acceptance remain open; this synthetic implementation is self-reviewed and is not authorized for comparisons.

Earlier dated entries describe the state at that time.

Earlier prerequisite: the journal rejects direct caller use of an internally generated bound conflict-stop ID; retries remain tied to the originating caller ID. At that point independent head verification and accounting acceptance remained open.

2026-12-03 Task 2 conflict-stop prerequisite: generated receipt-conflict stops now bind a versioned original caller ID, canonical command hash and predecessor, validated during replay. Unbound historical stops remain readable, but cannot establish a conflict retry; their bytes are not migrated. At that point the journal had no caller-held independent head; accounting acceptance and independent review remained open. This synthetic work is self-reviewed.


2026-12-03 independent-head attempt: the caller-held pin contract and crash cases were precommitted, but the implementation was not retained. At that attempt, receipt-conflict stops stored a generated ID without the original request ID; because caller IDs may collide with that namespace, the proposed retry check cannot prove that the immediate stop belongs to the retried request. A replay-validated origin binding and a compatibility rule for older stops were identified as prerequisites before recovery can safely advance a pin. Making pins mandatory also requires migrating existing callers and tests. At that point the journal had no independent external head; source authenticity, completeness, independent review and accounting acceptance remained open. This is self-reviewed.


The synthetic RIC receipt comparison preserves exact integer input precision when applying the absolute tolerance, preventing a large integer mismatch from disappearing during float conversion. This correction is self-reviewed; independent review and accounting acceptance remain open.

2026-12-03 Task 2 settlement recheck: the synthetic journal uses manifest version 4, compares receipt amounts within an absolute $0.000000001 tolerance, and durably blocks canonical receipt conflicts with collision-safe transaction IDs. All version 3 journals fail closed pending independent evidence; their bytes are preserved. Versions 1 and 2 retain their existing limited behavior. This is self-reviewed synthetic work; source completeness, an independent external head, independent review and accounting acceptance remain open.

2026-12-03 Task 2 settlement review fixes: the synthetic journal rejects duplicate symbol/ex-date entitlements and any unpaid initial close; receipt evidence now requires a source-qualified identity and revision, matching observed amount and an as-of date covering payment and preceding evidence and fills. Conflicting receipt retries persist a replayable stop without repeating cash. Existing receipt commands without the new evidence cannot be replayed by this revised prototype; historical pinned evidence was not modified. Source completeness, independent external head, review and accounting acceptance remain open. Self-reviewed.


2026-12-03 Task 2: a study-local synthetic journal now records one nonqualified RIC entitlement from the owned ex-date lots, a January receipt with separately dated evidence, a prior-year tax revision and full payment, optionally with a costed owned-lot sale. Dated hand cases were committed first. Source completeness, external head verification, independent review and accounting acceptance remain open; this is not authorized for comparisons. Self-reviewed.


Earlier dated progress entries below describe the state at the time they were written.

2026-12-03 Task 2: dated synthetic journaled RIC hand figures were recorded before tests; integration and accounting acceptance remain open.


The synthetic journal accepts previously valid midnight-form opening dates when checking manifest overlap, without changing the stored opening or its hash. Command dates retain their stricter format. This compatibility fix is self-reviewed; source and accounting acceptance remain open.

2026-12-03 Task 2 manifest review fixes: opening replay rejects known events on or before the window start; ordinary dividend commands cannot use pinned event identities; conflicting registration facts persist a block even after a valid registration. Ex-date evidence availability, real source completeness, an independent external head, settlement and accounting acceptance remain unresolved. This is self-review; independent review remains open.

2026-12-03 Task 2: the synthetic journal now pins versioned known-event identities and an asserted earliest cash date, requires registration before ex-date actions, and persists a block on invalid registration or conflicting/early receipt. Settlement remains unsupported; there is no independent head pin or source-completeness proof. Integration and accounting acceptance remain open. Self-reviewed. See the [journal report](../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-journal-core.md).


2026-12-03 Task 2: synthetic dividend manifest guard cases were precommitted before execution; implementation and accounting acceptance remain open.


The synthetic journal refuses a symbolic-link lock path so another journal cannot replace the inode being locked. This is a self-reviewed local safeguard; independent head verification, RIC integration and accounting acceptance remain open.

2026-12-03 journal review fixes: reject journal names ending in `.lock`, duplicate JSON keys, non-integer versions and noncanonical command dates on apply and replay. The synthetic remaining share was verified by a subsequent sale of one share with $40 basis. Empty manifests only; an independent external head, source completeness and RIC support are not implemented. Accounting acceptance and independent reviews remain open. See the [journal report](../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-journal-core.md).


2026-12-03 Task 2 partial journal core: a study-local synthetic journal replays an opening, interest, buys and sales with a stable lock, transaction retry IDs and synced atomic writes. It accepts only an empty synthetic event manifest; RIC timing, blocked-event persistence, receipt and full accounting remain unimplemented. This is self-reviewed, not accepted for comparisons. See the [slice report](../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-journal-core.md).


2026-12-03 Task 2 integration attempt: the requested durable, single-writer RIC comparison path is **not implemented**. The [implementation contract](../research/audits/b5-c8-accounting/evidence/2026-12-03-ric-integration-contract.md) maps the existing interfaces and a proposed journal, replay, chronology and atomic revision path. Accounting acceptance remains blocked; no new accounting result or independent review is claimed.


The isolated RIC revision prototype now requires explicit funding-sale proceeds and gain when a sale date is supplied; an explicitly zero gain remains valid. This self-reviewed correction does not integrate the model or establish accounting acceptance.

2026-12-03 Task 2: an isolated flat-rate synthetic RIC revision now stages an evidenced January receipt, prior-year ordinary-income assessment revision and full funding. The precommitted $10 receipt yields $2.40 tax and $7.60 cash; with a $5 later sale it yields $12.60 cash and a $2 next-year gain. This is not integrated into the comparison facade or accepted for comparison. Its single-rate model excludes loss history, refund, real source verification and durable replay; independent review remains open. The original January 2 $14.40/$145.60 example lacks the required RIC facts and was not executed. Self-reviewed.


2026-12-03 Task 2: prospective synthetic RIC recognition and assessment-revision cases are recorded before implementation; integration and accounting acceptance remain open.


2026-12-03 B5 triage specifies a proposed 273-close calibration anchor, whole-share next-open fills, monthly 75/25 comparators in separate cash cases, and a 5-basis-point proxy-transfer sensitivity. Five considered constructions are recorded. Task 4 remains open pending data coverage, execution feasibility, accounting acceptance and owner acceptance of the material assumptions. Separate registration remains blocked.

2026-12-03: The B5 synthetic bill-rate prototype now uses an evidenced Eastern release date from the following calendar midnight. Exact timestamps still require release strictly before the cutoff. Synthetic tests cover a holiday weekend, source revision identity, and same-day revisions whose order cannot be established. Task 4 remains open pending release evidence, source coverage, integration and accounting acceptance. Self-reviewed.

2026-12-03: B5 proxy review fixes isolate each day from later invalid or conflicting quotes, compare release instants in UTC and reject nonfinite accrual results, boolean numeric inputs and blank revision IDs. Source completeness and accounting acceptance remain unverified; Task 4 remains open. Self-reviewed.

2026-12-03: A study-local synthetic bill-rate calculation now covers midnight selection, elapsed-time accrual and year splits against precommitted examples. It does not establish source completeness or accepted accounting; Task 4 remains open and no scoring or registration is authorized. Self-reviewed.

B5 proxy review: the proposed factor is selected strictly before Eastern midnight and held for that calendar day; intraday transfers accrue by elapsed fraction. At that point a preliminary candidate ledger recorded the two historic rules and two selected cash cases. The later triage note records the proposed family size, execution timing and proxy friction. This clarification is self-reviewed.

2026-12-03 B5 rate-proxy research: a [source and accrual proposal](../research/allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay-amendment.md) specifies an illustrative 90-day conversion, calendar-day accrual and ordinary-income convention. H.15/ALFRED historical release and vintage completeness remain unverified; integration, source completeness, friction sensitivity and accounting acceptance remain open. BIL and the synthetic proxy are separate cases; no scoring or registration is authorized. Self-reviewed.


2026-12-03 ETF source follow-up: an OCC notice independently matches the issuer's 2025 SSO 2-for-1 split; Alpha Vantage documents as-traded daily bars but reserves full history for premium access. This single-event check does not establish completeness, historic availability or free diagnostic-window price coverage. SPY, SSO and provisional BIL remain blocked; see the [evidence and hashes](../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md#independent-event-and-raw-price-follow-up-2026-12-03). This follow-up is self-reviewed.

2026-12-03 RIC gate review: **Task 2 remains open; do not use this prototype for comparisons.** A caught failed registration can leave actions available, the stop is not persisted in the event chain, caller-supplied payment observations have no verified source or revision, and concurrent registration and staged actions can race. A durable, single-writer event store and replay contract and source-bound, point-in-time corporate-action coverage are acceptance blockers; an in-memory hash marker cannot establish either persistence or completeness. No fix or acceptance is claimed.

2026-12-03 RIC comparison gate: a caller can register a synthetic, unclassified year-end RIC/REIT entitlement on the comparison facade. The gate reports the separately asserted payment date and evidence date without booking cash or tax and blocks further economic actions, including annual close and funding. It has no release or persistence mechanism; callers can omit an entitlement, and input labels are not verified. No qualified or unqualified classification is accepted. This is self-reviewed, not accounting acceptance; verified complete inputs, issuer character, point-in-time recognition, atomic funding and independent review remain blockers. See [precommitted cases](../research/paper-system/tax-lots/2026-12-03-ric-comparison-gate-cases.md).

The precommitted synthetic checks now identify mixed-term sale lots, tie the pre-window wash adjustment to its purchase, verify funding event order, and retry terminal liquidation after insolvency. The January example tests rejection only; its full continuation remains unsupported. These assertion corrections are self-reviewed; accounting acceptance remains open.

2026-12-03: Task 2 remains open after five separately precommitted synthetic comparison checks; the January dividend path remains unsupported and accounting unaccepted.

The synthetic comparison facade also rejects splits that overflow an unmatched wash-sale quantity, even when no shares remain. The failed action rolls back. This focused correction is self-reviewed; accounting acceptance and verified inputs remain open.

2026-12-03 facade review corrections: the synthetic comparison facade rejects legacy funding dividend credits, closed-year wash adjustments even when tax and carry remain unchanged, and splits producing nonfinite staged holdings or wash quantities. Failed actions leave the ledger unchanged. Same-year wash identity and the terminal seal have stronger regression checks. The pinned historical books and results are unchanged. These checks are self-reviewed; accounting acceptance and independent review remain open.


2026-12-03 synthetic comparison boundary: a new study-local facade owns an attested same-year opening, stages economic actions, requires the annual close and full payment together, and rejects closed-year amendments. The separately committed hand cases matched, including $240 2024 tax, $120 of 2025 sale gains, $1,001.20 terminal cash and atomic insufficient-funding rollback. The historical APIs remain available for historical work; only the new facade is the proposed comparison interface. This is self-reviewed, not accounting acceptance: verified data, January RIC recognition, late classification, broader precommitted cases and independent reviews remain open. Private Python state is not a security boundary. No backtest or production activity occurred.


2026-12-03: Hand calculations for a narrower synthetic comparison boundary were recorded before execution; implementation and accounting acceptance remain open.


2026-12-03 review correction: A retried synthetic year-end assessment now rejects an existing close with the wrong date or followed by a same-day economic action. A cross-year wash replacement overflow test confirms rollback of the original assessment, lots, cash, events and action date. The 203 study-local checks passed. This is self-reviewed; accounting acceptance and the existing blockers remain open.

The study-local synthetic OpeningBook now requires correctly dated prior-year assessments before public economic actions, rejects actions after the same-day close, and rejects midyear or skipped closes. Funding still stages its specified actions and payment atomically; ordinary actions do not force callers to use that operation. The checks are self-reviewed, and accounting acceptance remains blocked by unverified input completeness and provenance, dividend tax treatment, precommitted calculations and independent review. No historical tax-lot code or results changed.


Earlier, a review of the proposed unified accounting boundary found a test-contract conflict (subsequently resolved by migrating study-local tests): existing study tests require same-day sales, dividends and splits after a year-end assessment, and another requires a midyear assessment. The requested boundary must reject those calls. Four focused cases passed with the current behavior; preserving those tests unchanged prevents a compatible fix to this public interface. No accounting code was changed; the direct-action bypass and accounting acceptance remain open. This finding is self-reviewed.

The synthetic receivable interface now requires each earlier modeled year to have an assessment dated December 31 before recording an entitlement or payment. A focused regression first failed because a 2025 entitlement was accepted without a 2024 close; after the guard, 84 targeted receivable, integrated accounting and funding checks passed. Rejected actions leave the ledger unchanged. At that stage this guard did not cover ordinary trades or prove that an assessment followed every same-day action. Source records, dividend qualification, January recognition, complete opening history, comprehensive chronology and independent review remain unresolved; accounting acceptance remains blocked. This is self-reviewed synthetic work.

The isolated synthetic RIC/REIT timeline requires a separate caller-asserted payment evidence availability date. Before that date, payment and recognition remain unknown, even for an eventual February payment; an unsupported payment fails when evidence becomes available. Cash is dated to payment and recognition becomes known on the evidence date. Missing payment evidence stays pending; the zero cash output then means no confirmed cash, not proof of nonpayment. An evidence date without payment or before payment is invalid. Other supplied facts are assumed available by the ex-date, and the evidence is not verified. The calculation is not integrated with the ledger; existing January guards and accounting acceptance blockers remain. This change is self-reviewed.

Task 2 synthetic RIC/REIT timeline: hand-calculated examples were committed before tests and execution. An isolated, synthetic calculation separates entitlement, confirmed recognition on December 31 and actual January cash payment. It accepts only unclassified distributions and caller-asserted evidence; it is not connected to the ledger. The existing January guards stay in place. Accounting acceptance, verified facts, classification, lot-level holding periods and amendments remain open. This work is self-reviewed, not independently reviewed. See [the examples](../research/paper-system/tax-lots/2026-12-03-synthetic-ric-dividend-timeline.md).

The synthetic accounting interface now rejects all January dividend payments, including direct and funding credits, until issuer, declaration, record-date and payment facts can establish the proper tax year. This conservative guard also rejects some valid January payments. Investor holding-period qualification and verified source provenance remain open; accounting acceptance remains blocked. This correction is self-reviewed.

The study-local receivable path now rejects every payment scheduled in January after the ex-date year, because issuer, declaration, record and actual payment facts are unavailable; this conservative guard also rejects cases that would not qualify for the IRS rule. Earlier January funding examples remain historical and do not establish correct tax-year treatment. Separating tax year from cash payment and supporting delayed, lot-level holding-period qualification remain accounting acceptance blockers. Caller character is an unverified synthetic assertion; direct dividend credits can bypass this guard. This change is self-reviewed.

The synthetic path rejects unknown source labels, rejects mixing legacy dividend credits with receivable-based credits across the book, and checks finite tax aggregates after each replayed assessment. A staged close regression verifies rollback of a new assessment, dividend receipt and sale. Source identity and raw prices remain caller assertions; accounting acceptance remains blocked. These corrections are self-reviewed.

The study-local synthetic close now handles a previously assessed year and dated outstanding receivables alongside funding sales and payment, atomically. In the precommitted example a $24 assessment, $1 dividend and $100 sale leave $77 cash, with $0.15 dividend tax in 2025. A later receivable remains unpaid; explicitly unknown sources and ambiguous same-day ordering fail closed. The source label remains a caller assertion, not verified provenance. Targeted tests passed; this is self-reviewed and does not establish accounting acceptance. Direct-action bypasses, verified data, and independent review remain open. No production or broker action occurred.

Review corrections require payment of a dividend due in the assessed year before year-end assessment; reject renames with outstanding receivables and nonfinite replay aggregates, reject duplicate symbol/ex-date entitlements and same-day split/dividend ordering, and reject nonfinite annual tax aggregates atomically. Opening history now requires an explicit attestation that no pre-window dividends remain unpaid. The synthetic funding close now stages caller-labeled receivable payments in date order with funding sales and the tax payment; later receivables remain unpaid, and ambiguous same-day ordering fails closed. Source and raw-price labels are caller assertions, not bound to verified records, and duplicate detection cannot establish source completeness or distinguish multiple legitimate distributions on one ex-date. Actual dated corporate-action and price provenance, pre-window receivable support, broader funding integration, direct-action bypasses and independent review remain blockers for accounting acceptance and allocation comparisons. These changes are self-reviewed; no strategy run or production action occurred.


The study-local synthetic dividend path records an evidenced ex-date entitlement and values the unpaid receivable with raw prices; payable-date income uses the original shares even after sales. Unknown or late character, overdue payments, adjusted prices and terminal liquidation with an unpaid receivable fail closed. The model assumes character is known by ex-date and taxes income in the payment year. These are self-reviewed synthetic checks, not accounting acceptance; evidence completeness, direct-action bypasses, broader funding integration, and independent review remain open. No strategy run or production use occurred.


Review fixes seal a successfully terminally liquidated book against further economic actions; a later replacement purchase could otherwise turn the illustrative $150 into a $12 tax liability. The atomic close can stage caller-supplied dated dividends before funding sales; same-day dividend and sale ordering is rejected. The insolvency test now closes 2024 before the 2025 loss sales. Direct book actions can still bypass the close operation, input completeness and classifications are caller attestations, and full accounting acceptance remains blocked. These fixes are self-reviewed.

The study-local synthetic accounting interface now combines guarded opening history, close and funding, and exact-lot atomic terminal liquidation. Six new integration checks and 83 existing targeted checks passed. Direct actions can bypass the funding operation, inputs remain attestations, and independent review and accounting acceptance remain open; no production use is authorized.

What needs a decision or a date right now. Last updated 2026-12-17. The plan is in the [roadmap](roadmap.md), finished work is in the [history](history.md), and the older, longer version of this page is kept at [archive/next-steps-2026-11-29.md](archive/next-steps-2026-11-29.md).

## Where are we?

The lab can now test an idea quickly on better price histories, including stocks that later died. Recent studies have not found a rule that beats SPY (the fund that tracks the S&P 500) after costs and taxes. The next decision is which idea deserves a test.

The planned held-source measurements are complete, with six sources assessed from the Phase 1 (Source inventory) measurements only. The provisional verdicts name the intended use for each source. The publication-date check documents three local capture dates, three scoped examples and 32 sources without a matched example. Predictor publication dates remain unverified and candidate 7 is still blocked. [Timing evidence](../research/audits/data-source-verification/phases/2026-12-10-phase2-publication-date-supplement.md) The estimate files have one or two observation dates with unverified publication timing. [Held-data report](../research/audits/data-source-verification/phases/2026-12-10-phase2-held-data.md)

## Running phases

The data source verification programme is Running. Phase 1 (Source inventory) is Done. Phase 2 (Held data checks) remains Running because Gate 2 (Held data known) requires earliest usable dates that some sources cannot yet establish. [Gate evidence and provisional verdicts](../research/audits/data-source-verification/phases/2026-12-10-phase2-held-data.md#gate-2-held-data-known)

The audit produced no load plan. The scoreboard gives the supported uses and the dates or other evidence still needed for historical tests. [Scoreboard](../research/audits/data-source-verification/2026-12-11-data-source-verification.md).

No numbered strategy phase has a milestone under way. The separate
[B5 and C8 programme](../research/audits/b5-c8-programme/README.md) is Running.

The [B5 blocker-resolution plan](superpowers/plans/2026-12-03-b5-c8-blocker-resolution.md)
is Running for the remaining programme checks. The
[B5 completion plan](superpowers/plans/2026-12-09-b5-completion.md) offline build and
both independent vendor reviews (`codex/gpt-6.2-sol`, `claudeAgent/claude-sonnet-5-5`) are
Done (Option A-B5 `$0/month` Massive + State Street source policy, `20:30`/`09:00` +
`price_decision_at` fallback bridge, `v26` journal & pinned-fixture acceptance, three-arm
Case (h) fixture report, and `2027-09-30` registration proposal; `DTB3` / ALFRED proxy
explicitly deferred; `--full` tier passed `6,298` core + `2,875` study tests at `a8bb2f6a`).
On `2026-12-10T07:06:33+00:00`, the owner authorized `$10,000` opening cash per arm (`"10k and
I approve"`), Option A-B5 live verification is Done (`501` sessions `2024-12-10`–`2026-12-09`,
trailing `273`-close `SPY` warm-up verified, `$10,000` 6-session clean smoke dry-run complete),
and B5 prospective registration is now **Running** (`2026-12-10T08:50:48Z`, `--eval-start
2026-12-11`, `--eval-end 2027-09-30`, terminal cutoff `2028-06-30`, `19071fa9...`) with daily
`08:40`/`20:20 ET` collector timers enabled (`ggtrader-b5-morning-capture.timer`,
`ggtrader-b5-evening-capture.timer`); manual/follow-up receipt + ICI classification
settlement gates remain open.

The [B5 close-out plan](superpowers/plans/2026-12-10-b5-close-out.md) (written 2026-12-10) sets six stages from daily
capture to the closed report: collect daily to 2027-09-30, build receipt and tax-character
intake, keep the ledger healthy, close the scoring window, settle taxes to 2028-06-30, then
run the single final replay, write the report and take two independent vendor reviews. Until
the close, no performance number from any replay is read.

The [C8 completion plan](superpowers/plans/2026-12-09-c8-completion.md) offline build and
both independent vendor reviews (`antigravity/gemini-4-neon`, `claudeAgent/claude-sonnet-5-5`)
are Done. Option A is the chosen source at $0/month, and prospective registration
(`--eval-start 2026-12-10`, `--eval-end 2027-09-30`) is now Running (`a175f114...`). Real
historical execution opens remain outside Option A. The scoped bridge, journal and allocation
fixture records are linked from the [roadmap](roadmap.md#b5-and-c8-blocker-resolution).

B5 `v26` fixture accounting is accepted on pinned offline fixtures ([v26 acceptance](../research/audits/b5-c8-accounting/evidence/2026-12-09-b5-task-5-acceptance-v2.md)), superseding the B5 fixture portion of the [December 4 blocked decision](../research/audits/b5-c8-accounting/evidence/2026-12-04-task-5-blocked-decision-v1.md); live Option A-B5 pilot verification and the `273`-close `SPY` warm-up are complete, B5 prospective registration is Running (`19071fa9...`, `ggtrader-b5-{morning,evening}-capture.timer` enabled), and `DTB3` (deferred) plus receipt/ICI settlement follow-ups remain open.

The manifest checks intervening events through settlement's as-of date, enforces earlier registrations, and preserves an origin-bound conflict stop even when the reused ID belongs to another command. The scoped synthetic path was independently re-reviewed at `52a5ded8`.

The shared journal now exposes dated lot and tax audit events. Its durable synthetic tests cover the precommitted mixed-term, day-30/day-31 wash, costed funding gain and insufficient-funding rollback cases. Atomic terminal liquidation and an atomic year-end mark plus January funding are supported under limited synthetic rules; version 3 reports both gross value and after-tax value net of accrued modeled liability. Terminal losses were excluded in this historical slice and are supported in the v25 C8 fixture scope. A separate close mark blocks later same-day economic actions. Real input verification and independent review remain required.

Version 4 daily marks now report gross, accrued modeled tax and after-tax value, with provisional flags for unresolved distributions, wash losses and unsupported loss carries. Real source semantics and completeness remain unverified.

The v3 year-end mark's provisional rule now preserves pre-v4 replay, checked against a frozen tiny-wash fixture and separately retained head. Independent re-review remains required.

The [continuous RIC hand case](../research/audits/b5-c8-accounting/evidence/2026-12-03-continuous-ric-hand-case.md) precommitted a conservative nonspendable-receivable rule. Synthetic journal version 5 now exercises it with separately observed receipt and later unqualified classification; qualified character, losses, funded RIC tax sales and verified sources remain open.

The second continuous RIC hand case now runs through the shared owner with later qualified classification and a gain-only tax-funded sale. Its synthetic after-tax value is $31.395; this remains self-reviewed and is not accounting acceptance.

Shared journal version 7 durably stops reuse of the same source and receipt ID for different entitlements regardless of revision. Versions 5 and 6 keep earlier duplicate-credit behavior for replay and are not comparison-ready.

The [prospective capture contract](../research/audits/b5-c8-programme/2026-12-03-prospective-capture-contract.md) identifies Tiingo EOD as a candidate but does not verify its instrument-specific timing, price semantics or warm-up. Newly captured sessions alone would reach 273 closes in January 2028 under the stated calendar assumptions. The end date remains unchanged; no collection or registration is authorized by the contract.

Standing work, such as finding ideas and collecting prices, continues and is listed in the [roadmap](roadmap.md).

Two separate research studies are registered for forward scoring and place zero live or paper broker orders: `C8 SPY/SSO` under Option A ([C8 registration](../research/allocation/sso-allocation-review/_sso_allocation_prospective_registration.json), `--eval-start 2026-12-10` through `2027-09-30`) and `B5 SPY/BIL` under Option A-B5 ([B5 registration](../research/allocation/b5-volatility-overlay/_b5_volatility_overlay_prospective_registration.json), `--eval-start 2026-12-11` through `2027-09-30`).

Cross-year opening replay now assesses each December 31 after that day’s fills and before the next year. It requires an explicit attestation of no prior loss carries, unpaid tax or earlier taxable activity in the starting year, and no omitted taxable activity during replay; nonzero prior history is not supported. The same attestation is required before a later assessment of a same-year import. A cash-roundoff event records the exact target balance, avoiding a second floating-point addition. These are synthetic, self-reviewed fixes; independent review, verified complete history and accounting acceptance remain open.

Replay now requires a separate explicit attestation that no cash movements other than the recorded fills occurred during the history window, including tax payments, transfers, fees and income. Same-year imports without attested prior tax history reject reads of tax balances and loss carries. A versioned carry adjustment records each changed assessed-year carry even when tax dollars do not change. Cash-roundoff reconciliation treats target_cash as the authoritative balance. These synthetic fixes are self-reviewed; independent review, verified complete history and accounting acceptance remain open.

The [capture-to-accounting assessment](../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md#capture-to-accounting-assessment-2026-12-03) recorded the December 3 gaps before the C8 fixture adapter existed. Completeness, price semantics, payable dates, tax-character timing and availability still need verified real inputs. See the separate C8 and B5 work above.

## Decisions for the owner

1. The paper account: replaced the old paper account (`AVB` frozen holding) with fresh `$10,000` Alpaca paper keys (`status=ACTIVE`, `0` positions) in `.env`; a written clean-start decision and dry-run comparison are still required before restarting the paper trader.
2. Pushing to the shared repository: `b5b4d4c7` (Option A pilot) is pushed; prospective registration commit follows on `main`.
3. Restarting the paper trader: the trader and its schedule stay stopped until you say so.
4. Deploying new code, which is separate from restarting: new code reaches the live container only through the image build, and only if you say so.

5. The early-decades lock files: the early-decades test is scored. Its one-run lock files (`_early-A.claim`, `_early-B.claim` and `_early-C.claim`, which block a second scoring run on the same dates) stay in place until you decide what to do with them.

6. The synthetic close now rejects an existing December 31 assessment followed by a same-day economic action, using event order for every modeled year. Each buy records a dated version 1 `buy_cash_balance` event referencing the original buy; its `cash` is the authoritative resulting balance for reconciliation, not another transaction. The pinned book and historical results are unchanged. These fixes are self-reviewed; direct-action bypass, complete history, terminal integration, independent review and accounting acceptance remain open. The owner chose 2027-09-30 as the proposed forward end for both B5 and the allocation comparison and chose to review both risk/return trade-offs without a numerical pass bar. Each registration must separately fix its start, end and timestamp after its gates pass. The owner must also approve each registration after the applicable checks. Verified ETF data coverage is required for both; Task 3's capture path resolves action claims to source-qualified pinned records, compares effective dates, distribution amounts and tax character, and split ratios across overlapping claims, selects exact revisions as of a decision cutoff, rejects unresolved conflicts, sizes from one dated raw-price reference, and recovers interrupted appends with a synced atomic publication. Action coverage verifies the full pinned ledger before selecting claims and events available by the decision time. Its 45 synthetic checks pass. The [issuer-source audit](../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md#issuer-source-verification-2026-12-03) verified hashed current files: SPY and BIL distribution rows and four SSO split events with exact dated coverage. These accessible snapshots do not prove complete histories or historical point-in-time availability; SPY and BIL split coverage remains unresolved. The owner selected BIL and a Treasury-bill rate proxy as separate B5 research cases, subject to verified data and a defined proxy return. ETF registration remains blocked. The [B5 proposed brief](../research/allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay-brief.md) proposes a 75/25 fixed mix in each selected cash case, subject to data verification and remaining implementation choices; realized exposure mismatch is unknown and will be reported in Task 6 only if a valid comparison runs. The calibration anchor and opening execution are proposed. Source coverage, execution validation and accounting acceptance remain open. Verify the bill-rate release manifest and validate the proposed cash and execution assumptions. This earlier broad accounting blocker still applies to B5 where that path is needed. C8 has a separate scoped fixture acceptance and awaits verified forward readiness. Six synthetic checks matched, but the [accounting audit](../research/audits/b5-c8-accounting/2026-12-03-b5-c8-accounting.md) has a synthetic opening-lot and pre-window history prototype whose review fixes preserve purchase identity, require purchase ordering, guard chronology and reject ambiguous slices; the recheck also rejects ambiguous unused slices and noncanonical tickers and protects the public interface and recorded rates. Private state is not a security boundary, the pinned tax book’s terminal liquidation remains non-atomic; the experimental OpeningBook stages and rolls back failed actions, and now integrates exact fractional-lot terminal liquidation, completeness assumptions require verification, and acceptance still requires a complete lot policy, chronological year closing and tax-funding path. Review fixes enforce the next year-end boundary, reject prematurely dated assessments and nonfinite aggregates, and handle a tiny absolute cash-roundoff shortfall atomically. A focused recheck requires December 31 assessments for all prior modeled years since import and records any tiny cash adjustment as a dated event. A synthetic year-close and funding operation now tests dated, costed sales, actual-year gains and atomic failure, but the caller can bypass it and complete-path acceptance and independent review remain open. A study-local wrapper rolls back terminal insolvency and has fractional-lot and sale-accounting parity checks, but it is not an accepted shared comparison path.
7. Which of the remaining candidate backlog audit recommendations to pursue beyond B5 and C8 remains an open owner decision.
8. At the 2027-09-30 allocation checkpoint, review the completed evidence; the account's funding remains unverified. The 85/15 arm and illustrative existing-lot transition are research scenarios, not a policy change. A24 needs a separate decision after the allocation baseline; B13 is not automatically promoted.

9. C8 capture and registration: **Approved & registered `2026-12-10T02:29:30Z`**
   ([registration record](../research/allocation/sso-allocation-review/_sso_allocation_prospective_registration.json),
   [proposal](../research/allocation/sso-allocation-review/2026-12-09-prospective-registration-proposal.md)).
   Initialized Option A ledger `data/c8_option_a/prospective-c8-2026-12-10` through
   `2026-12-09` (`record_count=12`, pin `a175f114ac64d29010ff4eb5d4952425754daedad41c109a9341b4edf9b3dc97`),
   scoring `--eval-start 2026-12-10` through `--eval-end 2027-09-30` with `$10,000` fresh
   cash across the 6 fresh-cash arms and terminal accounting cutoff `2028-06-30`. Next
   operational gate is supplying an issuer Oct–Dec `declaration` record ahead of the December
   Q4 `SPY` ex-date (~`2026-12-18`). Paid subscriptions still require separate approval.
10. B5 capture and registration (`Option A-B5`, `$0/month` Massive + State Street; `DTB3` proxy
    explicitly deferred): **Approved & registered `2026-12-10T08:50:48Z`** (`"10k and I approve"`
    at `2026-12-10T07:06:33+00:00`,
    [registration record](../research/allocation/b5-volatility-overlay/_b5_volatility_overlay_prospective_registration.json),
    [B5 pilot summary](../research/allocation/b5-volatility-overlay/_b5_volatility_overlay_option_a_pilot.json),
    [B5 proposal](../research/allocation/b5-volatility-overlay/2026-12-09-prospective-registration-proposal.md)).
    Initialized `data/b5_option_a/prospective-b5-2026-12-11` through `2026-12-09`
    (`record_count=6`, pin `19071fa94ec622d524155d8207d2b317747097ebd9e215a8af52f4f1a1ef00bd`),
    pinned trailing `273`-close `SPY` warm-up (`2025-11-07`–`2026-12-09`, SHA-256 `57830b2d...`),
    scoring `--eval-start 2026-12-11` (baseline `2026-12-10 20:30 ET`) through `--eval-end
    2027-09-30` with `$10,000` per arm across 3 arms and terminal accounting through `2028-06-30`;
    `ggtrader-b5-morning-capture.timer` (`08:40 ET`) and `ggtrader-b5-evening-capture.timer`
    (`20:20 ET`) enabled Mon–Fri. Manual/follow-up brokerage cash receipts and State Street ICI
    tax-character workbooks remain separate follow-up supplements before payout-date settlement.

11. B5 receipts (Gate 1 (Receipt rule) in the [close-out plan](superpowers/plans/2026-12-10-b5-close-out.md#gates)). **Decided 2026-12-10:** the owner accepted the recommendation. When SPY or BIL pays a dividend, the study counts it as arrived on State Street's published payable date at the published amount, and the report labels it "modeled receipt, not a bank deposit". Nothing more is needed from the owner. The agent runs the receipt intake by hand when a payable date passes (the first are expected in January 2027); the daily check flags it if that is missed.
    C8 receipts (Gate 1 (C8 receipt rule)). **Decided 2026-12-17:** the owner chose the same modeled receipt as B5: a dividend counts as arrived on the issuer's published payable date at the published amount, labelled "modeled receipt, not a bank deposit". Task 3 Steps 2 and 3 are Done ([Forward operations plan, Task 3](superpowers/plans/2026-12-15-b5-c8-forward-operations.md)): `c8_settlement_supplements.py` (dry-run by default, explicit `--commit` to append under the C8 capture lock) passed 47 targeted tests and returned `No due receipts.` on a scratch copy of the live 52-record ledger; independent review and merge remain pending, and no owner action is needed. Tax-character intake (issuer year-end tables splitting ordinary from lower-taxed qualified dividend income) stays blocked on Gate 2 until State Street and ProShares publish files covering an in-window payout.

12. Insider cluster buying. **Closed and scored 2026-12-17** (single
    registered comparison on clean commit `fe581f0b`, `scoring_runs = 1`,
    re-score on seen dates). The insider rule did not beat SPY after costs
    and taxes, by 2.53 percentage points a year, on 2015-01-02 to
    2024-12-31 (7.86% a year, $212,907 final, -47.0% worst fall, 0.460
    Sharpe versus SPY 10.39% a year, $268,298 final, -31.9% worst fall,
    0.666 Sharpe; +0.50 hurdle not met; trailed 10.25% versus 12.03% before
    frictions). The Wabtec fractional-cash rate ($72.77 on 2019-03-01) is a
    modeled assumption, and the July 2026 study remains on record unchanged.
    No further owner action is needed for this study.
    [Score report](../research/stock-signals/insider-cluster-filed-time/2026-12-17-insider-cluster-filed-time.md),
    [plain-English summary](../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-17-insider-cluster-filed-time-reading.md),
    [history](history.md#2026-12-17-insider-cluster-buying-scored).

Each decision stands alone, so answering one does not answer the others. The readiness and engineering follow-ups are in [Before a restart](phases/paper-trade.md#before-a-restart). The engineering ones block no deploy or restart. A restart that places orders needs a written clean-start decision and a dry-run comparison first, as set out under [Restart](phases/paper-trade.md#restart).

## Timers that run on their own

| What | When |
|---|---|
| Forward collection of daily prices and the stock listing | Weekdays, 14:00 Pacific. Enabled 2026-11-28. First scheduled run Monday 2026-11-30. |
| Forward collection of share counts (a weekly job that retries on each trading day of the week) | Weekdays, 15:30 Pacific. |
| Forward collection health report (price coverage, gaps and newly ended stocks, written to the system journal) | Saturdays, 09:00 Pacific. |
| Membership check (is our list of S&P 500 members still current) | Saturdays, 06:00 Pacific. Look for its heartbeat message. |
| B5 ledger backup copies (`ggtrader-b5-ledger-backup.timer`, read-only on the ledger) | Weekdays, 09:10 and 20:50 Eastern (06:10 and 17:50 Pacific). Enabled 2026-12-10. Writes verified dated copies to `~/b5-ledger-backups/` and `/media/thesix/ggTrader-data/b5-ledger-backups/` (about 600 KB each; nothing is pruned). A failure sends the Telegram alert. |
| B5 SPY Q4 declaration reminder (`ggtrader-b5-q4-reminder.timer`, one-shot) | Friday 2026-12-18, 09:20 Eastern (06:20 Pacific), after the 08:40 capture. |
| C8 SPY/SSO Q4 declaration reminder (`ggtrader-c8-q4-reminder.timer`, one-shot) | Staged in `deploy/c8_capture/` for Friday 2026-12-18, 21:00 Eastern (18:00 Pacific), after the 20:30 capture; pending live install (replaces the older 2026-12-09 unit scheduled at 09:00 Pacific). |
| Database dump (a full backup copy) | Sundays, 04:30 Pacific. |
| Intraday observer (four recording timers that keep a pretend journal and place no orders) | Running. Last slot 2027-11-03. Its supervision job is paused (since 2026-11-06, reason unknown), so the manual checks under calendar actions below apply. |
| C8 Option A SPY/SSO daily capture (`ggtrader-c8-capture.timer`, read-only ledger append into `data/c8_option_a/prospective-c8-2026-12-10`, no orders) | Weekdays, 20:30 Eastern (17:30 Pacific). Enabled 2026-12-09. Repo copy in `deploy/c8_capture/` adds `OnFailure=ggtrader-c8-ledger-check-alert.service` (pending live install). |
| C8 daily ledger check (`ggtrader-c8-ledger-check.timer`, read-only, Telegram alert on failure) | Installed 2026-12-16 for weekdays, 08:00 Eastern (05:00 Pacific); first live run healthy after the owner-approved amendment for four shared files. A capture in progress is skipped, not failed. Known unrepairable gaps go in `data/c8_option_a/prospective-c8-2026-12-10-acknowledged.json`. |
| C8 ledger backup copies (`ggtrader-c8-ledger-backup.timer`, read-only on the ledger, Telegram alert on failure) | Staged in `deploy/c8_capture/` for weekdays, 20:50 Eastern (17:50 Pacific), after the 20:30 capture; pending review, merge and live install. Writes verified dated copies with `SHA256SUMS.txt` to `~/c8-ledger-backups/` and `/media/thesix/ggTrader-data/c8-ledger-backups/`, skipping a copy when nothing changed. |
| B5 Option A-B5 SPY/BIL morning capture (`ggtrader-b5-morning-capture.timer`, read-only ledger append into `data/b5_option_a/prospective-b5-2026-12-11`, no orders) | Weekdays, 08:40 Eastern (05:40 Pacific). Enabled 2026-12-10. |
| B5 Option A-B5 SPY/BIL evening capture (`ggtrader-b5-evening-capture.timer`, same ledger, no orders) | Weekdays, 20:20 Eastern (17:20 Pacific). Enabled 2026-12-10. |
| B5 daily ledger check (`ggtrader-b5-ledger-check.timer`, read-only, Telegram alert on failure) | Weekdays, 08:00 Eastern (05:00 Pacific). Enabled 2026-12-10, first run 2026-12-11. A capture in progress is skipped, not failed. Known unrepairable gaps go in `data/b5_option_a/prospective-b5-2026-12-11-acknowledged.json`. |

## Calendar actions (done by hand)

| What | When |
|---|---|
| Intraday observer health check, while supervision is paused | Daily: a local check that the recording timers ran. Weekly, or when a notice arrives: a calendar review. Keep any fault on record and never backfill a missed decision. |
| Intraday observer checkpoint (slot 20) | 2026-11-30. Review whether it ran reliably. This says nothing about performance. |
| Month-end check of the 70/30 SPY and SSO allocation (SSO is a fund that aims for twice SPY's daily move) | After each month's last NYSE close, once the real position is funded. Whether it is funded is unverified. The advisory helper (see the [CLI reference](cli_reference.md#a23-advisory-rebalance-check)) proposes trades and places no orders. Rebalance only if SSO leaves 22% to 38% of the pair. |
| Annual review of that allocation | 2027-09-30. The owner decides there whether SSO stays at 30% of the pair or drops to 15%. The [century study](../research/allocation/century-leverage/2026-10-23-century-leverage.md) records the trade-off. |
| B5 SPY Q4 dividend check | Expected 2026-12-18. Confirm the captured record carries its declaration and record dates; if not, attach State Street's declaration before year end. See the [close-out calendar](superpowers/plans/2026-12-10-b5-close-out.md#calendar). |
| B5 first test replay (a run that only checks the code still works; its results are not opened) | Early January 2027, after the 2026-12-31 year-end tax assessment falls in the window. |
| B5 scoring window ends, then tax settlement | 2027-09-30 scoring ends. Settlement runs to 2028-06-30. The single final replay follows. |

## Later

Each item says what it waits for.

- Before using OSAP in a historical test, verify when each predictor value was available
  and check the held-file key match against the intended CRSP release. The two retrieved
  earnings-estimate files have a single date or two dates, 14 days apart and need publication timing verified.
  [Free-data audit](../research/audits/free-data-lead-audit/2026-12-09-free-data-lead-audit.md).
- Before a rule uses a tax-lot engine, check that specific engine against a hand-checked year. The 2026-12-02 chronological example matched `TaxLotBook` on one synthetic case; it does not validate that whole engine or the distinct historical A23 `Book`.
- When a study proposes walk-forward runs, review how they fall back when a fold fails, before that study runs. A walk-forward run tunes a rule on an earlier slice of history and scores it on the next slice. A fold is one such pair of slices.
- Design the two-symbol paper sweep (parking idle cash in two funds) only after paper trading has restarted and its orders have been compared with the backtest. Building it is a separate owner decision. Design: [cash-sweep note](../research/paper-system/cash-sweep/2026-11-02-two-symbol-sweep-design.md).
- Before any branch or stash cleanup, look at what each holds. Never delete `data/`.
- The [insider-trade timestamp amendment](../research/audits/event-timing/2026-10-23-insider-acceptance-time-amendment.md) is still a draft. Leaving it unapproved blocks nothing now. The separate filed-time insider cluster rule (`insider-cluster-filed-time`) was scored and closed on 2026-12-17; the older insider-trade audit, post-earnings-drift study, and crypto stay parked.
- Backlog entry 6 still needs a dated Form 144 source for its comparison with Form 4.
  [Filing-time plan](superpowers/plans/2026-12-11-parallel-fixes-and-first-tests.md#task-3-insider-and-sec-filing-timestamps).
- After the next finished study closes, whatever its result, refresh the [research snapshot](../research/RESEARCH_SNAPSHOT.md).

Shared accounting Task 3 verification at `c97a1926`: 97 targeted accounting and 12 import-boundary/surface tests passed; 28 evidence pins and the accounting study layout passed. The [verification record](../research/audits/b5-c8-accounting/evidence/2026-12-03-shared-owner-verification.md) retains the exclusions. Accounting acceptance and verified sources remain open.

Task 3 journal v8 supports two separately identified RIC classifications in one tax year and tests durable insolvency retry, lot identities, incomplete opening and wrong source pin. Costed ordinary and terminal fills, post-terminal receivable settlement, distinct same-symbol same-day distributions and verified inputs remain open. Independent review and accounting acceptance remain required.

The precommitted synthetic costed-fill case runs in journal version 9 and yields $136.20 terminal cash. Costs remain optional caller assertions; independent review and accounting acceptance remain open.

The v10 execution-cost precision guard rejects unsupported magnitude and roundoff rather than silently losing cost. V9 preserves its old behavior; v10 and the full accounting path need independent review.

V11 extends the cost precision guard to annual and RIC tax funding; v10 preserves its earlier funding replay and is not comparison-ready. Independent review remains open.

The precommitted same-year ordinary terminal receivable case runs in v12 and yields $105.20 final cash. RIC and cross-year post-terminal settlement and independent review remain open.

Synthetic journal v13 records the precommitted provisional scoring-day mark with terminal sale; review and accounting acceptance remain open.

The v14 fully settled terminal scoring mark yields $136.20 in the costed example; independent review remains open.

V15 preserves the terminal scoring mark across audit and reopen. Review and accounting acceptance remain open.

V16 retains the original scoring-day mark separately through later settlement; review and accounting acceptance remain open.

Synthetic v17 runs the cross-year RIC terminal-sale case with $105.20 final cash and a separately retained $107.60 provisional scoring mark. Review and accounting acceptance remain open.

The v17 legacy RIC settlement bypass is rejected; any v17 journal that used it fails closed on replay. Independent review remains open.

The synthetic distinct same-day distribution case runs in journal v18 and yields $99.88 final cash; economic IDs and source completeness remain unverified.

Shared accounting Task 3 verification at `2b91b824`: 117 targeted accounting and 12 import-boundary/surface tests passed; study layout and all 28 evidence pins passed. A scoped whole-path audit, trustworthy inputs and accounting acceptance remain open.

The v19 zero-holding post-terminal event case runs; independent review remains open.

Synthetic v20 runs the in-year qualified RIC dividend hand case, yielding $108.05 final cash; evidence verification and independent review remain open.

Synthetic v21 runs the late-year in-year RIC qualification case, yielding $108.05 final cash; review and wash-adjusted holding-period handling remain open.

V22 rejects qualification on a post-entitlement wash-adjusted lot; v21 also rejects classification bypasses. Previously accepted v21 bypass journals fail closed on replay. Independent review remains open.

The synthetic v23 terminal-sale late-year RIC case yields $108.05 final cash and retains its $110 provisional scoring mark; independent review remains open.

Shared accounting Task 3 verification at `ae875717`: 125 targeted accounting and 12 import-boundary/surface tests passed; study layout and all 28 evidence pins passed. A scoped whole-path audit and verified inputs remain open.

The synthetic v24 multi-year RIC composition case yields $323.70 final cash; independent review remains open.

The selected v24 journal now exercises the precommitted synthetic accounting cases through one durable public path; whole-path review was pending at that revision.

The [selected-v24 coverage matrix](../research/audits/b5-c8-accounting/evidence/2026-12-04-v24-coverage-matrix.md) records 145 targeted accounting checks at `220b58be`; whole-path review was pending at that revision; verified inputs remain open.

The selected-path January and funding tests now assert tax-year allocation and event order; whole-path re-review was pending at that revision.

The scoped synthetic Task 3 review is complete. The broader blocker-resolution plan remains Running; no comparison is registered or scored.
