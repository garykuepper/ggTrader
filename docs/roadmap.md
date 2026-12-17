# Roadmap

2026-12-17 free historical diagnostics: completed zero-dollar after-cost, after-tax replays of C8 (`SPY`/`SSO`) and B5 (`SPY`/`BIL`) across Massive 2y (`2024-12-10` to `2026-12-09`), Alpaca 10y SIP raw (`2016-01-05` to `2026-12-15`, `0.0` max close diff vs Massive over 501 sessions), and saved A23 20y (`2006-06-22` to `2026-10-23`, close-to-close split-normalized diagnostic). C8 `85_15` (`1.15x`) led on 20y Sharpe (`0.599` vs `0.576` SPY) and recovery days (`1,106` vs `1,397`); B5 halved max drawdown (`-10.96%` vs `-33.21%` SPY on 8y Alpaca; `-22.40%` vs `-50.53%` on 19y A23) but trailed both `monthly_75_25` and `SPY` on CAGR and wealth in every dataset due to `91x-268x` turnover, pre-2018 raw `BIL` reverse-split block, and forced `qdi=0.0` wash rules. All three runs evaluate seen dates only; live Option A / Option A-B5 collectors remain untouched. [Report](../research/allocation/b5-c8-historical-backtests/2026-12-17-b5-c8-historical-backtests.md).

2026-12-05 merge preparation: the owner authorized a local merge after the full tier passes
without the unavailable two-vendor review. Research and registration gates remain open.

2026-12-05 source check: Tiingo returned calendar-matching historical prices and both proposed
273-session SPY warm-ups in memory. Historical revision times, action coverage and raw execution
semantics remain unverified; EOD rows lack payable-date and tax-character fields. The data and
registration gates remain blocked. The owner directed
the technical assessment to proceed despite the documented terms. [Evidence](../research/audits/b5-c8-programme/2026-12-04-etf-price-provider-follow-up.md#in-memory-api-feasibility-check--2026-12-05).
The current SPY distribution join matches 61 issuer rows within $0.000005; BIL has one extra
nonzero Tiingo date and 12 amount differences requiring reconciliation.

2026-12-04 source update: Tiingo Starter cannot support the proposed durable ETF capture under its
current terms. The [provider follow-up](../research/audits/b5-c8-programme/2026-12-04-etf-price-provider-follow-up.md)
records remaining free-source and paid-plan limits; the research data gates remain blocked.

2026-12-03. The owner approved the [blocker-resolution implementation plan](superpowers/plans/2026-12-03-b5-c8-blocker-resolution.md). Task 1 is Done. The [historical source audit](../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md#historical-source-audit-for-the-blocker-resolution-plan-2026-12-03-eastern) found no complete as-traded price and publication history for any case. Registration and scoring remain blocked.


2026-12-03: The synthetic ETF coverage reader rejects duplicate event IDs in a claim and tests source-specific claim selection and blob integrity after ledger verification. Verified provider completeness and historical availability remain open; registration stays blocked.


2026-12-03 Task 2. From November 1, 2024 through December 31, 2025, the separate synthetic ordinary January fixture matched the owned journal with $0 tax for 2024, $14.40 for 2025 and $145.60 terminal cash. The original January case still lacks issuer and recognition evidence. Task 2 remains open. Self-reviewed. [Evidence record](../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-accounting-acceptance-v3.md).

2026-12-03 Task 2: Synthetic manifest v10 netted mixed-term terminal losses through the owned journal. From November 1, 2024 through December 31, 2025, it closed with $230.40 cash, $9.60 total tax paid and zero basis. A recent same-symbol purchase preserved the prior journal and head. The v10 funding and insolvency cases also passed. Task 2 remains open pending verified sources, durable caller state and independent review. Self-reviewed. [Evidence record](../research/audits/b5-c8-accounting/evidence/2026-12-03-synthetic-accounting-acceptance-v2.md).

2026-12-03 Task 2: Prospective hand calculations cover a terminal netting case and rollback when the loss symbol has a purchase within 30 days. Accounting acceptance remains open. [Prospective cases](../research/audits/b5-c8-accounting/evidence/2026-12-03-terminal-loss-hand-cases.md).

2026-12-03 verification: The full local test tier passed at `7ea33415` using the worktree-local editable interpreter and the shared 4 GiB/no-swap runner. The study tier reported 2,621 passed; the core tier passed with documented skips and expected failures. This verifies tests, not real data coverage, accounting acceptance or a forward result.


2026-12-03 Task 2 test maintenance. The tax-lot study now loads shared fixtures and its spawned journal worker by importable module name in the full tier. The pinned v8 journal replay locates its evidence through the shared repository-root helper. The importlib study run passed 381 tests. Accounting acceptance and independent review remain open. Self-reviewed.

2026-12-03: Synthetic split sizing now checks action timing at the low-level entry point, and a split order requires matching confirmation at the open. These remain caller assertions; verified action sources and ledger integration are open.


2026-12-03 Task 4: The synthetic B5 split fixture matched forward and reverse split cases with whole-share entitlements. It preserves total lot basis and computes share ceilings from the split-adjusted close before the opening price is known. Fractional entitlements, unknown or cash-in-lieu dispositions, and conflicting or late action evidence stop the fixture. Task 4 remains open for verified sources, fractional settlement policy, accounting integration and owner acceptance. Registration and scoring remain blocked. Self-reviewed. [Split hand cases and results](../research/allocation/b5-volatility-overlay/evidence/2026-12-03-b5-split-hand-cases.md).

2026-12-03: The synthetic signal-to-open path now requires an event timestamp as well as availability: the declared close and open must match their respective session events. This is caller-asserted fixture evidence; real source identity and coverage remain open.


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


Owner decision 2026-12-03: use 2027-09-30 as the proposed forward end for both B5 and the allocation comparison. Registration must still be separately approved and must pin a prospective start, end and timestamp after data and accounting gates pass; the date does not authorize scoring or extension.

2026-12-03 B5 triage specifies a proposed 273-close calibration anchor, whole-share next-open fills, monthly 75/25 comparators in separate cash cases, and a 5-basis-point proxy-transfer sensitivity. Five considered constructions are recorded. Task 4 remains open pending data coverage, execution feasibility, accounting acceptance and owner acceptance of the material assumptions. Separate registration remains blocked.

2026-12-03: The B5 synthetic bill-rate prototype now uses an evidenced Eastern release date from the following calendar midnight. Exact timestamps still require release strictly before the cutoff. Synthetic tests cover a holiday weekend, source revision identity, and same-day revisions whose order cannot be established. Task 4 remains open pending release evidence, source coverage, integration and accounting acceptance. Self-reviewed.

2026-12-03: B5 proxy review fixes isolate each day from later invalid or conflicting quotes, compare release instants in UTC and reject nonfinite accrual results, boolean numeric inputs and blank revision IDs. Source completeness and accounting acceptance remain unverified; Task 4 remains open. Self-reviewed.

2026-12-03: A study-local synthetic bill-rate calculation now covers midnight selection, elapsed-time accrual and year splits against precommitted examples. It does not establish source completeness or accepted accounting; Task 4 remains open and no scoring or registration is authorized. Self-reviewed.

B5 proxy review: the proposed factor is selected strictly before Eastern midnight and held for that calendar day; intraday transfers accrue by elapsed fraction. At that point a preliminary candidate ledger recorded the two historic rules and two selected cash cases. The later triage note records the proposed family size, execution timing and proxy friction. This clarification is self-reviewed.

2026-12-03 B5 rate-proxy research: a [source and accrual proposal](../research/allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay-amendment.md) specifies an illustrative 90-day conversion, calendar-day accrual and ordinary-income convention. H.15/ALFRED historical release and vintage completeness remain unverified; integration, source completeness, friction sensitivity and accounting acceptance remain open. BIL and the synthetic proxy are separate cases; no scoring or registration is authorized. Self-reviewed.


Owner decision 2026-12-03: investigate BIL and a Treasury-bill rate proxy as separate B5 research cases, and show both studies’ drawdown and after-tax return trade-offs without a numerical pass bar. The proxy needs an explicit yield-to-return convention, availability timing and tax treatment. These choices do not approve registration, trades or an allocation change.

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

The goal is to find a stock-trading rule that beats SPY (the fund that tracks the S&P 500) after trading costs and taxes. The money sits in a taxable account, and the research uses free data only.

Each row gives one word for where that part of the work stands, and the detail lives in the plans it links to. For what the owner needs to decide or watch today, read [next steps](next_steps.md). For what happened and why, read the [history](history.md). The roadmap as it stood before this rewrite is kept in the [archive](archive/roadmap-2026-11-20.md).

## The owner's rules

- Paper trade first. Paper trading means placing pretend orders against real prices. The owner decides when a rule has earned real money.
- The paper trader stays stopped until the owner says to start it. Restarting it and deploying new code are two separate decisions.
- Test a rule only on data it never saw while it was being built, and let it use only what was known on each date.
- Include stocks that later stopped trading, so the test does not quietly drop the losers.
- Subtract trading costs and taxes, and compare with SPY over the same dates.
- Report a weak result plainly, with the measured numbers. Also report the full result of any run that fails a required check or triggers a trading halt, even one that beat SPY. Name the failed check or halt and give the measured size of any collapse.

## How a status is read

Each row shows one of four words:

- **Done:** finished.
- **Running:** work is under way now.
- **Waiting:** it needs the owner's decision.
- **Planned:** outlined, not started.

A phase is Running if any of its milestones is Running. Otherwise it is Done if all of its milestones are Done, and Waiting if every milestone that is not Done is Waiting. In every other case it is Planned. A Planned phase can still hold finished milestones, and those rows show Done. A standing-work line below a table is not a milestone and does not count, so a phase whose finite milestones are all Done reads Done even while its standing work continues.

## Collecting prices is not testing a rule

The daily collector saves new prices as they arrive. That is data gathering, and it scores nothing. A rule is tested only after it is registered, which means its rule, settings, costs, tax assumptions and two evaluation dates are written down and fixed. The first trading session that counts is one that begins after the registration time, and a price for an earlier session never counts, even if the collector saved it later.

## Candidate backlog audit

Done: the separate [candidate backlog audit](../research/audits/candidate-backlog/2026-12-02-candidate-audit.md) reviewed all 67 numbered candidates, preserved their verdicts and refreshed the research roster. Its recommendations do not change phase status or queue a test.

## B5 and C8 follow-up investigation

Done: the [investigation plan](superpowers/plans/2026-12-02-b5-c8-triage-investigation.md) and [combined report](../research/audits/b5-c8-triage/2026-12-02-b5-c8-investigation.md) record the checked evidence and remaining unknowns. B5 remains needs-investigation; C8 remains a reusable method. A24's historical NO-GO and the unresolved exposure-matched comparison remain unchanged. The 2026-12-02 review clarification corrects the C8 tax-lot chronology and metric labels and records further accounting and source limits without changing the milestone or queueing a candidate.

## Free-data lead audit (Done)

| Milestone | Status | Plan |
|---|---|---|
| Build and test bounded remote lead probes | Done | [Task 1](superpowers/plans/2026-12-09-free-data-lead-validation.md#task-1-scaffold-study--bounded-remote-downloadheader-probe) |
| Measure the overlap of held OSAP and CRSP keys | Done | [Task 2](superpowers/plans/2026-12-09-free-data-lead-validation.md#task-2-local-osap-vs-crsp-permno-overlap-module) |
| Run and report the live data audit for 25 targets | Done | [Task 3](superpowers/plans/2026-12-09-free-data-lead-validation.md#task-3-audit-driver-coderunpy-live-run-scoreboard-report--verification) |

## Data source verification

| Milestone | Status | Plan |
|---|---|---|
| Scaffold the study and test the download helpers | Done | [Task 1](superpowers/plans/2026-12-10-data-source-verification.md#task-1-scaffold-the-study-the-download-primitive-and-the-sec-fetcher) |
| Inventory held and candidate sources | Done | [Task 2](superpowers/plans/2026-12-10-data-source-verification.md#task-2-phase-1-source-inventory) and [inventory report](../research/audits/data-source-verification/phases/2026-12-10-phase1-inventory.md) |
| Measure held sources and estimate files, and record use-specific provisional verdicts | Done | [Task 6](superpowers/plans/2026-12-10-data-source-verification.md#task-6-phase-2-part-4-mcgill-spread-sec-not-loaded-files-forward-collection) and [held-data report](../research/audits/data-source-verification/phases/2026-12-10-phase2-held-data.md) |
| Rerun the inventory and remaining held-data checks from committed code | Done | [Task 6b](superpowers/plans/2026-12-10-data-source-verification.md#task-6b-pre-merge-rerun) |
| Check publication evidence and record the limits for 38 held sources | Done | [Publication-date register](../research/audits/data-source-verification/phases/2026-12-10-phase2-publication-date-supplement.md) |
| Verify remaining earliest usable dates for Gate 2 (Held data known) | Running | [Phase 2 (Held data checks)](superpowers/plans/2026-12-10-data-source-verification.md#task-6c-phase-2-held-data-checks-publication-dates) and [unverified dates](../research/audits/data-source-verification/phases/2026-12-10-phase2-held-data.md#gate-2-held-data-known) |
| Download and profile partial leads | Done | [Phase 3](superpowers/plans/2026-12-10-data-source-verification.md#task-7-phase-3-download-and-profile-the-partial-leads) |
| Retry blocked and unverified leads | Done | [Phase 4](superpowers/plans/2026-12-10-data-source-verification.md#task-8-phase-4-retry-the-unverified-and-blocked-leads) |
| Cross-check values and public dates for the audit comparisons | Done | [Phase 5](superpowers/plans/2026-12-10-data-source-verification.md#task-9-phase-5-cross-checks) |
| Publish verdicts and evidence for remaining blockers | Done | [Phase 6](superpowers/plans/2026-12-10-data-source-verification.md#task-10-phase-6-verdicts-and-unblock-list) |

## Source fixes and first registered tests (Done)

| Milestone | Status | Plan |
|---|---|---|
| B12 financial-conditions inputs, registered rule and one scored run. B12 did not beat SPY after costs and taxes on 2011-06-13 to 2026-12-04: 12.030% a year versus 12.227%, $15,976 behind on $100,000. The cut to 75% SPY applied in 2 of 808 weeks | Done | [Task 1](superpowers/plans/2026-12-11-parallel-fixes-and-first-tests.md#task-1-b12-financial-conditions-inputs-and-registered-rule) and [brief](../research/allocation/financial-conditions-scaler/2026-12-11-financial-conditions-scaler-brief.md) |
| B2 central-bank event inputs. 94 of 280 statement clocks are verified. Neither entry rule is registered | Done | [Task 2](superpowers/plans/2026-12-11-parallel-fixes-and-first-tests.md#task-2-b2-central-bank-event-inputs-and-registered-rule) and [brief](../research/stock-signals/fomc-country-etf-reaction/2026-12-11-fomc-country-etf-reaction-brief.md) |
| Insider and SEC filing timestamps. The SEC bulk file gives a stated acceptance time for 779,774 of 783,898 live Form 4 rows (99.474%) | Done | [Task 3](superpowers/plans/2026-12-11-parallel-fixes-and-first-tests.md#task-3-insider-and-sec-filing-timestamps) and [report](../research/audits/filing-timestamps/2026-12-11-filing-timestamps.md) and [bulk-file report](../research/audits/filing-timestamps/bulk/2026-12-12-filing-timestamps-bulk.md) |
| Insider cluster buying with verified filing times (backlog entry 1). The stock input check finished on 2026-12-14 when Yahoo returned HTTP 429 (rate limit) during setup for AAP. Both required prices were verified for 0 of 146 possible entries, below the minimum of 120. The rule remains registered and unscored for 2015-01-02 through 2024-12-31 | Done | [Registered brief](../research/stock-signals/insider-cluster-filed-time/2026-12-12-insider-cluster-filed-time-brief.md) and [2026-12-14 report](../research/stock-signals/insider-cluster-filed-time/2026-12-14-insider-cluster-filed-time.md) |
| Check the standard yfinance client for the registered insider study | Done | Yahoo returned prices for 85 tickers. Both CRSP closing-price comparisons matched for 82 possible entries with a Yahoo open. Scoring remains blocked. [Capture report](../research/stock-signals/insider-cluster-filed-time/2026-12-14-insider-cluster-filed-time-amendment.md) |
| Small scoreboard fixes. The CRSP file matches the publisher copy | Done | [Task 4](superpowers/plans/2026-12-11-parallel-fixes-and-first-tests.md#task-4-small-fixes) and [addendum](../research/audits/data-source-verification/phases/2026-12-11-small-fixes.md) |

## Insider price verification (Done)

| Milestone | Status | Plan |
|---|---|---|
| Publish the reviewed Yahoo capture | Done | `origin/main` advanced to `e31898dc`. [CI](https://github.com/garykuepper/ggTrader/actions/runs/49391241903) and the [image build](https://github.com/garykuepper/ggTrader/actions/runs/49391241830) passed. |
| Verify insider stock price coverage | Done | 101 of 146 entries verified for 2015-01-02 through 2024-12-31. The minimum is 120. [Task 2](superpowers/plans/2026-12-14-insider-price-verification.md#task-2--verify-the-stock-price-coverage) and [feasibility note](../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-14-insider-cluster-filed-time-amendment.md) |
| Verify the Fastenal split against the four held price pairs | Done | Four verified. [Price gap recovery Task 1](superpowers/plans/2026-12-14-insider-price-gap-recovery.md#task-1--verify-the-fastenal-split) |
| Recover ten missing Yahoo price pairs across six tickers | Done | Eight pairs verified from five tickers. [Price gap recovery Task 2](superpowers/plans/2026-12-14-insider-price-gap-recovery.md#task-2--recover-ten-missing-yahoo-price-pairs) |
| Verify the remaining price adjustments and recheck the 120-entry gate | Done | Seven more held pairs verified. The price gate passed at 120 of 146. [Price gap recovery Task 3](superpowers/plans/2026-12-14-insider-price-gap-recovery.md#task-3--verify-the-remaining-price-adjustments) |
| Verify insider stock corporate actions | Done | 120 of 120 price-verified holdings and SPY cleared the evidence-only preflight for 2015-01-02 through 2024-12-31 with 0 scoring runs. Wabtec fractional cash is a modeled assumption. [Preflight](../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-15-insider-ge-wabtec-preflight.md) |
| Corroborate remaining insider cash distributions | Done | All 213 payments reconciled and all 13 holdings with no payments checked. [Task 3 follow-up](superpowers/plans/2026-12-14-insider-price-verification.md#task-3-follow-up--close-the-remaining-accounting-checks) |
| Establish the GE spin-off holding treatment | Done | The score book implements the three rules approved December 15. The sourced action includes 59 Wabtec sessions, the February 25 reference close and the May cash dividend. 95 targeted study tests passed after review fixes. [Plan](superpowers/plans/2026-12-15-insider-ge-wabtec-accounting.md) |
| Review the spin-off accounting and rerun the evidence-only preflight | Done | One independent review of the score-book change and the clean preflight at `25dcd869` cleared 120 of 120 holdings and SPY (0 scoring runs; rest self-reviewed), then merged to `main` (`fe581f0b`). [Preflight](../research/stock-signals/insider-cluster-filed-time/evidence/2026-12-15-insider-ge-wabtec-preflight.md) |
| Run the registered comparison if the input checks pass | Done | Scored once on clean `fe581f0b` (`scoring_runs = 1`, seen dates re-score). Insider rule did not beat SPY after costs and taxes, by 2.53 percentage points a year, on 2015-01-02 to 2024-12-31 (7.86% vs 10.39% a year, $212,907 vs $268,298 final, -47.0% vs -31.9% worst fall, 0.460 vs 0.666 Sharpe; +0.50 hurdle not met; trailed 10.25% vs 12.03% before frictions). Study closed and pinned. [Score report](../research/stock-signals/insider-cluster-filed-time/2026-12-17-insider-cluster-filed-time.md) and [Task 4](superpowers/plans/2026-12-14-insider-price-verification.md#task-4--run-the-registered-comparison-once) |

## B5 and C8 blocker resolution

| Milestone | Status | Plan |
|---|---|---|
| Audit free historical sources | Done | [Task 1](superpowers/plans/2026-12-03-b5-c8-blocker-resolution.md#task-1-audit-free-historical-evidence) |
| Prospective provider and capture contract | Running | [Task 2](superpowers/plans/2026-12-03-b5-c8-blocker-resolution.md#task-2-specify-prospective-provider-and-capture-contract); [contract](../research/audits/b5-c8-programme/2026-12-03-prospective-capture-contract.md) |
| Licensed C8 SPY/SSO source and provenance | Done | [C8 completion plan](superpowers/plans/2026-12-09-c8-completion.md#task-1-resolve-spy--sso-data-source--provenance-gate-c8-subset-of-task-2); [Option A source decision](../research/audits/b5-c8-programme/2026-12-09-c8-spy-sso-source-decision.md) |
| C8 SPY/SSO capture-to-accounting bridge | Done | [C8 completion plan, Task 2](superpowers/plans/2026-12-09-c8-completion.md#task-2-build-and-test-the-verified-spysso-capture-to-accounting-bridge). The scoped synthetic bridge and independent recheck are complete. Live source verification remains open. |
| Shared research accounting owner | Done | [Task 3](superpowers/plans/2026-12-03-b5-c8-blocker-resolution.md#task-3-specify-and-validate-one-accounting-owner); [contract and limited owner](../research/audits/b5-c8-accounting/evidence/2026-12-03-shared-owner-contract.md) |
| C8 SPY/SSO accounting mechanics on pinned fixtures | Done | [C8 completion plan, Task 3](superpowers/plans/2026-12-09-c8-completion.md#task-3-close-real-input-v24-exclusions--issue-c8-accounting-acceptance-task-5-v2). Scoped fixture mechanics reviewed; live Option A ledger binding remains open. [v25 acceptance on pinned fixtures](../research/audits/b5-c8-accounting/evidence/2026-12-09-c8-task-5-acceptance-v2.md). |
| C8 SPY/SSO allocation fixture | Done | [Study report](../research/allocation/sso-allocation-review/2026-12-09-sso-allocation-review.md). Benchmark, transition, stress and sensitivity fixtures pass, including the opening-wealth drawdown recheck. Real historical opens are blocked under Option A. |
| C8 SPY/SSO prospective registration proposal | Done | [Proposal](../research/allocation/sso-allocation-review/2026-12-09-prospective-registration-proposal.md). Proposed scoring end 2027-09-30 and separate terminal accounting cutoff 2028-06-30. |
| C8 combined independent review | Done | [C8 completion plan, Task 5](superpowers/plans/2026-12-09-c8-completion.md#task-5-prospective-registration-package-repo-wide-gates-two-vendor-reviews--doc-reconciliation-task-8). Two independent vendor reviews (`antigravity/gemini-4-neon`, `claudeAgent/claude-sonnet-5-5`) and final scoped re-reviews passed with zero open Critical/Important issues. |
| C8 Option A pilot verification | Done | [Option A pilot plan](superpowers/plans/2026-12-09-c8-option-a-pilot.md); [pilot summary](../research/allocation/sso-allocation-review/_sso_allocation_option_a_pilot.json). Reconciled 501 live sessions (`2024-12-09..2026-12-08`), verified adapter 1x ledger scans and post-midnight receipt handling, cash-funded `close_and_fund` (with HIFO shortfall funding tested in unit tests), and cross-year `ric`/split dry-run replay (`2025-11-17..2026-12-08`). |
| C8 authenticated capture and prospective registration | Running | Registered `2026-12-10T02:29:30Z` (`--eval-start 2026-12-10`, `--eval-end 2027-09-30`, terminal cutoff `2028-06-30 23:59:59 ET`, `$10,000` fresh cash across 6 arms; inherited lot pair deferred without attested lots). Initialized ledger through `2026-12-09` (`12` records, pin `a175f114...`) in [registration record](../research/allocation/sso-allocation-review/_sso_allocation_prospective_registration.json); December Q4 `SPY` `ric` payouts require an issuer October to December `declaration` record. |
| B5 Option A-B5 SPY/BIL source and timing policy | Done | [B5 completion plan, Task 1](superpowers/plans/2026-12-09-b5-completion.md#task-1-precommit-v26--b5-hand-cases-and-amend-b5dataspec-v1); [Option A-B5 source decision](../research/audits/b5-c8-programme/2026-12-09-b5-spy-bil-source-decision.md). Approved `$0/month` Massive Stocks Basic + State Street SPY/BIL supplements (`20:30 ET` primary / `09:00 ET` fallback); `DTB3` / ALFRED proxy explicitly deferred. |
| B5 SPY/BIL capture-to-accounting bridge | Done | [B5 completion plan, Task 4](superpowers/plans/2026-12-09-b5-completion.md#task-4-generalize-capture-to-accounting-bridge--state-street-bil-parser). Offline fixtures cover `09:00` / `20:30` / fallback `price_decision_at`, `observed_per_share` preflight binding, exact `(1 ± 0.0005)^2` costs, State Street `BIL` parser, and fractional-split / cash-in-lieu rejection. |
| B5 SPY/BIL v26 accounting mechanics on pinned fixtures | Done | [B5 completion plan, Task 3](superpowers/plans/2026-12-09-b5-completion.md#task-3-implement-journal-manifest-v26-accounting-rules-research_accountingpy--research_accounting_journalpy); [v26 acceptance on pinned fixtures](../research/audits/b5-c8-accounting/evidence/2026-12-09-b5-task-5-acceptance-v2.md) (supersedes the B5 fixture portion of the [December 4 blocked decision v1](../research/audits/b5-c8-accounting/evidence/2026-12-04-task-5-blocked-decision-v1.md); offline-stage fixture acceptance, with live pilot subsequently verified below and `DTB3` deferred). |
| B5 SPY/BIL three-arm fixture | Done | [Fixture report](../research/allocation/b5-volatility-overlay/2026-12-09-b5-volatility-overlay.md), [raw JSON](../research/allocation/b5-volatility-overlay/_b5_volatility_overlay_results.json). Case (h) offline fixture on invented prices, not a scored market verdict (`--eval-start 2027-07-29 --eval-end 2027-09-30`, settled `2028-01-10`): overlay finished `$147.18` below SPY pre-sale and `$84.64` below settled (`descriptive_only = true`); `DTB3` proxy remains deferred. |
| B5 SPY/BIL prospective registration proposal | Done | [Proposal](../research/allocation/b5-volatility-overlay/2026-12-09-prospective-registration-proposal.md). Proposed Option A-B5 scoring end `2027-09-30` and terminal cutoff `2028-06-30`; opening cash (`$10,000` per arm) and 273-close `SPY` warm-up gates subsequently cleared on `2026-12-10`. |
| B5 combined independent review | Done | [B5 completion plan, Task 7](superpowers/plans/2026-12-09-b5-completion.md#task-7-repo-wide-gates-tracking-doc-reconciliation--two-vendor-independent-review). Repo-wide `--full` gates (`6,298` core + `2,875` study tests, Ruff, pins, study checks) and two independent vendor reviews (`codex/gpt-6.2-sol`, `claudeAgent/claude-sonnet-5-5`) plus Fix Rounds 1 and 2 passed at `a8bb2f6a` with zero open Critical/Important issues. |
| B5 Option A-B5 pilot verification | Done | [Option A-B5 source decision](../research/audits/b5-c8-programme/2026-12-09-b5-spy-bil-source-decision.md#authenticated-option-a-b5-pilot-verification--2026-12-10), [pilot summary](../research/allocation/b5-volatility-overlay/_b5_volatility_overlay_option_a_pilot.json). Reconciled `501` live sessions (`2024-12-10..2026-12-09`, `0` misses/discrepancies across `8` SPY and `24` BIL dividends after filtering two `2008–2009` historical BIL STCG rows), verified trailing `273`-close `SPY` warm-up (`2025-11-07..2026-12-09`, pin `57830b2d...`), and passed `$10,000` 6-session clean smoke dry-run (`clock_mode = reclocked_historical_pilot`). Observed cash receipts and dated State Street ICI tax-character workbooks remain unautomated follow-up gates. |
| B5 Option A-B5 authenticated capture and prospective registration | Running | Registered `2026-12-10T08:50:48Z` (`--eval-start 2026-12-11`, baseline cutoff `2026-12-10 20:30 ET`, `--eval-end 2027-09-30`, terminal cutoff `2028-06-30 23:59:59 ET`, `$10,000` per arm across 3 arms; `DTB3` deferred). Initialized `data/b5_option_a/prospective-b5-2026-12-11` through `2026-12-09` (`6` records, pin `19071fa9...`), pinned `273`-close `SPY` baseline (`57830b2d...`), and enabled Monday to Friday `08:40`/`20:20 ET` collector timers in [registration record](../research/allocation/b5-volatility-overlay/_b5_volatility_overlay_prospective_registration.json); brokerage cash receipts and State Street ICI tax-character workbooks remain manual/follow-up supplements before payout-date settlement. |
| B5 close-out plan | Done | [Close-out plan](superpowers/plans/2026-12-10-b5-close-out.md). Written 2026-12-10: six stages from daily capture to the closed report, three gates, a dated calendar and a what-if table. |
| B5 daily ledger check and tracked collector units | Done | [Close-out plan, Task 1](superpowers/plans/2026-12-10-b5-close-out.md#task-1-track-the-collector-units-and-add-a-daily-ledger-check). Puts the two live capture timers under version control and adds a check at 08:00 Eastern each weekday that names any missing session, late or early-stamped price, missed morning capture, pin mismatch, changed code file or overdue receipt. Done 2026-12-10: two independent reviews (Claude Sonnet 5.5 and Gemini 4 Neon), full test tiers green, merged and installed (`ggtrader-b5-ledger-check.timer`, first run Friday 2026-12-11). A Telegram alert fires from a systemd failure unit. |
| B5 payout receipt intake | Running | [Close-out plan, Task 2](superpowers/plans/2026-12-10-b5-close-out.md#task-2-receipt-intake-waits-for-gate-1-receipt-rule). Built and tested on the recommended rule (2026-12-10); two independent reviews are done and merged; Gate 1 (Receipt rule) was answered on 2026-12-10: the owner accepted a modeled receipt on the published payable date. It runs by hand when the first in-window payout reaches its payable date (expected January 2027). |
| B5 timed ledger backup and Q4 declaration reminder | Done | [Close-out plan, Task 1](superpowers/plans/2026-12-10-b5-close-out.md#task-1-track-the-collector-units-and-add-a-daily-ledger-check). Done 2026-12-10 at the owner's request (extra ledger copies are allowed and encouraged). `ggtrader-b5-ledger-backup.timer` runs at 09:10 and 20:50 Eastern on weekdays: it checks the ledger, takes one snapshot, and writes a verified dated copy with `SHA256SUMS.txt` to `~/b5-ledger-backups/` and `/media/thesix/ggTrader-data/b5-ledger-backups/`, skipping a copy when nothing changed. A one-shot Telegram reminder fires on 2026-12-18 at 09:20 Eastern for the SPY Q4 declaration check. Reviewed by Codex and DeepSeek (Gemini was out of quota), full test tiers green. |
| B5 tax-character file intake | Waiting | [Close-out plan, Task 3](superpowers/plans/2026-12-10-b5-close-out.md#task-3-tax-character-intake-waits-for-gate-2-first-tax-character-file). Waits for Gate 2 (First tax-character file): State Street's first published file covering a payout in the window. |
| B5 forward scoring window | Running | Collecting daily from 2026-12-11 to 2027-09-30; interim replays are plumbing checks only and no performance number is read before the close. [Close-out plan, Stages](superpowers/plans/2026-12-10-b5-close-out.md#stages). |
| B5 canonical replay, report and close | Planned | [Close-out plan, Task 4](superpowers/plans/2026-12-10-b5-close-out.md#task-4-final-capture-frozen-ledger-and-canonical-replay-stage-6-close-after-2028-06-30) and [Task 5](superpowers/plans/2026-12-10-b5-close-out.md#task-5-report-close-review-and-docs-stage-6-close). Runs once after the 2028-06-30 tax-settlement cutoff, then two independent vendor reviews. |
| C8 daily ledger check, alerts and backups | Running | [Forward operations plan, Tasks 1 and 2](superpowers/plans/2026-12-15-b5-c8-forward-operations.md#task-1-c8-daily-ledger-check-and-alerts). Task 1 is Done: daily check script, lock helper, unit copies and alert, 20 targeted tests, one independent review, installed and healthy on 2026-12-16 after the owner-approved amendment for four shared files. Task 2 Steps 1 and 2 are Done: backup script, 13 targeted tests and staged `deploy/c8_capture/` backup service and timer units (weekdays 20:50 Eastern, read-only on the ledger, writing verified dated copies to `~/c8-ledger-backups` and `/media/thesix/ggTrader-data/c8-ledger-backups`); independent review, merge, live install and first live copy remain pending. |
| C8 payout receipts and tax-character intake | Running | [Forward operations plan, Task 3](superpowers/plans/2026-12-15-b5-c8-forward-operations.md#task-3-c8-payout-receipts-and-tax-character-intake). Gate 1 (C8 receipt rule) was decided 2026-12-17: C8 counts each dividend as arrived on the issuer's published payable date at the published amount, labelled "modeled receipt, not a bank deposit". Steps 2 and 3 are Done: `c8_settlement_supplements.py` (modeled receipt intake holding the C8 capture lock, dry-run by default with explicit `--commit`) passed 45 targeted tests and returned `No due receipts.` on a scratch copy of the live 52-record ledger (independent review and merge pending). Tax-character files (official issuer year-end tables showing how much of each payout is ordinary income versus lower-taxed qualified income) still wait for Gate 2 (first published State Street and ProShares files covering an in-window payout). |
| December 18 declaration check for both studies | Running | [Forward operations plan, Task 4](superpowers/plans/2026-12-15-b5-c8-forward-operations.md#task-4-december-18-declaration-check-for-both-studies). One-shot C8 reminder unit pair staged in `deploy/c8_capture/` for 2026-12-18 21:00 Eastern (pending live install). Confirm the captured SPY Q4 record carries its declaration and record dates, or attach the issuer's record before year end. |
| Shared calendar and monthly plumbing replays | Planned | [Forward operations plan, Task 5](superpowers/plans/2026-12-15-b5-c8-forward-operations.md#task-5-shared-calendar-and-monthly-plumbing-replays). One calendar for both studies; exit-code-only replays at each month end, no performance read. |
| C8 canonical replay, report and joint close | Planned | [Forward operations plan, Task 6](superpowers/plans/2026-12-15-b5-c8-forward-operations.md#task-6-close-both-studies-stage-6-close-after-2028-06-30). Mirrors B5's close and adds one plain-words summary of both studies. |
| Free historical B5 and C8 backtests (Massive 2y, Alpaca 10y, A23 20y) | Done | [Historical report](../research/allocation/b5-c8-historical-backtests/2026-12-17-b5-c8-historical-backtests.md), [consolidated JSON](../research/allocation/b5-c8-historical-backtests/_summary.json), [implementation plan](superpowers/plans/2026-12-16-b5-c8-free-historical-backtests.md). Parity-verified fast `ResearchAccounting` v26 replay across 3 free datasets (`27` study tests passing); C8 `85_15` led on 20y Sharpe (`0.599` vs `0.576` SPY), while unbanded daily B5 halved drawdown (`-10.96%` vs `-33.21%` on 8y Alpaca) yet trailed `monthly_75_25` and `SPY` in every window on CAGR and wealth (`5.22%` vs `8.64%` SPY on 19y A23 `$1k`). Prospective collectors untouched. |

The shared owner's attested opening lots pass the mixed-term synthetic hand case, and same-year pre-window fills support the precommitted replacement example. A gain-only tax-funding sale also matches its hand case. Fictional ordinary and narrow RIC January cases, including a later lot-level qualification fixture, run through the shared journal, whose version 2 pins asserted entitlement terms and blocks conflicting registration. Explicit synthetic splits adjust shares and basis, and daily marks are journaled. The historical v24 scope excludes cross-year opening replay, qualified post-entitlement splits and broader funding. The v25 C8 fixture decision above covers qualified post-entitlement splits and capital-loss carry. Verified event completeness and raw-price semantics remain open.

The shared manifest checks settlement's as-of date and earlier registrations, and records a recoverable origin-bound stop for conflicting evidence even if its reused ID belongs to another command. The scoped synthetic path was independently re-reviewed at `52a5ded8`.

Precommitted mixed-term, wash-boundary, funding-gain and insufficient-funding cases now run through the durable shared journal with dated audit events. A close mark blocks later same-day economic actions. This remains synthetic evidence, not accounting acceptance.

Atomic terminal liquidation now rolls back insolvency. A version 3 combined year-end mark and January funding operation reports gross value and accrued-tax-adjusted December value separately, and later values reflect the payment without deducting tax twice. Version 25 covers terminal loss netting for C8 fixtures. Real-input verification remains open.

Version 4 synthetic daily marks also deduct accrued modeled liability and label unresolved tax facts provisional; source semantics and completeness are unverified.

A version 3 replay correction preserves its prior year-end provisional rule for a frozen tiny-wash fixture; independent re-review remains open.

Synthetic continuous RIC cases keep unobserved cash nonspendable while allowing trades using confirmed cash. A precommitted qualified case now includes a later gain-only tax-funding sale. Losses, verified evidence and accounting acceptance remain open.

A second hypothetical case precommits qualified classification and a tax-funded sale; it has not yet been implemented.

Journal version 7 stops reuse of one asserted source and receipt ID for two entitlements regardless of revision; versions 5 and 6 preserve earlier duplicate-credit behavior for replay and remain unsuitable for comparison.

## B5 and C8 full triage and testing

2026-12-03 Task 4: The synthetic B5 signal set the SPY/BIL share ceilings at the prior close. The next open reduced the BIL fill to preserve the cash reserve. At that stage, the test rejected missing or late inputs and all splits; a later fixture supports explicitly evidenced whole-share splits. Task 4 remains open for verified source coverage, settlement, accounting and owner acceptance. Registration and scoring remain blocked. Self-reviewed. [Hand case and results](../research/allocation/b5-volatility-overlay/evidence/2026-12-03-b5-signal-to-open.md).

2026-12-03 independent-head attempt: the caller-held pin contract and crash cases were precommitted, but the implementation was not retained. At that attempt, receipt-conflict stops stored a generated ID without the original request ID; because caller IDs may collide with that namespace, the proposed retry check cannot prove that the immediate stop belongs to the retried request. A replay-validated origin binding and a compatibility rule for older stops were identified as prerequisites before recovery can safely advance a pin. Making pins mandatory also requires migrating existing callers and tests. At that point the journal had no independent external head; source authenticity, completeness, independent review and accounting acceptance remained open. This is self-reviewed.

The synthetic close now rejects an existing December 31 assessment followed by a same-day economic action, using event order for every modeled year. Each buy records a dated version 1 `buy_cash_balance` event referencing the original buy; its `cash` is the authoritative resulting balance for reconciliation, not another transaction. The pinned book and historical results are unchanged. These fixes are self-reviewed; direct-action bypass, complete history, terminal integration, independent review and accounting acceptance remain open.

| Milestone | Status | Plan |
|---|---|---|
| B5 and C8 full triage and testing | Running | [Programme audit and lane checklist](../research/audits/b5-c8-programme/README.md), [interim evidence and blockers](../research/audits/b5-c8-programme/2026-12-03-interim-evidence.md), [implementation plan](superpowers/plans/2026-12-03-b5-c8-full-triage-testing.md) |

Cross-year opening replay now assesses each December 31 after that day’s fills and before the next year. It requires an explicit attestation of no prior loss carries, unpaid tax or earlier taxable activity in the starting year, and no omitted taxable activity during replay; nonzero prior history is not supported. The same attestation is required before a later assessment of a same-year import. A cash-roundoff event records the exact target balance, avoiding a second floating-point addition. These are synthetic, self-reviewed fixes; independent review, verified complete history and accounting acceptance remain open.

Replay now requires a separate explicit attestation that no cash movements other than the recorded fills occurred during the history window, including tax payments, transfers, fees and income. Same-year imports without attested prior tax history reject reads of tax balances and loss carries. A versioned carry adjustment records each changed assessed-year carry even when tax dollars do not change. Cash-roundoff reconciliation treats target_cash as the authoritative balance. These synthetic fixes are self-reviewed; independent review, verified complete history and accounting acceptance remain open.

B5 preparation and the C8 package review are running. C8 capture and registration await authorization and verified readiness. [B5 triage](../research/allocation/b5-volatility-overlay/2026-12-03-b5-volatility-overlay.md) is blocked for registration and scoring; its proposed 75/25 comparators pair SPY separately with BIL and the bill-rate proxy. A valid Task 6 run will determine whether each comparison meets the exposure tolerance. The calibration anchor and opening execution are proposed. Source coverage, execution validation and accounting acceptance remain open. The [accounting audit](../research/audits/b5-c8-accounting/2026-12-03-b5-c8-accounting.md) matched six synthetic examples. A study-local wrapper now rolls back terminal insolvency and has fractional-lot and sale-accounting parity checks; a synthetic opening-history importer now preserves lot dates and basis and replays same-symbol wash activity with explicit completeness assumptions. Review fixes preserve purchase identity and ordering, guard dated actions, reject malformed symbols and pin tax rates; ambiguous tied slices fail closed. Recheck fixes reject ambiguous unused slices and noncanonical tickers and guard the public interface and recorded rates. Private state is not a security boundary and the pinned tax book’s terminal liquidation remains non-atomic; the experimental OpeningBook stages and rolls back failed actions, and now integrates exact fractional-lot terminal liquidation. Acceptance remains blocked on verified history, lot policy, verified chronology and funding policy, input verification and independent review. Review fixes enforce the next year-end boundary, reject prematurely dated assessments and nonfinite aggregates, and handle a tiny absolute cash-roundoff shortfall atomically. A focused recheck requires December 31 assessments for all prior modeled years since import and records any tiny cash adjustment as a dated event. A study-local synthetic close-and-fund operation now closes December 31 before dated, caller-sized funding sales and a specified payment, committing all or none. It records costs and source lot identity; January gains are assessed in their actual year. The finite sale limit fails closed. Targeted examples passed, but direct book actions can bypass the operation, terminal liquidation is now integrated experimentally, and accounting acceptance and independent review remain open. This cross-phase milestone does not change
the status of any phase by itself. Task 3 now has an isolated file-capture contract with dated,
source-qualified pinned action identities, cross-source checks of effective dates, distribution
amounts and tax character, and split ratios, decision-cutoff revision selection, a single dated raw-price
sizing reference and retry-safe interrupted-append recovery. Action coverage verifies the full
pinned ledger and uses only claims and events available by the decision time. The version 1
synthetic read returns each selected coverage claim pin, including zero-action claims, and the
cutoff and action pins. The issuer-source audit verified
hashed current snapshots: SPY and BIL distribution rows and four SSO split events, with dated
coverage recorded in the [ETF data feasibility report](../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md#issuer-source-verification-2026-12-03).
Those accessible files do not prove complete histories or historical point-in-time availability;
SPY and BIL split coverage is unresolved. BIL and the Treasury-bill rate proxy are the selected separate research cases. ETF registration remains blocked.

The [capture-to-accounting assessment](../research/audits/b5-c8-programme/2026-12-03-etf-data-feasibility.md#capture-to-accounting-assessment-2026-12-03) recorded the December 3 source and accounting gaps before the C8 fixture adapter existed. Payable dates, tax-character timing, completeness and decision-time coverage still need verified real inputs. See the current C8 and B5 statuses above.

## The six phases

Each phase name carries its number, and the number is never written alone.

### Phase 1: Find ideas (Planned)

Gather candidate rules from books, papers and the idea backlog, and give each a plain reason it could beat SPY after costs and tax. A candidate is an idea, not a test.

| Milestone | Status | Plan |
|---|---|---|
| Set up the idea workflow | Done | [find-ideas.md](phases/find-ideas.md#idea-workflow) |
| Run agenda choices 1 to 4 (November 2026 shortlist) | Done | [find-ideas.md](phases/find-ideas.md#november-agenda) |
| List candidates from the new predictors and spread data | Done | [find-ideas.md](phases/find-ideas.md#candidates-from-the-new-data) |
| Triage the backlog | Planned | [find-ideas.md](phases/find-ideas.md#triage-the-backlog) |

Standing work: keep finding new candidates. Run the research prompt when the owner asks, merge the results into the backlog, and give each new idea a status. This never finishes and blocks nothing.

### Phase 2: Check the data (Planned)

Confirm that free data exists for the idea and is correct for each date. It must include stocks that later stopped trading.

| Milestone | Status | Plan |
|---|---|---|
| Load stock histories, including dead stocks | Done | [check-the-data.md](phases/check-the-data.md#stock-histories) |
| Load spread costs, predictors and historical SEC filings | Done | [check-the-data.md](phases/check-the-data.md#loaded-in-november) |
| Close the open data gaps (recent prices, delisting payouts, corporate actions) | Planned | [check-the-data.md](phases/check-the-data.md#gaps-still-open) |

Spread costs are monthly estimates of the effective spread (the cost of trading across the gap between the buying and selling price), worked out from prices rather than observed quotes. Predictors are company measures that might help pick stocks. SEC filings are the reports companies send to the US securities regulator.

### Phase 3: Fast screen (Planned)

Fix the rule, the dates, the costs and the tax method first. Then run a quick backtest (a replay of the rule on past prices) against SPY over identical dates, and report every version tried.

| Milestone | Status | Plan |
|---|---|---|
| Build the backtest engine and run the earlier screens | Done | [fast-screen.md](phases/fast-screen.md#engine-and-earlier-screens) |
| Write and run the spread-cost test (outline, not registered) | Planned | [fast-screen.md](phases/fast-screen.md#spread-cost-test) |
| Write and run the predictors screen (outline, not registered) | Planned | [fast-screen.md](phases/fast-screen.md#predictors-screen) |

### Phase 4: Fresh test (Planned)

Score each rule that survived the fast screen once, on dates or data it has never seen. Almost no untouched stretch of old history is left, so fresh data mostly means prices collected after the rule is registered.

| Milestone | Status | Plan |
|---|---|---|
| Set up forward collection | Done | [forward-collection.md](phases/forward-collection.md#collector) |
| Register a rule for forward scoring | Planned | [fresh-test.md](phases/fresh-test.md#registered-rule) |

Standing work: keep collecting prices. Three user timers are active: `ggtrader-forward-collect.timer` (daily prices and listings), `ggtrader-forward-shares.timer` (share counts, which wakes on weekdays and retries until the week's work is complete) and `ggtrader-forward-health.timer` (Saturday health report). Schedules are in [next steps](next_steps.md#timers-that-run-on-their-own). The health report writes to the system journal and sends no alert, so check for failures with the `journalctl` command in the [CLI reference](cli_reference.md#forward-collection-user-timers).

### Phase 5: Paper trade (Planned)

Place pretend orders with the rule that survived. This starts only when the owner says so.

| Milestone | Status | Plan |
|---|---|---|
| Track readiness and engineering follow-ups | Planned | [paper-trade.md](phases/paper-trade.md#before-a-restart) |
| Restart the trader (owner decision) | Waiting | [paper-trade.md](phases/paper-trade.md#restart) |

### Phase 6: Real money (Planned)

Put real money behind a rule. This is the owner's decision alone.

| Milestone | Status | Plan |
|---|---|---|
| Fund the account (owner decision) | Planned | [real-money.md](phases/real-money.md#funding) |

## Two things that are not phases

- Writing the test down before running it is a rule that runs through Phase 3: Fast screen.
- Independent review is a requirement. Before anything is merged, one review by a different model of the builder's family is needed, and every figure that reaches a report is checked. An exploratory screen is not held up by it.

The shared accounting owner passed its targeted synthetic checks at `c97a1926`; source verification and accounting acceptance remain open. See the [verification record](../research/audits/b5-c8-accounting/evidence/2026-12-03-shared-owner-verification.md).

Synthetic journal v8 supports successive RIC classifications and adds durable rollback and lot-identity checks. At that earlier revision execution costs, post-terminal receivables and distinct same-symbol same-day distributions remained open.

Synthetic journal version 9 supports explicit ordinary and terminal fill costs in a precommitted hand case. Cost inputs are optional and unverified; post-terminal receivables and accounting acceptance remain open.

Synthetic journal v10 adds execution-cost precision guards; v9 retains its original rounding behavior and is not comparison-ready.

Synthetic journal v11 applies the cost precision guard to annual and RIC funding sales; independent review remains open.

Synthetic journal v12 exercises a same-year ordinary dividend received and classified after terminal sale. RIC and cross-year settlement and independent review remain open.

Synthetic journal v13 records a provisional scoring-day after-tax mark atomically with terminal sale. Independent review and accounting acceptance remain open.

Synthetic journal v14 records a fully settled terminal scoring mark for the costed example; independent review remains open.

Synthetic journal v15 preserves the terminal scoring mark across audit and reopen; review remains open.

Synthetic journal v16 retains the original scoring-day mark through later settlement; review remains open.

Synthetic journal v17 runs the precommitted cross-year RIC terminal-sale case; review and accounting acceptance remain open.

V17 now rejects legacy RIC settlement; journals that previously used the bypass fail closed on replay. Review remains open.

Synthetic journal v18 distinguishes asserted economic event IDs for same-day distributions; source identity verification and accounting acceptance remain open.

The shared owner passed targeted verification at `2b91b824`; a scoped whole-path audit, verified inputs and accounting acceptance remain open.

Synthetic journal v19 handles zero-holding events after a sealed terminal sale; review remains open.

Synthetic journal v20 runs an in-year qualified RIC dividend case; independent review and verified inputs remain open.

Synthetic journal v21 exercises late-year RIC qualification after a provisional close; review remains open.

Synthetic v22 fails closed on post-entitlement wash-adjusted lots; v21 late-classification bypasses now fail closed on replay. Review remains open.

Synthetic v23 handles a terminal-sale case with next-year classification of a paid-December RIC dividend; review remains open.

The shared owner passed targeted verification at `ae875717`; a scoped whole-path audit and verified inputs remain open.

Synthetic v24 exercises multi-year RIC composition and effective classification timing; review remains open.

The selected v24 journal now exercises the precommitted synthetic accounting cases through one durable public path; whole-path review was pending at that revision.

Selected-v24 synthetic accounting coverage is recorded at `220b58be`; whole-path review was pending at that revision; verified inputs remain open.

The selected-path January and funding tests now assert tax-year allocation and event order; whole-path re-review was pending at that revision.

The shared owner Task 3 is Done for its scoped synthetic path and review at `52a5ded8`. Verified source data, integration and real accounting acceptance remain open.
