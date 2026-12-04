# Proposed shared research accounting owner, version 1

This contract defines a synthetic research interface. It is not accounting
acceptance, a source-completeness assertion, or permission to trade. The owner
will live under `ggTrader.lab` and must not import a study's private modules.
The pinned historical ledger and its saved results remain unchanged.

## Entry point and evidence

Open one versioned account with its opening lots, cash, tax parameters,
transaction history, fixed source revision and content hashes, and a manifest
of expected distributions. Submit uniquely identified, dated commands to that
same account and read the resulting daily value or terminal wealth. Inputs
identify their instrument, economic date, observation/availability date,
source revision and content hash. A matching hash proves bytes, not a source's
completeness, publication time, or truth. Reject unknown or mismatched required
pins before changing state.

One account owns buys, sells, splits, entitlement, receivable payment,
classification, annual assessment, tax funding and terminal liquidation.
Separate the entitlement date, actual payment date, tax recognition year and
date each fact became available. Preserve original purchase identity across
lot slices and use highest basis first. Preserve one gross distribution across
qualified and nonqualified portions. No claim can be used by an earlier
decision than its availability date.

Opening inputs require the supported complete transaction history, prior
tax and cash state, pending losses and unpaid receivables. Unknown history is
not zero. Until explicitly implemented, nonzero prior tax history, omitted cash
movements, outside replacement activity, cash in lieu and unsupported refund
or carry cases stop the affected operation or finalization.

## Chronology, persistence and finality

Annual closes and their funding must be chronological and atomic. A prior-year
assessment may be provisional if its treatment and evidence deadline were
precommitted; later evidence creates a dated linked adjustment. The comparison
cannot finalize its tax or terminal result with missing required character,
expired evidence, unresolved receivables or unresolved wash windows. Support
same-symbol loss replacements through day 30 inclusive; a day-31 purchase does
not replace the loss. Unsupported amendments or refunds must stop rather than
silently alter a closed year.

Keep the caller's confirmed journal head and exact canonical pending request
in an independently stored, versioned state file under one writer lock. Save
and sync intent before calling the journal. After an uncertain journal write,
recover only the matching immediate successor identified by predecessor,
request ID and command hash. Persist a blocked successor and its head before
returning the blocked result. A deterministic pre-write rejection may clear
pending only after confirming the old head still matches. After a successful
write, durably record the resulting head and outcome before acknowledging it.
A restart must never infer its trusted head from the journal it is checking.

An action validates inputs and stages all changes before publishing. Failure
must preserve cash, lots, liabilities, receivables, event sequence and trusted
head. Daily value includes cash, marked holdings and earned receivables after
modeled payments. Terminal wealth is a separate result after liquidation and
applicable pending items are settled. Synthetic attestations cannot establish
the verified provider evidence required for real comparisons.

## Hand calculations fixed before the shared implementation

These independent scenarios use fictional transactions and flat 24% short-term
and ordinary, 15% long-term rates. They are not actual holdings or tax advice.
The original issuer-unknown January scenario remains unsupported and unchanged.

1. **January, fictional ordinary issuer.** One X share has $100 basis. A $10
   ordinary dividend is earned in December and received January 2; X is sold
   January 2 for $150. Under the stipulated non-RIC, non-REIT receipt-year
   rule, 2024 tax is $0. 2025 tax is ($10 + $50) × 24% = $14.40; $160 gross
   cash less tax leaves $145.60. A fictional qualifying RIC with the same cash
   flows instead allocates $2.40 to 2024 and $12 to 2025; final cash is still
   $145.60. The test must assert each tax year and cash chronology.
2. **Forward wash boundary.** Ten X shares cost $1,000 and sell February 1
   for $800, a $200 loss. Ten replacement shares cost $700. On March 3
   (day 30) the loss is deferred and replacement basis is $900; sale for
   $1,000 yields $100 gain. On March 4 (day 31) the loss is not deferred,
   basis is $700 and the later gain is $300. Net 2025 gain is $100 in each
   case, giving $24 tax at 24%; loss matching and basis must also be asserted.
3. **Mixed-term terminal lots.** One short-term and one long-term share each
   have $100 basis and sell for $150. The $50 short-term gain owes $12 and
   the $50 long-term gain owes $7.50. From $300 proceeds, payment of $19.50
   leaves $280.50. Assert the sold lot IDs and one share from each.
4. **Tax-funded sale.** $100 interest produces $24 of 2024 tax. In January,
   selling one $100-basis share for $150 with a $15 cost nets $135 and yields
   a $35 gain in 2025. $100 + $135 − $24 = $211 cash; later $8.40 tax leaves
   $202.60. Assert dated close, sale, payment and following-year assessment.
5. **Insolvency.** $100 interest creates $24 tax. A later failed liquidation
   leaves the pre-attempt cash, lots, tax state, event chain and action date
   unchanged. A retained one-share lot with $100 basis, sold on retry for
   $100, supplies the $24 payment and leaves $76. No loss-carry refund is
   assumed.

These figures are hand expectations, not evidence that the shared path exists
or passes. Commit this contract before writing its shared-path tests or code.

## Shared core and first owner slice

The historical study-private `tax_lots.py` is preserved byte-for-byte. Because
the shared lab cannot import another study's private code, the new
`src/ggTrader/lab/research_tax_lots_v1.py` copies that baseline, renaming only
two unused arguments for lint. The historical source SHA-256 is
`e881458bf2dfee671dff202127c54fa2867ff5ce4d43a337d881f8fce52826d3`;
the shared copy SHA-256 is
`1b9935cba32413b46452982d8a938fd35edb30f9d558580d0e3ce5bcf029b432`.
The shared owner uses that copy; this is a fork of frozen historical evidence,
not a move or a claim that the two copies will remain interchangeable after
future changes. Tests pin both file hashes. Any later shared
version must document its own changes and preserve the historical pin.

The initial `ResearchAccounting` slice accepts a zero-history cash opening or
explicitly attested opening lots without earlier wash adjustments, synthetic
pinned same-year fills, and a fully funded December 31 final close
after all shares are sold and same-symbol wash windows are resolved. A dated,
gain-only funding sale and immediate synthetic cash settlement may bridge two
tax years. Funding losses, amendments, unresolved washes and carries stop.
Its source pin is a caller assertion, not verified provenance.
Same-day purchase ties are unsupported because original ordering is unknown.
The attestations remain caller assertions. The owner records ex-date synthetic
receivables, payable cash and later unqualified classification separately, and
marks cash, shares and unpaid receivables using caller-asserted raw prices.
The explicitly fictional non-RIC, non-REIT January example uses receipt-year recognition;
the shared owner records $0 for 2024, $14.40 for 2025 and $145.60 cash. Other
January or cross-year payments, qualified or mixed character, and missing
classification remain unsupported. Empty-cash openings are pinned on the first
actual action, without inventing an earlier date. Explicit splits update share
quantities and basis; same-day split and ex-date combinations stop. A complete,
attested pre-window fill history can be replayed for at least 30 days within one
tax year. Replay also requires explicit attestations that no cash movements were
omitted and no earlier same-year taxable activity is missing. Cross-year opening
replay and nonzero prior tax or wash adjustments remain unsupported.

A new shared journal replays supported owner commands and verifies an independently
retained caller head. Its durable caller records requests before publication and
recovers an exact uncertain successor. The fictional January example replays to
$145.60 through this path. The journal only accepts an empty, caller-asserted
distribution manifest in version 1. Version 2 pins asserted expected entitlement
terms and revisions, refuses ex-date actions until registration, and retains a
blocked outcome for a conflicting registration. Neither version independently
proves completeness or detects an event omitted from the manifest.
Registration of a later event cannot skip an earlier one; settlement checks its
as-of date for intervening events. A conflicting registration that reuses its
original transaction ID produces an origin-bound stop with collision-safe ID.
The same stop applies when the reused ID belongs to an unrelated command or
another event, and conflicting known evidence is checked before event order.
The journal records synthetic raw-price daily marks and prevents subsequent
economic actions on or before a recorded close mark. A replayable audit
command exposes the dated lot and tax events. The durable path now checks the
precommitted mixed-term, day-30/day-31 wash, funding-gain and insufficient-
funding examples, including lot basis and tax event values. It does not verify that a
caller-supplied price is raw or enforce external evidence. The shared owner
and journal now exercise a narrow synthetic RIC
case with a declared and record-dated fourth-quarter distribution, actual
January cash and later observed evidence. The preceding assessment explicitly
excludes pending receipt; after evidence, the model revises and funds the prior
year. The initial cash date is an asserted lower bound that blocks intermediate
actions. A synthetic optional later classification separates issuer eligibility
from each original lot's 61-day holding-period requirement; it requires complete,
unhedged holding history and source/revision assertions. Receipt observation and
classification dates remain separate. A post-entitlement split stops qualified
calculation because share units are unsupported. Losses and existing amendments
are unsupported. The 2024 tax revision is
$2.40, 2025 tax is $12 and final cash is $145.60 in the hand case. The source,
amount and timing remain unverified caller assertions; conflicting receipt
evidence does not yet create a durable blocked record. Independent review and accounting acceptance
remain open.

The precommitted four-share qualification example recognizes $7.50 qualified
and $12.50 ordinary income, $4.125 tax and $21.875 cash. It is replayed through
the shared journal. This fixture assumes no trading between earliest possible
cash and settlement; it does not establish a complete continuous comparison.

Version 5 adds an explicitly selected conservative RIC cash policy. Before
receipt evidence, the distribution remains a nonspendable receivable; trading
may use only confirmed cash. The receipt event is recorded when observed and
retains its asserted economic payment date. A later, separately sourced
unqualified classification revises the prior year and pays the resulting tax.
The precommitted continuous fixture marks $160 before and after the receipt
observation and $157.60 after paying $2.40. A conflicting observed amount or
early actual payment creates a durable journal stop. This synthetic path does
not yet support qualified classification, loss amendments, tax-funding sales,
or independently verified distribution evidence. It does not establish real
strategy results or accounting acceptance.

Version 6 also rejects and durably blocks reuse of a `(source, receipt ID,
revision)` tuple for a second entitlement. Version 5 retains its historical
replay behavior, which permits that duplicate credit and is not suitable for
comparisons. A revision is a version of the same receipt, so version 6 still
allows a second entitlement to reuse the same source and receipt ID under a
different revision. Version 7 blocks that case regardless of revision. Neither
version verifies that the caller's identity is authentic.

An atomic terminal operation now stages sales, assessment and payment, seals
the account on success, and rolls back insolvency. Terminal losses and prior
unresolved wash windows remain unsupported. The journal can record a December
31 value in the same atomic operation that funds tax the following January.
Version 3 labels gross value and accrued modeled tax separately and reports
their difference as the after-tax value; unresolved classification makes it
provisional. In the hand case gross is $200, accrued tax $24 and after-tax
value $176; after January payment the gross value is $176, so tax is not
deducted twice. Versions 1 and 2 retain their prior gross-only mark semantics.
Missing marks abort the whole operation. These rules are synthetic
and require independent review.
Version 4 daily marks deduct known modeled accrued tax and flag unresolved
distribution character, pending wash losses and unsupported loss carries as
provisional. Versions 1–3 preserve their earlier daily gross marks. Real source
semantics and a complete daily comparison remain unverified.

Version 3 year-end marks retain their original provisional rule (unclassified
distributions only); version 4 adds wash and carry flags. A fixture generated
from `bb0be74b` has SHA-256
`12057bf56977fda880c5edfa2c60186a49d012bc83a0021a4b5c631564e97ef8`
and independently retained head
`603c9b33e1c7e242068d4ff808f8715ee93439a0dc0b6c30d23d3e71ab4fbdfd`.
Its December tiny-unmatched-wash mark replays without changing the bytes.
It is not comparison-ready and has not received independent review.

The precommitted continuous qualified RIC case now also runs through the shared
owner. A later classification allocates $7.50 qualified and $12.50 ordinary
income, then a gain-only owned-lot sale funds the $4.125 prior-year tax. The
result is $31.395 of modeled after-tax value, including $0.48 of current-year
accrued tax. Failed funding and unsupported qualification leave the journal
unchanged. This synthetic slice is self-reviewed; real source completeness,
loss and refund handling, independent review and accounting acceptance remain
open.

Version 8 permits a later RIC classification after an earlier classified and
funded RIC adjustment, provided every prior adjustment directly follows its
recorded classification. The two-distribution hand case produces $15.20 cash
after two $2.40 tax payments. This is synthetic and self-reviewed. Ordinary
and terminal execution costs, post-terminal receivable settlement, distinct
same-symbol same-day distributions and source verification remain open.

Version 9 accepts explicit execution costs for ordinary fills and terminal
liquidation, incorporating buy costs in basis and sell costs in proceeds.
The precommitted case yields $136.20 terminal cash. Costs remain optional
caller assertions. The implementation does not support settlement of a
receivable after terminal liquidation; that and source verification remain
open and block accounting acceptance. This slice is self-reviewed.

Version 10 checks costed gross and cash balances against a $10^15 bound and
requires the represented execution and cash movement to match stated cost
within $0.000000001. Version 9 remains readable with its earlier behavior and
can lose cost to rounding. Neither version establishes accounting acceptance;
this correction is self-reviewed.

Version 11 applies the same execution and cash precision checks to both
annual and RIC funding sales. Version 10 retains its historical funding
behavior and is not comparison-ready. The synthetic correction is self-reviewed.

Version 12 adds an explicit terminal-sale phase that seals trading but allows
same-year ordinary dividend receipt and later classification before final tax
assessment. The precommitted synthetic case yields $105.20 final cash. RIC
and cross-year post-terminal settlement remain unsupported. This slice is
self-reviewed and does not establish source completeness or accounting acceptance.

Version 13 atomically records a provisional after-tax scoring-day mark after
the terminal sale, including outstanding receivables and currently modeled
tax. The precommitted case gives $110 gross and $107.60 provisional after tax,
then $105.20 final cash after receipt and classification. RIC and cross-year
terminal settlement and independent review remain open.

Version 14 also records an atomic post-sale, post-payment scoring mark when
terminal liquidation has no outstanding receipt. The costed hand example marks
$136.20 with zero remaining liability. This is synthetic and self-reviewed.

Version 15 preserves the terminal scoring mark across read-only audit and
reopen. Earlier versions retain their original replay behavior. This synthetic
correction is self-reviewed and accounting acceptance remains open.

Version 16 exposes the original scoring mark independently of later receipt,
classification and final-settlement marks. Earlier journal outputs retain their
recorded behavior. This synthetic change is self-reviewed.

Version 17 supports a conservative RIC receipt after a terminal sale, closing
the prior year before the receipt and recording the later tax revision. The
precommitted synthetic example retains its $107.60 provisional scoring mark
and yields $105.20 final cash. Trading remains sealed. This slice is
self-reviewed; verified evidence and accounting acceptance remain open.

The v17 conservative RIC guard rejects the legacy settlement command. A v17
journal that previously used that unsupported bypass fails closed on replay;
its bytes are not migrated. Earlier version guards retain their behavior.

Version 18 accepts distinct caller-asserted source-qualified economic event
IDs for distributions sharing a symbol and ex-date, and rejects repeated IDs
even across revisions. The synthetic hand case yields $99.88 final cash. The
model does not verify those identities or source completeness; independent
review and accounting acceptance remain open.

Version 19 permits settlement and audit past expected ex-dates strictly after
a fully liquidated, sealed terminal sale. It still requires registration of
events on or before the sale. This synthetic slice is self-reviewed.

Version 20 supports a same-year RIC distribution with separately dated
classification and ex-date lot snapshots. Qualification requires caller-asserted
complete, unhedged holding history and issuer eligibility; the precommitted
case yields $108.05 final cash. Source verification, independent review and
accounting acceptance remain open.

Version 21 supports a provisional close for a received but unclassified
late-year in-year RIC dividend and a separately dated prior-year tax revision
when qualification resolves. The precommitted case gives $108.05 final cash.
Wash-adjusted holding periods, source verification and independent review
remain open; the slice is self-reviewed and not accepted accounting.

Version 22 rejects qualified characterization when a wash adjustment occurs
after the entitlement snapshot and affects one of its lots. This is a stop,
not an implementation of a holding-period tacking rule. Version 21 now rejects
ordinary classification after the income year has been assessed and rejects
a classification revision on or before a saved mark. A v21 journal that used
either previously accepted bypass fails replay; its bytes are not migrated.
Independent tax review and accounting acceptance remain open.

Version 23 permits the in-year RIC prior-year classification revision while
a terminal sale remains sealed. The precommitted case retains its $110
provisional scoring mark and yields $108.05 final cash. Source and holding
history are asserted; this slice is self-reviewed and not accepted accounting.

Version 24 permits earlier fully funded assessments and consecutive supported
RIC classification adjustments, and compares the effective revision date
against saved marks. The synthetic multi-year example yields $323.70 final
cash. Unrelated amendments, losses, carries, source verification and independent
whole-path accounting acceptance remain open. This slice is self-reviewed.
