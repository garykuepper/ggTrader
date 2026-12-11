# Data source verification scoreboard

**Classification** Internal quantitative research

**Date** 2026-12-11 UTC

**Audience** ggTrader research and project owner

## 1. Executive summary and audit scope

The audit assigns 61 distinct sources a verdict for a specific use. It rates 22
**usable now**, 36 **usable with a fix**, and three **dead** for their stated use.
"Usable now" covers such work as inspecting a retained sample, reproducing a
fixed reference or comparing past closes. The evidence required to trade on a
value is when that particular version became public. The scoreboard gives the
earliest established date or explains what date is missing.
[Source-by-source scoreboard](verdicts.csv), [inventory](inventory.csv).

All 22 leads in the two download streams have measured data or a documented
reason for the gap. The partial-lead stream retained 124 files. The retry stream
retrieved data for nine of 11 leads, including both SEC archives, in 20 attempts.
The lead rehashed the 18 retained retry files. Both discovery gates passed.
[Phase 3 results](_phase3_leads.json), [Phase 4 results](_phase4_retries.json).

Gate 2 (Held data known) remains open. Three of the 38 held rows have confirmed
local capture dates for their local uses. The other 35 still lack a verified
date for the stated historical use. Three of those 35 have more limited dated
examples. The 38 include two EPS files already counted among the 25 original
leads. [Publication-date register](phases/held_source_availability.csv),
[publication-date evidence](phases/2026-12-10-phase2-publication-date-supplement.md).

## 2. Quantitative evidence

| Check | Result | Evidence |
|---|---|---|
| Three-month volatility index (VIX3M) | Cboe and Yahoo share 4,334 daily closes from 2009-09-18 through 2026-12-10. Twelve differ at the stated precision, by up to 1.05 index points. | [Price comparison](phases/2026-12-11-phase3-partial-leads.md#3-availability-and-revision-checks) |
| National Financial Conditions Index (NFCI) | Five archived releases from 2011-05-25 to 2011-06-22 differ from the current value for the same observation weeks. The largest gap is 0.033 index units. | [Archived values](_phase5_nfci_vintages.json) |
| U.S. central-bank statements | Five sampled San Francisco Fed announcement clocks match the Board's dated releases. | [Statements and evidence links](_phase5_retry_crosschecks.json) |
| Historical stock exits | The retained Finzdata samples agree with Wyeth's exit year. Quandl WIKI agrees with RadioShack's. The Stooq file index produced no confirmed name in the 11-company check. | [Probe outcomes](_phase5_held_crosschecks.json) |
| Repeated GDP keys and news exports | The Peru GDP samples have 3,131 monthly and 2,885 quarterly repeat rows with no conflicting values. In the sampled GDELT day, 1,878 events were dated before their export day. | [Raw comparisons](_phase5_lead_crosschecks.json) |

This audit measured data coverage, availability and revision. Strategy return
measurement remains in the strategy studies and their pinned evaluation dates.
[Research verdict roster](../../RESEARCH_SNAPSHOT.md).

## 3. Actionable research directions

**B12, financial conditions.** The official NFCI archive starts on 2011-05-25.
A later-window feasibility check can map each decision to the vintage already
available then. Archived versions are essential given the differences across four observation weeks in five archived
releases. The work estimate in the scoreboard is 1–2 days, before any strategy
test or window selection. [First five release comparisons](pit_events.csv).

**B2, country ETF reactions to central-bank decisions.** The five checked statement
clocks can serve as a calendar sample. Align the workbook's market-surprise
series and the eligible ETF quotes to the same event, then establish which
measure could be used at each possible entry. [Statement clock evidence](_phase5_retry_crosschecks.json).

**A2 and A4, commodity futures carry and price gaps.** The EIA natural-gas and
heating-oil workbooks contain four nearby futures series through 2024-04-05.
The TurtleTrader heating-oil archive provides contract files for an overlapping
portion. Map the delivery months and expected availability before comparing
same-contract settlements. [Futures profiles](phases/2026-12-10-phase4-retries.md#2-measured-coverage-and-access).

## 4. Closed source paths

The two EPS uploads are dead for historical estimate revisions because the files
hold only one or two observation dates and have unverified publication times.
The inspected companion CRSP files are dead for filling the missing trade
volume, delisting returns or security names. All 11 inspected companions lack
those fields. These verdicts apply to these files and their stated uses.
[EPS audit](phases/2026-12-10-phase2-held-data.md#3-earnings-estimate-files),
[CRSP companions](phases/2026-12-11-phase3-partial-leads.md).

## 5. Operational roadmap

Keep the three research directions above as file-based evidence checks. The
scoreboard has no cleared candidate and no database load order. A proposed new
test needs a dated source over its evaluation window, a matched comparison or an explanation of its absence,
and time-of-decision checks for the fields used. Column `potential_candidates`
records the possible use from the inventory. `discovery_use` records a narrower
verified contribution. The `unblocks` and `load_order` columns are blank.
[Scoreboard](verdicts.csv), [consolidated plan](../../../docs/superpowers/plans/2026-12-10-data-source-verification.md).

The lead checked figures against the saved phase results, verified the retry
fingerprints, and checked the ten dated rows. Phase 5 combines separate run
outputs and a manual workbook comparison. The Phase 5 command checks the
saved dates and fingerprints. [Evidence catalogue](_phase5_crosschecks.json).

An independent reviewer approved the scoreboard at `8c5ee402` and identified
corrections to the scope, reproducibility description and sample wording. The
lead applied and checked those corrections, and added cases for download
access refusal and the two evidence-check commands. The full repository run
passed 6,359 core tests and 3,157 study tests at the reviewed code revision.
Lead verification of the follow-up passed 239 focused audit and documentation
tests.

## 6. Parked research and unresolved evidence

Candidate 7 still requires as-published stock characteristics and matched
factor exposures. The OSAP panel lacks the requested size field and EquitAI's
rebalance labels lack verified publication times. For candidate 8, the
Wikimedia hourly samples and one SEC request day leave historical attention,
identity and publication gaps. FINRA provides its monthly 2005–2007 pilot
files by email, and FRASER's H.15 page indexes individual releases and links
to separate Fed series. [Held-data checks](phases/2026-12-10-phase2-held-data.md),
[Phase 3 profiles](phases/2026-12-11-phase3-partial-leads.md),
[Phase 4 access notes](phases/2026-12-10-phase4-retries.md).
