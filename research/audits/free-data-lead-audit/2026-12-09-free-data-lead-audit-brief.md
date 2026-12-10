# Brief: Free Data Lead Audit

**Status:** Approved 2026-12-09

**Study:** audits/free-data-lead-audit (kind: audit), written 2026-12-09.

**Decision fed:** The owner chooses which free sources warrant a closer check and whether
the held Open Source Asset Pricing (OSAP) keys support a historical join to CRSP.

## 0. Registered parameters

The study checker expects these standard parameters. Section 4 explains their applicability.

- eval_start: 2021-01-31
- eval_end: 2026-04-30
- max_leverage: 1.0
- benchmark: SPY buy-and-hold, same window and same costs
- costs: 5 bps per side fees plus 5 bps per side slippage (confirm against the lab config)
- family_size: 1
- seed: none (state a fixed seed here if any step is random)

## 1. Audit question and scope

Which of the 25 configured remote targets return usable files or evidence of the required
fields, and how much do the held OSAP and CRSP files overlap by security and calendar month?
Probe the equity, options, ETF, bond, attention, macro, rates, and futures leads in the
[approved design](../../../docs/superpowers/specs/2026-12-09-free-data-lead-validation-design.md).

## 2. Inputs and run record

Use the URLs and catalog IDs fixed in [the probe](code/probe_leads.py). Remote responses
can change, so record the run time, code revision, access status, and observed sample facts.
For the local comparison, read the two existing Parquet files identified in
[the driver](code/run.py) and record their paths, sizes, date ranges, and key counts.
Check the held CRSP schema inventory when deciding which Kaggle companions to inspect.

## 3. Probe and overlap method

Use one bounded sample or a file listing per target, with a total sample budget of 1 MiB
per lead. Where a catalog permits it, inspect one eligible file within the remaining
budget. Record the format, columns, row count, observed dates, and any required fields
visible in the sample. Compare distinct pairs of CRSP security ID (PERMNO) and calendar
month (YYYYMM), and count OSAP rows labeled after December 2024 and December 2025.

## 4. Portfolio and accounting

This read-only data-availability audit runs no strategy simulation, so eval_start,
eval_end, max_leverage, benchmark, and costs are N/A. It computes no trades, taxes, or
portfolio metrics. Family size and seed are template entries because the audit runs no
statistical trials and uses no random sampling.

## 5. Output plan

Save the per-lead HTTP or tool status, file evidence, and verdicts as a Markdown scoreboard.
Include a local overlap table with source totals, matched keys, matched shares, and later
OSAP month labels. Save the underlying observations and Git provenance in _summary.json.

## 6. Decision rule

A source advances to targeted review when the bounded probe establishes the needed fields,
or when the sample supports a specific remaining check. List other outcomes as partial,
listed without a sample, blocked, or unverified according to the evidence. Treat a local
key match as support for joining those files. Historical use still requires verifying when
predictor values became available.

## 7. Owner decisions and execution boundary

The approved scope covers technical retrieval and inspection of two held files. Respect
login, payment, CAPTCHA, and rate limits. Keep remote samples within 1 MiB per lead.
Write small JSON and Markdown evidence in the study directory. Database writes, bulk
downloads, edits to held data, and production trading changes are outside the audit scope.
