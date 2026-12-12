# Filing timestamps audit brief

**Study** `audits/filing-timestamps` (placement row 3).

## 0. Measurement parameters

- eval_start: 1900-01-01
- eval_end: 2026-12-11
- max_leverage: 1.0
- benchmark: SPY
- costs: 0 bps
- family_size: 1

This audit measures data timing only. The dates are inclusive calendar bounds for
screening impossible dates. They do not register a strategy evaluation window.

## 1. Question

Can the held insider-trade rows be linked to their historical public acceptance
clocks using the SEC accession, the unique identifier assigned to a filing?

## 2. Data and date checks

Read the live `public.form4_transactions` table and inspect the live SEC schema
through `connect_readonly`. Read the existing insider-trades Parquet and company
submissions CSV. Record the file hashes and the read time for the mutable database.
The accompanying company facts file is outside the join.

Exclude out-of-window or missing dates and quarantine Form 4 rows whose
transaction date follows the recorded filing date. Interpret a valid acceptance
clock as local Eastern time, accounting for daylight saving. Leave rows with
missing identifiers, missing clocks or conflicting clocks unmatched.

## 3. Measurements

Use the transaction year for live Form 4 and the source's `date` year for the
insider file, where the meaning of that field is unverified. Count matched trade
rows by year, and count after-close and weekend acceptance by distinct filing.
Measure delay in calendar days because the trade time of day is unavailable.

Check winter and summer acceptance clocks on a small set of official SEC filing
index pages. Keep these examples separate from the archive's match rate and save
coverage and source details alongside the report.
