# Task 3 — Insider and SEC filing timestamps

The [study report](../../../research/audits/filing-timestamps/2026-12-11-filing-timestamps.md)
and [raw counts](../../../research/audits/filing-timestamps/_filing_coverage.json)
cover `--eval-start 1900-01-01 --eval-end 2026-12-11`, inclusive. Implementation
commit `d41aabbe` adds `public_time_for`, the read-only coverage driver and four
study tests. The join keeps eligible trade rows with no reliable filing clock
and converts a valid Eastern timestamp to UTC, the common world time reference.

## What the sources support

| Input | Measured rows | Dates outside bounds | Trade date after filing date | Eligible rows | Exact clock matches |
|---|---:|---:|---:|---:|---:|
| `public.form4_transactions` | 783,982 | 10 | 74 | 783,898 | 0 |
| `insider_transactions_us.parquet` | 3,469,846 | 20 | Unavailable | 3,469,826 | 0 |

Both inputs had zero missing dates. The 783,898 eligible live transactions
have 362,941 distinct filing IDs. The Form 4 purchase code `P` appears on 19,615
eligible rows, with 347 plan flags set and 19,268 clear. The separate insider
file has no filing identifier and its date meaning remains unverified.

`submissions.csv` has 289,381 rows, 289,369 distinct filing IDs, zero invalid
IDs and zero ID overlap with the eligible live Form 4 transactions. It contains
210,123 quarterly reports, 67,086 annual reports, 6,355 quarterly amendments,
and 5,817 annual amendments. All measured years had a 0% match rate. Median,
90th percentile and maximum lag are unavailable for both source populations.
Zero matched filings were accepted after the close or on weekends. The actual
counts across all filings remain unknown.

The live schema showed no insider-trades, company-submissions or company-facts
tables for the retained inputs. `sec.filing_headers` and the SEC indexes provide
filing dates. They lack an acceptance timestamp. The measured Form 4 relation
is a standard PostgreSQL table, with no TimescaleDB chunks. The final driver
uses one consistent read-only database session and records the query time and
both input fingerprints in the raw JSON. No database writes, paper-state
writes, broker actions or strategy calculations occurred.

## Commands and evidence

- `scripts/study.py new audits filing-timestamps --kind audit --placement 3`
  created the study. `run.py --help` and `scripts/study.py check
  research/audits/filing-timestamps` were checked with the host virtualenv.
- `GGT_TEST_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh
  research/audits/filing-timestamps/code/tests -q` initially failed all four at
  the unimplemented join. The first implementation passed three and exposed a
  pandas error when every candidate clock was excluded. The join now preserves
  the UTC data type even when the clock lookup is empty. The final run passed all four tests..
- The first schema query in the worktree found no database configuration.
  Loading the configured host environment only for the standalone driver
  resolved it. The schema inspection and counts used `connect_readonly`.
- `PYTHONPATH=src GGT_RUN_MEM_MAX=4G scripts/run_capped.sh` ran the audit through
  the host virtualenv. The launcher loaded the configured host environment
  with `dotenv.load_dotenv`, then executed `code/run.py --eval-start 1900-01-01
  --eval-end 2026-12-11` using `runpy`. The final clean-commit rerun gave the same counts and source hashes..
- `ruff check .`, `ruff format --check research/audits/filing-timestamps` and
  `git diff --check` passed. Heavy runs waited for the shared lock when another
  job was active.
- Four SEC index requests via `sec_fetch.download_sec_file` all returned HTTP
  200. `download.write_manifest` saved each response's URL and SHA-256 in the
  new folders `/media/thesix/ggTrader-data/filing-timestamps-sec-index-2026-12-11/`
  and `/media/thesix/ggTrader-data/filing-timestamps-sec-form4-2026-12-11/`.
  Two company-report examples differed from the retained clock by 27 seconds
  early and 18 seconds late. The two actual Form 4 examples were accepted
  three and four calendar days after their trades, both after close and both on
  weekdays. The study report gives the full Eastern and UTC times and all four
  official links. These examples do not estimate population coverage or actual
  public distribution delay.

## Orchestrator integration

- Plan, Task 3. Mark Steps 1–4 Done and tick each box. State that the join
  returned no eligible clock matches and that population lag statistics remain
  unavailable. The historical timing gap remains open under Phase 2 (Held
  data checks) and Gate 2 (Held data known).
- Roadmap, Data source verification. Add a Done row for measuring exact filing
  acceptance coverage, linked to Task 3 and the study report. Keep the Gate 2
  (Held data known) row Running.
- Next Steps, Running phases. Add that Task 3 measured 0/783,898 eligible Form 4
  and 0/3,469,826 eligible third-party insider clock matches, and that both
  candidates remain without coverage for a historical test. No owner decision
  or timer changed. Move the dated Task 3 completion note to history when
  consolidating completed work.
- Changelog. Add a 2026-12-11 Pacific entry for the exact filing-ID audit. Include
  the two zero-match denominators and the two official Form 4 clock checks.
- `tests/tiers.py`. Task 3 adds four study tests. Increase `STUDIES_MIN_COLLECTED`
  by 4, from 3,162 to 3,166 before accounting for the other tasks.
- Entry 1 needs exact Form 4 acceptance coverage and checks on purchase and
  scheduled-plan coding. Entry 6 additionally needs official Form 144 notices
  and verified completeness of the corresponding Form 4 sale records.
  Company Facts filing matches, version timing and units remain unverified.
- The builder reviewed the diff and checked reported figures against the raw
  evidence. This was self-review. Independent review and the full suite belong
  to the orchestrator.

DONE_WITH_CONCERNS
