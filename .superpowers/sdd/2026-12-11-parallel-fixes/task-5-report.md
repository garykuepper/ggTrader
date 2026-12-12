# Task 5 — SEC bulk insider filing clocks

From 1900-01-01 through 2026-12-11, all 783,898 eligible live Form 4 rows
had an exact SEC filing ID match. Of those, 779,774 (99.474%) had a single
stated acceptance clock. The other 4,124 rows covered 1,826 filings whose
clock copies differed by four hours for 882 filings and five hours for 944.
The two official winter and summer index readings both matched the archive
to the second. The retained insider file lacks a filing ID and both entity
IDs. It yielded zero matches across 3,469,826 eligible rows.

Across the live rows with a single stated clock, the acceptance-date gap
had a median of two calendar days, a 90th percentile of four and a maximum
of 7,775 for accession `0001127602-15-012574`. The maximum is a discrepancy
between a trade dated December 10, 1993 and acceptance dated March 25, 2015.
Its cause is unverified. The measured dates showed zero instances where
acceptance preceded the trade. Among 361,115 distinct matched filings,
285,565 (79.079%) had a stated clock after 16:00 Eastern and zero fell on
a weekend. The same archive contained 139,407 distinct Form 144 filings
and 2,375 distinct amendments. Event-level public availability remains
unverified for both ideas.

[Study report](../../../research/audits/filing-timestamps/bulk/2026-12-12-filing-timestamps-bulk.md)
and [raw evidence](../../../research/audits/filing-timestamps/_bulk_form4.json).

## Commands and results

- Downloaded the official SEC archive with `sec_fetch.download_sec_file`
  and `download.write_manifest` after checking free space against a 6 GB
  floor, three times the rounded 2 GB archive estimate. The response was
  HTTP 200 with 1,585,130,406 bytes, equal to the response's Content-Length.
  The download manifest is in
  `/media/thesix/ggTrader-data/filing-timestamps-sec-bulk-2026-12-12/MANIFEST.json`.
  The archive SHA-256 is
  `6afb3649c235d1d68e58e407c8221dd935b0c01888b09cb743f3281409195f31`.
- `GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh -m study
  research/audits/filing-timestamps/code/tests/test_bulk_form4.py -q` failed
  all seven initial tests on the unimplemented interfaces.
- `GGT_PYTHON=/home/flynn/ggTrader/.venv/bin/python scripts/run_tests.sh
  research/audits/filing-timestamps/code/tests -m study -q --import-mode=importlib`
  passed all 12 study tests on the final implementation. The new date-count
  regression also exposed an empty-input clock dtype failure, which was fixed.
- `GGT_RUN_MEM_MAX=4G scripts/run_capped.sh env PYTHONPATH=src` ran the host
  virtualenv's Python with `code/bulk_form4.py build submissions.zip
  form-filings.parquet --build-record form-filings.build.json`. The reader
  streamed 1,002,322 JSON members in the two SEC layouts, encountered one
  other archive member, and wrote 11,507,244 filing rows outside the repo.
  The compact file is 180,932,890 bytes with SHA-256
  `dc4eb056af830e65604dbc565c53bea668c974ae827b61e65e391f8a3185c30b`.
  The filenames here are relative to the new download folder.
- The first `measure` run was killed when its scope reached the 6 GiB cap.
  The user journal confirmed an out-of-memory kill. The batched reader
  reduced peak memory to about 1 GiB on the final run at a 4 GiB cap.
  A preliminary measurement also misstated the retained outside-window count
  as zero. The date reconciliation and regression test corrected it to 20.
  The successful run used `GGT_RUN_MEM_MAX=4G scripts/run_capped.sh env
  PYTHONPATH=src` and the host virtualenv, loaded the configured database
  environment only for the driver, and ran `code/bulk_form4.py measure
  form-filings.parquet --build-record form-filings.build.json --insider-trades
  /media/thesix/ggTrader-data/market-data/kaggle/explore-2026-11-22/us-sec-insider-trading-dataset-3m-transactions/insider_transactions_us.parquet
  --eval-start 1900-01-01 --eval-end 2026-12-11`. The result records both Git
  revisions, one for extraction and one for measurement.
- `scripts/study.py check research/audits/filing-timestamps`, `ruff check .`,
  Ruff format check, the CLI help and `git diff --check` passed. The layout
  checker rejected the requested `-bulk` suffix at the study root. The
  report keeps the requested basename under the study's `bulk/` folder.

## Orchestrator integration

- [Parallel fixes plan, Task 3](../../../docs/superpowers/plans/2026-12-11-parallel-fixes-and-first-tests.md#task-3-insider-and-sec-filing-timestamps).
  Append the bulk follow-up after the original held-data test. Record
  779,774 single clocks, 4,124 unresolved rows and both exact index checks.
- [Roadmap, Data source verification](../../../docs/roadmap.md#data-source-verification).
  Add a Done milestone for this measurement. Gate 2 remains Running
  for event-level public availability.
- [Next Steps, Running phases](../../../docs/next_steps.md#running-phases).
  Add that entry 1 needs verified historical filing clocks, publication
  timing, corrected filings and purchase coding. Entry 6 also needs a
  notice-to-sale link and verified execution-window coverage, subject to
  the backlog's independent replication condition. The dated completion
  belongs in [History](../../../docs/history.md).
- [Changelog](../../../docs/changelog.md). Add a 2026-12-12 UTC entry for the
  pinned free archive, accession join and unresolved conflicting clocks.
- [Test tier](../../../tests/tiers.py). This branch adds **eight** study
  tests. Increase `STUDIES_MIN_COLLECTED` by 8 on the combined integration
  baseline. In this worktree the value is 3,162, which becomes 3,170 when
  counting this branch alone.
- The builder checked these figures against the raw evidence. This was
  self-review. Independent review and the full suite remain with the
  orchestrator. The database volume was treated as unbacked-up. All database
  access was read-only. No orders were sent and no strategy returns were
  calculated.

DONE_WITH_CONCERNS
