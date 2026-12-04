# Synthetic accounting acceptance record v3

Task 2 remains open. The original January case has an unsupported issuer
and recognition date, so its continuation remains unexecuted. The separate
manifest v11 case stipulates a fictional non-RIC, non-REIT corporation and
ordinary income recognized on receipt. Those inputs apply only to the
synthetic model. Verified source coverage, durable caller-held journal state
and independent accounting review remain open.

The [hand calculations](2026-12-03-ordinary-january-journal-case.md) were
committed before execution at `c994aaaa`. The [raw journal](_ordinary_january_journal_results.json)
holds the commands, opening pin, transaction hashes and replay results.
The [provenance file](../_ordinary_january_journal_results_provenance.json)
pins the raw journal and exact implementation, dependency and fixture files.
The implementation commit is `d886a862e7d4d8e5bb9a05d2842d4f7e78bc36d8`.

From November 1, 2024 through December 31, 2025, the journal recorded X's
one-share December 2 entitlement on $100 basis. It assessed $0 for 2024,
posted exactly one $10 cash receipt and one $10 ordinary income entry on
January 2, then realized a $50 short-term gain on the same-day sale from
the owned lot. The sale left $160 cash and zero basis. The December 31,
2025 close assessed and paid $14.40, leaving $145.60 cash and zero basis.

A sale before receipt, incorrect receipt amount, stale head, simulated
failure before file replacement and duplicate receipt preserved the prior
journal. Receipt retry and terminal replay succeeded. Version 10 rejected
the synthetic ordinary facts. Version 11 rejected RIC and REIT issuers,
different character, an external source label and late declaration evidence.
The [original case](2026-12-03-preexecution-full-path-cases.md) and
[v1](2026-12-03-synthetic-accounting-acceptance-v1.md) and
[v2](2026-12-03-synthetic-accounting-acceptance-v2.md) records remain
historical evidence.

The first run of the new regression failed because the journal rejected
manifest v11. An intermediate study run exposed two v5 tests that access
the replay state and the test that used v11 as an unsupported version.
The final run of the tax-lot study under the 4 GiB capped wrapper passed
393 tests. Replay against the recorded heads matched all seven published
v7, v8 and v10 journals checked, plus the new v11 journal. Ruff lint and
formatting checks passed. This result was
self-reviewed.
