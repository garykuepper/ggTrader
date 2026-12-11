# Data source verification

Which data sources ggTrader holds or is considering are usable now, usable with a fix, or dead, and which candidates can they unblock?

- [Scoreboard report](2026-12-11-data-source-verification.md) and [all source verdicts](verdicts.csv).
- [Study brief](2026-12-10-data-source-verification-brief.md)
- [Audit plan and phase gates](../../../docs/superpowers/plans/2026-12-10-data-source-verification.md)
- [Study card](study.toml)
- [Phase 1 inventory](phases/2026-12-10-phase1-inventory.md)
- [Source inventory CSV](inventory.csv) and [run summary](_inventory_summary.json)
- [Publication-date supplement](phases/2026-12-10-phase2-publication-date-supplement.md) and [38-source register](phases/held_source_availability.csv).
- [Phase 2 held-data checks](phases/2026-12-10-phase2-held-data.md), [CRSP results](_crsp_check.json), and [daily gap evidence](_crsp_gap_diagnostics.json)
- [OSAP availability](phases/2026-12-10-phase2-held-data.md#2-osap-predictor-availability), [run results](_osap_check.json), [lag table](osap_lag_table.csv), [coverage by predictor](osap_coverage_by_predictor.csv), [coverage by year](osap_coverage_by_year.csv), [main source documentation](_osap_source_docs.json), and [release source documentation](_osap_release_source_docs.json)
- [Earnings-estimate check](phases/2026-12-10-phase2-held-data.md#3-earnings-estimate-files), [results](_eps_check.json), [first attempt](_eps_first_attempt.json), and [first retry](_eps_check_retry1.json)
- [Other held sources and Gate 2 (Held data known)](phases/2026-12-10-phase2-held-data.md#gate-2-held-data-known), [run results](_held_other_check.json), and earlier evidence [_held_other_first_attempt.json](_held_other_first_attempt.json).

- [Phase 3 partial leads](phases/2026-12-11-phase3-partial-leads.md) and [raw profiles](_phase3_leads.json).
- [Phase 4 retries](phases/2026-12-10-phase4-retries.md) and [raw profiles](_phase4_retries.json).
- [Phase 5 cross-checks](phases/2026-12-11-phase5-crosschecks.md) and [held-file evidence](_phase5_held_crosschecks.json), [NFCI release comparison](_phase5_nfci_vintages.json), and [release-date events](pit_events.csv).
- [Cross-check evidence fingerprints](_phase5_crosschecks.json).

## Validate the saved comparisons and scoreboard

Run the study driver from the checkout:

```bash
python research/audits/data-source-verification/code/run.py --phase 5
python research/audits/data-source-verification/code/run.py --phase 6
```

These checks use the committed evidence. They verify the dated event rows,
file fingerprints, links to the evidence and the inventory coverage.
Phase 5 was assembled from separate runs of the held-file, macro and lead
comparison functions and a manual check of the retained Fed workbook. The
catalogue and combined event CSV were assembled from those outputs. The Phase 5
command checks the saved evidence. Rebuilding the evidence uses the
source-specific comparison functions and the workbook procedure.
The [Phase 5 report](phases/2026-12-11-phase5-crosschecks.md) identifies the
source files, sheet and fields for the workbook comparison.

## Repackage the held-data captures

The [first capture](phases/_held_other_first_capture_flat.json) and
[retry capture](phases/_held_other_retry_capture_flat.json) are the flat JSON
files saved by the live runs. The audit later moved their existing Git and
runtime environment metadata into the study's provenance block. The
[run evidence](phases/2026-12-10-phase2-held-data.md#run-evidence) gives the
fingerprints of both versions. A new live run with `--phase 2 --only other`
requires `--replace-held-other-result` to replace an existing result.

From the repository root, use the same writer and field selection to reproduce
the repackaged JSON in a temporary directory and compare it with the study files.

```bash
.venv/bin/python - <<'PY'
import json
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory

study = Path("research/audits/data-source-verification").resolve()
spec = spec_from_file_location("held_evidence", study / "code/check_held_other.py")
module = module_from_spec(spec)
spec.loader.exec_module(module)
fields = (*module.RUN_TIMING_FIELDS, "git_sha", "git_dirty", "diff_sha256", "lock_sha256", "python")
with TemporaryDirectory(dir=study) as scratch:
    for capture, result in (
        ("_held_other_first_capture_flat.json", "_held_other_first_attempt.json"),
        ("_held_other_retry_capture_flat.json", "phases/_held_other_check_before_clean_rerun.json"),
    ):
        evidence = json.loads((study / "phases" / capture).read_text())
        metadata = {name: evidence.pop(name) for name in fields}
        assert metadata["git_dirty"] is False
        output = Path(scratch) / Path(result).name
        module.write_held_result(output, evidence, metadata)
        assert output.read_bytes() == (study / result).read_bytes(), result
        print(result, "byte-identical")
PY
```
