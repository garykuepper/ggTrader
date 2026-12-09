# SPY and SSO allocation review

How do 70/30 and 85/15 SPY/SSO compare with same-date SPY after costs and taxes?
This prospective study is open. Its fixture uses fictional prices. Verified
Option A capture and prospective registration remain pending.

- [Frozen fixture brief](2026-12-09-sso-allocation-review-brief.md)
- [Prospective registration proposal](2026-12-09-prospective-registration-proposal.md)
- [Fixture report](2026-12-09-sso-allocation-review.md)
- [Raw fixture results](_sso_allocation_fixture_results.json)
- [Study card](study.toml)
- [Driver](code/run.py) and [metrics](code/metrics.py)

From the worktree root with the project environment active, run:

```bash
PYTHONPATH=src scripts/run_capped.sh python \
  research/allocation/sso-allocation-review/code/run.py \
  --eval-start 2025-12-29 --eval-end 2026-01-08 \
  --out /tmp/sso-allocation-fixture.json
```

The driver resolves fictional source records through the capture adapter and
replays the version 25 journal. Other evaluation bounds are rejected. The run
writes only scratch journals and the specified JSON.
