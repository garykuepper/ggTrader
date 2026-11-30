# Phase 5: Paper trade

Purpose: run a rule on the broker's practice account, with fake money and real prices, once the owner says so.

Phase status: Planned

## Before a restart

Status: Planned

These engineering follow-ups come from the old roadmap. Its dated copy is at [docs/archive/roadmap-2026-11-20.md](../archive/roadmap-2026-11-20.md). None blocks anything today, and the owner has not scheduled them. Do them before any restart or deploy.

1. Planned: a persist test on a disposable database. The code that writes lab results ([persist.py](../../src/ggTrader/lab/persist.py)) was checked against a real database fixture. That fixture is kept outside the repository and is not safe to use with a superuser connection. The test should run against a throwaway cluster instead. Background: the [refactor completion plan](../superpowers/plans/2026-11-20-refactor-completion-ii.md).
2. Planned: review the whole-job test broker before any of it is wired in. The broker ([whole_job_broker.py](../../scripts/whole_job_broker.py)) is a candidate for guarding test runs. It is not installed. Its trust model is in the [whole-job README](../../deploy/whole_job/README.md).
3. Planned: fix three small code defects.
   - [a23_rebalance.py](../../src/ggTrader/lab/a23_rebalance.py) checks a tax lot's date before it normalizes that date to midnight.
   - [membership_weekly.py](../../src/ggTrader/data/membership_weekly.py) has a bare `except Exception` around the lookup of the earlier attested date. It hides failures silently.
   - [run_with.py](../../tests/paper/equivalence/run_with.py) patches a method that no longer exists. The line cannot run.

## Restart

Status: Waiting

The paper trader is stopped. Restarting it is the owner's decision. Deploying new code to the live container is a separate owner decision. One does not imply the other. This plan does not recommend either.

1. Waiting: the owner decides about the restart. See [next steps](../next_steps.md) for the decisions and what each needs.
2. Waiting: the owner decides about deploying new code. The path is in the [architecture guide](../architecture.md) and the [CLI reference](../cli_reference.md).
3. Planned: after any restart, run dry-run first and check the order records against the backtest.

Which paper account to use is also the owner's call, and next steps names it in general words only.
