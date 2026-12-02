# Phase 5: Paper trade

Purpose: run a rule on the broker's practice account, with fake money and real prices, once the owner says so.

Phase status: Planned

## Contents

| Section | Status | What it covers |
|---|---|---|
| [Before a restart](#before-a-restart) | Planned | Readiness for a clean observation start and the engineering follow-ups |
| [Restart](#restart) | Waiting | The owner's restart and deploy decisions, then the clean-start decision and dry run |

## Before a restart

Status: Planned

These open items come from the old next steps, task list and roadmap. Their dated copies are in the [archive](../archive/next-steps-2026-11-29.md), the [old task list](../archive/working-task-list-2026-11-28.md) and the [old roadmap](../archive/roadmap-2026-11-20.md). The owner has not scheduled any of them. None authorizes a restart, a deploy or an order. Items 1 to 5 are readiness items. Items 6 to 8 are engineering follow-ups that block no deploy or restart. The one required step among them is the broker review in item 7, and only before that broker is wired in. What a restart that places orders needs is under [Restart](#restart).

### Readiness for a clean observation start

1. [ ] Planned: the start of a clean observation record is blocked
   - One holding in the paper account is frozen because the broker marks it untradable.
   - No start date can be declared until that is resolved.
   - Choosing which account to use, described in [next steps](../next_steps.md), does not by itself clear the block.
   - The start rule below must still be set.
2. [x] Done, 2026-11-11: the owner chose the scope of future parity checks and two reviews
   - Parity means the paper trader does what the backtest says it would do. Future parity checks compare the two.
   - The owner chose the original 80/20 cross-asset shadow as the scope. A shadow is a paper-only copy that places no orders.
   - The owner chose a three-month review of how the system runs (mechanics), followed by a twelve-month review of performance.
   - This sets no start date, review date or performance threshold. See the [readiness review](../../research/paper-system/observation-readiness/2026-11-02-paper-freeze-readiness.md).
3. [ ] Planned: settle the session-by-session reconciliation
   - The [proposal](../../research/paper-system/observation-readiness/2026-11-02-paper-freeze-readiness.md#proposed-session-by-session-reconciliation) keeps three cases apart: evidence that is missing, exits that a recorded check blocked, and orders whose fills are unresolved.
   - Four questions are open:
      - Which rule governs the reconciliation?
      - What starts a clean window, and what resets it?
      - What evidence is saved each day?
      - How are future decision inputs and outcomes preserved?
   - A calendar date alone does not show readiness.
4. [ ] Waiting: the owner is weighing whether to replace the paper account instead of sending the broker question
   - A draft question to the broker about the frozen holding is [held, not sent](../../research/paper-system/observation-readiness/2026-11-11-avb-broker-inquiry-draft.md).
5. [x] Done, 2026-11-12: the owner approved the exits-only halt policy
   - While a loss halt (a rule-triggered stop to trading) is on, the trader may still sell eligible holdings that have no unresolved order. It places no buys.
   - The code is on `main`. It takes effect only after a deploy and a restart, and each is a separate owner decision.
   - See the [design note](../../research/paper-system/observation-readiness/2026-11-11-unresolved-order-exit-design.md).

### Engineering follow-ups

6. [ ] Planned: run a persist test on a disposable database
   - The paper trader's writers ([persist.py](../../src/ggTrader/paper/persist.py)) have a real-database test, [test_persist_real_db.py](../../tests/paper/test_persist_real_db.py), with a fixture in the repository ([persist_scratch_db.py](../../tests/paper/persist_scratch_db.py)).
   - The fixture is inert: the test skips unless `GGT_SCRATCH_DB_ADMIN_URL` is set.
   - It is not safe to use with a superuser connection. Run it only on a throwaway cluster, with a dedicated role that can create databases and is not a superuser.
   - See the [changelog entry](../changelog.md#2026-11-20-the-real-database-persist-test-fixture-is-merged-inert-and-flagged) and the [refactor completion plan](../superpowers/plans/2026-11-20-refactor-completion-ii.md).
7. [ ] Planned: review the whole-job test broker before any of it is wired in
   - The broker ([whole_job_broker.py](../../scripts/whole_job_broker.py)) is a candidate for guarding test runs.
   - It is not installed, and it still needs its independent security review.
   - Its trust model is in the [whole-job README](../../deploy/whole_job/README.md).
8. [ ] Planned: fix three small code defects
   - [a23_rebalance.py](../../src/ggTrader/lab/a23_rebalance.py) checks a tax lot's date before it normalizes that date to midnight.
   - [membership_weekly.py](../../src/ggTrader/data/membership_weekly.py) has a bare `except Exception` around the lookup of the earlier attested date. It hides failures silently.
   - [run_with.py](../../tests/paper/equivalence/run_with.py) patches a method that no longer exists. The line cannot run.

## Restart

Status: Waiting

The paper trader is stopped. Restarting it is the owner's decision. Deploying new code to the live container is a separate owner decision. One does not imply the other. This plan does not recommend either.

1. [ ] Waiting: the owner decides about the restart
   - See [next steps](../next_steps.md) for the decisions and what each needs.
2. [ ] Waiting: the owner decides about deploying new code
   - The path is in the [architecture guide](../architecture.md) and the [CLI reference](../cli_reference.md).
3. [ ] Planned: make a clean-start decision and compare a dry run before a restart with orders
   - Before any restart that lets the trader place orders, write down a clean-start decision. It says what starts the clean window and how the frozen holding was resolved.
   - Then run the trader in dry-run mode, which records what it would do and sends no orders, and compare those records with the backtest.
   - Do not restart with orders enabled until both are done.

Which paper account to use is also the owner's call, and next steps names it in general words only.
