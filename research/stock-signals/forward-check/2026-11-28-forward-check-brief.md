<!--
TEMPLATE NOTES (delete before registering the brief):
- scripts/study.py new copies this file into a new study folder and fills the placeholders.
- The skeleton follows the October 2026 briefs (century leverage, static leverage, cross-asset
  sleeve): a fixed question, frozen data, a fixed model, the accounting, the output plan and the
  decision rule are all written down BEFORE anything is computed.
- Section 0 is read by the checker. Keep its seven "key: value" lines, one per line. The values
  filled in are checker placeholders (the dates are past dates and the family size is not a real
  count; leverage 1.0 and SPY as the benchmark are the project defaults). Replace the placeholders
  at registration, and say why in section 4.
- Anything computed after registration that changes a number here needs a new dated brief or a
  dated amendment, never a silent edit.
-->

# Brief: Forward Check

**Status:** DRAFT. Not registered: nothing below is fixed until the owner approves this brief.
**Note (2026-11-29):** the dates and family size shown in section 0 are placeholders kept so the study checker accepts this unregistered draft. The dates are in the past and the family size is not a real count. Choose both evaluation dates (in the future) and count every rule and variant at registration.
**Scope (2026-11-30):** this draft applies only to survivors of choices 1 to 4 in the 2026-11-26 agenda. Any other surviving rule starts from the blank registration form in this folder.
**Study:** stock-signals/forward-check (kind: screen), written 2026-11-28.
**Decision fed:** TODO: name the one decision this study informs, and who makes it.

## 0. Registered parameters

These lines are checked by the study tool. Every cited figure in the report must use these
values or say which line it departs from.

- eval_start: 2021-01-31
- eval_end: 2026-04-30
- max_leverage: 1.0
- benchmark: SPY buy-and-hold, same window and same costs
- costs: 5 bps per side fees plus 5 bps per side slippage (confirm against the lab config)
- family_size: 1
- seed: none (state a fixed seed here if any step is random)

## 1. Question and fixed arms

TODO: one sentence for the question. Then list every arm (variant) that will be run. The family size above is the count of every arm and variant considered, including any that
are dropped before running.

## 2. Data and freeze before calculation

TODO: the exact data (tape file and its hash, or the free source and download date), the
universe rule (point in time, no survivorship), and the date the inputs are frozen. Inputs that
cannot be frozen need a stated reason.

## 3. Registered model

TODO: the signal or allocation rule with every parameter fixed. Define each term. Say which
lookahead guard applies (signals use data through the prior close only).

## 4. Portfolio and accounting

TODO: sizing, leverage cap, rebalance rule, costs and, for a taxable account, the tax treatment.
Explain any departure from the defaults in section 0.

## 5. Frozen output plan

TODO: the tables and charts the report will contain, the results JSON it will write, and the
metrics reported for the study and for SPY on the same window (CAGR, Sharpe, maximum drawdown,
and the share of required checks passed).

## 6. Pre-registered decision rule

TODO: the bar, written as numbers, that turns the result into a plain statement of whether the
rule beat SPY after costs and taxes. A result that did not beat SPY is a successful outcome of a
well-run study. State what a missed bar means and what it does not.

## 7. Calls for the owner to check and execution boundary

TODO: the judgment calls the owner should confirm before the run. State what this task may
touch: new study code only, no engine, no paper-trading code, no database writes.
