# Data source verification brief

The study is an open audit under placement rule 3. Its verdicts inform the owner's decisions about which data can support research and which data need fixes or a separate load plan.

## 0. Registered parameters

These are required by the study checker. The audit measures sources and runs no strategy tests, so the portfolio parameters do not apply.

- eval_start: 2021-01-31
- eval_end: 2026-04-30
- max_leverage: 1.0
- benchmark: SPY buy-and-hold
- costs: 5 bps per side fees plus 5 bps per side slippage
- family_size: 1
- seed: none

## 1. Question and phases

Which data sources ggTrader holds or is considering are usable now, usable with a fix, or dead, and which candidates can they unblock?

1. **Source inventory.** List each source, what it covers, how it identifies securities, and which field records when its values became public.
2. **Held data checks.** Remeasure coverage and check when the values in each held source first became usable.
3. **Download and profile the partial leads.** Retrieve the files where available, fingerprint them with SHA-256, and measure their fields, coverage, duplicates and gaps.
4. **Retry the unverified and blocked leads.** Make bounded attempts to locate and retrieve the data, and record the outcomes.
5. **Cross-checks.** Compare values with independent sources where available and check what information was public on sampled dates.
6. **Verdicts and unblock list.** Publish one verdict and the affected research candidates per source. Include any fix, the earliest usable date and a proposed load order where applicable.

## 2. Evidence and execution

Write one dated report per phase with the underlying JSON or CSV beside it. Record measured counts, date ranges, and the evidence for each verdict. The [design](../../../docs/superpowers/specs/2026-12-10-data-source-verification-design.md) gives the gate for each phase.

Check free space before downloading into a new dated folder under `/media/thesix/ggTrader-data/`. Record a manifest row for every download and a SHA-256 fingerprint for each completed file. Leave held files and the database untouched. Respect login, payment, CAPTCHA and HTTP access blocks.
