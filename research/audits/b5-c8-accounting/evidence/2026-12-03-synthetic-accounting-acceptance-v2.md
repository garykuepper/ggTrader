# Synthetic accounting acceptance record v2

The specified v10 synthetic fixtures matched their hand calculations through the same
owned journal entry points, `create`, `transact` and `read`. Task 2 remains Running.
The [v1 record](2026-12-03-synthetic-accounting-acceptance-v1.md) preserves the earlier
fixtures, their chronology and open acceptance gates. This update is self-reviewed.

All cases below pin 2024-11-01 through 2025-12-31. The new
[terminal-loss calculations](2026-12-03-terminal-loss-hand-cases.md) were committed at
`716a03cb` before tests ran. The tested implementation is
`fe1c976dc53b048800cf82911734d6e9b2b0f3c2`. The existing wash, funding and mixed-term
insolvency cases reuse the prospective inputs described in v1. Terminal-loss netting and
the combined wash/funding case were checked in separate journals.

| Case | Observed v10 outcome |
| --- | --- |
| January receipt and same-day sale, followed by terminal netting | Paid $2.40 for 2024. The $50 short-term gain, $10 short-term loss and $10 long-term loss produced $7.20 in 2025 tax. Final cash was $230.40, cumulative paid tax $9.60 and remaining basis $0. |
| Purchase exactly 30 days before terminal losses | Rejected liquidation. Prior journal bytes, expected head, $7.60 cash, $250 basis and $2.40 paid for 2024 were preserved. Manifest v9 separately rejected the terminal losses without the recent purchase. |
| Insolvent terminal liquidation | Rejected zero-price liquidation and preserved the prior journal and head. The solvent retry retained both lot terms, paid $55.50 for 2025 and left $402.10 cash, $57.90 total paid tax and $0 basis. |
| Pre-window wash, funded close and terminal settlement | The $18 net funding attempt preserved the prior journal and head. The successful funding sale yielded $135 and a $35 short-term gain. Final cash was $398.70, total paid tax $36.30 and remaining basis $0. |

The v10 rule allows a terminal loss only at the sealed December 31 close and rejects
a purchase of the loss symbol in the inclusive 30-day lookback. Any recognized terminal
loss has zero disallowance. The raw sale event retains the engine's provisional loss label.
Synthetic inputs assume no replacement purchases elsewhere
or after closing. The guard deliberately rejects some cases that might be eligible after
full examination of purchases and sales. The tests cover current-year gain netting and
assign no terminal value to loss carryforwards. No nonterminal loss policy was extended.

The [raw journals](_terminal_loss_journal_results.json) include the commands, committed
snapshots, expected replay heads and selected rejected attempts. The
[provenance file](../_terminal_loss_journal_results_provenance.json) identifies the exact
tested source bytes by SHA-256. Scratch replay matched all four final snapshots and
both historical v9 fractional snapshots. A separate decimal calculation confirmed
$230.40 final cash and $9.60 total paid tax for the new netting case.

The first red run reached manifest validation and rejected v10. With the version admitted
and no terminal-loss logic, both v10 tests reached liquidation and failed at the old
loss rejection. The v9 check passed. After implementation, the following capped runner
invocation reported **124 passed** under the shared lock with 4 GiB memory and no swap.
The scratch evidence capture used `--basetemp` to retain those journals.

```sh
scripts/run_tests.sh --studies research/audits/b5-c8-accounting/code/tests/test_b5_c8_accounting.py \
  research/paper-system/tax-lots/code/tests/{test_precommitted_full_paths,test_comparison_journal,test_january_ric_path,test_mixed_term_journal,test_wash_funding_journal,test_independent_journal_head,test_journaled_ric_settlement}.py
```

Accounting acceptance and dependent comparisons remain blocked. The original January case
still lacks issuer evidence and its continuation remains unexecuted. Verified data and
coverage, broader loss and dividend handling, a durable independent caller and two vendor
reviews remain outstanding.
