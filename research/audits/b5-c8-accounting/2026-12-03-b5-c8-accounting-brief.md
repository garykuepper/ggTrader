# Brief: B5 C8 accounting synthetic audit

**Status:** Research audit; not a strategy registration. Written 2026-12-03.

## 0. Registered parameters

- eval_start: 2023-01-01
- eval_end: 2025-12-31
- max_leverage: 1.0
- benchmark: SPY not applicable; synthetic accounting examples only
- costs: 0 bps per side in synthetic examples
- family_size: 1
- seed: none

## 1. Question and method

Can the existing tax-lot book support a complete allocation comparison? Exercise only synthetic
transactions, not investment returns. The dates cover the examples, not a performance window.

## 2. Hand calculations and event order

The calculations were recorded with the audit; a prior commit before execution was not established.
All examples assume 24% short-term/ordinary and 15% long-term/qualified rates, no fees,
no outside transactions, fractional shares and no immediate loss refund. A holding is long term
only after its one-year anniversary. Cash listed is after operations explicitly stated.

1. Start $1,000; buy 10 X at $100 on 2023-01-01; sell 2 at $150 on 2025-01-02; credit $1
   qualified dividend per remaining share on 2025-01-02; then assess 2024 on 2025-01-02
   and 2025 on 2025-12-31. 2024 tax $0, 2025 tax $16.20; cash $308,
   remaining basis $800.
2. Start $1,300; buy 10 X at $50 on 2023-01-01, then 10 at $80 on 2024-12-01; sell 5
   at $100 on 2025-01-02. Highest-basis-first (HIFO) selects $80: short-term gain $100,
   assessed on 2025-12-31: tax $24, cash $500, remaining basis $900.
3. Start $1,400; buy 10 X at $100 on 2024-01-01 and 5 at $80 on 2024-12-02; sell
   10 at $70 on 2025-01-01. The case window starts 2025-01-01, so the 2024-12-02
   purchase is pre-window. Assess 2025 on 2025-12-31. Half the $300 short-term loss is deferred into the five
   replacement shares bought exactly 30 days earlier. Remaining basis $550, cash $700,
   recognized short-term loss $150 and tax $0, assuming no later replacement.
4. Start $1,000; buy 10 X at $100 on 2024-01-01, sell 5 at $200 on 2024-12-31:
   short-term gain $500, assessed 2024-12-31 at $120. Buy 10 Y at $100 on 2025-01-01, sell 0.6 X at $200
   on 2025-04-15 and pay the $120: cash $0, remaining basis $1,440; the $60 long-term
   funding gain incurs $9 of 2025 tax, assessed 2025-12-31 and unpaid.
5. Start $1,000; buy 10 X at $100 on 2024-01-01; sell all at $200 on 2024-12-31,
   assess 2024 on 2024-12-31 at $240; buy 20 Y at $100 on 2025-01-01. A 2025-01-02 payment of $240 must fail
   without changing zero cash, $2,000 remaining basis or $240 unpaid tax. If terminal
   liquidation is then attempted on 2025-01-02 at $1 per Y, the sale executes before the
   payment fails: this separate branch sells Y, assesses 2025, then attempts payment; cash is $20, no shares remain and $240 is unpaid.
6. Start $1,300; buy 10 X at $50 on 2023-01-01 and 10 at $80 on 2024-12-01;
   on 2025-01-02 estimate value, sell both lots at $100, assess 2025 tax of $123, then pay it. Long-term tax $75 plus short-term tax $48 leaves
   $1,877 cash and zero basis. Marked liquidation value and actual cash match here.

## 3. Decision and limits

Require all examples to agree, but never accept a complete comparison path without an opening-lot
and pre-window history contract and a dated tax-funding and insolvency policy. Inputs are constructed
from historical synthetic buys, not an opening-lot interface. No production, broker or database
access is authorized. The source under test is pinned by Git commit and file hash in the record.
