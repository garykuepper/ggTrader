# Prospective synthetic RIC qualification cases

These are hand calculations committed before the corresponding tests and implementation, not
results or acceptance. They use the flat synthetic rates 24% ordinary and 15% qualified; no fees,
losses, prior tax history, hedges, diminished-risk days, stock loans, related payments, transfers,
splits or amendments are present. All evidence and complete histories are caller assertions.

The event is a common-share RIC dividend, declared 2024-11-15, ex-date 2024-12-02,
record date 2024-12-03, paid 2025-01-10, $5 per original share. The issuer's ordinary
dividend eligible fraction is 50%, first available 2025-02-01, and does not itself establish
shareholder qualification. Receipt evidence is also available 2025-02-01. The holding window
is 2024-10-03 through 2025-01-31 inclusive; exclude acquisition day, include disposition day.
Publication 550 (2025), *Dividends received in January*, *Qualified Dividends* and *Holding
period*, https://www.irs.gov/publications/p550, describes these rules and diminished-risk limits.

The opening cash is $12, no lots; buy four X shares at $3 on 2024-11-02. Register all four
on ex-date. Close 2024 with zero payment on 2025-01-01, then sell one X at $3 that day (60
days from November 3 through January 1); sell one at $3 on January 2 (61 days). The remaining
two are held through the window. After those sales cash is $6, remaining basis $6 and realized
gain zero. Three of the four original shares satisfy the holding period. Gross receipt is $20;
qualified income is 3 × $5 × 50% = $7.50, ordinary income is $12.50. Revised 2024 tax is
$7.50 × .15 + $12.50 × .24 = $4.125; after payment cash is $21.875, basis $6. Evidence and
revision cannot be used before February 1; the payment is February 2. Subsequent transactions
inside the unobserved interval are disallowed in this narrow model.

Boundary checks: an acquisition 2024-10-02 and disposition 2024-12-01 intersect the window
for 60 days; disposition 2024-12-02 gives 61. Holding a lot to 2025-01-31 includes that last
day, while 2024-10-02 acquisition itself is outside the window. Any unclassified, late or
unavailable issuer information, unproven no-hedge assertion, incomplete prior history, refund,
earlier amendment, conflicting disposition, or stock without a definite acquisition date must
be rejected rather than classified by inference. Existing v4 journal bytes and replay must remain
unchanged. These examples are hypothetical and do not establish source completeness.

Additional prospective case: buy one share on 2024-10-02 and one on 2024-10-03, both
held on the December 2 ex-date and both sold on that date after registration. The October 2
share is held in the window October 3 through December 2 inclusive, 61 days; the October 3
share counts October 4 through December 2, 60 days. At $5 per share and a 50% issuer-eligible
fraction, qualified income is $2.50, ordinary income $7.50, tax $.375 + $1.80 = $2.175.
Sales at cost create no gain. This also checks that the acquisition date is excluded. Separately,
a share bought December 1 and held through January 31 has 61 window days; as of January 30 it
has only 60, so a 50%-eligible $5 dividend remains unresolved until January 31, then has $2.50
qualified and $2.50 ordinary income, tax $.975. These are future synthetic checks.

The delayed issuer evidence must explicitly identify the full payment as an ordinary dividend;
an eligible percentage alone cannot rule out return of capital or other unsupported components.
The no-diminished-risk and complete-history assertions cover the entire window and are made only
at or after its end, not predicted in the opening manifest.
