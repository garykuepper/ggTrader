# Prospective terminal-loss hand cases

Evaluation starts 2024-11-01 and ends 2025-12-31. Use synthetic inputs and the owned
comparison journal. The rates are 24% for ordinary income and short-term gains and 15%
for long-term gains. Starting cash is zero. Opening history begins on October 1, 2024
with a $100-basis X share acquired and purchased on June 1, 2024 and a $100-basis
Y share acquired and purchased on January 2, 2023. Opening replay has no fills.

Register the synthetic X regulated investment company distribution on December 2.
Close 2024 on December 31 at $0. Observe and receive $10 on January 2, 2025 and pay
the $2.40 revision of 2024 tax, leaving $7.60. Sell X that day at $150 for a $50
short-term gain. Buy one Y
at $100 the same day. Cash is $57.60 and remaining basis is $200.

At terminal liquidation on December 31, 2025, sell both Y shares at the synthetic $90
raw mark, with no cost and no purchases of Y within the preceding 30 days. This synthetic
account ceases all purchases at liquidation and assumes no replacement activity elsewhere.
Recognize one $10 short-term loss and one $10 long-term loss. The $40 net short-term
gain absorbs the $10 net long-term loss, leaving $30 taxable at 24%, or $7.20 for 2025.
Final cash is $57.60 + $180 − $7.20 = $230.40, with $9.60 tax paid overall and zero basis.
The previous manifest version should still reject the same close.

For a conservative rejection case, buy one more Y share for $50 on December 1,
exactly 30 days before closing. Cash is $7.60 and basis is $250. The $90 mark
still gives a loss on each older Y lot. Reject that terminal command because of the
recent Y purchase. The committed bytes, head, assessment of $2.40 for 2024, total
paid of $2.40, cash of $7.60 and basis of $250 must survive. The original January
example still lacks its issuer facts and is unrelated to these synthetic assertions.
