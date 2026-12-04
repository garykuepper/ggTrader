# Synthetic journal wash and funding hand cases

## Precommitted inputs and expected results

Use November 1, 2024 through December 31, 2025, with a synthetic 24% short-term
and ordinary income rate and 15% long-term rate. Begin October 1 with $80 cash,
one X share bought January 2, 2024 for $100 and one Y share bought June 1, 2024
for $100. Buy one X for $80 on October 20 before the window.

1. On November 5 sell the higher-basis X for $70. The October replacement absorbs
   the $30 loss, so cash is $70 and remaining basis is $210 including Y.
   The adjustment references both X lots and the sale.
2. Register one nonqualified X dividend on December 2 with $10 due January 2.
   Earn $100 interest and buy Z for $170 on December 3, leaving zero cash.
3. Assess 2024 on December 31. The fully disallowed X loss contributes zero and
   interest produces $24 tax. Sell Y January 1 for $150 less 10% cost, yielding
   $135 proceeds, $100 basis and $35 short-term gain in 2025. Pay $24 that day,
   leaving $111 cash and $280 basis. A $20 quoted price produces only $18 in
   proceeds and fails funding. The accepted head and bytes must survive the
   failure. A funding command dated January 2 must fail because its payment falls
   on the dividend receipt date.
4. Receive $10 on January 2, revise 2024 tax by $2.40 and pay the revision.
   Cash is $118.60 and the 2024 tax is $26.40.
5. Sell X for $120 and Z for $170 on December 31, 2025. Adjusted X basis is
   $110, so the long-term gain is $10. Z has zero gain. The $35 short-term
   Y gain and $10 long-term X gain create $9.90 tax in 2025. Final cash is
   $398.70, paid tax is $36.30, and basis is zero.

If only half an X share was bought in October, the November sale leaves half its
loss unaccounted for by that date. The new version must reject that sale and
preserve the journal and head. An unknown manifest version must be rejected.
Version 7 must continue rejecting the wash scenario and opening a version 8
journal with the pinned version 7 reader must fail without changing its bytes.
