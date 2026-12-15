# Insider cash checks complete, GE–Wabtec accounting still blocked

The evidence-only rerun cleared **119 of 120 price-verified holdings**
for `--eval-start 2015-01-02 --eval-end 2024-12-31`. All **213 stock cash
payments** have verified ex-dates, payable dates and amounts, and issuer
records cover all **13 holdings with no payments**. The GE spin-off is
the sole remaining accounting failure. There were **zero scoring runs**.

| Registered check | Initial preflight | Follow-up |
|---|---:|---:|
| Price pairs verified out of 146 possible entries | 120 | 120 |
| Verified cash observations out of 213 | 62 | 213 |
| Fully checked holdings out of 120 | 30 | 119 |
| Verified opens with unresolved exits | 0 | 0 |
| Portfolio scores | 0 | 0 |

The 26 entries without verified opens remain cancelled under the
registered rule. SPY passed with 40 distributions and 2,515 independent
closing prices within one cent. The largest difference was $0.0044.
[Initial accounting preflight](2026-12-15-insider-accounting-preflight.md).

## Cash evidence

Alpaca's market-data corporate-action feed supplied 65 of the missing
records. Twelve filtered requests retained 1,915 records. Only records
with the declared payable date were used for cash timing. The first
pagination probe returned symbols outside its filters and was excluded.
Tiingo refused the dividend endpoint request with HTTP 403. The request
was stopped there. No trading endpoint was used.
[Alpaca corporate-actions reference](https://docs.alpaca.markets/us/reference/corporateactions-1).

Marilux's public dividend history tables supplied 48 payments. Dated
public records supplied the remaining 38. The evidence joins the
observations within each holding's exact dates and reconciles the
nominal amount against the archived amount as reported, adjusted for
later share changes or rounded where applicable. Coty identifies its
March and June 2017 payments as returns of capital. The registered
comparison uses the owner-approved illustrative 20% rate for every
cash distribution.
[Marilux stock data documentation](https://marilux.dev/en/docs/stocks),
[Coty investor FAQ, question 8](https://investors.coty.com/investor-resources/investor-faqs/default.aspx).

## GE–Wabtec decision before scoring

The remaining GE holding ran November 15, 2018 through May 20, 2019.
GE distributed **0.005371 Wabtec shares per GE share**. The declared
taxable value and starting basis were **$78.06 per Wabtec share**, and
GE's basis stayed the same. Wabtec prices are verified for all 59
sessions through the GE exit. A position carried through May 9 would
earn **$0.12 per share** payable May 24, after the GE exit.
[GE completion filing](https://www.sec.gov/Archives/edgar/data/40545/000120677419000569/ge3551581-ex991.htm),
[Wabtec distribution accounting and quote checks](2026-12-15-ge-wabtec-followup.md).

The share-sale timing and how received shares count toward position
limits need a rule. The exchange agent was to sell pooled fractional
shares within five business days and remit net proceeds. The actual
net proceeds per fractional share and the cash availability date
remain unverified. Obtain transfer-agent evidence or register explicit
settlement assumptions, along with the tax treatment of the stock
distribution, before changing the score book and rerunning the gate.
The existing 20% cash assumption alone supplies no treatment for a
distribution in shares. The scorer requires all price-verified holdings
to clear the accounting check.
[Wabtec prospectus, pp. 85 and 91–92](https://www.sec.gov/Archives/edgar/data/943452/000114036119003057/s002443x16_424b3.htm).

## Evidence and reproduction

The rerun bound clean revision `75fabf01d4cd5e6db86ef847f83c289a36539a43`
with `--preflight-only`, membership `db:4`, release `1`,
`--dead-stock-loss 1.0`, the original State Street workbook and both
evaluation dates above. The action bundle validated, and the command
returned 1 because one holding failed accounting. Each source, exact
payment and exclusion is named in the raw evidence. The lead rederived
the record counts, checked overlaps between sources, rehashed all 73
source files and reproduced the amounts and dates in the 22 retained
public tables. One Codex delegate checked the Wabtec sources. All 90
targeted tests, Ruff and the study layout check passed. The report and
cash reconciliation were self-reviewed. The full suite was outside
this evidence-only follow-up.

The raw evidence, source manifests, bundle builder and a copy of this
report are together under
`/media/thesix/ggTrader-data/insider-cash-accounting-followup-2026-12-15/`.
Vendor extracts are kept in the local research archive under their
source terms. [Marilux data terms](https://marilux.dev/en/terms).

| File | SHA-256 |
|---|---|
| `stock_accounting_preflight_followup.json` | `c451e9cf2efc0ee079c93ff723c2757154b4a72dc4125c2d2dc84e1560ef9724` |
| `stock_accounting_actions_followup.json` | `4f641a4720fd30eda93f56f3379d1a2f1d195b44fccfa1331181076e67e2a390` |
| `alpaca-cash-batches.json` | `985db602486fdefe90b62512ecc2db3e072514bcf54b6b04a66b1b331043b3ed` |
| `marilux-cash-manifest.json` | `ea0a03a72c552496b8185070ed4319ca8446f13fbb804a58a32487e492d6712b` |
| `public-cash-evidence.json` | `4a37aee099c0b3e12c6e756275f73844859caaa271674d799ebf37b470608adb` |
| `build_bundle.py` | `bf54f5b7f273526653eb49a6e60101cecdbdbfccb818d537e8b4c0ecbbc4e8f8` |
