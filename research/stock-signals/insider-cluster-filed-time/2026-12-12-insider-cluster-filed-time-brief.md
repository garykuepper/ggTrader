# Insider cluster buying after the filing becomes public

**Registered rule, December 12, 2026. Status is not scored.**

## Dates and comparison

- eval_start: 2015-01-02
- eval_end: 2024-12-31
- max_leverage: 1.0
- benchmark: SPY bought at the first regular open and sold at the last regular close
- costs: 0.05% fee and 0.05% adverse slippage on each purchase or sale
- family_size: 1

This is backlog entry 1. The window starts at the beginning of the sustained live
Form 4 coverage and ends on the last CRSP date measured in combined release 1.
Both SPY tapes cover every regular session in this window. The dates overlap the
July 2026 study's historical windows. A later return comparison would be a
re-score on seen dates, with new timing and portfolio rules. It would supply no
fresh-date evidence. The earlier result and its unresolved protocol remain in
the record. [Backlog entry](../../candidates/insider-cluster-buying-signal-sec-form-4.md),
[historical verdict](../../VERDICT_REGISTER.md#study-stocks-insider-cluster-buy).

## Registered rule

1. **Purchases.** Use original Form 4 filings. The live table holds purchases of
   securities recorded outside its separate derivatives table. Keep purchase code
   P with acquisition code A, positive shares and price, and both SEC identity
   numbers, called CIKs, for the issuer and reporting insider. Drop a row if its
   trade is dated after its filing, and drop an amendment when the accession
   identifies only a corrected filing. Codes for grants and option exercises
   cannot qualify. P covers open-market and private purchases. The live table
   cannot distinguish them, so use P as the fixed proxy and describe any later
   score as applying to that mixture. Distinct insiders means distinct stored
   reporting-owner CIKs. The loader retains the first reporting owner and
   does not resolve related entities. [SEC Form 4 instructions, §8, printed p. 11](https://www.sec.gov/files/form4.pdf),
   [local evidence review](../../audits/event-timing/2026-10-22-event-evidence-resolution-workbook.md).

2. **Trading plans.** Exclude purchases flagged true for a 10b5-1 plan, a
   prearranged trading schedule. Allow unknown flags because the rule excludes
   plans where the source flags them. A stored false value can mean a missing
   checkbox. The April 1, 2023 checkbox compliance date is copied from the earlier
   audit. For the coverage check, count null flags and false flags from filings
   before that date as unverifiable. This does not prove every earlier checkbox
   was absent or every later one was read correctly.
   [Local checkbox audit](../../audits/event-timing/2026-10-21-event-timing-audit.md#insider-cluster-buying-form-4).

3. **Event and time.** Sort by the SEC's stated acceptance time, then by issuer
   CIK, accession (the filing ID), insider CIK and trade date. Match the exact
   accession across the bulk file, require it in the issuer's original Form 4
   history, and discard conflicting clocks and clocks before the trade day.
   Use Eastern dates for the rule and store filing instants in UTC. Scan each
   issuer separately. At each disclosure, trigger when a third distinct
   insider becomes public and the three trade dates fall within 14 calendar
   days of the earliest trade, inclusive. Use only trades already disclosed. If several windows
   qualify, use the earliest start, then the earliest qualifying trade per prior
   insider. After a trigger, consume that issuer's trade dates through the last
   day of its 14-day window and ignore later disclosures of those dates or
   earlier ones. Use the acceptance of the filing that completed the cluster.
   The third insider to become public can have traded earlier than one or both
   other insiders. The trade date never sets the entry time.
   [SEC bulk-clock audit](../../audits/filing-timestamps/bulk/2026-12-12-filing-timestamps-bulk.md).

4. **Universe and entry.** Use the S&P 500 list in force on the Eastern
   acceptance date, including constituents that later left the index or stopped
   trading. Pin membership vintage `db:4` and its content fingerprint
   `0d1cfd8f45f2fdea430b1edcd081c68ee7a5ed589bfbbb7c7aab289a8069e7c5`.
   Use the filing ticker, normalized like the price loader. Do not substitute
   a different ticker or use the current membership list. Enter at the first
   regular New York Stock Exchange open strictly after acceptance, including
   same-day entry when acceptance precedes the open. Cancel the entry if that
   exact opening price is absent. Acceptance is a proxy for when investors
   could see the filing. SEC publication can follow it. Require a credible
   release-time check for filings received close to the opening bell before
   any score is interpreted as executable.
   [Earlier source amendment](../../audits/event-timing/2026-10-23-insider-acceptance-time-amendment.md),
   [SEC publication timing](https://www.sec.gov/about/webmaster-frequently-asked-questions).

5. **Hold and size.** Buy at most ten positions at once and at most one per
   issuer. Admit by entry open, then acceptance instant and issuer/filing order.
   Skip a signal if the issuer is held or all ten slots are occupied at the
   open. A position sold at that day's close still occupies its slot at the
   open. Give every new position the same initial target, 10% of the account
   value marked at that open before orders and costs. Leave it to drift with
   prices until exit. Transfer the needed funds from SPY. If idle SPY and
   cash are insufficient after charges and tax reserves, skip the entry.
   Keep remaining investable capital in SPY. Sell at the close of the 126th
   trading session, counting the entry session as day one. This gives roughly
   six months for the signal to play out without choosing among holding periods
   after seeing returns. Skip entries whose full scheduled holding period would
   extend past the evaluation end. Apply no leverage.

6. **Price tape and ended stocks.** Use combined release 1 through
   2024-12-31 and use the Yahoo database tape as a coverage comparison. When
   the combined tape marks a held stock as ended with no successor, follow the
   lab rule and exit on its last valid bar. Use `--dead-stock-loss 1.0`, a
   conservative stress assumption of zero recovery on that exit. Actual
   distributions to shareholders can differ. A missing
   planned close for a stock with no ended-series marker blocks a clean score
   until it can be reconciled. Do not pretend that close was tradable.
   [Combined tape and limitations](../../../docs/kaggle_import_runbook.md).

7. **Costs, taxes and pass bar.** Apply the fee and slippage on both sides,
   including SPY. Use the repo's illustrative 37% short-term and 20% long-term
   capital-gains tax rates for both arms. Apply the long-term rate only when a
   purchase was held more than one year. Use separate taxable lot accounting
   for each arm, including annual netting, loss carryforwards and wash-sale
   adjustments, which defer certain losses when the same security is bought back.
   Include distributions once, using the same tax methods for both arms, and
   verify the price basis and cash distributions before running the tax ledger.
   Close both accounts on the final session and deduct remaining tax. The rule
   passes this historical comparison only if its compounded annual growth
   after costs and taxes exceeds SPY's by at least **0.50 percentage points**
   on the same dates. That is half a dollar more per year per hundred dollars
   at the annual growth rate, a minimum chosen to give a small stock sleeve a
   meaningful hurdle.
   [Tax-lot accounting](../../../src/ggTrader/lab/research_tax_lots_v1.py),
   [illustrative tax settings](../../allocation/b5-volatility-overlay/_b5_volatility_overlay_results.json).

## Owner-approved price and accounting amendment, 2026-12-13

The owner approved this amendment on December 13, 2026 before any score. The
single authorized comparison remains a re-score on dates the July 2026 study
saw. The filing signal, membership pin, order timing, position size and limit,
hold length, use of SPY, dates, trading costs and capital-gain rates follow the
original registration above.

1. Use combined release 1 and its documented source fields to verify as-traded
   opens and closes, meaning prices on the share basis investors traded at the
   time, and explicit cash distributions for insider stocks. Include stocks
   that later stopped trading. On Yahoo-only dates after the CRSP end guard,
   reconstruct as-traded prices from adjusted bars only where the explicit
   distribution record supports it. The original evaluation window still ends
   at the CRSP cutoff. Cancel any entry without a verified price at its exact
   scheduled open. Measure exact open, close and distribution coverage for the
   146 possible entries from the frozen coverage check. If the verified inputs
   are too sparse to test the registered rule faithfully, stop before scoring
   and preserve the measured coverage. The last valid bar and zero-recovery
   assumption for an ended stock without a successor remain in force.
2. Rebuild SPY's as-traded prices from the dividend-adjusted Yahoo bars and the
   retained State Street distribution workbook. Verify the absence of splits
   during the window and reconcile rebuilt closes to independent as-traded
   closes from the saved A23 prices or raw SPY closes in the combined source.
   If the reconciliation fails, stop before scoring and report the difference.
3. Credit each explicit cash distribution once and use a 20% rate for every
   distribution in both arms, treating it as qualified dividend income. This
   is an illustrative assumption. The issuers' actual tax classifications
   have not been verified.

### Direct Yahoo stock input check, 2026-12-13

The research lead specified a direct Yahoo check under the approved price
and accounting amendment before viewing any direct Yahoo result. For the
tickers in the 146 possible entries, retain the daily OHLC, adjusted close
and action observations from yfinance with `auto_adjust=False`, from
2014-12-01 through 2025-06-30 inclusive. Preserve a dated source manifest
and checksums. Stop provider requests on HTTP 401, 403 or 429 or another
access block. Use the existing combined release for the linked raw CRSP
closing checks and ended-stock evidence.

Check the linked raw closing prices on both the entry and exit dates to
within 1%. Reconcile the provider's adjusted-to-unadjusted price ratio with
its dated cash distributions and split records. Verify the as-traded
price units, including undoing any split restatement before execution, and
apply splitting of shares to holdings on the effective date. Verify the
exact entry open and the applicable exit close. Cancel an entry with a
missing exact open, and use the registered last-valid-bar and zero-recovery
assumption for an ended stock without a successor where its final bar can
be verified.

**Stop before scoring if fewer than 120 of the 146 possible entries have
both a verified as-traded open and a verified exit close.** The source
check, threshold and comparison window are fixed. The registered filing
signal, order rules and approved 20% cash-distribution tax assumption
continue to govern both arms.

### Standard yfinance client check, 2026-12-14

The owner requested the standard yfinance client after the custom HTTP
session hit a rate limit during setup. Use the session selected by the
locked yfinance release, with fresh in-memory setup data. The capture
observes provider responses and stops on the first access refusal. The
dates, price verification and 120-entry scoring threshold above still apply.

## Owner-approved GE–Wabtec accounting amendment, 2026-12-15

The owner approved these three rules on December 15, 2026, before any score.
They apply only to a held General Electric (GE) position on the Wabtec (WAB)
spin-off of February 25, 2019, which is the one holding the accounting check
still blocks. The registered signal, dates, costs and every other rule are
unchanged. Equiniti, the exchange agent, had not been shown to reply when the
rules were approved, so rule 3 is a modeled assumption until a dated notice or
broker statement replaces it.

1. **Holding rule.** Whole Wabtec shares received stay with the GE position
   and are sold at the same close as GE, with the registered fee and
   slippage. They use no position slot and add no second entry.
2. **Tax rule.** The reporting value of $78.06 per Wabtec share is dividend
   income taxed at the same 20% as every other dividend. The shares bring no
   cash, so the tax is paid from other account money. The Wabtec lot starts
   at $78.06 per share with its own acquisition date.
3. **Fractional cash rule.** The fraction of a Wabtec share left over after
   whole shares is paid in cash on March 1, 2019 at $72.77 per Wabtec share.
   This is a modeled assumption taken from a public brokerage statement
   account; the report labels it as such. The fraction is valued at $78.06
   when received, so the cash creates a short-term gain or loss. If Equiniti
   or a broker statement later gives the real rate and date, a rerun is a
   new amendment and the earlier result stays on record.
