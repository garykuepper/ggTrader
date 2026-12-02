# B3. Bond ETF stale-NAV/fair-value dislocations

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b3-bond-etf-stale-navfair-value-dislocations).

## Details

- Prior draft: Item 7, Tier 2, "High" confidence. It proposed buying the raw discount.
  - A gap in the reasoning led to a lower assessment of that rule and a proposed redesign.
- Mechanism: The original rule buys bond ETFs at a discount to their reported net asset value (NAV), especially high-yield ETFs.
- Sources: Fulkerson, Jordan & Riley, "Predictability in Bond ETF Returns," Journal of Fixed Income 23(3) (2013), published in the Winter 2014 issue.
  - The DOI and working-paper date are 2013. The print issue is Winter 2014, a minor but real correction to the original date.
- Result as recorded: confirms large
  historical return differences, ~0.96%/month long-short alpha in-sample.
- Sources: Karmaziene & Terrada, "Fast ETFs, Slow Bonds," Finance Research Letters 90 (2026), verified.
- Result as recorded: rising yields widen discounts primarily in
  high-yield ETFs; ETF prices react quickly while NAVs lag because
  underlying bonds trade infrequently; discounts subsequently disappear.
- Gap in the original logic: A disappearing discount does not necessarily mean the ETF price rose.
  - The ETF price may not rise at all if it already reflects the news. The stale NAV can fall toward it.
  - The mechanism as described does not directly support a rule that buys a raw discount on the assumption that the ETF price will rise.
- Proposed rule: Estimate an independent fair-value NAV from recent bond trades, Treasury moves, credit-index moves and what the ETF price already reflects.
  - Trade the gap between the ETF's price and estimated fair value at the same time. Do not use the raw premium or discount to the official NAV, which may be stale.
  - Before relying on the trade, measure the subsequent ETF-price return and subsequent change in reported NAV separately. Measure how much each contributes to the narrowing of the gap.
  - Also measure the bid-ask spread, the gap between prices to buy and sell, and shorting costs.
- Data requirements: Issuers and ETF portals often make live premium and discount data free.
  - The main difficulty is assembling a long, clean historical series.
  - The fair-value rule also needs data on bond trades, Treasuries and credit indexes.
- How it differs from what's already been tried: The idea depends on how fixed-income ETFs and their bonds trade.
- Evidence status: Both papers are peer-reviewed.
- Rule correspondence: The literature supports the mechanism only. The raw-discount rule was downgraded and the redesigned rule that uses fair value is pending.
- Implementation class: Professional. Fair-value estimation is difficult.
- Validation stage: Literature only.

## Original status

Status: untriaged; build the fair-value-residual version, not the raw
discount rule.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: low
- Disposition: needs investigation
- Next action: Identify a free point-in-time source for historical bond trades and independent fund fair values.

**Priority rationale.** Proposed rule depends on difficult independent valuation and may be explained by stale reported fund value rather than an executable ETF return.

**1. Purpose (fact):** Trade gaps between ETF price and independently estimated holdings value; separately measure ETF price and reported net asset value (NAV) contributions to convergence. [B3 detail, Proposed rule](../candidates/bond-etf-stale-nav-fair-value-dislocations.md#details).

**2. Evidence (recorded claim):** Fulkerson et al. report about 0.96% monthly long-short alpha in-sample, not validated after-tax performance; Karmaziene and Terrada describe stale bond NAV and ETF discounts. A closing gap may result from NAV falling. The card calls local status literature only; search for related tests. [B3 detail, Gap in original logic](../candidates/bond-etf-stale-nav-fair-value-dislocations.md#details).

**3. Change (inference):** The stale-NAV flaw weakens the original raw-discount rationale but does not overturn an existing result; independent fair-value rule is a new hypothesis.

**4. Feasibility (unknown):** Free historical bond trades, holdings, credit indexes, publication times, valuation accuracy, ETF delistings, spreads, short availability/borrow, taxes and after-tax return vs SPY are unverified; inspect free sources and their point-in-time records. Underlying default and fund closure treatment also require definition.

**5. Windows (unknown):** Paper and local test endpoints not in card; inspect papers and ledger before designating a fresh sample.

**6. Open:** Specify estimation model without circular use of ETF price, entry/exit, financing, shorts and attribution. Data investigation precedes any test proposal.
