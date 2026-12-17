# Prompt: Discover New Trading-Strategy Ideas (External Research Only)

**Portable prompt — paste this whole thing into a web-research tool (e.g.
Google Gemini's or Claude's research/web-search feature).** It assumes only
general web-browsing/search ability, nothing else — no code execution, no
file access, no specific tools or plugins. Do not write code, backtest
anything, or assume access to any codebase. Your job is research and
recommendation only; someone else will implement and test whatever you find.

Refresh the context below from the current research record whenever it is
materially out of date — last context refresh 2026-12-17.

---

## Your task

You are a quantitative-strategy research scout. Search broadly across
academic finance research, quantitative-trading blogs and newsletters,
practitioner write-ups, and relevant online communities for **genuinely new
trading-strategy ideas or market anomalies** — the kind of thing a skilled
independent/retail quant could plausibly build and test, not a purely
institutional strategy requiring infrastructure a home-lab setup can't
replicate.

Good sources to draw on (not exhaustive — use your judgment and cite
whatever you actually find, don't limit yourself to this list): academic
papers (SSRN, arXiv's q-fin category, NBER working papers), practitioner
research blogs (e.g. Alpha Architect, Two Sigma's and AQR's public research,
QuantConnect/Quantopian-style community writeups), reputable quant-finance
forums and communities, and recent (last 1-3 years, so it reflects a
still-relevant market regime) coverage of trading anomalies or novel
factor/signal research.

## Context: what's already been tried (don't just resurface these)

The system this feeds is a systematic US-equities research lab; crypto is parked. New work uses data the rule did not see while being chosen, information available on each date, and stocks that later stopped trading. Compare with the S&P 500 fund on identical dates after trading costs and taxes. Paper trading comes first and the owner decides when real money is earned. Previous fixed statistical thresholds and paper stages are retired for new work.

**Historical daily-bar model and benchmark:** A majority-vote ensemble of
five technical indicators (Bollinger Bands, RSI, EMA crossover, MACD
divergence, volume-confirmed Bollinger Bands) buying individual S&P 500
stocks on short-term mean-reversion with a modeled idle-cash sweep into an S&P 500 ETF. Actual paper-path environment settings are unknown.
Earlier backtests suggested an edge, but a strict 2026-10-19 production-replica
audit configured for 2021-01-31–2026-04-30, with paired return dates 2021-02-01–2026-04-29, found the then-configured daily-bar model was historically classified **NO-GO**: compound
annual growth rate (CAGR) before tax of 14.19% versus S&P 500 ETF (SPY) 14.83%, an excess
of −0.64 percentage points per year, and an autocorrelation-adjusted t-statistic
(Newey-West) of −0.69, which did not establish a statistical edge (Sharpe ratio 0.925 versus
SPY 0.903, maximum drawdown −21.44% versus −24.50%). The model halted trading on 83 days; no after-tax replay was run. Live parity was unverified (10 of 32 orders explained), and the older holdout stopped on data artifacts and is non-citable; that tainted model recorded 67 halted days. The root-cause investigation judged the result inconclusive for small effects: whole-account detectability was about 4.2 percentage points a year, conditional on an unmeasured price error. Earlier reports of the
combined book beating or tying the index (including the earlier historical
claim of a 0.80 Sharpe ratio versus 0.78 for SPY) were based on selected backtest parameters rather than production
rules. The stock-picking part on its own, re-run on newer simulation software over
2022-01-31 to 2026-04-29, earned 3.50% a year (Sharpe ratio 0.3905) against 13.02%
(Sharpe 0.7792) for the index over the same dates. Its historical fold checks passed 1 of 17; all 17 used the fallback, and a regime halt applied in folds 5–17, including the sole passing fold 12. The paper-path cash sweep is off by default and its actual environment settings are unknown. Live operations are frozen and
the paper trader and cron stay stopped until the owner says otherwise. During the freeze use dry-run only, leave production paper state untouched, and send no orders to the paper broker; never place live orders. Focus on research and strategy evidence;
the owner explicitly asks that we stop recommending retirement decisions,
including retiring the stock-picking sleeve, and retirement accounts. The
account is taxable only. **These findings do not establish a reliable after-cost and after-tax edge over holding the S&P 500.** The completed
century-long momentum screen using Ken French's academic portfolio data is
**NO-GO** for both large and small companies. Both failed the Holm test, which
adjusts significance for testing two groups, and the required post-publication
return advantage (test A2). No paid data will be bought; Phases 2–5 of that historical plan, including
the after-tax replay, are cancelled. This was an idea-level screen against the
academic market benchmark, not a new SPY-relative or after-tax result.
Any new idea is effectively funded by selling an S&P 500 index holding,
so it must earn more than the index would have on the same days after all taxes
and frictions. Treat any number this scout is given as provisional until it has
passed that kind of scrutiny.

**Allocation evidence.** A23 is the owner’s allocation choice, with funding unverified and no change authorized; A24 was a historical NO-GO as a return improvement. The models used 24% short-term and ordinary-income tax, 15% long-term and qualified-dividend tax, and 1 basis point per trade side. On 2006-06-21–2026-09-29, modeled after-tax CAGR was 10.40% for SPY, 12.00% for static 70/30 SPY/SSO and 11.73% for the timing rider. Drawdowns were −55.34%, −66.39% and −58.04%, respectively. Sharpe was 0.64 for SPY and 0.61 for the static mix. Drawdown and Sharpe use account values after annual tax payments funded from each portfolio and before terminal liquidation. The historical engine could count first-new-year sales and distributions in the prior year's tax calculation. The impact is unmeasured. The static mix's approximately 1.3x exposure exceeds production's 1.0x. The volatility-sizing study still needs verified bill inputs, its price warm-up and accepted accounting. The new SPY/SSO proposal has a 2027-09-30 scoring end and a separate 2028-06-30 accounting cutoff. The bridge and journal passed fictional fixtures. Real capture verification, forward readiness and registration approval remain open. Both studies would report after-tax return and drawdown without a numerical pass bar. The earlier 80% SPY / 20% protection comparison is separate.

**Signal history length.** Over 125 sessions (2026-03-30–2026-09-25), 120 calendar days of signal history produced 4.0% entry, 3.4% exit and 7.0% last-exit mismatches against full history. A 365-day window had zero mismatches in that sample. The code now defaults to 365 days. Actual deployment settings remain unknown.

**Historical data timing:** Many free data files give the observation date while leaving the original release date unknown. The two tested earnings-estimate files are too short for revision research. Five archived financial-conditions releases differ from current values for four observation weeks. For a timing idea, identify the archived release that a user could have accessed by each decision.

**Data and recent studies:** Daily US stock history including companies that later stopped trading is now available from 1968 through 2024, alongside limited monthly company characteristics and partial filings from the SEC, the US Securities and Exchange Commission. The stock history lacks trading volume and the final payout when a stock stops trading; recent free prices do not cover all failed companies. Tests of monthly recent-winner selection, a fresh earlier period, random selections, payment assumptions and company filings are complete. The scoring periods 2000–2004, 2005–2019 and 2020–2024 are spent for those questions; early prices from August 1998 were also used. Earlier decades have prior portfolio studies and other limited uses, so they are not wholly untouched. A frozen SPY price series now covers 1993–1999. The early-decades rule was scored on 1969-02-03–1998-07-31, with a non-investable broad-market stand-in before SPY existed. The registered split found 7 of 18 settings ahead before 1993 and none ahead of SPY after; because tax timing differs, a continuous-account comparison instead found 6 ahead before and 2 after. Under total assumed dead-stock loss and 0.5% cost per side, the monthly rule returned −4.7% a year versus the combined comparator’s 11.5%, with a 94.5% peak-to-trough fall. Actual payouts are unknown. Monthly estimated stock spreads, additional company measures and historical filing indexes have been loaded, but availability timing, spread units and trading capacity still need checking. The additional predictor file carries accounting values into future-labeled months through 2027-11; labels after 2025-12 are unusable until documented. In June 2015 only 88 of 209 measures covered at least half the stocks. An exploratory company-measure screen on 2001-02-01–2023-12-29 found two apparent leads concentrated in 2001–2002. At 0.183% cost per purchase or sale, the slice from 2002-12-31 closing values through 2023-12-29 returned 9.73% a year for SPY, 8.57%–9.44% for low dollar trading volume (0.29–1.16 percentage points less) and 7.29%–9.00% for low stock-specific volatility (0.73–2.44 points less), across assumed dead-stock losses of 0%, 50% and 100%. These are slices of continuing accounts, including final liquidation tax on earlier gains, not standalone backtests. The original scored raw and detail files were lost; a smoke copy survives. No candidate is queued or registered, and no new study is authorized by this context.

**Historical results and tried ideas — don't propose close variants of these
without a genuinely different mechanism:**
- A machine-learning classifier gating which technical-indicator signals to
  trade (proved anti-predictive/worthless across several redesigns).
- Weighting the ensemble's votes by each indicator's historical predictive
  skill, instead of equal-weighting (hurt risk-adjusted return; re-tested
  under the stricter membership rules and still worse).
- Position-sizing by the Kelly criterion or by per-trade "conviction"
  strength, instead of a flat size (both underperformed flat sizing).
- Take-profit / time-based exit rules layered on or replacing the current
  exit logic (worse than the existing rule-based exit).
- Cross-sectional or absolute price momentum ranking on large-cap U.S.
  equities: on a recent replay, 12-month momentum (buying past 12-to-2 month
  winners) showed +4.37 percentage points per year excess compound annual growth
  rate over SPY, but an autocorrelation-adjusted t-statistic (Newey-West) of
  only 0.761 (falling far short of the statistical significance bar of t ≥ 3).
  A dual-momentum variant was identical because its negative-momentum filter
  never triggered. The completed century-long academic-data screen is **NO-GO**:
  both company-size groups failed the Holm significance adjustment and the
  post-publication return test (A2). Since 1994, net excess growth was only
  +0.08 percentage points per year for large companies and +0.20 for small
  companies, below the required +1.0. No paid data will be bought; Phases 2–5
  are cancelled. No after-tax replay was run. Do not re-propose momentum variants.
- Classic stock factors and share issuance on long academic history: value (high
  book-to-market), profitability, low investment, a value-plus-momentum combination, and
  holding large companies that shrink their share count all failed the
  multiple-testing-adjusted significance test and the required post-1994 net return
  advantage (the best, profitability, earned +0.83 percentage points a year against a
  +1.0 bar). Heavy issuers do lag, but that is a short-side effect a long-only account
  cannot use. Do not re-propose these sorts or close variants.
- Pre-FOMC drift on Treasuries (holding Treasury ETFs TLT, IEF, and EDV ahead of
  announcements): a day-clustered event study across 113 Federal Open Market
  Committee (FOMC) meeting dates showed gross t = 2.258, but net t = 0.981
  (fails statistical significance after transaction costs; the earlier
  unclustered reference of 3.619 gross / 1.572 net counted each meeting day
  three times across the three ETFs).
- Eight more published stock-portfolio screens, run over decades of academic data
  against the broad market (not the S&P 500 ETF), all with an assumed 1% annual cost
  and before tax: 52-week highs, consistent earnings growth, high research spending
  relative to market value, monthly reversal, low total variance, a bundled
  accounting-quality score, low accruals and expected investment growth. None passed
  both the significance bar (adjusted t of at least 3) and the post-1994 bar (at least
  +1.0 percentage point a year). The closest, expected investment growth, earned
  +2.63 percentage points a year since 1994 but only t = 2.73 over the full history.
  The research-spending screen was exploratory and had no independent registration. The accounting score and research-spending portfolios looked strong in older decades
  but trailed recently and fell 74% to 79% at their worst month-end. A published
  portfolio is not a list of stocks you can buy: a stock-level version still needs
  verified dated identities, market values and filing-availability times. Do not propose another sort
  of the same large U.S. stocks by a company characteristic without a genuinely new
  mechanism.
- A short-horizon rule on the S&P 500 ETF: buy the last half hour of the trading day
  when the ETF is up at 10:00 a.m. New York time, otherwise stay out. Tested once on
  free one-minute bars from 2016-01-05 to 2026-09-30, excluding two missing-price days, it lost 1.46 basis points a day after costs
  (t = -3.48), lost money even before costs, and about three quarters of the loss
  was trading cost. Six zero-capital-gain legs were accepted after inspection; a strict reading of the protocol would stop as unresolved. Any intraday idea on this ETF has to clear roughly 2 basis points
  per round trip.
- A blunt volatility/VIX-level regime filter that blocks entries outright
  during "risky" markets (did not help in the tested version).
- An overnight-gap mean-reversion signal, and a standalone
  low-idiosyncratic-volatility (defensive/low-vol factor) strategy — both
  underperformed on their own.
- Timing 2x/3x leveraged ETFs (long/inverse rotation, and a simpler
  trend-following-with-volatility-overlay version) — both lost to simply
  buying and holding the same leveraged ETF; leveraged-instrument decay in
  choppy markets is a real, hard-to-time cost.
- **Correlated equity diversification.** Blending several U.S. equity universes trailed the stock core in the historical tests, even with risk-based weights. Other diversification sleeves failed because of shared market exposure, mismatched evaluation dates or weak signals at the available data quality.
- **Prior equity sleeves and the fixed-default book.** Earlier event and stock signals did not establish a reliable incremental sleeve; some results have missing raw data, timing flaws or unmatched windows. A separate filed-time S&P 500 three-insider SEC Form 4 purchase-cluster test on 2015-01-02 to 2024-12-31 (re-score on seen dates, point-in-time index membership, verified as-traded prices and corporate actions, idle cash in SPY, after trading costs and taxable-account taxes) did not beat SPY after costs and taxes, by 2.53 percentage points a year: 7.86% versus 10.39% compound annual growth, -47.0% versus -31.9% worst fall, 0.460 versus 0.666 Sharpe ratio, trailing 10.25% versus 12.03% even before trading costs and taxes (118 entered trades; 295 of 343 clusters carried unverifiable prearranged trading-plan flags). The fixed-default stock-plus-index model also trailed SPY on the dates and pretax assumptions above. These findings do not rule out a small edge from a distinct stock-selection mechanism.
- **Data and history flaws.** Historical results can be distorted by survivors-only universes, event dates used before disclosure, reused ticker symbols and bad price histories. Corrected data do not guarantee a rerun will fail; check availability and identity before drawing a conclusion.
- Holding intermediate Treasuries (e.g. a 7–10 year Treasury ETF) only over
  the last few trading days of each month, a published month-end Treasury
  premium. The effect was genuinely there out of sample. But funding it by
  selling the index holding added nothing, because the stock index earns at
  least as much over the same turn-of-month days. Distinct two-way month-end and averaged-threshold stock-to-bond constructions remain untested; a one-sided single-band threshold and a separate one-sided month-end calendar rule were screened. **General lesson: a calendar or flow premium in
  one asset may simply overlap with a premium the index already collects on
  the same days.** Say which days your idea is invested, and why the index
  wouldn't already earn the same thing then.
- **Tests that cannot tell a small effect from zero.** The historical replica averaged about 85% an
  S&P 500 ETF and 9% individual stocks, so that model could not stray far from the index, and
  its stock part could only detect an excess above about 45 percentage points a
  year. The root-cause audit judged 72 earlier tests insufficient to establish a reliable edge; its classifications do not rescore historical verdicts or rule out an edge of 1 to 4 percentage points a year. No stock-selection test after 1994 reached the gap to doubling the index's total return. Only 2x leverage (more
  market exposure, not skill) and momentum before 1994 reached their window's gap. So say what
  size of effect your idea claims, and whether free data over a long history could
  resolve an effect that small.
- Earlier feasibility checks found four ideas infeasible with then-available data: analyst-estimate revisions, firm-characteristic rebalancing flow, option-implied volatility skew, and crypto funding-rate carry. The checks found gaps in analyst estimates, options history, identifier mapping and crypto funding data. The project now holds identifiers from CRSP, the university stock-price database this copy comes from, and limited monthly company characteristics; check the actual historical coverage, mapping and availability dates for each proposed rule. Other gaps may still require unavailable or paid sources.
- A later, cross-asset-focused research pass (FX, commodities, rates,
  crypto) already surfaced and evaluated a wide net of ideas in those
  categories. Most were well-supported, but several were found to be
  weakly sourced (unverified or fabricated citations, blog-only sourcing,
  off-topic citations) and are deliberately not worth re-proposing unless
  you can bring a genuinely stronger source than what's already been
  checked: a Treasury-duration regime-switching signal driven by an
  unverified GitHub/arXiv source; a crypto options volatility-risk-premium
  harvest with no crypto-specific academic backing; stablecoin CeFi/DeFi
  yield arbitrage sourced only from industry reports; a crypto token-
  unlock event-driven short with no empirical crypto study; a G10
  currency carry-momentum-value portfolio whose cited paper turned out to
  be real but to support a different factor model (dollar + carry +
  business-cycle), not that rule; an ETH/BTC ratio mean-reversion idea with
  only practitioner-blog sourcing; a commodity harvest/planting
  seasonality signal whose only located citation turned out to study an
  unrelated topic; and an energy pre-holiday seasonal trade that its own
  source labeled non-academic. If you land on something in these same
  specific niches, it needs a materially better citation than "an industry
  report" or "a practitioner blog post" to be worth including.

Earlier findings should guide the next question, not rule out an entire asset class or stock-selection approach. Require a distinct mechanism, usable dated data and a fair comparison after costs and taxes.

## Constraints — keep recommendations realistic for a retail/home-lab setup

- **Data cost**: use free data only. You may identify a paid source as unavailable evidence for feasibility, but do not recommend buying it.
- **Instrument scope**: U.S. equities (large/mid/small-cap indices) remain in scope; crypto research is parked, not ended. Per the note above, ideas in
  **other liquid, retail-accessible asset classes** (developed-market
  international equities, Treasury/duration instruments, commodities,
  currencies) reachable via common ETFs are welcome alongside distinct U.S.-equity ideas. Note
  which asset class each idea is in.
- **Execution realism**: this is a single retail-sized account, not a fund
  — avoid strategies that only work at institutional scale/capacity, or
  that require latency/infrastructure a retail trader can't get.
  Concretely, the account trades through a retail broker that offers U.S.
  stocks, ETFs, listed options and spot crypto — **no futures, no spot
  FX** — without leverage (1.0x), and makes **one decision per day on
  daily bars, shortly before the U.S. close**. If an idea needs futures,
  FX forwards, leverage or intraday trading, say which ETF proxy could
  stand in and how closely it tracks the studied effect.
- Favor ideas with genuine, articulable economic or structural rationale
  (why should this anomaly exist and persist) over pure pattern-mining.

## Required output format

**Group candidates by strategy type, and give every candidate all seven
fields below (four of which are now independent ratings, not one) — both
parts are required, not either/or.** Two prior runs each fixed one gap:
the first produced a well-organized report but skipped several
per-candidate fields; the second added the fields back but used a single
"Confidence" score, which a later independent review showed conflates
three genuinely different questions (is the source real? does it test
*this* exact rule? can this project's instruments actually reproduce the
effect?) — collapsing them cost real accuracy (a real paper wrongly
labeled "fabricated," a venue misattributed, a magnitude overstated, a
finding's direction flipped without a direct re-read to confirm). Both
fixes now apply together.

### Grouping

Organize candidates by **strategy type**, not by source-prestige tier:
- **A. Active strategy replication queue** — candidates with a plausible
  path to a specific tradable rule. Order roughly by how directly the
  cited evidence maps to the proposed trade (not by how prestigious the
  journal is).
- **B. Risk and exposure overlays** — candidates better used as risk-
  management triggers (position-size cuts, leverage reduction, hedge
  ratio) than as standalone directional trades. A source can strongly
  support the *mechanism* (e.g. "X raises jump risk") without supporting
  the *direction* of a trade built on it (e.g. "so always short after
  X") — say so explicitly when that's the case rather than proposing the
  more aggressive standalone-trade framing by default.
- **C. Portfolio-construction and research methods** — not standalone
  alpha sources; methods for improving an existing strategy set (pair
  selection, automated discovery frameworks, etc.).
- **D. Parked hypotheses** — plausible mechanism, thin/unverified/
  off-topic sourcing. Still include these (a labeled long-shot is useful
  triage material), but say plainly the sourcing is weak rather than
  dressing it up, and don't recommend real research time on them —
  a fast, cheap, frozen-rule falsification test is the right scope, not
  a full build.

Within each group, order roughly by how promising + feasible you judge
each idea. Aim for at least 5-8 candidates total so there's real triage
material.

### Per-candidate fields (required for every candidate, in every group)

1. **Name** — short, descriptive.
2. **Mechanism** — 2-4 sentences: what the signal/strategy actually is and
   how it would generate trades. If a source only supports the underlying
   *mechanism* but not the *specific trading rule* being proposed on top
   of it, say so here explicitly (this is the single most common gap
   found on review — don't let a well-cited mechanism paper silently
   stand in for an untested rule built on top of it).
3. **Source(s)** — real citations: paper titles/authors/links, blog posts,
   or other sources you actually found. Do not fabricate citations. If you
   can't find a solid source, say so explicitly rather than inventing one
   — but also don't declare a citation "fabricated" without a thorough
   search (title, claimed ID, author names, working-paper repositories,
   conference programs, faculty pages) — a citation that looks unfindable
   on a first pass can still be real under a slightly different title or
   ID. If you're reusing a source already cited for another candidate in
   this same report, say so rather than re-describing it as new. Check
   basic facts that are easy to get wrong: publication venue (a working
   paper can have been accepted since your training data), exact figures
   (don't round or misremember a headline number), and date.
4. **Ratings** — four independent ratings, not one combined score:
   - **Evidence status**: Peer-reviewed / Accepted / Working paper /
     Practitioner / Unsupported — how mature and credible is the source
     itself?
   - **Rule correspondence**: Direct / Close adaptation / Mechanism only /
     Unrelated — did the source test *this exact* tradable rule, or just
     the underlying mechanism?
   - **Implementation class**: Retail / Professional / Institutional —
     can retail-accessible instruments (ETFs, major exchange
     APIs) actually reproduce the studied effect, or does it need
     futures/forwards/swaps/institutional access this project doesn't
     have? Flag explicitly when a retail proxy is only an approximation
     of what the paper actually studied.
   - **Validation stage**: always "Literature only" at this stage (a
     source existing is not the same as a rule being backtested) — state
     it anyway for consistency with how this project tracks
     already-built candidates.
5. **Why it's plausible** — the economic or structural rationale for why
   this edge should exist. Do not fold this silently into the mechanism
   description — call it out explicitly.
6. **Data requirements** — what data it needs, and whether that's
   free or unavailable (see constraints above).
7. **How it differs from what's already been tried** — one explicit
   sentence per candidate tying it back to the "don't re-propose" list
   above (both the technical-signal list and, if relevant, the specific
   weakly-sourced niches named there from a prior pass).
