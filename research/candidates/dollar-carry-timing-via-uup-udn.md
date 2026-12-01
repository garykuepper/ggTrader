# A21. Dollar carry timing via UUP/UDN

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a21-dollar-carry-timing-via-uupudn).

## Details

- Dedupe correction (2026-09-28): The skill test found that A21 and the parked 18A DOL-CAR-GAP idea belong to the same family of mechanisms. See the "G10 currency three-factor core" bullet under [Parked hypotheses in the 2026-07-19 batch](../WEB_RESEARCH_CANDIDATES.md#d-parked-hypotheses--cheap-falsification-only-not-research-priorities).
  - 18A had the factor model and no trading rule. A21 supplies a rule that times the dollar factor month by month. The rule comes from the original paper.
  - Treat 18A and A21 as one candidate. A21 gives the build specification.
- Mechanism: Each month, compare the average short-term rate across the USDX currencies with the US short rate. The gap approximates the average forward discount through covered interest parity.
  - If the gap is positive, hold UDN for a short dollar position. Otherwise hold UUP for a long dollar position. Cash is the conservative variant.
- Sources: Lustig, Roussanov & Verdelhan, *"Countercyclical Currency Risk Premia,"* *JFE* 111(3), 527–553 (2014). The citation was verified.
- Result as recorded: The dollar carry trade
"delivers large excess returns, uncorrelated with the returns on well-known
carry trade strategies"; the average forward discount and US industrial
production growth "forecast up to 25% of the dollar return variation at the
one-year horizon." The paper uses forwards on a developed basket. USDX is
euro-heavy, with six currencies.
- Why it's plausible: Dollar carry compensates investors for holding a short dollar position in bad times.
- Result as recorded: The long-USD state could hedge an equity book: UUP made Sharpe 1.03 in
2022, when SPY lost 18% (sanity table). That hedge must be measured, not
assumed.
- Terms: Sharpe is return relative to volatility. The sanity table is in the [batch introduction](../WEB_RESEARCH_CANDIDATES.md#2026-09-28-batch--commodity-positioning-the-dollar-factor-credit-stress-sizing-crypto-trend).
- Alpaca version: UDN is a partnership that issues K-1 tax forms and is hard to borrow. USDU has no K-1 and only takes a long dollar position. See the [Alpaca tradability note](../WEB_RESEARCH_CANDIDATES.md#2026-09-28-batch--commodity-positioning-the-dollar-factor-credit-stress-sizing-crypto-trend).
  - Use "USDU when US rates are higher, else T-bills (SGOV/BIL)". The rule keeps the hedge state and drops the short dollar leg.
- Data requirements: Most inputs are free. `fred_series` already holds the euro-area and Japan short rates (`IRSTCI01EZM156N`, `IRSTCI01JPM156N`) and `TB3MS`.
  - Short rates for GBP, CAD, SEK and CHF still need to be added.
  - UUP and UDN prices start in 2007 and are not in `ohlcv`.
- Risks: UDN is small and its assets have declined. The report cites $113M in assets under management in Jun 2026. The figure is unverified.
  - UUP and UDN are commodity pools that issue K-1 tax forms, which matters for a real-money account.
  - The fund history covers only about two long rate regimes.
- How it differs from what's already been tried: The rule is a single bet on the dollar, timed month by month.
  - The nearest closed study was `fx_hedge_overlay` (A1). The study found no basis to proceed with a hedge for EWJ and EZU that varied with carry, value and trend. That study chose the fraction of currency exposure to hedge and did not take a dollar-factor position.
- Evidence status: Peer-reviewed.
- Rule correspondence: Close adaptation.
- Implementation class: Retail, with funds as proxies.
- Validation stage: Literature only.

## Original status

Status: untriaged; shortlist.
