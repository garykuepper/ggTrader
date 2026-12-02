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

## Candidate audit 2026-12-02

- Type: strategy
- Priority: medium
- Disposition: needs investigation
- Next action: Audit available historical rate vintages and tradable fund data for the USDU-or-bills variant.

**Priority rationale.** A dollar exposure might diversify equity risk, but proxy, tax and timing differences make the paper an imperfect validation and the portfolio hedge remains unmeasured.

**1. What it is and what it is for.** Monthly compare foreign short rates to US rates and choose long/short dollar funds; the proposed Alpaca variant uses long USDU or bills, omitting the short-dollar leg. [Detail](#details) consolidates parked 18A; A1 hedges foreign equity currency instead.
**2. Original claim and local evidence.** Lustig et al. (2014) studied developed-currency forwards, not this ETF rule. The [sanity script](../allocation/artifacts-2026-09-28-web-batch/sanity_checks.py) pins 2022-01-01–2022-12-31; its [output](../allocation/artifacts-2026-09-28-web-batch/sanity_checks_output.txt) reports pre-tax buy-and-hold UUP CAGR +9.5%, Sharpe 1.03 and drawdown −8.7%, versus SPY −18.2%, −0.71 and −24.5%. This is not the carry rule or an after-tax comparison; no trading costs are deducted for these buy-and-hold rows. The distinct [A1 FX hedge study §§1–2](../allocation/fx-hedge/2026-07-20-fx-hedge-overlay-nogo.md) tested two currency-hedged equity ETF pairs over 2017-01-02–2026-06-30: its dynamic proxy returned 6.0% annualized versus 9.7%–14.7% for static hedges using the same instruments; SPY returned 15.2% as a reference. Standard fees and slippage were modeled; tax treatment is undocumented. Its historical NO-GO remains, while the [verdict register](../VERDICT_REGISTER.md#study-fx-hedge-overlay) marks its protocol and evidence unresolved. It is not a test of this dollar carry rule.
**3. What has changed.** The 18A deduplication and long-only USDU alternative clarify design but do not prove a hedge or overturn A1's distinct conclusion.
**4. Test and use feasibility.** Detail records euro-area, Japan and US rates available in the database, while GBP, CAD, SEK, CHF and UUP/UDN prices were missing at that time; this is not a current database check. Rate release and vintage dates, fund histories and closures, execution spreads, USDU tradability, K-1 treatment of UUP/UDN and tax on bills remain to be verified. No dead-stock equity selection is involved; fund closures still matter.
**5. Windows and prior attempts.** UUP/UDN begin in 2007 per detail; paper sample endpoints and exact local evaluation flags are unknown. Obtain the paper, data provenance and A1 raw run; no untouched period is established. Only sessions beginning after registration are prospective.
**6. Open questions.** Resolve basket weights, rate conventions and publication lag, state threshold, allocation size, funding and bills; then specify matched-date after-tax SPY and equity-hedge benchmarks. Historic fund tax character requires verification.

**Evidence and unknowns.** The links above identify the local evidence; source-paper details, missing dates, data availability and other unresolved facts are identified with ways to verify them in the numbered answers.
