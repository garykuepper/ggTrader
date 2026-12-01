# B6. VIX/VIX3M term-structure sizing of the index holding

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b6-vixvix3m-term-structure-sizing-of-the-index-holding).

## Details

- Mechanism: Reduce the SPY weight on VIX curve inversion, with VIX divided by VIX3M above about 0.95. Restore the weight quickly when the curve normalizes.
  - Terms: The curve compares expected market volatility across horizons. Inversion means near-term volatility is high relative to longer-term volatility.
  - Do not use the rule as an exit or short signal, per the report's evidence.
  - Result as recorded: backwardation has
    predicted *positive* subsequent S&P returns (a contrarian result, per
    Macrosynergy's 2018 summary).
  - Terms: Backwardation is the inverted curve.
- Sources: David P. Simon and Jim Campasano, "The VIX Futures Basis: Evidence and Trading Strategies," Journal of Derivatives 21(3), 54–69 (2014).
- Result as recorded: verified. It supports the basis as a VIX-futures risk premium, not
  SPY timing.
- Terms: The futures basis is the gap between the futures price and the index.
- Six Figure Investing supplies the practitioner thresholds.
- Why it's plausible: Curve inversion marks forced deleveraging, when market participants have to reduce leveraged positions.
- Data requirements: Free daily ^VIX and ^VIX3M. VXV history starts in 2007-12.
- How it differs from what's already been tried: The rule adjusts position size based on the shape of the VIX curve. The rejected gate blocked entry based on the VIX level.
  - The rule remains close to that rejected family.
  - The direction of the published evidence argues against cutting risk when the curve inverts.
- Evidence status: Peer-reviewed mechanism. Practitioner rule.
- Rule correspondence: Mechanism only.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: untriaged; low; B5 covers the same need with better evidence.
