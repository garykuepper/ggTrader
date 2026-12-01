# B13. Drawdown-controlled de-leveraging (Grossman–Zhou / CPPI-style) of the leverage sleeve

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#b13-drawdown-controlled-de-leveraging-grossmanzhou--cppi-style-of-the-leverage-sleeve).

## Details

- Mechanism: Size the SSO sleeve to the cushion, the amount by which portfolio value exceeds the floor. Set the floor at (1−α) of the portfolio's high-water mark, its highest value to date, with α ≈ 20%.
- Leverage falls as drawdown, the loss from the portfolio peak, deepens. Leverage returns as the portfolio makes new highs.
- The rule uses the portfolio's own path. It uses no market indicator.
- Sources: Grossman and Zhou, *"Optimal Investment Strategies for Controlling Drawdowns,"* *Mathematical Finance* 3(3), 241–276 (1993).
  - Result as recorded: verified: optimal risky allocation proportional to surplus over the
    floor.
- Sources: The Chekhlov, Uryasev and Zabarankin paper in *IJTAF* 8(1) (2005) exists.
- Why it's plausible: Sizing the sleeve against the floor is the only overlay in the batch that offers a survival guarantee rather than a forecast.
  - Forsyth et al. find that the winning leveraged ETF strategies reduce leverage after gains. See [A23](../WEB_RESEARCH_CANDIDATES.md#a23-static-fractional-leverage-spy--sso-at-1315x-with-band-rebalancing).
- Data requirements: Free. The rule uses portfolio equity only.
- How it differs from what's already been tried: No closed study sizes exposure based on its own drawdown. The live trader's 15% drawdown halt stops trading. It does not size positions.
- Known failure: "Cash lock" can follow a fast crash, such as 2020. The cushion disappears at the bottom. The sleeve then misses a sharp rebound (a V-recovery).
  - Each reduction in leverage triggers a short-term realization for tax purposes.
- Evidence status: Peer-reviewed mechanism.
- Rule correspondence: Mechanism only.
- Implementation class: Retail.
- Validation stage: Literature only.

## Original status

Status: untriaged; low; cheap frozen-rule test only, after A23.
