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

## Candidate audit 2026-12-02

- Type: overlay
- Priority: low
- Disposition: needs investigation
- Next action: Define a floor, execution and same-average-exposure comparator under C8 before considering an A23-dependent study.

**Priority rationale.** A23 is an owner-adopted 70/30 SPY/SSO allocation; whether the real position is funded is unverified. A cheap frozen-rule B13 test remains conditional on a separately specified brief and does not alter that allocation. Path-dependent rebound loss and taxable turnover matter.

**1. What it is and what it is for.** Size an SSO sleeve in proportion to the cushion above a floor tied to the portfolio's historical high; related to A23, A24 and C8.
**2. Original claim and local evidence.** The card records Grossman–Zhou's modeled allocation proportional to surplus, not a test of this rule. No local B13 matched after-cost, after-tax SPY result, drawdown or failed checks/halts is stated. The card's “survival guarantee” is a model claim and must not be assumed under gaps, discrete trading, costs or taxes. Related A24 failed as an after-tax return improvement: on 2006-06-21 through 2026-09-29, with 1 bp per side and the report's taxes, it returned 11.73% a year versus static 1.3× at 12.00% and SPY at 10.40% (24/15 bracket); maximum drawdown was −58.0%, −66.4% and −55.3%, respectively, on account values after annual tax payments and before terminal liquidation. At the higher bracket A24 returned 10.80% versus static 11.33% and SPY 9.78%. A24 is not B13, and 1.3× is above production leverage of 1.0. On those same dates, the A23 +2.5 percentage point financing-cost scenario reduced its annual after-tax lead over SPY to 0.80 percentage points at the 24/15 bracket and 0.79 at the top bracket, below that study’s original 1-point gate ([report §3](../allocation/static-leverage/2026-09-30-static-fractional-leverage.md#3-actionable-research-directions), [raw scenario](../allocation/static-leverage/_static_leverage_aftertax_rf_plus0.025.json)). This historical gate is not a new requirement.
**3. What has changed.** The owner adopted A23 on 2026-09-30 with the funding-cost result known; actual account funding is unverified (report opening and docs/next_steps.md, Calendar actions). This allocation decision does not establish that the account was funded or authorize changes. The configured paper trader’s 15% peak-to-trough drawdown halt stops trading; it is a separate guardrail from the studies’ checks and does not establish whether a B13 study halted ([production replica plan, finding 5](../../docs/superpowers/plans/2026-10-19-production-replica-audit.md)). A24 is historically NO-GO as an after-tax return improvement; B13 remains a separate, conditional frozen-rule research question. A floor does not eliminate cash lock after fast crashes or change other study conclusions.
**4. Test and use feasibility.** Portfolio value is the signal, but real SSO prices, timing, gaps, fees, tax lots and distributions must be modeled. C8 requires comparison with SPY and static same-average-exposure holdings, after tax on identical dates. Any leverage above production 1.0 must be explicitly labeled; drawdown floor is not guaranteed in live execution. A portfolio of SPY/SSO does not require dead-stock selection history.
**5. Windows and prior attempts.** A23/A24 used real SSO from 2006-06-21 through 2026-09-29 and synthetic SSO holdout 1993-02-01 through 2006-06-20 (report §2); neither interval is fresh for related exploration. Grossman–Zhou sample is unspecified; verify its paper and related raw artifacts before identifying untouched history. Only post-registration sessions count prospectively.
**6. Open questions.** Specify 20% illustrative floor, multiplier, rebalance schedule, re-entry and tax treatment, then check data, A23 prerequisites and feasibility under gaps.
**Evidence.** [drawdown-controlled-de-leveraging-grossman-zhou-cppi-style-of-the-leverage-sleeve.md](drawdown-controlled-de-leveraging-grossman-zhou-cppi-style-of-the-leverage-sleeve.md), Details and Original status; [WEB_RESEARCH_CANDIDATES.md](../WEB_RESEARCH_CANDIDATES.md), B13 and C8 cards; [2026-09-30-static-fractional-leverage.md](../allocation/static-leverage/2026-09-30-static-fractional-leverage.md), opening owner decision, §§2 and 4 and referenced raw JSON; [next_steps.md](../../docs/next_steps.md), Calendar actions; [RESEARCH_SNAPSHOT.md](../RESEARCH_SNAPSHOT.md), A23/A24 roster.

**Unknowns.** The missing source, data, rule and prior-result facts and the steps to resolve them are identified in questions 2 and 4–6 above.

The [raw after-tax results](../allocation/static-leverage/_static_leverage_aftertax_results.json) accompany the leverage report; see its main-window and tax-scenario results.
