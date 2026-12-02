# C3. Hierarchical Risk Parity (HRP) allocation across sleeves

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#c3-hierarchical-risk-parity-hrp-allocation-across-sleeves).

## Details

- Sources: López de Prado, "Building Diversified Portfolios that Outperform Out of Sample," Journal of Portfolio Management 42(4), 59–69 (2016), verified.
- Mechanism: Hierarchical Risk Parity (HRP) groups portfolio sleeves by distances derived from correlation, then repeatedly divides the groups and allocates by their variance, a measure of return dispersion.
  - The method uses no matrix inversion.
  - The method forecasts no returns and is useful only when there are several genuinely different sleeves.
- How it differs from what's already been tried: The method would sit alongside the lab's existing blend overlay, which gives less weight to more volatile holdings (`lab/blend.py`). The allocation method would not replace a signal.

## Original status

Status: untriaged; method; defer
until there is more than one non-equity sleeve.

## Candidate audit 2026-12-02

- Type: method
- Priority: low
- Disposition: method to apply elsewhere
- Next action: Revisit a simple equal-weight and inverse-volatility comparison if multiple distinct non-equity sleeves become available.

**Priority rationale.** Low priority due to dependency on diverse sleeves.

**1. What it is and what it is for.** Method: hierarchical grouping and variance-based allocation of existing sleeves; complements C1 and the existing blend. [hierarchical-risk-parity-hrp-allocation-across-sleeves.md](hierarchical-risk-parity-hrp-allocation-across-sleeves.md), Details.

**2. Original claim and local evidence.** Fact: card cites López de Prado (2016) for the method; it states no ggTrader test. It describes existing inverse-volatility blend as a related variant. Do not infer the original source's sample performance.

**3. What has changed.** Inference: the original card defers this until several distinct non-equity sleeves are available; this is a deferral, not a claim that mixed sleeves were never tested; revisit only when portfolio choices warrant it.

**4. Test and use feasibility.** Feasibility: requires aligned, point-in-time sleeve return histories, rebalance and execution conventions, trading costs and tax lots. Missing and dead assets need treatment if stock portfolios are inputs. Verify available data and compare on identical dates to SPY and simple allocations.

**5. Windows and prior attempts.** Paper sample and local prior allocation windows unknown; read paper and ledger before choosing holdout. No local test identified in card. Only sessions beginning after registration count toward prospective scoring.

**6. Open questions.** Unknown: eligible sleeves, clustering/estimation window and stability relative to simpler allocations; resolve by inventorying candidate sleeves and defining an out-of-sample comparison. Low priority due to dependency on diverse sleeves.

**Evidence.** The linked local card and studies above identify the relevant sections and results; source claims not independently checked remain qualified.

**Unknowns.** The missing source samples, prior windows and feasibility details and how to resolve them are listed in questions 4–6 above.
