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
