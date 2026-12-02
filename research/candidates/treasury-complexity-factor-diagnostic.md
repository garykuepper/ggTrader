# C6. Treasury complexity-factor diagnostic

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#c6-treasury-complexity-factor-diagnostic).

## Details

- Mechanism: When a Treasury allocation appears to diversify SPY, check whether it gains that benefit from the yield curve's level, its slope or the paper's fourth factor, which pays off in recessions.
- Sources: Filipović, Pelger & Ye, *"Shrinking the Term Structure,"* *Review of Finance*, online 2026-08-21 (doi 10.1093/rof/rfag033). The citation was verified.
- Result as recorded: "The
fourth factor … substantially reduces pricing errors and pays off during
recessions."
- Data requirements: Faithful replication needs the full Treasury cross-section, which covers securities across maturities.

## Original status

Status: untriaged; method; relevant only once a
duration sleeve is being built.

## Candidate audit 2026-12-02

- Type: method
- Priority: low
- Disposition: method to apply elsewhere
- Next action: Establish free point-in-time Treasury cross-section coverage if a duration sleeve is proposed.

**Priority rationale.** Low priority because relevant only if a Treasury sleeve is developed.

**1. What it is and what it is for.** Method: diagnose sources of Treasury diversification, connected to A5 and Treasury duration proposals, not a trading signal. [treasury-complexity-factor-diagnostic.md](treasury-complexity-factor-diagnostic.md), Details.

**2. Original claim and local evidence.** Fact: card cites Filipović, Pelger and Ye (online 2026-08-21) for a fourth factor; the A5 study explicitly says its three ETFs cannot reproduce it. Its related curve-timing approximation produced 0.8% CAGR vs SPY 13.8% (13.0 percentage points per year lower) over 2014-01-01 to 2026-06-30, 0.19 vs 0.74 Sharpe, drawdown −8.2% vs −33.7%; walk-forward efficiency 0.44 below that report's 0.50 floor and regime halt active, with recommended configuration selected in 17/50 folds. 100% SHY returned 1.5% CAGR, 0.90 Sharpe, −5.7% drawdown. Costs/taxes and exact evaluation flags are not established in the report excerpt and must be checked in raw artifacts before characterizing as after-tax. Source: [2026-07-20-treasury-curve-nogo.md](../allocation/treasury-curve/2026-07-20-treasury-curve-nogo.md), §§1–4. Historical NO-GO stands; it is not a direct fourth-factor test.

**3. What has changed.** Inference: fourth-factor attribution remains untested despite failed ETF approximation; this alone does not justify rerunning A5.

**4. Test and use feasibility.** Feasibility: full maturity cross-section and as-of prices/security identifiers are required for faithful replication; data availability and revisions are unknown. Compare instrument and trading constraints, costs, taxes and same-date SPY before any deployable application.

**5. Windows and prior attempts.** A5 configured eval-start 2013-01-01 and used 2014-01-01–2026-06-30 out of sample; source paper sample and untouched local windows unknown. Read paper and relevant study records before selection. Only sessions beginning after registration count toward prospective scoring.

**6. Open questions.** Unknown: replicable data, factor construction, crisis attribution and actionable instruments; inspect paper and available free data. Low priority because relevant only if a Treasury sleeve is developed.

**Evidence.** Related candidates: [A5](treasury-term-structure-factors.md). The linked local card and studies above identify the relevant sections and results; source claims not independently checked remain qualified.

**Unknowns.** The missing source samples, prior windows and feasibility details and how to resolve them are listed in questions 4–6 above.
