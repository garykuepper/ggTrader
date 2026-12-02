# A8. Headline/LLM sentiment on small/mid-cap equities — RESOLVED, NO-GO (2026-07-24)

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a8-headlinellm-sentiment-on-smallmid-cap-equities--resolved-no-go-2026-07-24).

## Details

- Result as recorded: *(Prior draft: item 12, Tier 3, "High" confidence. Publication claim
corrected; author-acknowledged decay risk added.)*
- Mechanism: Use a large language model (LLM) or natural language processing (NLP) classifier to score news headlines. Each day, buy, stay out of or short smaller stocks to trade the delayed market response after publication.
- Sources: Lopez-Lira & Tang, *"Can ChatGPT Forecast Stock Price Movements?,"* SSRN and arXiv, latest public revision October 28, 2025.
  - Remove the earlier claim that the paper is forthcoming in the *Journal of Financial Economics*. The public SSRN and arXiv records confirm the paper and its latest working-paper revision. They do not independently confirm acceptance at the journal. State that journal acceptance has not been independently confirmed.
  - The latest abstract confirms the earlier observation that the drift is stronger in smaller stocks and after negative news.
  - The authors also report a decline in strategy returns as LLM use spreads. They warn that the edge can decay as the trade becomes more crowded.
  - Saqur, Kato, Vinden & Rudzicz, *"NIFTY Financial News Headlines Dataset,"* arXiv:2405.09747, was verified. Use the dataset as a data resource. It provides no independent replication of the reported return advantage.
- Data requirements: Use headlines as they were available on each date. Pin the model and its version, specify how long elapsed between publication and use, account for delisted firms and set an execution-cost threshold.
- How it differs from what's already been tried: The signal uses headlines. It does not sort companies by price movements or fundamentals.
  - The mechanism differs from paused candidate #8, which uses Google Trends. The approaches do not duplicate each other. See the [batch's relation note](../WEB_RESEARCH_CANDIDATES.md#how-to-read-this-batch).
- Evidence status: Real working paper, still under active revision when reviewed.
- Rule correspondence: Direct, with a risk of decay acknowledged by the authors.
- Implementation class: Professional. Data available as of each decision date are the main difficulty.
- Validation stage in the literature assessment: Literature only.
- Study report: [Headline-sentiment test](../stock-signals/headline-sentiment/2026-07-24-headline-sentiment-nogo.md).
- Terms: WFO is walk-forward optimization, which tunes and tests settings in successive periods. OOS is out of sample. Sharpe is return relative to volatility. WFE is walk-forward efficiency, how much of the tuning result survives on held-out data.

## Original status

Status: RESOLVED, NO-GO. Built and tested, genuine point-in-time
data confirmed feasible (Alpaca `/news`, 0-day publish lag by design), a
50-symbol/2-year midcap400 pilot backfilled and scored (7,975 headlines,
real score variance), but WFO OOS Sharpe 0.25 vs SPY 1.14, aggregate WFE
0.02 (target ≥ 0.50), the in-sample edge does not survive out of sample.
Full report: `research/stock-signals/headline-sentiment/2026-07-24-headline-sentiment-nogo.md`.

## Candidate audit 2026-12-02

- Type: strategy
- Priority: medium
- Disposition: needs investigation
- Next action: Assess point-in-time headline coverage and model contamination for a representative historical universe before proposing a new pilot.

**Priority rationale.** Medium priority because a representative data and contamination assessment could clarify a weak, limited pilot.

**1–2. What it is, original claim and local evidence.** Rank smaller equities using LLM-scored headlines; differs from Google Trends attention. López-Lira and Tang claim headline-based signals predict delayed stock returns, strongest in smaller stocks and after negative news ([report §1](../stock-signals/headline-sentiment/2026-07-24-headline-sentiment-nogo.md#1-executive-summary--core-engine-audit)). [July report §§1–2 and 2026-07-25 amendment](../stock-signals/headline-sentiment/2026-07-24-headline-sentiment-nogo.md) documents 50 alphabetically selected midcaps, 7,975 headlines covering 2024-07-21–2026-07-21 and three folds; the headline archive dates differ from the scoring evaluation dates below. For evaluation 2024-08-01–2026-07-21, held-out fold months 2025-08–2026-05 (exact dates unknown), strategy Sharpe 0.25, CAGR 4.8%, drawdown -18.7%; originally reported SPY 1.14, 22.9%, -9.1%. Fold 2 Sharpe 1.44 failed the then parameter stability gate, variance 0.53 versus 0.20; fold 3 Sharpe -0.38; aggregate WFE 0.02, below the historical 0.50 check, and fold 3 WFE -0.48. Fees and tax are unknown, as is exact comparable held-out endpoint; do not call the gap after-tax.

**3. What has changed.** Amendment downgrades no-go to provisional: 3 folds, industry-skewed alphabetic selection and 7–8 holdings make the pilot underpowered. Benchmark data error understated SPY Sharpe: corrected approximately 1.61, with corrected SPY CAGR 21.6% over its OOS window versus 4.8% strategy, a 16.8 percentage point/year gap before unknown tax. The separately measured SPY benchmark window was 2025-08–2026-07, while documented test folds end in 2026-05; the 16.8-point comparison is not established as same-window. The report also gives MDY Sharpe 1.39/CAGR 22.9% and IJH 1.41/23.3% over that benchmark window; exact endpoints, fees and tax are unknown. The [November verdict register](../VERDICT_REGISTER.md#study-headline-sentiment) marks the historical inference UNRESOLVED because day-shift, duplicate-SPY, anchor-leak and deflated-Sharpe contamination accompany the missing raw artifact and missing brief; it preserves the provisional no-go and closes this specification. The reported unfavorable gap does not establish a comparable after-tax result or settle the mechanism. [Implementation audit](../audits/implementation/2026-07-25-strategy-implementation-audit.md).

**4–6. Feasibility, windows and open questions.** Headline timestamps were used with zero publication-day lag, but decision-time availability, archive completeness and model training contamination are unverified. Need point-in-time constituent and delisted-stock coverage, precise model/version and latency, realistic costs, tax, and executable long/short constraints. Source sample and exact OOS dates unknown; inspect source and raw provenance. Define neutral/error behavior, universe, score window and timing before considering a separate, representative test.

**Evidence and unknowns.** The linked sources above identify the evidence and its locators. Missing dates, tax treatment, source details and data availability are unknown where stated; resolve each through the cited source, raw provenance or a dated data inventory before proposing a test.
