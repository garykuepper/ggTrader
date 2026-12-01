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
