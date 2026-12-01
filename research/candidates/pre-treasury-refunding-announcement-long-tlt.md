# A11. Pre-Treasury-Refunding-Announcement long TLT

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a11-pre-treasury-refunding-announcement-long-tlt).

## Details

- Mechanism: Four times a year, hold TLT from the close two trading days before the Quarterly Refunding Announcement (TRA) to the close of the preceding day. Hold cash at all other times.
- Sources: Chen Wang and Kevin Zhao, “Pre-Refunding Announcement Gains in U.S. Treasurys,” SSRN 4764295. First posted in March 2024, with a July 2025 draft. The sample contains 129 TRAs from 1991 to 2023.
- Result as recorded: Verified: 30-year bonds earn 24.3 bp on pre-TRA
  days vs 1.9 bp on other days; 10-year 12.6 bp vs 1.8 bp; "annualized Sharpe
  ratio exceeding four". That Sharpe comes from about 4 days a year in the
  market, so it is not comparable with always-invested strategies.
- Terms: A bp is a basis point, one hundredth of a percentage point. Sharpe is return relative to volatility. Annualized means expressed on a yearly basis.
- Award: Won 1st place in the Quantpedia Awards 2024.
- Why it's plausible: Investors may earn a premium for holding duration, or exposure to interest-rate changes, until the announcement resolves uncertainty about bond supply.
  - Treasury implied volatility, the volatility reflected in market prices, falls on pre-TRA days.
  - The effect reportedly grew as debt rose relative to gross domestic product (GDP).
- Data requirements: Free. Build the historical TRA date list by hand from the Treasury website.
  - The list needs about 130 events, with about 20 in the pinned window.
  - The small sample is the main statistical risk.
- How it differs from what's already been tried: A fiscal-event duration trade. The closest closed study, A7, used Federal Open Market Committee (FOMC) events.
  - The paper reports that the effects interact. Pre-TRA gains are stronger just after an FOMC meeting.
- Evidence status: Working paper.
- Rule correspondence: Direct. The only change is substitution of an exchange-traded fund (ETF).
- Implementation class: Retail.
- Validation stage: Literature only. No sanity check was run. The date list is needed first.

## Original status

Status: untriaged. Test it together with A10 as one "Treasury event
calendar" sleeve funded from idle cash.
