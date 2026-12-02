# A11. Pre-Treasury-Refunding-Announcement long TLT

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a11-pre-treasury-refunding-announcement-long-tlt).

## Details

- Mechanism: Four times a year, hold TLT from the close two trading days before the Quarterly Refunding Announcement (TRA) to the close of the day before it. Hold cash at all other times.
- Sources: Chen Wang and Kevin Zhao, "Pre-Refunding Announcement Gains in U.S. Treasurys," SSRN 4764295. First posted in March 2024, with a July 2025 draft. The sample contains 129 TRAs from 1991 to 2023.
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

## Candidate audit 2026-12-02

- Type: strategy
- Priority: medium
- Disposition: needs investigation
- Next action: Build and verify a dated announcement calendar and establish a realistic funding benchmark before proposing a study.

**Priority rationale.** Distinct quarterly event mechanism with inexpensive public source material, but few observations and no evidenced local test.

**1. What it is and what it is for.** Long TLT from two sessions before a quarterly refunding announcement to the prior close; cash otherwise. Related to A7 and A10; interacts with FOMC according to source claim (detail §Details).

**2. Original claim and local evidence.** Original paper's 129 announcements, 1991–2023; recorded 30-year pre-event 24.3 bp versus 1.9 bp otherwise and Sharpe above four from approximately four invested days per year, which is not comparable to an always-invested Sharpe. This is bonds adapted to ETF, not local after-tax SPY evidence. Card says literature only; verify other prior work before claiming none exists.

**3. What has changed.** A10's failed SPY-funded result makes funding and lost equity return material; it does not disprove a different quarterly event.

**4. Test and use feasibility.** Historical announcement dates, announcement timing, TLT adjusted distributions and close execution need verification. Model cash yield, costs and taxable gains, and SPY on identical dates. Fund history and ETF closure risks matter, not stock-selection dead-stock bias.

**5. Windows and prior attempts.** Original 1991–2023 is used; no local test window established. Separate overlapping historical exploration from genuinely fresh data; prospective scoring only after registration.

**6. Open questions.** Unknown: historical event dates, public availability time, overlapping FOMC rule, actual funding and tax treatment; build an official-source dated calendar and inspect market data before any design.

**Evidence.** [detail](../candidates/pre-treasury-refunding-announcement-long-tlt.md); [A10 report](../allocation/month-end-treasury/2026-09-24-month-end-treasury-sleeve-nogo.md) §§2–3.

**Unknowns.** The unresolved facts and how to check them are listed in questions 4–6 above.
