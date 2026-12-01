# C2. QuantEvolve-style automated strategy discovery

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#c2-quantevolve-style-automated-strategy-discovery).

## Details

- Prior draft: item 25, Tier 4, "High" confidence on citation.
- The backlog reclassified the entry as a research method. The authors did not present the work as a trading strategy.
- Mechanism: The evolutionary search applies constraints and uses multiple agents to propose and refine candidate rules across data for multiple assets. The aim is rules a reader can interpret. The rules must pass walk-forward and deflated-Sharpe checks.
- Terms: Evolutionary search refines candidate rules over successive rounds. Walk-forward validation tests on later periods. Sharpe is return relative to volatility. Deflated Sharpe adjusts the assessment for the number of trials.
- Sources: Yun, Lee & Jeon, *"QuantEvolve,"* arXiv:2510.18569 (2025), verified, Qraft Technologies, accepted at an ACM ICAIF-affiliated workshop.
- Why it matters here: The hypothesis-generation framework is research infrastructure for proposing trading rules. The framework does not itself specify trades.
- Cap the search budget, reserve a final test set and keep it unchanged, record every attempted rule, and report results adjusted for the number of tests if the project uses the framework.
- Data requirements: Broad data across assets and a strict process for checking the rules.
- How it differs from what's already been tried: The framework searches for rules and does not specify a single hand-built signal.
- Evidence status: Peer-reviewed-quality (workshop-accepted).
- Rule correspondence: No corresponding trading rule. The entry describes a research method.
- Implementation class: Research infrastructure.
- Validation stage: Literature only.

## Original status

Status: untriaged; lowest build priority given the effort to stand up
an evolutionary search pipeline; a method to keep in mind, not a queued
candidate.
