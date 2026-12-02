# Template: one candidate audit record

Copy the block below to the end of a candidate's detail page under `research/candidates/`, keeping
the existing content above it. Write the section once per candidate. A later audit replaces the
section in place rather than adding a second one.

Tell facts from inference from unknowns in the prose. Name the missing fact and how to resolve it
for each unknown. Cite a locator for every piece of evidence, for example a study section or a line
range in a results file.

````markdown
## Candidate audit 2026-12-02

- Type: strategy
- Priority: medium
- Disposition: needs investigation
- Next action: One single-line sentence naming the concrete next step.

**Priority rationale.** One or two sentences saying why this priority, against the payoff, the
evidence, the feasibility and the effort.

**1. What it is and what it is for.** Strategy, risk overlay or method. The purpose it serves and
the candidates or methods it belongs with, by ID where they exist.

**2. Original claim and local evidence.** What the source claims and what we already know locally:
the study, the verdict, the two evaluation dates, the result after costs and taxes against SPY on
the same dates, any failed check or trading halt, and the known flaws. Say plainly when a status
label is the only evidence; treat prior testing as unverified unless independently established.

**3. What has changed.** Whether new data, new knowledge or a material flaw changes the recommended
next action, and why. Say plainly that a flaw or new data does not by itself overturn an old verdict.

**4. Test and use feasibility.** Data coverage, whether each input was available on the decision
date, identifiers, missing and dead stocks, realistic execution, costs, taxes and instrument
constraints. For a risk overlay, identify the after-tax return and drawdown trade-off against SPY
over identical dates where available. Label anything unverified.

**5. Windows and prior attempts.** The dates earlier studies already read, the source paper's sample
where known, and which part of any proposed test would be fresh rather than already used. Only
sessions beginning after registration count toward prospective scoring.

**6. Open questions.** The rule details needed before a test and what is still unknown, each with
how it would be resolved.

**Evidence.** Links to the reports, result files, ledger rows and library items used above, with
locators.

**Unknowns.** The facts still missing, and for each one how to get it.
````

## The four machine-readable fields

These four lines are read by `scripts/candidate_contents.py`. They must be single-line, must appear
once each, in this order, directly under the heading, and must use these exact names and values.
Nothing else in the section may start with one of these four names.

| Field | Allowed values |
|---|---|
| `Type` | `strategy`, `overlay` or `method` |
| `Priority` | `high`, `medium` or `low` |
| `Disposition` | `candidate for a test`, `needs investigation`, `blocked`, `retain existing conclusion` or `method to apply elsewhere` |
| `Next action` | Free single-line text: one concrete action |

All three priority values mean the idea is worth pursuing or closing out; priority is not
readiness, so a high-priority candidate may be blocked. A `blocked` disposition names the obstacle
in the next action and in the evidence. A candidate recommended for a test is not queued and is not
registered.

## Rules for the prose

- One heading, of the form `## Candidate audit YYYY-MM-DD`. The date is the day the record was
  written.
- Existing sections and the original verdict stay as they are. The audit adds a dated
  recommendation; it rewrites no history.
- No table in the record, to keep the generated backlog table the one table to read.
- Write the record so a reader who has not opened the linked study can follow the claim, without
  restating the whole study.
