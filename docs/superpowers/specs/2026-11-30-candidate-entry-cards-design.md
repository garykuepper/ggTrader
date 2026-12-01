# Candidate entry cards: design

Status: approved by the owner on 2026-11-30. Amended the same day at the owner's request: each idea's detail moves to its own file (the owner picked "cards in the main file, detail in a file per idea"). The amendment is marked below and needs the owner's re-approval before building continues. A fresh reader raised six questions, Astra six findings and Opus eight more; the answers are folded in below. Date: 2026-11-30.

## Intent and why

`research/WEB_RESEARCH_CANDIDATES.md` is the running backlog of 67 web-sourced strategy ideas, about 27,000 words. The owner finds the body messy and hard to scan. The roadmap and the phase plans read well because each item has one headline line with a checkbox and the detail sits in bullets below. The backlog entries do not: they are blocks of run-in labels ("Mechanism.", "Source(s).", "Evidence status: ... Rule correspondence: ...") followed by long notes, and the oldest ones run 30 lines of dated lead notes. A reader cannot see from the top of an entry what it is, whether it has been tested, or what to do next.

The goal is that you can skim the backlog and see, for every entry, its status, the idea, how it works, the evidence, the data and the next step in about seven short lines, with the full detail one click away.

## Goals

- Every entry starts with a short card in the phase-plan style.
- The detail moves to a page of its own for each idea, split into short bullets, in plain words (humanizer rules). The main file keeps every heading and each entry's card, so it reads in one sitting.
- No fact is lost: every number, date, citation, link, caveat, warning and result stays, and no result is re-scored, softened or strengthened.

## Non-goals

- No new research, no re-checking of any figure or source.
- No change to any heading, so anchors, the contents list and links from other documents keep working.
- No change to what any entry concluded. Old results and statuses stay as history.

## Anti-goals

- A card that claims more than its entry says. Card lines come only from the entry's own text.
- A tidy page with a lost caveat. Meaning drift is the failure to avoid.
- Verdict-label wording in any new text.

## The card

Directly under each numbered entry heading, in the main file. The entry's Details live in a file of its own, one per idea:

```
### A17. ENSO-conditioned soft-commodity allocation
- [ ] Status: untriaged; low; the ETF proxies don't cover most of the studied contracts
- Idea: use the El Niño state plus price features to forecast soft-commodity futures
- How it works: fit a ridge model (a regression with a size penalty) on NOAA's ENSO (Niño 3.4) state plus price features to forecast coffee, cocoa, sugar, cotton and orange-juice futures
- Evidence: the paper (working paper, SSRN 6789516) reports a cost-adjusted out-of-sample Sharpe of 1.05; the climate state adds about 0.10 and climate alone is negligible; most of the reported edge comes from price features, not climate. Our own result: none stated
- Data: feasibility risk. The paper used ICE futures from Datastream/WRDS; the retail ETN proxies for coffee, cocoa and cotton were largely delisted, leaving CANE (sugar), CORN, SOYB and WEAT, all already in `ohlcv`
- Next: none stated
- Full entry: [research/candidates/enso-conditioned-soft-commodity-allocation.md](candidates/enso-conditioned-soft-commodity-allocation.md)
```

The idea's file, `research/candidates/<name>.md`, starts with the entry's heading text as its title, a link back to the backlog heading, and then the Details (the card is the only place the current status lives):

```
# A17. ENSO-conditioned soft-commodity allocation

Back to the [backlog entry](../WEB_RESEARCH_CANDIDATES.md#a17-enso-conditioned-soft-commodity-allocation).

## Details
- Mechanism: ...
- Sources: ...
(every remaining fact, one per bullet)

## Original status
(the entry's original Status line, word for word; for the 14 entries of the 2026-07-16 batch, which have no Status line, the heading's status tail quoted word for word, or no section when the heading has none)
```

Rules:

1. The first line has one fixed grammar: `- [x| ] Status: <label>[ <date>][; <note>]`. The label is one of the generator's own labels: `untriaged`, `queued`, `testing`, `resolved`, `resolved, infeasible`, `infeasible, checked`, `built, blocked on live data` or `parked`; the optional date follows the label, so the written forms are `resolved 2026-09-24` and `infeasible, checked 2026-07-20`. It uses plain words and never the old verdict labels. The box is ticked only for the two resolved labels. Written out:
   - Crypto perpetual-futures funding-rate carry: `- [ ] Status: infeasible, checked 2026-07-20`
   - Retail-attention-conditioned factor anomalies: `- [ ] Status: built, blocked on live data`
   - Option-implied volatility skew as a return predictor: `- [x] Status: resolved, infeasible 2026-07-19`
   - Month-end Treasury duration sleeve: `- [x] Status: resolved 2026-09-24` (the entry's own "CLOSED NO-GO (2026-09-24)" maps to resolved with its date)
   - Lagged spot-ETF flow persistence: `- [ ] Status: parked; infeasible for walk-forward until about 4+ years of self-archived point-in-time flows exist`
   The entry's original Status line, with its label wording, results and report links, stays word for word in the idea's file as history. `classify()` gains real `queued` and `testing` branches (unticked, counted in their own groups); today they would fall through to untriaged. In the count line the groups appear in this order: resolved, queued, testing, untriaged, infeasible, built, parked.
2. Idea, How it works, Evidence, Data and Next are one line each (How it works may run to two or three short sentences), written only from the entry's own text. How it works is a basic high-level outline of the rule in plain words, in steps where the entry gives steps (what is bought or sold, when, on what signal, held or rebalanced how), taken only from the entry's own Mechanism text and numerals; where the entry gives no rule (a method, a benchmark or a diagnostic), it says so in a few words, for example "a method for judging other rules, not a trading rule", and where it gives nothing it says "none stated". They reuse the entry's own numerals and never compute, count or total anything, so the no-new-number rule covers the cards as well as Details. Where the entry gives no basis for a line, the line says "none stated" and does not guess (the ENSO-conditioned soft-commodity allocation card's Data line says nothing about cost unless the entry does). Where an entry has both a paper's claim and our own result, Evidence leads with our result and names the paper's claim second. Each Evidence line says whose result it reports (the paper's, a replication's, or ours) and keeps the caveat that changes what the result means. For Month-end Treasury duration sleeve the Evidence line reads: "Our result: the standalone premium held out of sample (frozen IEF rule, Sharpe 0.96 at 1 bp), but the SPY-funded overlay added nothing (0.909 against 0.896, with a worse maximum drawdown), and the walk-forward run halted with winner stability 5/17. Paper: Sharpe around 1 and about 20 bp a month at the 10-year maturity." "Winner stability 5/17" is the entry's own term. The builder defines it in plain words only from the linked study report's own definition, and if the report gives none, leaves the term as written with the report link. Each Evidence line follows that shape: "Our result: ... Paper: ...", or one of the two when only one exists.
3. The idea's file holds everything else, in order, as short bullets under "Details". The old run-in labels (Mechanism, Source(s), Why it's plausible, Data requirements, How it differs from what's already been tried, Evidence status, Rule correspondence, Implementation class, Validation stage) become plain "Label: text" bullets. No bold.
4. Dated lead notes in the oldest entries become one bullet per dated note, each keeping its date.
5. Resolved entries keep their result paragraph in full in the idea's file, with the link to the study report. The entry's original Status line is kept word for word under "Original status" in that file; the card carries only the short, plain status.
6. Cards go on the 67 numbered entry headings only. These places get no card and stay where they are:
   - QuantEvolve-style automated strategy discovery ends at line 1544, before the separate `# D. Parked hypotheses` section (Parked hypotheses). The nested "Status:" bullets of the parked ideas (about lines 1567 to 1664, and the matching D sections of the later batches) stay under D, unchanged in place.
   - The stray `- Status: tested 2026-09-28 ...` bullet (about line 2400) sits in a batch introduction, not in an entry. It stays.
   - Every unnumbered heading: the A, B, C and D group headings, the tables, and the notes between batches ("Where to spend research time first", "Minimum validation standard", "Bottom line"). They get the humanizer pass and bullets where a run-on paragraph reads better as a list, but no cards.
7. The 14 entries of the 2026-07-16 batch have no Status line. Their record is the heading, and the batch note stays word for word. Their cards take the status from the heading when it names one and otherwise say "untriaged". Analyst estimate-revision momentum is plain untriaged; Form 144 vs. Form 4 and DeFi/tokenized-equity 24/7 arbitrage keep their heading qualifier ("low priority"; "unverified, most speculative, no source located").

8. The file name comes from one shared function, `idea_file_name(heading) -> str`, in `scripts/candidate_contents.py`, which builders call and never write by hand. It drops the entry code and any status tail after " — " (the 14 entries of the 2026-07-16 batch carry tails such as "RESOLVED, NO-GO (2026-07-19)"), lower-cases the title, turns every run of characters that are not letters or digits into one hyphen (so parentheses, slashes, dashes and quotes disappear), and trims hyphens, for example `enso-conditioned-soft-commodity-allocation.md`. The files live in `research/candidates/`. Two entries with the same name get `-2`, `-3`. The back link in each file uses `make_slug()` from the same script, which adds `-1`, `-2` to repeated headings as GitHub does, and a test checks that every back link resolves to a real heading. Every card has exactly one link to its file, every file is linked from exactly one card, and a test checks both. Relative links in the moved text are rewritten: a link written relative to `research/` gets `../` in front, and a same-file `#` link becomes `../WEB_RESEARCH_CANDIDATES.md#...`. The checking script resolves each link target to a path from the repository root before it compares old and new, and a test confirms every relative link in an idea file points to a file that exists. The idea file's title line, its back link and the card's `Full entry:` line are excluded from the no-new-number check, because file names and anchors contain digits, and the no-new-number check runs on the idea file as well as on the main file.

## Contents list

The "Candidates at a glance" list at the top of the file is part of this work. It already has short titles, status first and a count line. This change finishes it:

- The generator (`scripts/candidate_contents.py`) reads each numbered entry's status from the card's first line and nowhere else, so the list and the cards cannot disagree. The existing generator already ignores nested statuses, because any heading resets the current entry; the card removes the need to search for a Status line at all.
- Each candidate stays on one line: checkbox, status (with date when resolved), short title as a link, and at most one short note. No idea summaries or results in the list; those are on the cards.
- The count line and batch labels stay. The existing "Status legend" section is updated to quote the exact labels: `untriaged`, `queued`, `testing`, `resolved`, `resolved, infeasible`, `infeasible, checked`, `built, blocked on live data`, `parked`. No second legend is added.
- The regenerated list must match today's list line for line, except for edits the owner has seen. The pilot proves this. In particular, the DeFi/tokenized-equity 24/7 arbitrage note ("unverified, most speculative, no source located") comes today from the heading's tail with no length limit, and the 32-character cap on Status-line notes would drop it. The rule is explicit: the contents note is the text of the card's status after its first semicolon, up to the next semicolon or the end, so `untriaged; low; the ETF proxies don't cover…` gives the note `low`, exactly as today's list does, and the list shows a note only when it is 32 characters or fewer, as today, with one exception for entries 6 and 10, whose notes come from their heading as they do now. This keeps Bitcoin/equity shared-risk budget, Commodity basis-momentum rotation and Spot-coin tax-loss harvesting (36 to 38 characters) without a note and drops Lagged spot-ETF flow persistence's long note, exactly as today.
- The existing tests still apply. New checks confirm that every numbered entry has the five card lines (Idea, How it works, Evidence, Data, Next) and a Full entry link, that the box matches the status, and that the 67 original entries stay present with their IDs and titles in order (statuses may change as entries are queued and resolved; extra entries must satisfy the card rules). The pinned list from commit e56205f7 is kept as a fixture file, because CI checks out only the latest commit. The tests also cover queued and testing for future entries.
- The intro, labels and wording of the list get the humanizer pass like the rest.

## Writing rules

- Every builder invokes the `humanizer:humanizer` skill before it writes, and follows it in file mode on its part. This covers the card lines, the Details bullets, the tables and the text between batches. It means no bold labels, no dashes used as connectors, no staged contrasts or closing one-liners, no sales or inflated wording, and plain words with each technical term defined where it first appears.
- The humanizer never overrides the no-loss rule. If a tidier sentence would drop a fact or soften a caveat, the fact stays.
- The Google developer documentation style (`writing-skills:google-dev-docs`) applies only to the "How this file gets updated" steps: second person, present tense, active voice, one task per step, a verification step. The entries are research notes, not instructions, so they do not take that style.
- The last pass on the "How this file gets updated" steps is the `de-ai` skill, as the Google style asks.
- Both reviewers check for leftover tells as well as for lost facts.

## Approaches considered

- Cards only: add the card, leave the detail as it is. Fast and low risk, but the messy body stays. Not picked.
- Cards plus tidied detail (picked by the owner): the scannable result they asked for. It touches all 27,000 words, so it needs the same checks as the earlier rewrite.
- Move the detail of every entry to its own file and turn the backlog into an index. Cleanest pages, but the cards and headings would leave the main file and break heading links. Variant picked by the owner on 2026-11-30: the main file keeps every heading and card, and only the detail moves to a file per idea, so headings, anchors and the contents list keep working.

## How it gets built

0. Pilot first. The pilot also creates the three idea files. After approval, the builders convert the ENSO-conditioned soft-commodity allocation entry, the Month-end Treasury duration sleeve entry, the QuantEvolve-style automated strategy discovery entry and the boundary before the Parked hypotheses section alone. The checking script and a reviewer run on those before the work is split six ways. The pilot also proves the regenerated contents list matches today's.
1. The file is split into six parts at batch and section boundaries. Six Codex builders each convert one part in a scratch copy, producing the part's cards and one idea file per numbered entry in a scratch folder. None edits the repo.
2. The parts are stitched back together. A script checks the result against the original, pinned at its current commit:
   - Headings are identical.
   - Entry by entry, with the new cards excluded from the counts, every number, date, URL, link target and code span in the original still appears at least as often in that entry's idea file, and the text that moved appears nowhere else in the main file. No number appears, on a card or in Details, that the original did not contain.
   - Result passages appear word for word. A result passage is every Status paragraph and any paragraph that holds a report link or a measured figure. Batch notes, tables and the heading-based statuses of entries 1 to 14 are covered the same way.
   Both reviewers then check each claim against its source, including signs, units, comparisons, negations and caveats.
3. The contents generator and its tests are updated once, as described under Contents list. The "How this file gets updated" steps are rewritten as plain second-person steps (Google developer documentation style) and get the humanizer pass. Steps 5 and 6, which set the status to queued and then to resolved, now say to edit the card's first line.
4. Upkeep text is updated so cards stay current. The research-prompts skill fills a brief from the card plus the idea file's Details and Original status, reads the status for its duplicate check from the card, and creates the new idea file. The research-snapshot skill reads status from the card and the result from the idea file, and its list of folders in the research root names `research/candidates/`. A line in `research/README.md` says `candidates/` is not a study category, so the study placement rules do not apply to it. The `research-prompts` skill's entry template (about lines 153 to 162 of its SKILL.md) still prescribes bold run-in labels and `**Status: untriaged.**`; it changes to the card format, and the skill copies the full entry into briefs. Step 4 of that skill says never to rewrite or reorder earlier batches; this one-time reformat is the owner-approved exception, and the rule applies as before afterwards. The `research-snapshot` skill reads the current status from the card and the result from Details.
5. Before any push the owner can see a list of inbound links to this file's headings. The dated verbatim excerpts in reports (for example the Month-end Treasury duration sleeve brief) are left as written, pinned to the source revision they quote.
6. Reviewers read every changed passage against the original. Fixes follow until the reviewers approve. The new prose is also checked for plain wording and for verdict labels, while historical wording and scores stay as they were.
7. The change is committed locally. Nothing is pushed without the owner's yes.

## Calls I made (the owner can overrule)

- Card labels: Idea, Evidence, Data, Next. They map to what the entries already say and what a reader needs to decide.
- Each idea file has a `## Details` heading. Those anchors live only in the idea files; the main file's headings and anchors do not change.
- The checkbox sits on the Status line, as in the phase plans.

## Left to the builder

- Exact wording of each card line.
- How to split each long paragraph into bullets.
- The order of bullets inside Details, as long as the original order of facts is kept.

## Done when

- All 67 entries have a card, the tests pass, both reviewers approve, and the original-versus-new check shows nothing lost.
