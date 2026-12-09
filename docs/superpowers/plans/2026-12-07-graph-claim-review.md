# Graph claim review implementation plan

> **Status: Superseded (2026-12-08).** Task 1 (`Done`) ran under this plan; Tasks 2–4 were superseded by and completed in [2026-12-08-graph-claim-review-completion.md](2026-12-08-graph-claim-review-completion.md) (all 27 steps checked `[x]`, `1,473` claims reconciled, and verified views published to `graphify-out/`).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to carry out this plan. A checked item must have status **Done**; unchecked items use **To do**. Do not start the review until the owner chooses the execution approach.

**Goal:** Review every graph node flagged `_unverified_prior_extraction`, correct the current graph where evidence warrants it, and leave an auditable disposition for every flagged node.

**Architecture:** Freeze a copy of the graph and an inventory of flagged nodes, then review claims in source-file batches against the actual source and any linked original evidence. Apply reviewed decisions to a separate graph, verify it against the frozen copy, and publish updated graph views only after the accounting and integrity checks pass. Preserve the frozen graph and the original research documents.

**Tech stack:** Existing graphify installation, Python 3 and JSON/JSONL. Generated review artifacts live under the ignored `graphify-out/` directory; no database or broker access is required.

**Spec:** The owner's request to plan the review of flagged claims, together with [ggTrader agent instructions](../../../AGENTS.md). There is no separate approved design document.

## Global constraints

- The baseline on 2026-12-07 has 1,473 flagged nodes across 357 source files; its graph SHA-256 is `7da8d89c587bbf43437b263e72d91c0f08da93904943751ecaae6b3489270dae`. These are inventory figures, not evidence that any claim is false. Recount and repin at execution; do not assume the graph is unchanged.
- Keep production paper trading and cron stopped; do not send broker orders, alter paper state, place live orders or use the database.
- Read each claim's source at the relevant location. A historical document is evidence of what it said at its date; it does not override current owner instructions. Use current [AGENTS.md](../../../AGENTS.md) for current rules. Preserve historical negative, inconclusive and failed results and their context.
- Record a specific source locator and SHA-256 for each supporting or contradicting file. Use PDF page numbers for PDF sources. A matching cache, another graph node, an LLM assertion or a filename alone is not proof.
- Keep all source documents and graph backups intact. Do not silently remove a node or its links. A duplicate may be redirected only with evidence and an explicit node and edge mapping; retain a record of the old IDs.
- The 2,265 unattributed nodes reported in the previous audit are a separate inventory. Review an unattributed node only when it is needed to resolve a flagged claim or one of its links; do not claim they are all verified.
- Before delegation, follow `~/docs/MODEL_STRATEGY.md`, `agent-quota` and the owner's non-Claude preference. Check every figure that reaches a report with an eligible stronger model; Astra and other small-quota critical-only models need the owner's approval for each use. Record actual reviewer and model when the runtime confirms them; never call self-review independent.
- Any changes headed for merge need independent reviews from two different vendors and the project-required checks. Graph-only outputs are ignored and do not themselves constitute a merge. Do not broaden this plan into a trading, strategy or research verdict change.
- If review work becomes a tracked research phase or changes an existing phase's status, update its plan, roadmap and next steps together as required by AGENTS.md. At session end re-read the roadmap and next steps and correct any affected statements. Keep the graph review plan's checkboxes and status words in sync.

## Review focus

1. A flagged claim may be valid even when its extraction cache differs; do not reject it on that basis alone.
2. A source may be missing, changed after the pinned snapshot, or too vague to establish the claim; retain the flag and explain the evidence gap.
3. An old rule or result may be accurate for its date but conflict with a newer rule; preserve and label the history without presenting it as current authority.
4. Removing or merging a duplicate can sever links, collapse multiple relations, or lose a hyperedge; preserve the original graph and verify every affected endpoint and mapping.
5. A completed batch can be counted twice, a partial batch mistaken for complete, or a worker can read an outdated source; pin batch membership and source hashes and reconcile each node exactly once.

## Files and dependency map

- `graphify-out/graph.json`: current graph; never edit in place during review.
- `graphify-out/claim-review/baseline/graph.json`: byte-for-byte frozen input, with `manifest.json` recording its hash, repository HEAD, inventory count, source paths and source-file hashes. Preserve existing backup directories as well.
- `graphify-out/claim-review/inventory.jsonl`: one row per flagged node, keyed by its graph node ID; includes the original label, source file, locator, adjacent edges and incident hyperedges.
- `graphify-out/claim-review/batches/`: immutable batch manifests and one result JSONL per batch; group by source file and split only when a source makes a batch too large.
- `graphify-out/claim-review/decisions.jsonl`: reconciled ledger, exactly one row per baseline node. Each row has `node_id`, `disposition`, `source_file`, `source_sha256`, `locator`, `explanation`, `replacement_label`, `replacement_node_id`, `edge_mapping`, `reviewer`, and `review_model`; optional fields use JSON `null`, not invented evidence.
- `graphify-out/claim-review/staged/`: candidate graph, matching report, analysis, labels, signatures and HTML; publish only after Task 4 checks. `graphify-out/GRAPH_REPORT.md`, `graph.json` and `graph.html` are the user-facing outputs.
- `graphify-out/claim-review/final-report.md`: counts, unresolved examples, source and reviewer limitations, backup paths and remaining work. This is an operational graph audit, not a new research verdict.

## Task 1: Pin and inventory the claims

- [x] **Done:** Copy the existing graph and its report, HTML, manifest, analysis and label sidecars into `baseline/`; record SHA-256 for each. Record the repository HEAD and each claimed source's current hash or `missing`. Do not overwrite an existing baseline: start a newly dated review directory if the snapshot differs.
- [x] **Done:** Generate `inventory.jsonl` from nodes whose `_unverified_prior_extraction` value is true. Record each node's complete attributes and all incident edges and hyperedges, including IDs and provenance. Verify unique IDs and report counts of nodes, source files, missing sources and incident links.
- [x] **Done:** Partition the inventory into source-file batches of at most 40 claims, unless one source alone exceeds 40; split an oversized source into numbered chunks with no overlap. Save node IDs and pinned source hashes in every batch manifest. Verify that the union is exactly the inventory and that batch intersections are empty.
- [x] **Done:** Exercise the inventory and partition checks with a small scratch graph containing duplicate IDs, a missing source, an oversized source and a hyperedge. They must reject duplicate IDs, report the missing file, split the source and preserve the hyperedge in the inventory. Record the command and output in `final-report.md`.

Task 1 done 2026-12-07 (builder pi/deepseek-flash; reviewer claude sonnet; counts re-verified by orchestrator). Deviations: self-test evidence is in `claim-review/task1-selftest.md` (Task 4 will copy it into `final-report.md`); source pins on live files such as `docs/roadmap.md` can drift, so compare against the pinned hash.

## Task 2: Review each batch against its sources

- [ ] **To do:** Assign each batch once. Before reading, compare each source's hash with its batch manifest; if it changed or is missing, record `unresolved` for its affected claims and do not silently substitute the new content. Read every affected document through the relevant passage; consult the authoritative original when the document summarizes another record.
- [ ] **To do:** For every claim record exactly one disposition: `supported` (source supports the claim in its stated time and scope); `corrected` (source supports a specifically written replacement); `historical` (accurate as a dated historical statement but not current authority); `duplicate` (same claim and scope as an identified node); `unsupported` (source contradicts the claim); or `unresolved` (evidence insufficient). Explain the decision and provide file hash and locator; missing evidence uses `null` with a reason.
- [ ] **To do:** For a `duplicate`, provide the target node ID and a mapping for every incident edge and hyperedge; if the target would collapse distinct relationships or the mapping cannot be established, use `unresolved`. Do not treat the same title or wording as sufficient evidence of equivalence.
- [ ] **To do:** Check the supporting source for every numeric claim selected for the audit report and have an eligible stronger model sample each batch, following the model strategy and owner approval rules. Record sampled node IDs, reviewer model when confirmed, disagreements and their resolution. The orchestrator reads each batch's decisions and source samples; disclose any self-review.
- [ ] **To do:** Check each batch result against its manifest: every assigned ID occurs once, no unassigned ID appears, dispositions are valid, hashes match, and supported/corrected/historical/duplicate/unsupported decisions have a specific locator and reason. Missing results and disagreements remain `unresolved`. Save the validated result before starting a retry.

## Task 3: Reconcile and stage graph changes

- [ ] **To do:** Combine the validated batch results into `decisions.jsonl`; reject duplicates, missing baseline IDs, unknown IDs or conflicting source hashes. Record counts by disposition and require their sum to equal the frozen inventory count. A cache miss or a flag is not a disposition.
- [ ] **To do:** Make the candidate from the frozen graph in `staged/`. Clear the flag only for supported, corrected or accurately dated historical claims after adding the evidence locator. Apply a corrected label only from its recorded decision. Keep unsupported and unresolved nodes flagged with a visible explanation; do not delete them.
- [ ] **To do:** Apply a duplicate redirect only when its reviewed mapping preserves all represented relations and hyperedges. If the graph's simple-edge format cannot preserve multiple distinct relations, keep the original node flagged `unresolved`. Save an old-to-new ID and edge mapping for every applied redirect.
- [ ] **To do:** Check scratch fixtures for a supported claim, a changed source, a historical rule, two different relations between the same endpoints, and a hyperedge involving a duplicate. Verify respectively that the flag clears with a locator, the changed source remains unresolved, the rule remains dated, the conflicting relations are not collapsed, and the hyperedge remains traceable.

## Task 4: Verify and publish

- [ ] **To do:** Verify the frozen graph and source hashes still match their manifest; verify every baseline ID has exactly one ledger decision, every applied change matches its decision, all graph edges and hyperedges have existing endpoints, and every retained or redirected original link is accounted for. A source change, missing decision or unexplained lost link blocks publication.
- [ ] **To do:** Generate the staged report, analysis, community labels, signatures and aggregated HTML using the same candidate graph. Do not use `graphify cluster-only` if it drops the two prompt nodes previously identified by the overwrite guard; use a lossless loader and verify node and edge identities before writing. Preserve the build commit and report unknown extraction token usage as unknown.
- [ ] **To do:** Write `final-report.md` with the frozen and final graph hashes, total reviewed, counts by disposition, number still flagged, number and examples of evidence gaps, link and hyperedge accounting, review coverage, reviewer/model limitations, unattributed-node scope and all backup paths. Verify every figure against the inventory, ledger and staged graph and have an eligible stronger model check those figures.
- [ ] **To do:** Publish the staged files together after validation; preserve the old files in a dated backup. Reopen the published graph and verify its hash, node and link totals, flags, report, analysis, labels and HTML match the staged versions. Report unresolved claims plainly. Do not claim a completely verified graph while any claims remain unresolved or the separate unattributed-node inventory remains unreviewed.
