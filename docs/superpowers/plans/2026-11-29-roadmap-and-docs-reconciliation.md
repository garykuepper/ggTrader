# Roadmap and planning documents: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the stale roadmap, next steps and task list with a one-page roadmap that shows the status of each milestone, a detailed plan for each phase in `docs/phases/`, a thin next-steps page and a short history page, without losing old text or breaking links.

**Architecture:** Archive first. Then write the phase plans, so every roadmap link has a target and every status comes from a finished plan. Then write the roadmap and history, then next steps, then fix the pointers elsewhere, then check and review. Documentation only: no code, no database, no paper trader changes.

**Tech stack:** Markdown, `git`, `rg`. Writing skills: `writing-skills:plain-language`, then `writing-skills:de-ai`.

**Spec:** [docs/superpowers/specs/2026-11-29-roadmap-and-docs-reconciliation-design.md](../specs/2026-11-29-roadmap-and-docs-reconciliation-design.md). Read it before starting. It holds the phase names, the milestone-to-plan table, the file table and the nine calls.

## Global constraints

- Filenames `docs/roadmap.md`, `docs/next_steps.md` and `docs/working_task_list.md` do not change.
- Plain words. Define each technical term in the sentence where it first appears. Phases are numbered 1 to 6, and a number never appears without its name ("Phase 3: Fast screen").
- Roadmap statuses are single words: Done, Running, Waiting (on the owner) or Planned. No qualifiers, dates or result numbers on the roadmap. Finished milestones stay visible as Done.
- No verdict-label words (the two-letter "go" pair and its negative) in new or edited prose. Old reports and archived bodies keep their original words.
- No retired rule as a requirement in the roadmap, next steps, README or `AGENTS.md`. `docs/history.md` may name them as retired. The one line in `AGENTS.md` that names them in order to ban them stays.
- Delete nothing. Old text goes to `docs/archive/` with a banner reading "superseded, kept for the record".
- The paper trader stays stopped. State it once, as a fact. Restarting it and deploying new code are separate owner decisions.
- No merge or push without the owner's say. Before merge: two reviews from different vendors (Sol and Gemini), the link check, the owner's own read, and the full local test suite run by the orchestrator (this plan runs no tests because it changes no code, but that is a statement about this handover only).
- Reviewers receive a redacted copy (Task 6), because the archived pages hold paper-account details.

## Review focus

1. **A rewritten page loses an open item.** The old roadmap's engineering follow-ups (the disposable-database persist test, the whole-job broker review, three code defects) go to `docs/phases/paper-trade.md#before-a-restart`. Task 4 checks each appears there and that next steps links to it.
2. **A link to a removed heading breaks.** `next_steps.md#current-research-decision-2026-10-23` in the forward-paper brief points at the archive copy (Task 1). Task 6 checks fragments in every new or changed link.
3. **A roadmap status word drifts from its plan.** Task 6 compares each roadmap row with the status line under its linked plan heading.
4. **The history repeats a loose count or credits a report with more than it says.** Task 3 names each report and says the 2026-11-05 audit ranked six causes by judgment and did not put missing dead stocks first.
5. **Forward collection is described as a strategy under test.** `forward-collection.md` says collection is running and `fresh-test.md#registered-rule` is Planned. Whether a forward rule is registered is stated in next steps only, and both plans link there.

---

### Task 1: Archive the three old pages and repoint links

**Files:**
- Create: `docs/archive/roadmap-2026-11-20.md`, `docs/archive/next-steps-2026-11-29.md`, `docs/archive/working-task-list-2026-11-28.md`
- Modify: `research/programme/evidence-standard/2026-10-23-forward-paper-standard.md` (the anchor link near line 39)

**Interfaces:**
- Produces: the three archive filenames. Later tasks link to them.

- [ ] **Step 1: Copy each old page byte for byte** into its archive file with `cp`. Put this banner above the original text: "Superseded on 2026-11-29 by the new roadmap, phase plans, next steps and history pages. Kept for the record. Old terms and labels below are history, not current rules."
- [ ] **Step 2: Rewrite relative links inside the three archive files** so they resolve from `docs/archive/` (for example `archive/roadmap-2026-06-to-2026-11.md` becomes `roadmap-2026-06-to-2026-11.md`, and `../research/...` becomes `../../research/...`). Link the archive files to one another where the originals referred to each other.
- [ ] **Step 3: Repoint the anchor.** In the forward-paper brief change `next_steps.md#current-research-decision-2026-10-23` to the path of `docs/archive/next-steps-history-2026-11-03.md#current-research-decision-2026-10-23`, with the depth adjusted so it resolves.
- [ ] **Step 4: Verify.** Extract every link target in the three archive files and in the brief with `rg -o '\]\(([^)]+)\)'`. For each, check the file exists (`test -e`) and, for each `#fragment`, check a heading with that slug exists in the target. Expected: no missing file and no missing heading.
- [ ] **Step 5: Commit** with message "Archive the old roadmap, next steps and task list".

### Task 2: Write the phase plans

**Files:**
- Create: `docs/phases/find-ideas.md`, `docs/phases/check-the-data.md`, `docs/phases/fast-screen.md`, `docs/phases/fresh-test.md`, `docs/phases/forward-collection.md`, `docs/phases/paper-trade.md`, `docs/phases/real-money.md`

**Interfaces:**
- Produces: exactly the plan sections in the spec's milestone-to-plan table, with these heading slugs: `idea-backlog`, `candidates-from-the-new-data`, `stock-histories`, `loaded-in-november`, `gaps-still-open`, `engine-and-earlier-screens`, `spread-cost-test`, `predictors-screen`, `registered-rule`, `collector`, `before-a-restart`, `restart`, `funding`. Task 3's roadmap links to them and Task 6 compares statuses.
- Every plan file starts with its phase number and name (for example "Phase 3: Fast screen"), a one-line purpose, a line `Phase status: <Done|Running|Waiting|Planned>` (every file except `forward-collection.md`, which is a milestone file of Phase 4 whose main file is `fresh-test.md`) (rule in the spec: A phase is Running if any of its milestones is Running. Otherwise it is Done if all its milestones are Done, Waiting if every milestone that is not Done is Waiting, and Planned in every other case. Planned on a phase means nothing in it is running; its finished milestones still show Done in their own rows. Task 6 derives the expected value from the milestone statuses), and then one section per milestone. Each milestone section starts with a line `Status: <Done|Running|Waiting|Planned>`, followed by an outline of numbered steps. Each step has a status word, a date where it has one, and links to the reports, code or changelog entries behind it.

- [ ] **Step 1: Write `check-the-data.md`** from the repo and the window-use ledger, not from memory notes. Sections `stock-histories` (CRSP with dead stocks, the Yahoo copy, the membership history), `loaded-in-november` (spread, predictors and historical SEC filings, loads 10 to 12 on 2026-11-29, with the date ranges here), `gaps-still-open` (2025–26 prices, delisting payouts, corporate actions).
- [ ] **Step 2: Write `fast-screen.md`.** `engine-and-earlier-screens`: the engine in `src/ggTrader/engine/` has no tax ledger; list which tools each earlier study used by reading its pin file, and link each report by name (the dead-stock reports, early decades, company measures; the ledger lists reruns and investigations that produced no return score, so give no count). `spread-cost-test` and `predictors-screen`: outlines marked "outline, not a registered test", status Planned, listing what must be fixed before a run (rule, dates, costs, tax, SPY dates). Register and score nothing.
- [ ] **Step 3: Write `fresh-test.md`.** `registered-rule` (status Planned): the ledger summary (almost no untouched historical window remains), the forward-scoring rule (both evaluation dates fixed at registration; the first counted session begins after the registration time; a price for an earlier session never counts even if fetched later; decision-time inputs only), and a link to next steps for whether a rule is registered (do not state the registration fact here).
- [ ] **Step 4: Write `forward-collection.md`.** `collector` (status Running): the collector, the weekly shares job and the health report. The timer dates live in next steps only; link to it instead of repeating them.
- [ ] **Step 5: Write `paper-trade.md`.** `before-a-restart` (status Planned): the disposable-database persist test, the whole-job broker review and the three code defects, copied from the old roadmap's engineering follow-ups with a link to the archive copy. `restart` (status Waiting): the trader is stopped (say so once, as a fact); restart is the owner's decision, and deploying new code is a separate owner decision.
- [ ] **Step 6: Write `real-money.md`** with the section `funding` (status Planned): a short placeholder; the decision is the owner's alone.
- [ ] **Step 7: Write `find-ideas.md`.** `idea-backlog` (status Running): the backlog file, the 2026-11-26 agenda as a dated shortlist and which of its choices are done. `candidates-from-the-new-data` (status Planned): the new predictors and spread data as a source of candidates.
- [ ] **Step 8: Run the plain-language and human-voice passes** on all seven files, keeping every fact and link.
- [ ] **Step 9: Verify.** Check every link target and fragment. Search the seven files for the verdict-label words and the retired rules (expected: no matches). Run `rg -n -o --pcre2 '(?i:phase) [0-9](?!: [A-Z])' docs/phases` (expected: no output). Confirm each of the 13 headings above exists and has a `Status:` line with one of the four words. Confirm each of the six main files has exactly one `Phase status:` line and `forward-collection.md` has none. Derive Phase 4's expected status from the milestones in both `fresh-test.md` and `forward-collection.md`, then check the line against it.
- [ ] **Step 10: Commit** with message "Phase plans with status outlines".

### Task 3: Write the roadmap and the history page

**Files:**
- Modify (rewrite in place): `docs/roadmap.md`
- Create: `docs/history.md`

**Interfaces:**
- Consumes: the 13 plan sections from Task 2 and their `Status:` lines.
- Produces: roadmap rows, one per milestone in the spec's table, in the form `milestone | status word | link to docs/phases/<file>.md#<slug>`.

- [ ] **Step 1: Write `docs/roadmap.md` fresh,** about one page: the goal in two sentences (beat SPY after costs and taxes, taxable account, free data); the owner's plain rules; the six phases ("Phase 1: Find ideas" and so on), each with one sentence; beside each phase name its `Phase status:` word copied from the main plan file, and under each phase a table of its milestones with the status word copied from the plan's `Status:` line and the link. Name milestones without dates ("historical SEC filings", not a date range). Say that collecting prices and testing a rule are different things. Include the fresh-test counting rule in one sentence. Link next steps for the owner decisions and timers, the history page, and the archive copy of the old roadmap.
- [ ] **Step 2: Gather the history facts** from the closed study reports under `research/`, the window-use ledger (to list the studies) and `docs/changelog.md`. Read the 2026-11-05 executive summary and the data-gaps review for the "where did we go wrong" paragraph.
- [ ] **Step 3: Write `docs/history.md`:** one short paragraph per period since 2026-11-06, each linking to its report or changelog entry. Cover the freeze; the engine rebuild and refactor; the "where did we go wrong" work (the 2026-11-05 audit ranked six causes by judgment, target size first, the 85% SPY and 9% stocks mix second, leaks third, and did not put missing dead stocks first; the owner reads the later dead-stock and data-gap work as showing data mattered most; say both); the data additions; the reading library; the studies by name and their mixed results; and the retired evidence rules, including that the B0/B1 proposal was only ever a draft.
- [ ] **Step 4: Run the plain-language and human-voice passes** on both files.
- [ ] **Step 5: Verify.** Run `rg -n -i 'part a|holm|newey|b0/b1|six-month' docs/roadmap.md` (expected: no matches) and `rg -n '20[0-9]{2}-[0-9]{2}-[0-9]{2}' docs/roadmap.md` (expected: only dates inside link paths). Check every link target and fragment. Confirm each roadmap status word equals the `Status:` line of its linked section, each phase status equals the `Phase status:` line of its plan file, and every status is one of the four words.
- [ ] **Step 6: Commit** with message "Roadmap with milestone status, and history page".

### Task 4: Rewrite next steps and shrink the task list

**Files:**
- Modify (rewrite in place): `docs/next_steps.md`, `docs/working_task_list.md`

**Interfaces:**
- Consumes: phase and milestone names from Task 3, plan files from Task 2, archive filenames from Task 1.

- [ ] **Step 1: List the open items.** Read the archived next steps, the archived task list and the old roadmap's engineering follow-ups. Owner decisions and timers stay on next steps. Engineering follow-ups are in `paper-trade.md#before-a-restart` already (Task 2). Closed studies and finished milestones go to history (add any missing ones to `docs/history.md`).
- [ ] **Step 2: Write `docs/next_steps.md` fresh,** aiming for about 50 lines without cutting owner decisions. Open with a three-sentence "Where are we?": the lab tests ideas quickly on better histories; recent studies have not found a rule that beats SPY after costs and taxes; the next decision is which idea deserves a test. Then: each phase that is Running, by number and name, with a link to its plan (more than one can be Running); the owner decisions (the paper-account decision, named in general words only, with no account details; whether to push the local commits; restarting the trader and deploying new code as two separate decisions); the running timers with dates (forward collection enabled 2026-11-28 with the first scheduled run 2026-11-30 at 14:00 Pacific; the Saturday membership check; the Sunday database dump; the intraday observer timers, its 2026-11-30 checkpoint and the paused supervision job; the A23 annual review date from the archived next steps); a link to the open follow-ups in `paper-trade.md#before-a-restart`; a line that no forward rule is registered. No finished milestones, no detailed status, no "retire" items.
- [ ] **Step 3: Replace `docs/working_task_list.md`** with a three-line pointer to next steps and to `docs/archive/working-task-list-2026-11-28.md`.
- [ ] **Step 4: Run the plain-language and human-voice passes** on both files.
- [ ] **Step 5: Verify.** Confirm each open item from Step 1 appears in next steps or in `paper-trade.md` (`rg -n` for a distinctive phrase of each). Search both files for the retired terms and verdict-label words (expected: none). Check link targets and fragments.
- [ ] **Step 6: Commit** with message "Rewrite next steps; task list becomes a pointer".

### Task 5: Fix the pointers and stale lines elsewhere

**Files:**
- Modify: `README.md`, `AGENTS.md` (`CLAUDE.md` is a symlink to it: edit `AGENTS.md` once, keep the link), `.claude/skills/research-snapshot/SKILL.md`, `research/WEB_RESEARCH_CANDIDATES.md`, `research/programme/next-research-agenda-2026-11-26.md`, `docs/changelog.md`

- [ ] **Step 1: README.** Remove the dated "Where things stand" block (about lines 14 to 27), the dated parts of the Documentation section (about lines 145 to 163) and the old roadmap blurb. Replace with links to the roadmap, next steps and history.
- [ ] **Step 2: `AGENTS.md`.** Add two lines: whoever finishes a step updates that plan's outline and the milestone's roadmap status word in the same commit, and also the phase status in the plan, on the roadmap and in next steps' list of Running phases whenever the phase rule's result changes; the roadmap keeps a finished milestone as a visible Done row, and only its dated completion note moves from next steps to `docs/history.md`. Rewrite the label wording on the lines that use it (about lines 9, 19 and 22) into plain description, such as "did not beat SPY after costs and taxes, by this much, on these dates", keeping the owner's rules intact (keep old reports, never delete or rescore them, no authority to shut down or change the account). Keep the line that names the retired rules in order to ban them. Check `test -L CLAUDE.md`.
- [ ] **Step 3: Research-snapshot skill.** Correct stale status and rewrite its label wording into plain description. Leave the `git log` search near line 90 that tools still match.
- [ ] **Step 4: Idea backlog.** Reword step 5 of "How this file gets updated", the Status legend near line 30, and the note near line 20 that points at `next_steps.md` as a queue (point it at `docs/phases/find-ideas.md`). Leave every existing entry untouched. Leave the `scripts/study.py` filename rule in `AGENTS.md` as it is.
- [ ] **Step 5: Agenda banner.** Add at the top of the 2026-11-26 agenda: "Dated shortlist from 2026-11-26. Choices 1 to 3 ran as arms A to C of the early-decades study; choice 4 (company measures) closed 2026-11-29; choice 5 needs a registered rule; choices 6 and 7 are conditional. See the roadmap and the phase plans."
- [ ] **Step 6: Changelog.** Add a new dated entry at the top: the gap-data loads (loads 10 to 12 ran on 2026-11-29, correcting the entry below it), the membership-check limit change and this documentation reconciliation. Leave the stale entry as written.
- [ ] **Step 7: Verify.** Run `test -L CLAUDE.md && echo symlink-ok`. Scan `AGENTS.md` and the skill in full for the label words, skipping the two tool-matched lines. Check the label words in the other edited files on the edited lines only.
- [ ] **Step 8: Commit** with message "Point README, agent rules, backlog and agenda at the new pages".

### Task 6: Check, review and hand over

**Files:** none new. Reads everything above.

- [ ] **Step 1: Link check with fragments.** On the parent commit of Task 1, extract every inline link in every tracked Markdown file, resolve it relative to its file, and record the missing files and missing fragments. Repeat on the current commit. Expected: no failure that the parent commit did not already have. Check fragments for every new or changed local link, including archive cross-links and roadmap links into the phase plans.
- [ ] **Step 2: Status check.** For each roadmap row, read the `Status:` line under its linked heading and confirm the two are equal. For each phase, derive the expected phase status from its milestone statuses using the rule in the spec, confirm the Running phases listed in next steps match the roadmap, then confirm the roadmap's phase status and the plan's phase status both equal it, and equal the `Phase status:` line of its plan file. Search every new or edited page for a phase number without its name (expected: none).
- [ ] **Step 3: Text search.** In newly written or edited prose, search for the verdict-label words and the retired rules per the spec's scope rules: full scan of `AGENTS.md` and the skill; check each new archive banner but not archived bodies; skip link destinations and the two tool-matched lines. Expected: no matches outside the exemptions.
- [ ] **Step 4: Confirm the change is documentation only.** Run `git diff --stat <Task 1 parent>..HEAD` and check that only Markdown and the skill file changed.
- [ ] **Step 5: Independent reviews.** Build a review packet in the scratchpad from the final text only: the new and rewritten pages, the phase plans, this plan and the spec. Include no diff of next steps or the task list (their deleted lines hold paper-account details) and none of the archived bodies. Replace any private account detail with a placeholder, and read the whole packet yourself before sending it. Send it to Sol (Codex) and Gemini 4 Neon (Antigravity) for read-only review. Fix anything Important and re-send until both approve. Review the original diffs and the archive bodies and their links locally yourself.
- [ ] **Step 6: Hand over** to the owner: link the roadmap, next steps, history and phase plans; list the calls made; ask for the owner's read and whether to push the local commits. Run the full local test suite before any merge request. Do not push without the owner's yes.

---

## Self-review notes

- **Spec coverage:** file table (Tasks 1 to 5); milestone table and statuses (Tasks 2 and 3); fresh-test rule (Tasks 2 and 3); history (Task 3); next steps (Task 4); calls 1 to 9 (Tasks 1 to 6); risks (Task 6).
- **Type consistency:** the 13 heading slugs are listed once in Task 2 and reused in Tasks 3, 4 and 6.
