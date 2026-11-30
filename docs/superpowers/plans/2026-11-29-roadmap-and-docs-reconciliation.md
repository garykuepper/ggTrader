# Roadmap and planning documents: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the stale roadmap, next steps and task list with a one-page phase roadmap, a live next-steps page and a short history page, without losing any old text or breaking links.

**Architecture:** Archive first, then write the new pages fresh, then fix the pointers (README, `AGENTS.md`, skill, backlog, agenda, changelog), then run the checks. Documentation only. No code, no database, no paper trader changes.

**Tech stack:** Markdown, `git`, `grep`, `rg`. Writing skills: `writing-skills:plain-language`, then `writing-skills:de-ai`.

**Spec:** [docs/superpowers/specs/2026-11-29-roadmap-and-docs-reconciliation-design.md](../specs/2026-11-29-roadmap-and-docs-reconciliation-design.md). Read it before starting. It holds the phase names, the file table and the eight calls.

## Global constraints

- Filenames `docs/roadmap.md`, `docs/next_steps.md` and `docs/working_task_list.md` do not change.
- Plain words. Define each technical term in the sentence where it first appears. Name phases by what they do. No phase numbers.
- No verdict-label words (the two-letter "go" pair and its negative) in any new or edited prose. Old reports and archived bodies keep their original words.
- No retired rule as a requirement in the roadmap, next steps, README or `AGENTS.md`. `docs/history.md` may name them as retired. The one line in `AGENTS.md` that names them in order to ban them stays.
- Delete nothing. Old text goes to `docs/archive/` with a banner reading "superseded, kept for the record".
- The paper trader stays stopped. State it once, as a fact, never as an open item.
- No merge or push without the owner's say. Two reviews from different vendors (Sol and Gemini) before merge, plus the link check, plus the owner's own read.
- Tests run only through `scripts/run_tests.sh`. This plan runs none, because it changes no code.

## Review focus

1. **A rewritten page loses an open item.** The old roadmap's engineering follow-ups (the disposable-database persist test, the whole-job broker review, three code defects) are easy to drop. Task 3 lists every one in next steps.
2. **A link to a removed heading breaks.** `next_steps.md#current-research-decision-2026-10-23` in the forward-paper brief must point at the archive copy. Task 1 fixes it and Task 5 checks every heading link.
3. **The roadmap quietly regains dated status.** Task 5 searches it for dates and result numbers.
4. **The history repeats a loose count or credits a report with more than it says.** Task 2 names each report, and says the 2026-11-05 audit ranked six causes by judgment and did not put missing dead stocks first.
5. **Forward collection is described as a strategy under test.** Task 3 states the timers' dates and that no rule is registered.

---

### Task 1: Archive the three old pages and repoint links

**Files:**
- Create: `docs/archive/roadmap-2026-11-20.md`, `docs/archive/next-steps-2026-11-29.md`, `docs/archive/working-task-list-2026-11-28.md`
- Modify: `research/programme/evidence-standard/2026-10-23-forward-paper-standard.md` (the anchor link near line 39)

**Interfaces:**
- Produces: the three archive filenames above. Tasks 2 to 4 link to them.

- [ ] **Step 1: Copy each old page byte for byte into its archive file** with `git mv`-free copies (`cp`). Put this banner at the top of each, above the original text: "Superseded on 2026-11-29 by the new roadmap, next steps and history pages. Kept for the record. Old terms and labels below are history, not current rules."
- [ ] **Step 2: Rewrite relative links inside the three archive files** so they resolve from `docs/archive/` (for example `archive/roadmap-2026-06-to-2026-11.md` becomes `roadmap-2026-06-to-2026-11.md`, `../research/...` becomes `../../research/...`). Link the three archive files to one another where the originals referred to each other.
- [ ] **Step 3: Repoint the anchor.** In the forward-paper brief, change `next_steps.md#current-research-decision-2026-10-23` to `../../../docs/archive/next-steps-history-2026-11-03.md#current-research-decision-2026-10-23`, adjusting the path depth so it resolves.
- [ ] **Step 4: Verify the archive links.** Run `rg -o '\]\(([^)#]+)' docs/archive/{roadmap-2026-11-20,next-steps-2026-11-29,working-task-list-2026-11-28}.md` and check each target exists with `test -e`. Expected: no missing target.
- [ ] **Step 5: Commit** with message "Archive the old roadmap, next steps and task list".

### Task 2: Write the new roadmap and the history page

**Files:**
- Modify (rewrite in place): `docs/roadmap.md`
- Create: `docs/history.md`

**Interfaces:**
- Consumes: archive filenames from Task 1.
- Produces: the six phase names, spelled exactly as in the spec: Find ideas, Check the data, Fast screen, Fresh test, Paper trade, Real money. Task 3 uses them to name the current phase.

- [ ] **Step 1: Write `docs/roadmap.md` fresh,** about one page. Sections: the goal in two sentences (beat SPY after costs and taxes, taxable account, free data); the owner's plain rules; the six phases, each one sentence plus links; a pointer to next steps for where we are now; a link to the archive copy and to the history page. No dates, no results, no per-study status. Say that collecting prices and testing a rule are different things. Include the fresh-test counting rule: both evaluation dates fixed at registration, and the first counted trading session begins after the registration time.
- [ ] **Step 2: Gather the history facts** from the closed study reports under `research/`, the window-use ledger (to list the studies) and `docs/changelog.md`. Do not use memory notes. Read the 2026-11-05 executive summary and the data-gaps review for the "where did we go wrong" paragraph.
- [ ] **Step 3: Write `docs/history.md`:** one short paragraph per period since 2026-11-06, each linking to its report or changelog entry. Cover: the freeze; the engine rebuild and refactor; the "where did we go wrong" work (the 2026-11-05 audit ranked six causes by judgment, target size first, the 85% SPY / 9% stocks mix second, leaks third, and did not put missing dead stocks first; the owner reads the later dead-stock and data-gap work as showing data mattered most; say both); the data additions; the reading library; the named studies and their mixed results; and the retired evidence rules, including that the B0/B1 proposal was only ever a draft.
- [ ] **Step 4: Run the plain-language pass** (`writing-skills:plain-language`), then the human-voice pass (`writing-skills:de-ai`), on both files. Keep every fact and link.
- [ ] **Step 5: Verify.** Run `rg -n -i 'part a|holm|newey|b0/b1|six-month' docs/roadmap.md` (expected: no matches) and `rg -n '20[0-9]{2}-[0-9]{2}-[0-9]{2}' docs/roadmap.md` (expected: only dates inside link paths). Check every link target exists.
- [ ] **Step 6: Commit** with message "New phase roadmap and history page".

### Task 3: Rewrite next steps and shrink the task list

**Files:**
- Modify (rewrite in place): `docs/next_steps.md`, `docs/working_task_list.md`

**Interfaces:**
- Consumes: phase names from Task 2; archive filenames from Task 1.

- [ ] **Step 1: List the open items.** Read the archived next steps, the archived task list and the old roadmap's engineering follow-ups. Keep only items that need an owner decision or have a pending action. Closed studies and finished milestones go to history (add any missing ones to `docs/history.md`).
- [ ] **Step 2: Write `docs/next_steps.md` fresh,** aiming for about 50 lines without cutting open defects or owner decisions. Open with a three-sentence "Where are we?": the lab tests ideas quickly on better histories; recent studies have not found a rule that beats SPY after costs and taxes; the next decision is which idea deserves a test. Then: the current phase by name; active work; the owner decisions (the AVB and paper-account question; whether to push the local commits); every engineering follow-up from the old roadmap; the running timers with dates (forward collection enabled 2026-11-28, first scheduled run 2026-11-30 at 14:00 Pacific, Saturday membership check, Sunday database dump, intraday observer timers); the paper trader is stopped (once, as a fact); no forward rule is registered. No finished milestones. No "retire" items.
- [ ] **Step 3: Replace `docs/working_task_list.md`** with a three-line pointer to next steps and to `docs/archive/working-task-list-2026-11-28.md`.
- [ ] **Step 4: Run the plain-language and human-voice passes** on both files.
- [ ] **Step 5: Verify.** Confirm each open item from Step 1 appears in next steps (`rg -n` for a distinctive phrase of each). Search both files for the retired terms (expected: none). Check link targets.
- [ ] **Step 6: Commit** with message "Rewrite next steps; task list becomes a pointer".

### Task 4: Fix the pointers and stale lines elsewhere

**Files:**
- Modify: `README.md`, `AGENTS.md` (`CLAUDE.md` is a symlink to it: edit `AGENTS.md` once, keep the link), `.claude/skills/research-snapshot/SKILL.md`, `research/WEB_RESEARCH_CANDIDATES.md`, `research/programme/next-research-agenda-2026-11-26.md`, `docs/changelog.md`

- [ ] **Step 1: README.** Remove the dated "Where things stand" block (about lines 14 to 27), the dated parts of the Documentation section (about lines 145 to 163) and the old roadmap blurb. Replace with three links: roadmap, next steps, history.
- [ ] **Step 2: `AGENTS.md`.** Add one line: status lives in `docs/next_steps.md`; keep it short; move finished rows to `docs/history.md`. Rewrite the label wording (for example "Report ... plainly") into plain description such as "did not beat SPY after costs and taxes, by this much, on these dates". Keep the line that names the retired rules in order to ban them. Keep the symlink (`test -L CLAUDE.md`).
- [ ] **Step 3: Research-snapshot skill.** Correct stale status and rewrite its label wording into plain description. Leave the `git log` search at about line 90 and the `scripts/study.py` filename rule that tools still match.
- [ ] **Step 4: Idea backlog.** Reword step 5 of "How this file gets updated" and the Status legend near line 30 so builders record a plain result, not a label. Leave every existing entry untouched.
- [ ] **Step 5: Agenda banner.** Add at the top of the 2026-11-26 agenda: "Dated shortlist from 2026-11-26. Choices 1 to 3 ran as arms A to C of the early-decades study; choice 4 (company measures) closed 2026-11-29; choice 5 needs a registered rule; choices 6 and 7 are conditional. See the roadmap and next steps."
- [ ] **Step 6: Changelog.** Add a new dated entry at the top: the gap-data loads (loads 10 to 12 ran on 2026-11-29, correcting the line below it), the membership-check limit change, and this documentation reconciliation. Leave the stale entry as written.
- [ ] **Step 7: Verify.** Run `test -L CLAUDE.md && echo symlink-ok`, then check each edited file with the label-word search on the edited lines only.
- [ ] **Step 8: Commit** with message "Point README, agent rules, backlog and agenda at the new pages".

### Task 5: Check, review and hand over

**Files:** none new. Reads everything above.

- [ ] **Step 1: Link check.** For every tracked Markdown file, extract inline link targets (`rg -o '\]\(([^)]+)\)' --glob '*.md'`), strip anchors, resolve relative to the file, and report targets that do not exist. For links with anchors into the three rewritten pages, confirm the heading exists. Expected: no broken link that the parent commit of Task 1 did not already have (run the same check on that commit first and compare).
- [ ] **Step 2: Text search.** In newly written or edited prose, search for the verdict-label words and the retired rules per the spec's scope rules (full scan of `AGENTS.md` and the skill; check each new archive banner but not archived bodies; skip link destinations and the two tool-matched lines). Expected: no matches outside the exemptions.
- [ ] **Step 3: Confirm the change is documentation only.** Run no tests, because no code changed. Confirm with `git diff --stat <Task 1 parent>..HEAD` that only Markdown and the skill file changed.
- [ ] **Step 4: Independent reviews.** Send the diff (as a file) and the spec to Sol (Codex) and Gemini 4 Neon (Antigravity) for read-only review. Fix anything Important and re-send until both approve.
- [ ] **Step 5: Hand over** to the owner: link the new roadmap, next steps and history; list the calls made; ask for the owner's read and whether to push the local commits. Do not push without the yes.

---

## Self-review notes

- **Spec coverage:** file table (Tasks 1 to 4); phases and fresh-test rule (Task 2); history content (Task 2); calls 1 to 8 (Tasks 1, 3, 4, 5); risks (Task 5 searches and link check).
- **Proportion:** five tasks for a documentation job; no code bodies.
