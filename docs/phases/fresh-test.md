# Phase 4: Fresh test

Purpose: score each rule that survived the fast screen once, on dates or data it has never seen.

Phase status: Planned

This phase has two plan files. This one is the main file and holds the phase status. The price collector has its own file, [forward-collection.md](forward-collection.md). The collector's setup is Done and its daily collection is standing work, so this phase waits on a registered rule.

## Contents

| Section | Status | What it covers |
|---|---|---|
| [Registered rule](#registered-rule) | Planned | Choosing, registering and scoring one rule once |

The price collector has its own milestone file with a Done setup section and a standing-work list: [forward-collection.md](forward-collection.md).

## Registered rule

Status: Planned

A rule is registered when its settings, its two evaluation dates and its comparison with SPY (the fund that tracks the S&P 500) are written down and committed before any score exists. This milestone stays Planned until a rule is registered. Whether a rule is registered right now is a dated fact. It lives only in [next steps](../next_steps.md), so the two pages cannot disagree.

1. [ ] Planned: read the window-use ledger before choosing a test window
   - The [window-use ledger](../../research/programme/window-use-ledger.md) lists the periods already used to build or score a rule.
   - Almost no untouched historical window remains for stock-picking rules. Fresh data therefore mostly means prices collected after registration.
   - The ledger's closing notes on the Yahoo years from January 2025 explain why the held prices give no clean later window.
2. [ ] Planned: check coverage before registration
   - Verify that the collector covers every stock the rule could pick, including stocks that may later stop trading. Survivor-only data cannot show their losses.
   - Recheck coverage through the whole scoring window, and report any gap.
3. [ ] Planned: write the registration for a surviving rule
   - Use the blank form [forward-check registration template](../../research/stock-signals/forward-check/2026-MM-DD-forward-check-registration-TEMPLATE.md) for any surviving rule.
   - The draft [forward-check brief](../../research/stock-signals/forward-check/2026-11-28-forward-check-brief.md) applies only to survivors of choices 1 to 4 in the [November 26 agenda](../../research/programme/next-research-agenda-2026-11-26.md).
   - Count every rule and variant considered together as the family size.
   - Start only from a rule that came out of [Phase 3: Fast screen](fast-screen.md).
4. [ ] Planned: apply the forward-scoring counting rule below, then score once
   - Compare each collected session with the counting rule before it is scored.
5. [ ] Planned: report the result against SPY
   - Use the same dates, after costs and tax, with the measured size of any gap.

### Forward-scoring counting rule

- Both evaluation dates are fixed at registration. Neither moves afterward.
- The first session that counts is one that begins after the registration time.
- A price for an earlier session never counts, even if the collector fetched it after registration. For example, the collector could fetch Monday's prices on Wednesday. If Monday began before registration, Monday does not count.
- Record the registration time with its time zone.
- At each simulated decision, the rule may use only inputs that were available at that time.

### Links

- Where the prices come from: [forward collection](forward-collection.md#collector).
- Study folder: [forward-check](../../research/stock-signals/forward-check/README.md).
- Agenda this grew from: [research agenda of 2026-11-26](../../research/programme/next-research-agenda-2026-11-26.md).
