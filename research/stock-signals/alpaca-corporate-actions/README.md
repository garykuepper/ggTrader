# Alpaca corporate-action sample

This pilot requested records from 2016-01-01 through 2026-11-28 for the 20 symbols in the
forward-check sample and the later symbols SIVBQ and SAVEQ. It made 22 requests. Eight sampled
securities returned merger terms as acquired companies; SIVBQ and SAVEQ returned worthless
removals. CTL returned a name change. These selected cases do not measure overall coverage.
BBBY records relate to a later reuse of that symbol, and PXD appears as both a buyer and an
acquired company in different deals. A symbol alone does not prove a security's identity.

[Summary and request list](_summary.json) gives the raw-file hashes, record dates, identifiers,
deal roles and numeric terms. Duplicate records remain separate; buyer records receive no target
payout. `first_observed_at` is the request time, not the time the information first became public.
Alpaca can publish records late. The raw answers are in the ignored `raw/` folder and must stay
out of git until rights to keep and share them are settled. The summary was self-reviewed.

Run `code/run.py --help` for the pinned date options. Requests are read-only and need credentials
from the repository owner's `.env`; the script falls back to `/home/flynn/ggTrader/.env`.
