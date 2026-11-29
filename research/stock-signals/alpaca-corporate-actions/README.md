# Alpaca corporate-action sample

This pilot requested records from 2016-01-01 through 2026-11-28 for the 20 symbols in the
forward-check sample and the later symbols SIVBQ and SAVEQ. It made 22 requests. Eight sampled
securities returned merger terms as acquired companies; SIVBQ and SAVEQ returned worthless
removals. CTL returned a name change. These selected cases do not measure overall coverage.
Nine of the 20 sampled symbols (AET, MON, CELG, RTN, VIAB, DPS, FRC, SBNY, and the original
BBBY company) have no ending record. Every merger before 2020 in the sample is missing, as are
worthless-removal records for the two failed banks. Of 20 BBBY records, 16 are 2016–2020
dividends of the original company and four are 2025–2026 records from the reused symbol.
RTN's April 2020 merger is also missing.
PXD appears as both a buyer and an
acquired company in different deals. A symbol alone does not prove a security's identity.
Security identifiers (CUSIPs) may be current codes written onto old records, as the CTL to LUMN
example suggests; this remains unverified.

[Summary and request list](_summary.json) gives the raw-file hashes, record dates, identifiers,
deal roles and numeric terms. Duplicate records remain separate; buyer records receive no target
payout. `first_observed_at` is the request time, not the time the information first became public.
An earlier PXD probe produced the same response hash as the saved PXD request; its request
parameters and time were not retained, so it is not included in the 22-request list.
Alpaca can publish records late. The raw answers are in the ignored `raw/` folder and must stay
out of git until rights to keep and share them are settled. The summary was self-reviewed.

Run `code/run.py --help` for the pinned date options and `--saved` to rebuild from saved responses.
Requests are read-only and need credentials
from the repository owner's `.env`; worktrees fall back to the main checkout's `.env`.
