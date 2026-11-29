# Market benchmark consistency check

From 1998-01-01 through 1998-01-31, all 20 trading dates matched. CRSP is the Center for Research
in Security Prices; load 1 is the selected imported version of its data. The French series is
Kenneth French's published market factor, a broad stock-market return less the Treasury bill rate.
The largest daily difference
was 0.0637 percentage points on January 12, when CRSP returned 0.6963% and French 0.76%.
Compounded over the month, CRSP returned 0.4609% and French 0.5487%, a difference of
−0.0879 percentage points (CRSP minus French). The French market factor excludes the daily
Treasury bill return; we added that return before compounding. Both inputs draw on CRSP and use
different inclusion rules, so this is a consistency check, not independent proof. French's
factor figures are rounded to hundredths of a percent. These figures were self-reviewed.

The [raw comparison](_comparison.json) records each date, both returns and the source file's
size, version header and SHA-256 hash (a file fingerprint). The 178,326-byte French zip is ignored in `raw/`; download it from the
URL in that JSON to reproduce. Run `code/run.py --help` for the pinned dates. CRSP load 1 is
read in a server-enforced read-only session.
