# Bankruptcy candidates

The Florida-UCLA-LoPucki Bankruptcy Research Database is the source of the bankruptcy cases;
its creators claim copyright in the selection and organization of the data and certain protocols.
[Use conditions](https://lopucki.law.ufl.edu/conditions_of_use.php) require this attribution.
The archived source is on local storage; its size and SHA-256 (a file fingerprint) are checked
against [_manifest.json](_manifest.json) before reading.

For 2000-01-01 through 2022-12-31, exact names after punctuation and case normalization and
matching filing and final trading calendar years produced 22 candidate pairs. A second route
matches CUSIP-6, the first six characters of a security identifier, with filing year within one
year of the final stock date: 133 pairs, including 113 in the exact year. Among 8,093 ended
securities, 1,589 (19.6%) have a name; 863 cases were filed in the period, out of 1,218 cases
in the full 1980–2022 file. See [_candidates.json](_candidates.json). These are leads for
checking actual plans, not confirmed identities or losses. The exact-year and exact-name rules
miss cases, and an ended series need not mean bankruptcy. CRSP is the Center for Research in
Security Prices; stock spans describe the first and last dates of a stock's recorded series.
The CRSP daily and stock-spans tables have no company names: the most recent name and identifier
on or before the last bar come from McGill's company-characteristics dataset, load 2, which starts
in 2000, joined by CRSP stock number. Release 1 is the selected published data version; this is not a complete
list of all dead stocks. This result was self-reviewed.

Twenty pairs appear in both routes, giving 135 distinct stock-and-case pairs. The 133 identifier
matches involve 131 distinct stocks because NRG and Hercules Offshore each match two cases.
Identifier matches inherit errors in the source file: stock number 86155, CUMULUS MEDIA A,
incorrectly matches case 1114, Real Industry. LoPucki swapped the CUSIP-6 values for cases
1114 and 1115; Cumulus's actual case is 1115, which both routes miss. The false pair remains in
the results with a warning.

`DistribEquity` is the total dollars for common and preferred holders combined, is only partially
complete, and blank means unknown. No field here is treated as a common-stock loss. Check the
actual plan and the share class before drawing conclusions. Run `code/run.py --help` for options;
the database connection is read-only.
