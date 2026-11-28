# Bankruptcy candidates

The Florida-UCLA-LoPucki Bankruptcy Research Database is the source of the bankruptcy cases;
its creators claim copyright in the selection and organization of the data and certain protocols.
[Use conditions](https://lopucki.law.ufl.edu/conditions_of_use.php) require this attribution.
The archived source is on local storage and its hash and size are in [_manifest.json](_manifest.json).

For 2000-01-01 through 2022-12-31, exact names after punctuation and case normalization and
matching filing and final trading calendar years produced 22 candidate pairs from 1,589 named
ended securities and 1,218 cases. See [_candidates.json](_candidates.json). These are leads for
checking actual plans, not confirmed identities or losses. The exact-year and exact-name rules
miss cases, and an ended series need not mean bankruptcy. The CRSP daily and stock-spans tables
have no company names: the most recent name on or before the last bar comes from McGill load 2,
which starts in 2000, joined by CRSP stock number. Release 1 is used; this is not a complete
list of all dead stocks. This result was self-reviewed.

`DistribEquity` is the total dollars for common and preferred holders combined, is only partially
complete, and blank means unknown. No field here is treated as a common-stock loss. Check the
actual plan and the share class before drawing conclusions. Run `code/run.py --help` for options;
the database connection is read-only.
