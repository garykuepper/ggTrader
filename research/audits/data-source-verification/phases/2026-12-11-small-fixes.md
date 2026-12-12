# Data source verification: small checks addendum

**Date:** 2026-12-11

This addendum preserves the original scoreboard text. The scoreboard itself is unchanged.

## meliodaz-crsp-68-24

Original scoreboard fields (unchanged):

> verdict: usable with a fix
>
> stated_use: Identify and independently check the held CSV before considering it as another price input.
>
> limitation: The publisher's filename matches a held file. The audit skipped the remote copy.
>
> fix: Compare the publisher's version and fingerprint against the retained CSV.
>
> fix_size: 1–2 hours
>
> earliest_usable: Unverified. The remote file was skipped.
>

The December 12, 2026 Kaggle CLI download and the retained CSV have the same SHA-256, a file fingerprint: `6e11886168d81035b095f7576cd23765d6824b02fba2de7ea9067bd214b3592d`. Both contain 95,844,006 data records and 5,263,006,843 bytes, with the same eight columns: `PERMNO`, `date`, `SHRCD`, `EXCHCD`, `PRC`, `RET`, `SHROUT`, `vwretd`. Since their fingerprints match, there are no differing bytes to locate. [Raw comparison](2026-12-11-small-fixes-crsp.json) and [download manifest](/media/thesix/ggTrader-data/data-source-small-fixes-2026-12-12-0701/MANIFEST.json).

Kaggle's listing reports the dataset's last update as `2025-05-31T04:45:57.993000` and the file creation time as `2025-05-31T04:48:19.286000`; the listing did not provide a version number or timezone. Matching files establish that this retained copy matches the file served by the publisher at download time. The match does not independently verify the underlying CRSP-derived values, historical availability or redistribution rights.

Suggested `fix_size`: **unestimated for independent value checks**. Suggested `limitation`: “The retained file and the publisher's December 12, 2026 copy have identical fingerprints, 95,844,006 records and eight columns. Publisher version number, independent value accuracy, historical availability and redistribution rights remain unverified.”

## stooq

Original scoreboard fields (unchanged):

> verdict: usable with a fix
>
> stated_use: Calendar dates only. Compare retrospective prices for a selected set of instruments.
>
> limitation: The files mix markets and the first accepted date may be a placeholder. Check the instrument IDs, earliest observations and historical price adjustments in the subset (estimated 1–2 days).
>
> fix: Check the instrument IDs, earliest observations and historical price adjustments in the subset.
>
> fix_size: 1–2 days
>
> earliest_usable: not verified — date labels carry no publication or revision history.
>

The scan read 16,826 files; nine had no valid dated record. Of all files, 2,255 have an earliest valid calendar date before 2005-02-25. The earliest is 1792-03-01 for `XAGUSD`, in `world/currencies/major/xagusd.txt`. The earlier report's 1900-01-01 was the scan's lower acceptance cutoff, not the earliest date in the archive: `10YUSY.B` begins 1871-01-01 and `^AOR` begins 1875-01-01. The dates alone do not verify the instruments or historical prices.

An instrument ID is a label in a file. `IQEI.US` and `IQEL.US` each occur in two files, one in the `nysemkt etfs` folder and one in `nyse etfs/1`; whether the two copies identify the same instrument is unresolved. The earliest 1792 instrument ID's meaning also needs independent confirmation. The complete per-file dates and repeated IDs are in [raw evidence](2026-12-11-small-fixes.json). The files mix markets; date labels do not establish publication time or revisions, and price adjustments remain unchecked.

Suggested `fix_size`: **unestimated for a selected subset**. Suggested `limitation`: “The full archive has 2,255 files starting before 2005-02-25; its earliest valid record is 1792-03-01. IQEI.US and IQEL.US occur in two market folders each. Verify selected instrument identities, early values, adjustments and release history before use.”

## arandkei

Original scoreboard fields (unchanged):

> verdict: usable with a fix
>
> stated_use: Calendar dates only. Cross-check selected stocks' retrospective price histories through delisting.
>
> limitation: The sample has unreadable dates. Correct or exclude those records and compare the selected exits against an independent history (estimated 1–2 days).
>
> fix: Correct or exclude those records and compare the selected exits against an independent history.
>
> fix_size: 1–2 days
>
> earliest_usable: not verified — the file has price dates without a verified historical vintage.
>

A ticker is a short trading symbol, and matching symbols do not prove that two records describe the same company. The scan excluded 31 rows with unreadable dates. It found 1,627 rows labelled `0` in the AKRO file and 7,468 rows labelled `ADVL` in the AVDL file, so neither file supplies a trustworthy exit through the filename alone. After excluding those two incomplete files, 18 files have a last valid price date for the symbol named in their file. The held Finzdata company list contains zero matching symbols.

The held WIKI price archive has four matching symbols, but no verified company matches or exit-date matches: its last price may be its coverage limit, and common upstream data is not ruled out. WIKI ends 2018-03-27 for each: AHL's other-file last price is 2026-02-23 (2,890 calendar days later), MOFG 2026-02-13 (2,880 days), ZEUS 2026-02-12 (2,879 days), and THS 2026-02-10 (2,877 days). These are gaps between observed last prices, not measured exit-date errors. [Raw evidence](2026-12-11-small-fixes.json).

Suggested `fix_size`: **unestimated**. Suggested `limitation`: “The retained independent histories do not verify any selected company exit: Finzdata has no matching ticker and four WIKI ticker sightings stop in 2018, well before the other files. Resolve company identity, source independence, missing dates and mismatched ticker fields before comparing exits.”
