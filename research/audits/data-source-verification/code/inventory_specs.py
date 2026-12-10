"""Describe the held sources and the endpoints of the earlier candidate probes."""

from dataclasses import dataclass
from pathlib import Path

DATA = Path("/media/thesix/ggTrader-data")
MARKET = DATA / "market-data"
EXPLORE = MARKET / "kaggle/explore-2026-11-22"
KAGGLE = MARKET / "kaggle/2026-11-22"


@dataclass(frozen=True)
class Input:
    """One relation or file pattern contributing to a held source."""

    location: str | Path
    date_column: str | None = None
    where: str = ""
    reader: str = "sql"


@dataclass(frozen=True)
class HeldSpec:
    """The inputs and interpretation of a held source."""

    source_id: str
    family: str
    status: str
    stock_id: str
    inputs: tuple[Input, ...]
    public_date_column: str = "none"
    unblocks: str = ""
    note: str = ""


LOADED = "held-loaded"
FILES = "held-not-loaded"
YAHOO_FILTER = "venue = 'yfinance' AND interval = '1d'"
SEC_INDEX = "sec.index_entries_complete"
HELD_SOURCE_SPECS: tuple[HeldSpec, ...] = (
    HeldSpec(
        "crsp-daily",
        "equity",
        LOADED,
        "PERMNO",
        (Input("kaggle_crsp.daily", "date", "load_id = 1"),),
        note="The table includes stocks that ceased trading and omits delisting returns.",
    ),
    HeldSpec(
        "mcgill",
        "equity",
        LOADED,
        "PERMNO",
        (Input("kaggle_chars.mcgill", "date", "load_id = 2"),),
        unblocks="2 (earnings estimate revisions)",
        note="Estimate fields exist. The file's dated history of revisions is unverified.",
    ),
    HeldSpec(
        "crsp-derived-bars",
        "equity",
        LOADED,
        "PERMNO",
        (Input("market.daily_bars", "date", "load_id = 3"),),
        note="Derived from the CRSP daily source above.",
    ),
    HeldSpec(
        "yahoo-daily",
        "equity",
        LOADED,
        "ticker",
        (Input("public.ohlcv", "timestamp", YAHOO_FILTER),),
        note="Timestamps store UTC without an attached time zone.",
    ),
    HeldSpec(
        "frozen-yahoo",
        "equity",
        LOADED,
        "ticker",
        (Input("market.yahoo_daily_frozen_20261126", "timestamp", YAHOO_FILTER),),
    ),
    HeldSpec(
        "spy-1993-99",
        "equity",
        LOADED,
        "ticker",
        (Input("market.spy_daily_yahoo_1993_1999", "date"),),
        note="SPY is implicit in the table name.",
    ),
    HeldSpec(
        "sec-load-4",
        "filings",
        LOADED,
        "none",
        (Input("sec.fetched_files", "fetched_at", "load_id = 4"),),
        note="Fetch time records when ggTrader collected the file.",
    ),
    HeldSpec(
        "sec-load-5",
        "filings",
        LOADED,
        "none",
        (Input("sec.fetched_files", "fetched_at", "load_id = 5"),),
        note="Fetch time records when ggTrader collected the file.",
    ),
    HeldSpec(
        "sec-load-6",
        "filings",
        LOADED,
        "none",
        (Input(SEC_INDEX, "date_filed", "load_id = 6"),),
        "date_filed",
    ),
    HeldSpec(
        "sec-load-7",
        "filings",
        LOADED,
        "none",
        (Input("sec.filing_headers", "filed_date", "load_id = 7"),),
        "filed_date",
    ),
    HeldSpec(
        "sec-load-8",
        "filings",
        LOADED,
        "PERMNO",
        (Input("sec.death_labels", "last_date", "load_id = 8"),),
    ),
    HeldSpec(
        "sec-load-9",
        "filings",
        LOADED,
        "PERMNO",
        (Input("sec.death_labels", "last_date", "load_id = 9"),),
    ),
    HeldSpec(
        "spread",
        "equity",
        LOADED,
        "PERMNO",
        (Input("market.spread_monthly", "month_end", "load_id = 10"),),
        note="Monthly estimates of the gap between bid and ask prices.",
    ),
    HeldSpec(
        "sec-load-11",
        "filings",
        LOADED,
        "none",
        (Input(SEC_INDEX, "date_filed", "load_id = 11"),),
        "date_filed",
    ),
    HeldSpec(
        "osap-predictors",
        "equity",
        LOADED,
        "PERMNO",
        (Input("kaggle_chars.oap_predictors", "month_end", "load_id = 12"),),
        unblocks="7 (factor crowding)",
        note="Month labels do not establish when the predictors became public.",
    ),
    HeldSpec(
        "sp500-membership",
        "membership",
        LOADED,
        "ticker",
        (Input("universe.membership", "valid_from", "index_name = 'sp500'"),),
        unblocks="13 (index deletion history)",
        note="Membership rows include earlier versions and dates label interval starts.",
    ),
    HeldSpec(
        "sp500-membership-vintages",
        "membership",
        LOADED,
        "none",
        (Input("universe.loads", "coverage_end", "index_name = 'sp500'"),),
        note="A vintage is a saved version of the membership history. Counts are versions.",
    ),
    HeldSpec(
        "forward-collection",
        "equity",
        LOADED,
        "ticker",
        (
            Input("forward.loads", "day"),
            Input("forward.listing_snapshots", "day"),
            Input("forward.daily_bars", "day"),
            Input("forward.gaps", "day"),
            Input("forward.symbol_status", "last_seen"),
            Input("forward.shares_outstanding", "day"),
        ),
        note="Counts combine different record types. Capture time appears on collection runs.",
    ),
    HeldSpec(
        "form4-transactions",
        "filings",
        LOADED,
        "ticker",
        (Input("public.form4_transactions", "transaction_date"),),
        "filing_date",
        unblocks="1 (insider cluster buying); 6 (Form 144 vs Form 4)",
    ),
    HeldSpec(
        "gu-kelly-xiu",
        "equity",
        FILES,
        "PERMNO",
        (Input(EXPLORE / "gkx-han2022/datashare.csv", "DATE", reader="csv"),),
        unblocks="7 (factor crowding)",
    ),
    HeldSpec(
        "insider-trades",
        "filings",
        FILES,
        "ticker",
        (
            Input(
                EXPLORE / "us-sec-insider-trading-dataset-3m-transactions/"
                "insider_transactions_us.parquet",
                "date",
                reader="parquet",
            ),
        ),
        unblocks="1 (insider cluster buying); 6 (Form 144 vs Form 4)",
    ),
    HeldSpec(
        "sec-company-facts",
        "filings",
        FILES,
        "none",
        (Input(EXPLORE / "company-facts-2/facts.parquet", "end", reader="parquet"),),
        unblocks="7 (company measures)",
        note="Join to SEC submissions on adsh, the filing identifier, for the acceptance time "
        "and ticker.",
    ),
    HeldSpec(
        "sec-company-submissions",
        "filings",
        FILES,
        "ticker",
        (Input(EXPLORE / "company-facts-2/submissions.csv", "accepted", reader="csv"),),
        "accepted",
        note="Accompanies SEC company facts. Acceptance time belongs to the filing.",
    ),
    HeldSpec(
        "spy-holdings",
        "membership",
        FILES,
        "ticker",
        (
            Input(
                EXPLORE / "s-and-p-500-holdings-and-weights-spy-2000-2024/*.csv",
                "file year",
                reader="holdings",
            ),
        ),
        unblocks="13 (index deletion cross-check)",
        note="Only the year is specified by the filename.",
    ),
    HeldSpec(
        "sp500-membership-features",
        "membership",
        FILES,
        "ticker",
        (
            Input(
                EXPLORE / "s-and-p-500-quantitative-daily-features-and-pit-dataset/*.parquet",
                "Date",
                reader="parquet",
            ),
        ),
        unblocks="13 (index deletion history)",
        note="Effective dates do not establish when changes were announced.",
    ),
    HeldSpec(
        "quandl-wiki",
        "equity",
        FILES,
        "ticker",
        (Input(KAGGLE / "quandl-wiki/WIKI_PRICES.csv", "date", reader="csv"),),
    ),
    HeldSpec(
        "stooq",
        "multi-asset",
        FILES,
        "ticker",
        (Input(MARKET / "stooq/2026-11-22/extracted/data/daily/**/*.txt", "<DATE>", reader="csv"),),
        note="Covers the extracted US, world and macro files. Empty files contribute zero rows.",
    ),
    HeldSpec(
        "arandkei",
        "equity",
        FILES,
        "ticker",
        (Input(KAGGLE / "arandkei-delisted/*.csv", "DATE", reader="csv"),),
    ),
    HeldSpec(
        "finzdata",
        "equity",
        FILES,
        "ticker",
        (
            Input(KAGGLE / "finzdata-2008-2009/prices_2008_2009.csv", "date", reader="csv"),
            Input(KAGGLE / "finzdata-2008-2009/companies.csv", "last_trading_date", reader="csv"),
            Input(KAGGLE / "finzdata-2008-2009/survivorship_case_results.csv", reader="csv"),
        ),
        note="Combines price rows, a list of companies and a third-party test comparison.",
    ),
    HeldSpec(
        "fama-french",
        "reference",
        FILES,
        "none",
        (Input(Path("external/french/*.zip"), "period", reader="french"),),
        unblocks="7 (factor comparison)",
        note="Rows include repeated periods across separate tables. Periods use their first day.",
    ),
    HeldSpec(
        "shiller",
        "reference",
        FILES,
        "none",
        (Input(Path("external/shiller/ie_data.xls"), "Date", reader="shiller"),),
        note="Monthly labels use the first day. Early historical dates are valid for this "
        "source but excluded from the range by the audit's common date rule.",
    ),
    HeldSpec(
        "alpaca-spy-minute-bars",
        "equity",
        FILES,
        "ticker",
        (Input(DATA / "intraday_momentum_r9/chunks/minute_bars_*.json", "t", reader="bars"),),
        note="SPY is implicit in the chunk requests. Bar times label trading minutes.",
    ),
    HeldSpec(
        "alpaca-sip",
        "equity",
        FILES,
        "ticker",
        (Input("https://docs.alpaca.markets/docs/about-market-data-api", reader="catalog"),),
        note="SIP is Alpaca's consolidated US exchange feed. The provider catalog has no "
        "local table to count. Held minute bars and forward bars have their own rows.",
    ),
    HeldSpec(
        "massive",
        "equity",
        FILES,
        "ticker",
        (
            Input(
                Path("b5_option_a/pilot-2024-12-10-2026-12-09/blobs/*"),
                "session_date",
                reader="massive",
            ),
            Input(
                Path("c8_option_a/pilot-2024-12-09-2026-12-08/blobs/*"),
                "session_date",
                reader="massive",
            ),
        ),
        unblocks="B5 and C8 (prospective ETF price coverage)",
        note="Counts saved price observations in both research pilots. The two pilots may "
        "contain the same session and asset. Provider-wide counts are unavailable offline.",
    ),
    HeldSpec(
        "state-street",
        "fund actions",
        FILES,
        "ticker",
        (
            Input(
                Path("b5_option_a/pilot-2024-12-10-2026-12-09/issuer/ssga-*.xlsx"),
                "EX-DATE",
                reader="distributions",
            ),
        ),
        unblocks="B5 and C8 (SPY and BIL distribution checks)",
        note="The retained distribution workbook covers multiple funds. An ex-date is "
        "the first trading day without the payout and gives no announcement time.",
    ),
    HeldSpec(
        "proshares",
        "fund actions",
        FILES,
        "ticker",
        (
            Input("https://www.proshares.com/resources/data-downloads", reader="catalog"),
            Input(
                "https://www.proshares.com/resources/tax-and-filing-documents/tax-supplements",
                reader="catalog",
            ),
        ),
        unblocks="C8 (SSO split, distribution and tax checks)",
        note="Earlier work inspected issuer files. No retained source workbook was found "
        "in the held data. Issuer files are unmeasured in this offline run.",
    ),
)

# The audit JSON preserves the observations, while its report links to the endpoint catalog.
CANDIDATE_LOCATIONS = {
    "marketparquet": "https://marketparquet.com/guides/free-historical-stock-data",
    "jwigginton-sp500-eps": "https://huggingface.co/datasets/jwigginton/earnings-estimate-sp500",
    "chuyin-eps": "https://huggingface.co/datasets/chuyin0321/earnings-estimate-stocks",
    "equitai-pit-scores": "https://www.kaggle.com/datasets/equitai/point-in-time-us-equity-fundamental-scores",
    "finzdata-2008-delisted": "https://www.kaggle.com/datasets/finzdata/us-stocks-2008-2009-with-delisted-companies",
    "meliodaz-daily-crsp": "https://www.kaggle.com/datasets/meliodaz/daily-crsp-df",
    "meliodaz-crsp-68-24": "https://www.kaggle.com/datasets/meliodaz/crsp-with-mkt-ret-68-24",
    "options-dataset-hist": "https://api.github.com/repos/anahatsingh-ui/options-dataset-hist/contents",
    "dolthub-options": "https://www.dolthub.com/api/v1alpha1/post-no-preference/options/master?q=SHOW+TABLES",
    "finra-reg-sho": "https://www.finra.org/filing-reporting/adf-regulation-sho-pilot-program",
    "osbap-bond-panel": "https://openbondassetpricing.com/",
    "wikimedia-pageviews": "https://dumps.wikimedia.org/other/pageviews/2026/2026-11/pageviews-20261102-120000.gz",
    "sec-edgar-logs": "https://www.sec.gov/data-research/sec-markets-data/edgar-log-file-data-sets",
    "gdelt-v2": "http://data.gdeltproject.org/gdeltv2/lastupdate.txt",
    "sec-nport": "https://www.sec.gov/data-research/sec-markets-data/form-n-port-data-sets",
    "brauer-fx-etf-pdf": "https://ewfs.org/wp-content/uploads/2026/02/ETF_Exchange_Rate_Expectations_29.pdf",
    "peru-gdp-zenodo": "https://zenodo.org/api/records?q=Peru+GDP+real-time",
    "sffed-usmpd": (
        "https://www.frbsf.org/research-and-insights/data-and-indicators/"
        "us-monetary-policy-event-study-database/"
    ),
    "cboe-vix3m": "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv",
    "fraser-h15": "https://fraser.stlouisfed.org/title/h15-selected-interest-rates-86",
    "chicagofed-nfci": "https://www.chicagofed.org/-/media/publications/nfci/nfci-data-series-csv.csv",
    "bis-cbpol": "https://data.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/D.US?lastNObservations=5&format=csv",
    "eia-natgas": "https://www.eia.gov/dnav/ng/ng_pri_fut_s1_d.htm",
    "eia-heating-oil": "https://www.eia.gov/dnav/pet/pet_pri_fut_s1_d.htm",
    "turtletrader-futures": "https://www.turtletrader.com/hpd/",
}
CANDIDATE_LINKS = {
    "jwigginton-sp500-eps": "2 (earnings estimate revisions)",
    "chuyin-eps": "2 (earnings estimate revisions)",
    "equitai-pit-scores": "7 (factor crowding)",
    "options-dataset-hist": "14 (option skew)",
    "dolthub-options": "14 (option skew)",
    "finra-reg-sho": "3 (short interest); 5 (short sellers)",
    "wikimedia-pageviews": "8 (retail attention)",
    "sec-edgar-logs": "8 (retail attention)",
    "gdelt-v2": "A8 (news sentiment)",
    "brauer-fx-etf-pdf": "A6 (ETF-implied FX expectations)",
    "sffed-usmpd": "B2 (FOMC country ETF price discovery)",
    "cboe-vix3m": "B6 (VIX term structure)",
    "chicagofed-nfci": "B12 (financial conditions)",
    "bis-cbpol": "A21 (dollar carry)",
    "eia-natgas": "A2 (commodity carry); A4 (futures basis)",
    "eia-heating-oil": "A2 (commodity carry); A4 (futures basis)",
    "turtletrader-futures": "A2 (commodity carry); A4 (futures basis)",
}
