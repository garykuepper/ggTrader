"""Rank measures using the latest available stock observation."""

import numpy as np
import pandas as pd


def rank_scores(
    frame: pd.DataFrame, measure: str, higher_is_better: bool, decision_date: pd.Timestamp
) -> pd.Series:
    """Return signed measure values for current, nonmissing stock observations."""
    rows = frame.loc[pd.to_datetime(frame["date"]) <= decision_date].sort_values(
        ["date", "permno"], kind="stable"
    )
    rows = rows.drop_duplicates("permno", keep="last")
    rows = rows.loc[pd.to_datetime(rows["date"]) >= decision_date - pd.Timedelta(days=35)]
    rows = rows.dropna(subset=["permno", measure])
    scores = rows.set_index("permno")[measure].astype(float)
    scores = scores[np.isfinite(scores)]
    return scores if higher_is_better else -scores


def scores_by_month(
    frame: pd.DataFrame, measure: str, higher_is_better: bool, decision_dates: list[pd.Timestamp]
) -> pd.DataFrame:
    """Return one row of scores for each decision date."""
    return pd.DataFrame(
        {date: rank_scores(frame, measure, higher_is_better, date) for date in decision_dates}
    ).T
