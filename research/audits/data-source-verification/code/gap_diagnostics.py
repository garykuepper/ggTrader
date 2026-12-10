"""Measure how a single daily return contributes to an observed monthly gap."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def measure_daily_gap(
    month: dict[str, Any], crsp: pd.DataFrame, yahoo_closes: pd.Series
) -> dict[str, Any]:
    """Retain daily evidence and recompute the month after replacing one return."""
    start, end = pd.Timestamp(month["previous_day"]), pd.Timestamp(month["crsp_last_day"])
    crsp_days = crsp.set_index("date").sort_index().loc[start:end]
    crsp_daily = crsp_days[["prc", "ret"]].rename(
        columns={"prc": "crsp_raw_price", "ret": "crsp_total_return"}
    )
    yahoo = yahoo_closes.loc[start:end].abs()
    yahoo = yahoo.where(np.isfinite(yahoo) & yahoo.gt(0)).dropna()
    yahoo_daily = yahoo.rename("yahoo_adjusted_close").to_frame()
    yahoo_daily["yahoo_return"] = yahoo.pct_change(fill_method=None)

    daily = crsp_daily.join(yahoo_daily, how="outer").sort_index()
    # The first close anchors the interval, so its incoming return stays outside it.
    returns = crsp_daily.loc[crsp_daily.index > start, "crsp_total_return"]
    differences = (returns - yahoo_daily["yahoo_return"]).dropna()
    largest = None
    if not differences.empty:
        day = differences.abs().idxmax()
        yahoo_return = yahoo_daily.at[day, "yahoo_return"]
        replaced = returns.mask(returns.index == day, yahoo_return)
        adjusted_month = (1 + replaced).prod(skipna=False) - 1
        yahoo_month = yahoo.iloc[-1] / yahoo.iloc[0] - 1
        largest = {
            "date": day.date().isoformat(),
            "crsp_total_return": returns.at[day],
            "yahoo_return": yahoo_return,
            "difference_pts": differences.at[day] * 100,
            "monthly_residual_pts": (adjusted_month - yahoo_month) * 100,
        }
    return {
        **month,
        "crsp_only_dates": crsp_daily.index.difference(yahoo.index).strftime("%Y-%m-%d").tolist(),
        "yahoo_only_dates": yahoo.index.difference(crsp_daily.index).strftime("%Y-%m-%d").tolist(),
        "largest_daily_gap": largest,
        "daily": daily.assign(date=daily.index.strftime("%Y-%m-%d")).to_dict("records"),
    }
