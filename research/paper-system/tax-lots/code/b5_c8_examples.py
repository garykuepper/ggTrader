"""Run six isolated synthetic tax-lot examples for the B5/C8 accounting audit."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from ggTrader.utils.study import bootstrap

bootstrap(__file__)

from tax_lots import InsufficientCash, TaxLotBook, TaxParams  # noqa: E402


def _book(cash: float) -> TaxLotBook:
    return TaxLotBook(TaxParams(), cash=cash)


def _basis(book: TaxLotBook) -> float:
    return sum(lot.qty * lot.per_share for lot in book._lots)


def run_examples() -> dict[str, dict[str, float | bool]]:
    """Exercise dated synthetic inputs and return observable amounts."""
    t = pd.Timestamp
    results = {}
    b = _book(1000)
    b.buy("X", 10, 100, t("2023-01-01"))
    b.sell("X", 2, 150, t("2025-01-02"))
    b.dividend("X", 1, t("2025-01-02"), True)
    results["january"] = {
        "tax_2024": b.year_end(2024, t("2025-01-02")),
        "tax_2025": b.year_end(2025, t("2025-12-31")),
        "cash": b.cash,
        "basis": _basis(b),
    }
    b = _book(1300)
    b.buy("X", 10, 50, t("2023-01-01"))
    b.buy("X", 10, 80, t("2024-12-01"))
    b.sell("X", 5, 100, t("2025-01-02"))
    results["mixed"] = {
        "tax": b.year_end(2025, t("2025-12-31")),
        "cash": b.cash,
        "basis": _basis(b),
    }
    b = _book(1400)
    b.buy("X", 10, 100, t("2024-01-01"))
    b.buy("X", 5, 80, t("2024-12-02"))
    b.sell("X", 10, 70, t("2025-01-01"))
    tax = b.year_end(2025, t("2025-12-31"))
    results["replacement"] = {"tax": tax, "cash": b.cash, "basis": _basis(b), "carry_st": b.cf_st}
    b = _book(1000)
    b.buy("X", 10, 100, t("2024-01-01"))
    b.sell("X", 5, 200, t("2024-12-31"))
    tax_2024 = b.year_end(2024, t("2024-12-31"))
    b.buy("Y", 10, 100, t("2025-01-01"))
    b.sell("X", 0.6, 200, t("2025-04-15"))
    b.pay_tax(120, t("2025-04-15"))
    tax_2025 = b.year_end(2025, t("2025-12-31"))
    results["funding"] = {
        "tax_2024": tax_2024,
        "tax_2025": tax_2025,
        "cash": b.cash,
        "basis": _basis(b),
        "unpaid": b.unpaid_tax,
    }
    b = _book(1000)
    b.buy("X", 10, 100, t("2024-01-01"))
    b.sell("X", 10, 200, t("2024-12-31"))
    b.year_end(2024, t("2024-12-31"))
    b.buy("Y", 20, 100, t("2025-01-01"))
    try:
        b.pay_tax(240, t("2025-01-02"))
        rejected = False
    except InsufficientCash:
        rejected = True
    results["insufficient"] = {
        "rejected": rejected,
        "cash": b.cash,
        "basis": _basis(b),
        "unpaid": b.unpaid_tax,
    }
    b = _book(1300)
    b.buy("X", 10, 50, t("2023-01-01"))
    b.buy("X", 10, 80, t("2024-12-01"))
    estimate = b.liquidation_value({"X": 100}, t("2025-01-02"))
    cash = b.terminal_liquidate({"X": 100}, t("2025-01-02"))
    results["terminal"] = {"estimate": estimate, "cash": cash, "basis": _basis(b)}
    return results


def main() -> None:
    """Print the isolated examples as JSON."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(run_examples(), sort_keys=True))


if __name__ == "__main__":
    main()
