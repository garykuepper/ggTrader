"""Render the registered screen's results as a Markdown table."""

import argparse
import json
from pathlib import Path


def render(data: dict) -> str:
    """Render every saved cell against the saved SPY comparison."""
    spy = data["comparison"]["cagr_after_tax"] * 100
    lines = [
        "| Measure | Cost % | Loss % | Annual return % | Difference points | "
        "Drawdown % | Trades | Dead exits | Tax $ | Costs $ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cell in data["cells"]:
        annual = cell["cagr_after_tax"] * 100
        lines.append(
            f"| {cell['measure']} | {cell['cost'] * 100:.3f} | "
            f"{cell['dead_stock_loss'] * 100:.0f} | {annual:.2f} | {annual - spy:+.2f} | "
            f"{cell['max_drawdown_pct']:.2f} | {cell['n_trades']:,} | "
            f"{cell['n_dead_exits']:,} | {cell['tax_paid']:,.2f} | "
            f"{cell['cost_paid']:,.2f} |"
        )
    return "\n".join(lines)


def main() -> None:
    """Print the table from the supplied raw screen file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    args = parser.parse_args()
    print(render(json.loads(args.screen.read_text())))


if __name__ == "__main__":
    main()
