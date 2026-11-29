"""Render the registered screen's results as a Markdown table."""

import argparse
import json
import math
from collections import defaultdict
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


def annual_values(cell: dict) -> dict[str, float]:
    """Calculate calendar-year account changes from saved month ends."""
    ends = {date[:4]: value for date, value in cell["account_value_month_end"]}
    previous = 100_000.0
    returns = {}
    for year, value in ends.items():
        returns[year] = value / previous - 1
        previous = value
    return returns


def contributions(cell: dict) -> dict[str, float]:
    """Allocate account tax to profitable stocks in proportion to their net cash gains.

    This is an accounting convention, not the tax caused by each individual stock.
    """
    flows = defaultdict(float)
    cost = cell["cost"]
    for trade in cell["trades"]:
        quantity = trade["qty"]
        value = quantity * trade["price"]
        flows[trade["symbol"]] -= value + abs(value) * cost
    positive = sum(max(value, 0.0) for value in flows.values())
    if positive == 0 and cell["tax_paid"]:
        raise ValueError("Cannot allocate tax without positive stock gains")
    return {
        symbol: value - cell["tax_paid"] * max(value, 0.0) / positive if positive else value
        for symbol, value in flows.items()
    }


def concentration(cell: dict) -> tuple[int, list[tuple[str, float]], float, float]:
    """Calculate stock and year concentration with a reconciled allocation."""
    values = contributions(cell)
    ranked = sorted(values.items(), key=lambda item: item[1], reverse=True)
    gain = cell["after_tax_final"] - 100_000.0
    if not math.isclose(sum(values.values()), gain, abs_tol=0.05):
        raise ValueError("Stock cash flows do not reconcile to after-tax account gain")
    years = annual_values(cell)
    logs = [math.log1p(value) for value in years.values()]
    return (
        len(values),
        ranked[:3],
        sum(v for _, v in ranked[:10]) / gain,
        sum(sorted(logs, reverse=True)[:3]) / sum(logs),
    )


def render_periods(screen: dict) -> str:
    """Compare saved account values in three calendar periods."""
    spy = screen["comparison"]
    spy_years = annual_values(spy)
    lines = [
        "| Measure | Loss % | 2001–2002 total | 2003–2023 per year | "
        "2014–2023 per year | Years ahead of SPY (of 23) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    selected = [spy] + [
        c
        for c in screen["cells"]
        if c["measure"] in ("dolvol_126d", "ivol_capm_252d") and c["cost"] == 0.00183
    ]
    for cell in selected:
        ends = {date[:4]: value for date, value in cell["account_value_month_end"]}
        years = annual_values(cell)
        ahead = sum(years[y] > spy_years[y] for y in spy_years)
        name = cell.get("measure", "SPY")
        loss = f"{cell['dead_stock_loss'] * 100:.0f}" if "measure" in cell else "—"
        first = ends["2002"] / 100_000 - 1
        later = (ends["2023"] / ends["2002"]) ** (1 / 21) - 1
        recent = (ends["2023"] / ends["2013"]) ** (1 / 10) - 1
        lines.append(
            f"| {name} | {loss} | {first * 100:.2f}% | {later * 100:.2f}% | "
            f"{recent * 100:.2f}% | {ahead if name != 'SPY' else '—'} |"
        )
    return "\n".join(lines)


def render_context(screen: dict) -> str:
    """Show comparator concentration and dead-exit counts from saved results."""
    spy = screen["comparison"]
    years = annual_values(spy)
    logs = [math.log1p(value) for value in years.values()]
    share = sum(sorted(logs, reverse=True)[:3]) / sum(logs)
    ends = {date[:4]: value for date, value in spy["account_value_month_end"]}
    pretax = (ends["2023"] + spy["tax_paid"]) / ends["2022"] - 1
    before_final = ends["2023"] + spy["tax_paid"]
    before_2003 = (before_final / ends["2002"]) ** (1 / 21) - 1
    before_2014 = (before_final / ends["2013"]) ** (1 / 10) - 1
    counts = [
        f"{cell['measure']}: {cell['n_dead_exits']}"
        for cell in screen["cells"]
        if cell["cost"] == 0.00183
        and cell["dead_stock_loss"] == 0
        and cell["measure"]
        in ("rvol_21d", "rmax1_21d", "prc_highprc_252d", "dolvol_126d", "ivol_capm_252d")
    ]
    volume = next(
        c
        for c in screen["cells"]
        if c["measure"] == "dolvol_126d" and c["cost"] == 0.00183 and not c["dead_stock_loss"]
    )
    volume_years = annual_values(volume)
    ahead = sum(volume_years[y] > years[y] for y in years)
    adjusted = (
        ahead - int(volume_years["2023"] > years["2023"]) + int(volume_years["2023"] > pretax)
    )
    return (
        f"SPY best three years' share: {share * 100:.1f}%. "
        f"SPY 2023 before final tax: {pretax * 100:.2f}%; "
        f"after final tax: {years['2023'] * 100:.2f}%.\n\n"
        f"SPY before final tax: 2003–2023 {before_2003 * 100:.2f}% per year; "
        f"2014–2023 {before_2014 * 100:.2f}% per year.\n\n"
        f"Dead exits (lower cost, zero loss): {', '.join(counts)}.\n\n"
        f"Low volume (lower cost, zero loss): {volume['n_trades']:,} trades; "
        f"mean yearly turnover {volume['mean_yearly_turnover']:.2f} times.\n\n"
        f"Low volume 2023: {volume_years['2023'] * 100:.2f}%; "
        f"years ahead: {ahead}; replacing only SPY's 2023 with its pre-final-tax return: "
        f"{adjusted}."
    )


def render_detail(screen: dict, details: dict[str, dict]) -> str:
    """Render concentration and calendar-year results for all settings."""
    lines = [
        "| Measure | Cost % | Loss % | Stocks | Top three allocated gains ($) | "
        "Top 10 share | Best 3 years share | Dead exits | Loss impact ($) | "
        "Share of zero-loss gain |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in ("dolvol_126d", "ivol_capm_252d"):
        cells = details[name]["cells"]
        for cell in cells:
            count, top, stock_share, year_share = concentration(cell)
            baseline = next(
                c for c in cells if c["cost"] == cell["cost"] and not c["dead_stock_loss"]
            )
            impact = baseline["after_tax_final"] - cell["after_tax_final"]
            leaders = ", ".join(f"{symbol} {value:,.2f}" for symbol, value in top)
            lines.append(
                f"| {name} | {cell['cost'] * 100:.3f} | {cell['dead_stock_loss'] * 100:.0f} | "
                f"{count} | {leaders} | {stock_share * 100:.1f}% | {year_share * 100:.1f}% | "
                f"{cell['n_dead_exits']} | {impact:,.2f} | "
                f"{impact / (baseline['after_tax_final'] - 100_000) * 100:.1f}% |"
            )
    spy = annual_values(screen["comparison"])
    names = list(details)
    for cost in (0.00183, 0.005):
        for loss in (0.0, 0.5, 1.0):
            series = {
                name: annual_values(
                    next(
                        c
                        for c in details[name]["cells"]
                        if c["cost"] == cost and c["dead_stock_loss"] == loss
                    )
                )
                for name in names
            }
            lines.extend(
                [
                    "",
                    f"### Cost {cost * 100:.3f}%, loss {loss * 100:.0f}%",
                    "",
                    "| Year | SPY | " + " | ".join(names) + " |",
                    "| --- | " + " | ".join(["---:"] * (len(names) + 1)) + " |",
                ]
            )
            for year, value in spy.items():
                numbers = [value, *(series[name][year] for name in names)]
                lines.append(f"| {year} | " + " | ".join(f"{v * 100:.2f}%" for v in numbers) + " |")
    return "\n".join(lines)


def main() -> None:
    """Print the table from the supplied raw screen file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("screen", type=Path)
    parser.add_argument(
        "--detail", action="store_true", help="Include concentration and annual tables"
    )
    args = parser.parse_args()
    screen = json.loads(args.screen.read_text())
    if args.detail:
        names = dict.fromkeys(cell["measure"] for cell in screen["cells"])
        details = {
            name: json.loads((args.screen.parent / f"_screen_detail_{name}.json").read_text())
            for name in names
        }
        print(render_periods(screen))
        print()
        print(render_context(screen))
        print()
        print(render_detail(screen, details))
    else:
        print(render(screen))


if __name__ == "__main__":
    main()
