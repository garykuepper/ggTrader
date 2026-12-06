"""Alpaca paper trading broker adapter."""

from __future__ import annotations

import logging
import os
from datetime import date

from alpaca.data.enums import CorporateActionsType
from alpaca.data.historical.corporate_actions import CorporateActionsClient
from alpaca.data.requests import CorporateActionsRequest
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

from ggTrader.paper.dividend_check import normalize_since
from ggTrader.paper.split_check import compute_split_corrections
from ggTrader.utils.config import _load_env

_log = logging.getLogger(__name__)


class AlpacaBroker:
    """Thin wrapper around alpaca-py TradingClient for paper trading."""

    def __init__(self) -> None:
        _load_env()
        key = os.environ.get("APCA_API_KEY_ID")
        secret = os.environ.get("APCA_API_SECRET_KEY")
        if not key or not secret:
            raise ValueError("APCA_API_KEY_ID and APCA_API_SECRET_KEY must be set in .env")
        self._key = key
        self._secret = secret
        self._client = TradingClient(key, secret, paper=True)

    def get_account(self) -> dict:
        """Return cash, portfolio value, last equity, buying power and multiplier as floats.

        last_equity is None when it is missing or does not convert to a float; NaN, infinity,
        zero and negative values pass through, and the later risk check halts on all of them.
        """
        acct = self._client.get_account()
        try:
            last_equity = float(getattr(acct, "last_equity", None))
        except (TypeError, ValueError):
            last_equity = None
        return {
            "cash": float(acct.cash),
            "portfolio_value": float(acct.portfolio_value),
            "last_equity": last_equity,
            "buying_power": float(acct.buying_power),
            "multiplier": float(acct.multiplier),
        }

    def get_positions(self) -> dict[str, dict]:
        """Return the open positions keyed by symbol, with their values and P&L as floats.

        unrealized_pl, unrealized_plpc and change_today are None when the broker omits them. A
        missing qty, market_value, current_price, avg_entry_price or cost_basis raises. The first
        read of a run then stops it before any order; a failed post-trade read skips the snapshot.
        """
        positions = self._client.get_all_positions()
        return {
            p.symbol: {
                "qty": float(p.qty),
                "market_value": float(p.market_value),
                "current_price": float(p.current_price),
                "avg_entry": float(p.avg_entry_price),
                "unrealized_pl": float(p.unrealized_pl) if p.unrealized_pl is not None else None,
                "unrealized_plpc": float(p.unrealized_plpc)
                if p.unrealized_plpc is not None
                else None,
                "change_today": float(p.change_today) if p.change_today is not None else None,
                "cost_basis": float(p.cost_basis),
            }
            for p in positions
        }

    def get_untradable(self, symbols: list[str]) -> set[str]:
        """Symbols the broker currently marks `tradable: false`.

        A merger or delisting can leave a paper position un-exitable (AVB,
        merged into EQR 2026-08-17, is `inactive` and never converted).
        """
        return {s for s in symbols if not self._client.get_asset(s).tradable}

    def submit_buy(self, symbol: str, notional: float, client_order_id: str) -> str:
        """Submit a DAY market buy for a dollar amount; return the broker order id.

        The amount is rounded to cents.
        """
        req = MarketOrderRequest(
            symbol=symbol,
            notional=round(notional, 2),
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY,
            client_order_id=client_order_id,
        )
        order = self._client.submit_order(req)
        return str(order.id)

    def submit_sell(self, symbol: str, qty: float, client_order_id: str) -> str:
        """Submit a DAY market sell for a share quantity; return the broker order id."""
        req = MarketOrderRequest(
            symbol=symbol,
            qty=qty,
            side=OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
            client_order_id=client_order_id,
        )
        order = self._client.submit_order(req)
        return str(order.id)

    def get_order(self, order_id: str) -> dict:
        """Return the normalized fields of the order with this broker order id."""
        return self._normalize_order(self._client.get_order_by_id(order_id))

    def get_order_by_client_id(self, client_order_id: str) -> dict:
        """Return the normalized fields of the order with this client order id."""
        return self._normalize_order(self._client.get_order_by_client_id(client_order_id))

    @staticmethod
    def _normalize_order(o: object) -> dict:
        """Normalize broker order fields without inventing missing fill values."""
        return {
            "id": str(o.id),
            "client_order_id": o.client_order_id,
            "symbol": o.symbol,
            "side": o.side.value if hasattr(o.side, "value") else str(o.side),
            "qty": float(o.qty) if o.qty is not None else None,
            "notional": float(o.notional) if o.notional is not None else None,
            "filled_qty": float(o.filled_qty) if o.filled_qty is not None else None,
            "filled_avg_price": float(o.filled_avg_price)
            if o.filled_avg_price is not None
            else None,
            "status": o.status.value if hasattr(o.status, "value") else str(o.status),
        }

    def get_clock(self) -> dict:
        """Return whether the market is open, with the next open and close times as strings."""
        clock = self._client.get_clock()
        return {
            "is_open": clock.is_open,
            "next_open": str(clock.next_open),
            "next_close": str(clock.next_close),
        }

    def _get_corporate_action_splits(
        self, symbols: list[str], since: date
    ) -> dict[str, list[tuple[date, float]]]:
        """Query Alpaca's corporate-actions feed for forward/reverse splits.

        Returns `{symbol: [(ex_date, factor), ...]}` where `factor` is
        `new_rate / old_rate`. Raises on failure -- the caller
        (`get_split_corrections`) is the fail-soft boundary.
        """
        client = CorporateActionsClient(self._key, self._secret)
        req = CorporateActionsRequest(
            symbols=symbols,
            types=[CorporateActionsType.FORWARD_SPLIT, CorporateActionsType.REVERSE_SPLIT],
            start=since,
        )
        result = client.get_corporate_actions(req)
        data = result.data
        splits: dict[str, list[tuple[date, float]]] = {}
        for key in ("forward_splits", "reverse_splits"):
            for action in data.get(key, []):
                factor = float(action.new_rate) / float(action.old_rate)
                splits.setdefault(action.symbol, []).append((action.ex_date, factor))
        return splits

    def _get_split_activity_symbols(self, since: date) -> set[str]:
        """Symbols with a SPLIT activity already booked against this account on/after `since`.

        Raises on failure -- see `_get_corporate_action_splits`.
        """
        activities = self._client.get("/account/activities/SPLIT", {"after": since.isoformat()})
        return {a["symbol"] for a in activities if a.get("symbol")}

    def get_split_evidence(
        self, symbols: list[str], since: date
    ) -> dict[str, dict[str, list[tuple[date, float]]] | set[str]]:
        """Return the ingredients behind a split-correction decision for `symbols`.

        The broker's corporate-actions feed (`corp_splits`) and, as a secondary signal only, this
        account's own SPLIT activities (`activity_applied`) -- see `split_check`'s module
        docstring for why `paper_snapshots` history, not this activities feed, is the primary
        evidence for whether a split was actually applied to this account.

        Returns `{"corp_splits": {symbol: [(ex_date, factor), ...]},
        "activity_applied": {symbol, ...}}`. Fails soft: any API error is
        logged as a warning and both come back empty rather than raising --
        this must never abort a trading run.
        """
        empty: dict[str, dict | set] = {"corp_splits": {}, "activity_applied": set()}
        if not symbols:
            return empty
        try:
            corp_splits = self._get_corporate_action_splits(symbols, since)
            if not corp_splits:
                return empty
            activity_applied = self._get_split_activity_symbols(since)
            return {"corp_splits": corp_splits, "activity_applied": activity_applied}
        except Exception as exc:
            _log.warning("Split evidence check failed (non-fatal): %s", exc)
            return empty

    def get_split_corrections(self, symbols: list[str], since: date) -> dict[str, float]:
        """Propose a split correction per symbol, from the feed and this account's activities.

        Cross-reference the broker's corporate-actions feed against this account's own SPLIT
        activities to propose a correction for each symbol in `symbols` that has split events but
        no SPLIT activity and whose combined factor is not 1.0. That absence is a signal, not
        proof that the split went unapplied.

        Returns `{symbol: correction_factor}` (see
        `split_check.compute_split_corrections`). Built on `get_split_evidence`,
        so it shares its fail-soft behavior: any API error returns `{}` ("no
        corrections known") rather than raising -- this must never abort a
        trading run. Kept as the activities-feed-only view for callers that
        don't need snapshot-based evidence; `PaperTrader` combines this with
        `split_check.find_split_applied_symbols` instead of relying on this
        method alone (see its docstring and module docstring for why).
        """
        evidence = self.get_split_evidence(symbols, since)
        return compute_split_corrections(evidence["corp_splits"], evidence["activity_applied"])

    def _get_corporate_action_dividends(
        self, symbols: list[str], since: date
    ) -> dict[str, list[tuple[date, float]]]:
        """Query Alpaca's corporate-actions feed for cash dividends.

        Returns `{symbol: [(ex_date, rate), ...]}` where `rate` is the
        per-share cash amount. Raises on failure -- the caller
        (`get_dividend_corrections`) is the fail-soft boundary.
        """
        client = CorporateActionsClient(self._key, self._secret)
        req = CorporateActionsRequest(
            symbols=symbols,
            types=[CorporateActionsType.CASH_DIVIDEND],
            start=since,
        )
        result = client.get_corporate_actions(req)
        data = result.data
        dividends: dict[str, list[tuple[date, float]]] = {}
        for action in data.get("cash_dividends", []):
            dividends.setdefault(action.symbol, []).append((action.ex_date, float(action.rate)))
        return dividends

    def _get_dividend_activity_keys(self, since: date) -> set[tuple[str, date]]:
        """`(symbol, date)` pairs already credited via a real DIV activity on/after `since`.

        Raises on failure -- see `_get_corporate_action_dividends`.
        """
        activities = self._client.get("/account/activities/DIV", {"after": since.isoformat()})
        keys: set[tuple[str, date]] = set()
        for a in activities:
            symbol = a.get("symbol")
            raw_date = a.get("date")
            if not symbol or not raw_date:
                continue
            keys.add((symbol, date.fromisoformat(raw_date)))
        return keys

    def get_dividend_corrections(
        self, symbols: list[str], since: date | str
    ) -> dict[str, dict[str, list[tuple[date, float]]] | set[tuple[str, date]]]:
        """Return the broker's cash-dividend events for `symbols` and this account's credits.

        The caller compares the two to find dividend events with no returned DIV activity under
        the same (symbol, date) key.

        `since` is coerced via `dividend_check.normalize_since` *before* the
        fail-soft boundary below, so a caller passing the wrong type (e.g.
        a `str` where a split-check-style caller might expect `date`) fails
        loudly here instead of being silently swallowed by the `except`
        below into a "no dividends known" `{}` -- see
        `dividend_check.normalize_since`'s docstring for the split-check
        landmine this avoids.

        Returns `{"corp_dividends": {symbol: [(ex_date, rate), ...]},
        "credited_keys": {(symbol, ex_date), ...}}`. Fails soft on any API
        error: logs a warning and returns empty collections rather than
        raising -- this must never abort a trading run.
        """
        since = normalize_since(since)
        empty: dict[str, dict | set] = {"corp_dividends": {}, "credited_keys": set()}
        if not symbols:
            return empty
        try:
            corp_dividends = self._get_corporate_action_dividends(symbols, since)
            if not corp_dividends:
                return empty
            credited_keys = self._get_dividend_activity_keys(since)
            return {"corp_dividends": corp_dividends, "credited_keys": credited_keys}
        except Exception as exc:
            _log.warning("Dividend correction check failed (non-fatal): %s", exc)
            return empty
