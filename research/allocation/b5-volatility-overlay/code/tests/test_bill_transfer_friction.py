"""Check predeclared synthetic proxy transfer amounts and balance guards."""

from datetime import UTC, datetime

import pytest
from bill_rate_proxy import EASTERN, transfer_with_friction

pytestmark = pytest.mark.study

INITIAL = datetime(2024, 12, 31, 9, 30, tzinfo=EASTERN)
TAX_FUNDING = datetime(2025, 1, 2, 9, 30, tzinfo=EASTERN)
TERMINAL = datetime(2025, 1, 3, 16, tzinfo=EASTERN)


def test_predeclared_transfer_sequence() -> None:
    """Initial, tax-funding and terminal transfers each charge gross principal."""
    initial = transfer_with_friction(reserve=10_005, proxy=0, principal=10_000, at=INITIAL)
    tax = transfer_with_friction(
        reserve=initial.reserve, proxy=initial.proxy, principal=-2_000, at=TAX_FUNDING
    )
    terminal = transfer_with_friction(
        reserve=tax.reserve, proxy=tax.proxy, principal=-8_000, at=TERMINAL
    )
    assert (initial.reserve, initial.proxy, initial.fee) == (0, 10_000, 5)
    assert (tax.reserve, tax.proxy, tax.fee) == (1_999, 8_000, 1)
    assert (terminal.reserve, terminal.proxy, terminal.fee) == (9_995, 0, 4)
    assert terminal.at == datetime(2025, 1, 3, 21, tzinfo=UTC)
    assert terminal.principal == -8_000


def test_fee_excludes_retained_interest_and_zero_transfers() -> None:
    """Only the transferred principal enters the fee calculation."""
    moved = transfer_with_friction(reserve=0, proxy=8_001.25, principal=-8_000, at=TERMINAL)
    zero = transfer_with_friction(
        reserve=moved.reserve, proxy=moved.proxy, principal=0, at=TERMINAL
    )
    assert (moved.reserve, moved.proxy, moved.fee) == (7_996, 1.25, 4)
    assert (zero.reserve, zero.proxy, zero.fee) == (7_996, 1.25, 0)


@pytest.mark.parametrize(
    ("reserve", "proxy", "principal", "message"),
    [
        (10_004.99, 0, 10_000, "reserve"),
        (0, 8_000, -8_000.01, "proxy"),
        (-1, 0, 0, "nonnegative"),
        (0, -1, 0, "nonnegative"),
        (float("nan"), 0, 0, "finite"),
        (0, float("inf"), 0, "finite"),
        (0, 0, float("-inf"), "finite"),
        (0, 0, True, "finite"),
        (1.5e308, 1.5e308, 1e308, "finite"),
    ],
)
def test_rejects_overdrawn_or_nonfinite_transfers(
    reserve: float, proxy: float, principal: float, message: str
) -> None:
    """Reject invalid balances and transfers before delivering a result."""
    with pytest.raises(ValueError, match=message):
        transfer_with_friction(reserve=reserve, proxy=proxy, principal=principal, at=INITIAL)


def test_requires_aware_timestamp() -> None:
    """Require an exact instant for each transfer."""
    with pytest.raises(ValueError, match="timezone"):
        transfer_with_friction(reserve=0, proxy=0, principal=0, at=INITIAL.replace(tzinfo=None))
