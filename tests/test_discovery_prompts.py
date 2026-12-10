"""Structural and portability checks for the modular free-data discovery prompts."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROMPTS_DIR = ROOT / "research" / "prompts"

FAMILY_PROMPTS: tuple[str, ...] = (
    "free-data-equity-micro-prompt.md",
    "free-data-macro-vintages-prompt.md",
    "free-data-futures-fx-prompt.md",
    "free-data-etf-attention-prompt.md",
)


def test_all_four_family_prompts_exist_and_are_portable() -> None:
    for name in FAMILY_PROMPTS:
        path = PROMPTS_DIR / name
        assert path.is_file(), f"Missing {name}"
        text = path.read_text(encoding="utf-8")
        lower = text.lower()
        assert "/home/flynn" not in text
        assert "apca_api_key" not in lower
        assert "i do not need any of these again" not in lower
        assert "prefer primary sources" not in lower
        assert "crypto" not in lower or "exclude crypto" in lower
        _, _, body = text.partition("\n---\n")
        assert 0 < len(body.strip()) <= 4096, f"{name} body exceeds DeepThought 4096-char cap"


def test_prompts_enforce_usable_gate_and_channels() -> None:
    required_terms = (
        "kaggle",
        "hugging face",
        "dataverse",
        "zenodo",
        "license",
        "sample",
        "point-in-time",
        "proxy",
    )
    for name in FAMILY_PROMPTS:
        lower = (PROMPTS_DIR / name).read_text(encoding="utf-8").lower()
        for term in required_terms:
            assert term in lower, f"{name} missing required term {term!r}"


def test_prompts_require_version_pin_retrieval_and_leads_only_separation() -> None:
    for name in FAMILY_PROMPTS:
        lower = (PROMPTS_DIR / name).read_text(encoding="utf-8").lower()
        assert "leads only" in lower, (
            f"{name} must separate incomplete/unverified hits as leads only"
        )
        assert "latest.csv" in lower or "version pin" in lower, (
            f"{name} must require a pinned release/snapshot instead of unpinned URLs"
        )
        assert "full-history" in lower and "rate limit" in lower, (
            f"{name} must require full-history retrieval and rate-limit details"
        )


def test_prompts_are_single_family_and_keep_prerequisites() -> None:
    equity = (PROMPTS_DIR / "free-data-equity-micro-prompt.md").read_text(encoding="utf-8").lower()
    assert "permno" in equity
    assert "delist" in equity
    assert "until i measure" in equity and "date span" in equity
    assert "second-month" not in equity

    macro = (PROMPTS_DIR / "free-data-macro-vintages-prompt.md").read_text(encoding="utf-8").lower()
    assert "excess bond premium" in macro
    assert "vix3m" in macro

    futures = (PROMPTS_DIR / "free-data-futures-fx-prompt.md").read_text(encoding="utf-8").lower()
    assert "second-month" in futures or "2nd-month" in futures
    assert "eia" in futures

    etf = (PROMPTS_DIR / "free-data-etf-attention-prompt.md").read_text(encoding="utf-8").lower()
    assert "n-port" in etf
    assert "bräuer" in etf or "brauer" in etf
    assert "defer" in etf and "direction" in etf
