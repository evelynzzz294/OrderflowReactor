"""
Tests for the L3 order-book reconstruction (book.py).

Covers the invariants the whole project rests on: adds, partial and full cancels,
modifies (same-level and cross-level), resets, and the malformed-event cases that
strict mode must catch. Run with:  pytest tests/test_book.py -v
"""

import pytest
from src.book import Book


# ---- basic adds / levels ------------------------------------------------------

def test_add_builds_levels_and_validates():
    b = Book(strict=True)
    b.add(1, "B", 100.00, 5)
    b.add(2, "B", 99.75, 3)
    b.add(3, "A", 100.25, 4)
    b.validate()
    assert b.best_bid() == (100.00, 5)
    assert b.best_ask() == (100.25, 4)


def test_add_same_level_aggregates():
    b = Book(strict=True)
    b.add(1, "B", 100.00, 5)
    b.add(2, "B", 100.00, 3)   # same price, different order
    b.validate()
    assert b.best_bid() == (100.00, 8)   # sizes aggregate at the level


# ---- cancels ------------------------------------------------------------------

def test_partial_then_full_cancel_removes_level():
    b = Book(strict=True)
    b.add(1, "B", 100.00, 5)
    b.add(2, "B", 99.75, 3)
    b.cancel(1, 2)             # partial: 5 -> 3
    b.validate()
    assert b.best_bid() == (100.00, 3)
    b.cancel(1, 3)             # full: level empties, order removed
    b.validate()
    assert b.best_bid() == (99.75, 3)
    assert 1 not in b.orders


def test_cancel_larger_than_resting_is_clamped():
    b = Book(strict=True)
    b.add(1, "B", 100.00, 5)
    b.cancel(1, 100)           # cancel more than exists -> clamp to 5, not negative
    b.validate()
    assert b.best_bid() is None
    assert 1 not in b.orders


# ---- modifies -----------------------------------------------------------------

def test_modify_moves_order_to_new_level():
    b = Book(strict=True)
    b.add(10, "A", 101.00, 6)
    b.modify(10, "A", 101.25, 6)   # move price up
    b.validate()
    assert b.asks[101.25] == 6 and 101.00 not in b.asks


def test_modify_size_only():
    b = Book(strict=True)
    b.add(10, "A", 101.00, 6)
    b.modify(10, "A", 101.00, 2)   # same price, smaller size
    b.validate()
    assert b.asks[101.00] == 2


def test_modify_shared_level_leaves_other_order_intact():
    b = Book(strict=True)
    b.add(10, "A", 101.00, 6)
    b.add(11, "A", 101.00, 4)      # same level, two orders -> 10
    b.modify(10, "A", 101.50, 6)   # move only order 10 away
    b.validate()
    assert b.asks[101.00] == 4     # order 11 still there
    assert b.asks[101.50] == 6


# ---- reset / clear ------------------------------------------------------------

def test_clear_empties_everything():
    b = Book(strict=True)
    b.add(20, "B", 99.50, 2)
    b.clear()
    assert b.best_bid() is None and not b.orders and not b.bids


# ---- duplicate add (bug fix) --------------------------------------------------

def test_duplicate_add_lenient_replaces_without_phantom_size():
    b = Book(strict=False)
    b.add(1, "B", 100.00, 5)
    b.add(1, "B", 100.00, 3)       # same id again: must not leave phantom size
    b.validate()                   # would fail if old 5 were still in the level
    assert b.best_bid() == (100.00, 3)
    assert b.stats["duplicate_add"] == 1


def test_duplicate_add_strict_raises():
    b = Book(strict=True)
    b.add(1, "B", 100.00, 5)
    with pytest.raises(RuntimeError):
        b.add(1, "B", 100.00, 3)


# ---- malformed events: strict raises, lenient counts --------------------------

def test_unknown_cancel_strict_raises_lenient_counts():
    b = Book(strict=True)
    with pytest.raises(RuntimeError):
        b.cancel(999, 1)

    b2 = Book(strict=False)
    b2.cancel(999, 1)
    assert b2.stats["unknown_cancel"] == 1


def test_unknown_modify_strict_raises_lenient_adds():
    b = Book(strict=True)
    with pytest.raises(RuntimeError):
        b.modify(999, "B", 100.0, 5)

    b2 = Book(strict=False)
    b2.modify(999, "B", 100.0, 5)   # lenient: falls back to add
    b2.validate()
    assert b2.best_bid() == (100.0, 5)
    assert b2.stats["unknown_modify"] == 1


# ---- a longer sequence, validated at every step -------------------------------

def test_event_sequence_stays_consistent():
    b = Book(strict=True)
    events = [
        ("add", 1, "B", 100.00, 5),
        ("add", 2, "A", 100.25, 4),
        ("add", 3, "B", 99.75, 2),
        ("cancel", 1, 2),
        ("modify", 2, "A", 100.50, 4),
        ("add", 4, "A", 100.25, 6),
        ("cancel", 3, 2),
    ]
    for ev in events:
        if ev[0] == "add":
            b.add(ev[1], ev[2], ev[3], ev[4])
        elif ev[0] == "cancel":
            b.cancel(ev[1], ev[2])
        elif ev[0] == "modify":
            b.modify(ev[1], ev[2], ev[3], ev[4])
        b.validate()   # invariant holds after every single event
    assert b.best_bid() == (100.00, 3)
    assert b.best_ask() == (100.25, 6)
