import numpy as np
import pandas as pd
import pytest

from src.features import (OUTCOME_COLS, PREDICTOR_COLS, MOVE_BOTH, MOVE_CLEARED, MOVE_INSIDE, MOVE_NONE, TICK,
                          _read_states, build_features, l1_bin, rth_mask)

T = TICK
H = TICK // 2
NS = 1_000_000_000
# 2026-05-21 14:00:00 UTC = 10:00 New York (EDT), inside RTH
T0 = int(pd.Timestamp("2026-05-21 14:00:00", tz="UTC").value)


def make_states(quotes, start=T0, step=NS):
    """quotes: list of (bid, ask, bid_size, ask_size) in ticks/lots."""
    rows = []
    for k, (b, a, qb, qa) in enumerate(quotes):
        rows.append({
            "ts_event": start + k * step, "seq": k,
            "best_bid": b * T, "best_ask": a * T,
            "bid_size_1": qb, "ask_size_1": qa,
            "mid": (b * T + a * T) // 2, "imbalance": qb / (qb + qa),
            "bid_sz_2": 5, "ask_sz_2": 15,
        })
    return pd.DataFrame(rows)


def old_label(df):
    """The labeling code copied verbatim from src/label.py / the experiments."""
    df = df.sort_values("seq").reset_index(drop=True)
    is_move = df["mid"] != df["mid"].shift(1)
    moves = df[is_move].reset_index(drop=True)
    moves["next_mid"] = moves["mid"].shift(-1)
    df["seg"] = is_move.cumsum()
    seg_next = moves["next_mid"].copy(); seg_next.index = range(1, len(moves) + 1)
    df["next_mid"] = df["seg"].map(seg_next)
    return np.where(df["next_mid"].notna(), (df["next_mid"] > df["mid"]).astype(float), np.nan)


QUOTES = [
    (100, 101, 5, 3),   # seg 1
    (100, 101, 5, 1),   # seg 1, ask queue shrinks
    (100, 102, 5, 7),   # ask level cleared -> mid up (CLEARED)
    (100, 102, 4, 7),   # seg 2
    (101, 102, 1, 7),   # bid improves inside spread -> mid up (INSIDE)
    (100, 101, 6, 2),   # both quotes change -> mid down (BOTH)
    (100, 101, 6, 3),   # tail, no future move
]


def test_labels_match_existing_code_exactly():
    df = make_states(QUOTES)
    feat = build_features(df)
    np.testing.assert_array_equal(feat["is_up"].to_numpy(), old_label(df))


def test_labels_match_existing_code_on_random_walk():
    rng = np.random.default_rng(0)
    n, b, a, quotes = 5000, 1000, 1001, []
    for _ in range(n):
        r = rng.random()
        if r < 0.1 and a - b > 1: b += 1
        elif r < 0.2: b -= 1
        elif r < 0.3 and a - b > 1: a -= 1
        elif r < 0.4: a += 1
        quotes.append((b, a, int(rng.integers(1, 20)), int(rng.integers(1, 20))))
    df = make_states(quotes)
    np.testing.assert_array_equal(build_features(df)["is_up"].to_numpy(), old_label(df))


def test_segments_and_tail():
    feat = build_features(make_states(QUOTES))
    assert feat["seg_id"].tolist() == [1, 1, 2, 2, 3, 4, 4]
    assert feat["is_up"].tolist()[:5] == [1.0, 1.0, 1.0, 1.0, 0.0]
    assert np.isnan(feat["is_up"].iloc[5]) and np.isnan(feat["is_up"].iloc[6])
    assert feat["time_to_move_ns"].tolist() == [2 * NS, NS, 2 * NS, NS, NS, -1, -1]


def test_next_move_type():
    feat = build_features(make_states(QUOTES))
    assert feat["next_move_type"].tolist() == [
        MOVE_CLEARED, MOVE_CLEARED, MOVE_INSIDE, MOVE_INSIDE, MOVE_BOTH, MOVE_NONE, MOVE_NONE]


def test_bid_cleared_is_cleared_not_inside():
    feat = build_features(make_states([(100, 101, 1, 5), (99, 101, 8, 5)]))
    assert feat["next_move_type"].iloc[0] == MOVE_CLEARED
    assert feat["is_up"].iloc[0] == 0.0


def test_spread_crossed_and_depth():
    feat = build_features(make_states([(100, 102, 1, 1), (100, 100, 1, 1)]))
    assert feat["spread_ticks"].tolist() == [2.0, 0.0]
    assert feat["crossed"].tolist() == [False, True]
    assert feat["deep_imb"].iloc[0] == pytest.approx(5 / 20)


def test_empty_deep_book_gives_half():
    df = make_states([(100, 101, 1, 1)])
    df["bid_sz_2"], df["ask_sz_2"] = 0, 0
    assert build_features(df)["deep_imb"].iloc[0] == 0.5


def test_rth_handles_daylight_saving():
    def ns(s): return int(pd.Timestamp(s, tz="UTC").value)
    # May (EDT, UTC-4): RTH is 13:30-20:00 UTC
    assert rth_mask(np.array([ns("2026-05-21 13:29:59"), ns("2026-05-21 13:30:00"),
                              ns("2026-05-21 19:59:59"), ns("2026-05-21 20:00:00")])).tolist() \
        == [False, True, True, False]
    # January (EST, UTC-5): RTH is 14:30-21:00 UTC
    assert rth_mask(np.array([ns("2026-01-15 14:00:00"), ns("2026-01-15 14:30:00")])).tolist() \
        == [False, True]


def test_l1_bin_convention():
    assert l1_bin([0.0, 0.049, 0.05, 0.5, 0.999, 1.0]).tolist() == [0, 0, 1, 10, 19, 19]


def test_sorts_by_seq():
    df = make_states(QUOTES)
    shuffled = df.sample(frac=1, random_state=1)
    pd.testing.assert_frame_equal(build_features(shuffled), build_features(df))


def test_read_states_sums_all_depth_levels(tmp_path):
    df = make_states(QUOTES)
    for i in range(3, 11):
        df[f"bid_sz_{i}"], df[f"ask_sz_{i}"] = 1, 2
    path = tmp_path / "states.parquet"
    df.to_parquet(path, index=False)
    feat = build_features(_read_states(str(path)))
    assert feat["deep_bid"].iloc[0] == 5 + 8 * 1
    assert feat["deep_ask"].iloc[0] == 15 + 8 * 2


def test_outcome_and_predictor_columns_disjoint_and_present():
    feat = build_features(make_states(QUOTES))
    assert not set(OUTCOME_COLS) & set(PREDICTOR_COLS)
    assert set(OUTCOME_COLS) | set(PREDICTOR_COLS) <= set(feat.columns)
