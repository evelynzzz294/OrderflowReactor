"""
Shared per-day feature file: one place for labeling, spread, depth and session flags.

Reads   MNQ_book_states_{date}.parquet   (written by src/record_states.py)
Writes  MNQ_features_{date}.parquet

One row per recorded book state (top-of-book change), sorted by seq. Columns:

  ts_event, seq                 exchange timestamp (ns, UTC) and state index
  best_bid, best_ask, mid       fixed-point prices (1e-9); mid moves in half-ticks
  bid_size_1, ask_size_1        best-queue sizes
  imbalance                     q_b / (q_b + q_a)
  spread_ticks                  (best_ask - best_bid) / TICK
  crossed                       best_ask <= best_bid (crossed/locked reconstruction state)
  deep_bid, deep_ask, deep_imb  summed size on levels 2..10 and their imbalance (0.5 if empty)
  rth                           09:30 <= New York time < 16:00 (handles daylight saving)
  seg_id                        constant-mid segment id, 1-based, restarts each day

OUTCOME columns (see OUTCOME_COLS) describe the FUTURE. Use them only as targets or for
evaluation/stratification of results, never as predictors at time t:
  next_mid                      mid of the next distinct-mid state (NaN in the end-of-day tail)
  is_up                         1.0 / 0.0 first-passage label, NaN in the tail
  next_move_type                how the next mid change happened (MOVE_* codes below)
  time_to_move_ns               ns from this state to the next mid change (-1 in the tail)

The label is identical to the one in src/label.py and the experiments: computed on the
full state sequence BEFORE any filtering. Crossed/locked rows are flagged, not dropped,
so each analysis decides for itself.

Usage (from repo root):
  python -m src.features                      # all SESSIONS
  python -m src.features --dates 20260521     # one day
  python -m src.features --check              # also verify labels against MNQ_labeled_*
"""

import argparse
import os

import numpy as np
import pandas as pd

from src.paths import data_dir

SESSIONS = ["20260427", "20260505", "20260513", "20260521"]
TICK = 250_000_000            # full exchange tick in fixed-point units
DEPTH_LEVELS = range(2, 11)   # levels 2..10 for the deep-book features
N_L1_BINS = 20

# next_move_type codes
MOVE_NONE = 0      # no future move (end-of-day tail)
MOVE_CLEARED = 1   # one best quote retreated: that best level was emptied (trades or cancels)
MOVE_INSIDE = 2    # one best quote advanced: a new order improved inside the spread
MOVE_BOTH = 3      # both best quotes changed in the same event

# future information: targets / evaluation only, never model inputs
OUTCOME_COLS = ["next_mid", "is_up", "next_move_type", "time_to_move_ns"]
# known at time t: safe as predictors
PREDICTOR_COLS = ["imbalance", "bid_size_1", "ask_size_1", "spread_ticks", "deep_bid",
                  "deep_ask", "deep_imb", "rth"]

CORE_COLS = ["ts_event", "seq", "best_bid", "best_ask", "bid_size_1", "ask_size_1",
             "mid", "imbalance"]


def states_path(date, base=None):
    return os.path.join(base or data_dir(), f"MNQ_book_states_{date}.parquet")


def features_path(date, base=None):
    return os.path.join(base or data_dir(), f"MNQ_features_{date}.parquet")


def l1_bin(imbalance, n_bins=N_L1_BINS):
    """Canonical imbalance bin, same convention as the backtests (np.digitize, left-closed).
    Bin k covers [k/n, (k+1)/n); imbalance == 1.0 goes in the top bin. So I = 0.5 is in bin
    n/2, NOT in the bin below it as pd.cut(right=True) would put it."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    return np.clip(np.digitize(np.asarray(imbalance), edges) - 1, 0, n_bins - 1).astype(np.int16)


def _to_ns(ts):
    ts = pd.Series(ts)
    if pd.api.types.is_datetime64_any_dtype(ts):
        if ts.dt.tz is not None:
            ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
        return ts.astype("datetime64[ns]").astype("int64").to_numpy()
    return ts.astype(np.int64).to_numpy()


def rth_mask(ts_ns):
    """True during the NYSE cash session, 09:30-16:00 America/New_York."""
    ny = pd.to_datetime(ts_ns, unit="ns", utc=True).tz_convert("America/New_York")
    minutes = ny.hour * 60 + ny.minute
    return np.asarray((minutes >= 9 * 60 + 30) & (minutes < 16 * 60))


def label_first_passage(mid, best_bid, best_ask, ts_ns):
    """First-passage labels on the full state sequence.

    Returns seg_id, next_mid, is_up, next_move_type, time_to_move_ns (numpy arrays)."""
    mid = np.asarray(mid, dtype=np.int64)
    n = len(mid)
    is_move = np.ones(n, dtype=bool)
    is_move[1:] = mid[1:] != mid[:-1]
    move_rows = np.flatnonzero(is_move)              # first row of each segment
    seg_id = np.cumsum(is_move)                      # 1-based

    # the next move for a row in segment s starts at move_rows[s] (0-based list)
    has_next = seg_id < len(move_rows)
    nxt = np.where(has_next, move_rows[np.minimum(seg_id, len(move_rows) - 1)], 0)

    next_mid = np.where(has_next, mid[nxt], np.nan)
    is_up = np.where(has_next, (mid[nxt] > mid).astype(float), np.nan)
    time_to_move = np.where(has_next, ts_ns[nxt] - ts_ns, -1).astype(np.int64)

    # classify each move row by which best quote changed, then map to rows before it
    bid = np.asarray(best_bid, dtype=np.int64)
    ask = np.asarray(best_ask, dtype=np.int64)
    db = np.zeros(n, dtype=np.int8); db[1:] = np.sign(bid[1:] - bid[:-1])
    da = np.zeros(n, dtype=np.int8); da[1:] = np.sign(ask[1:] - ask[:-1])
    bid_chg, ask_chg = db != 0, da != 0
    retreat = (db < 0) | (da > 0)
    row_type = np.select(
        [bid_chg & ask_chg, retreat, bid_chg | ask_chg],
        [MOVE_BOTH, MOVE_CLEARED, MOVE_INSIDE],
        default=MOVE_NONE,
    ).astype(np.int8)
    next_move_type = np.where(has_next, row_type[nxt], MOVE_NONE).astype(np.int8)

    return seg_id.astype(np.int64), next_mid, is_up, next_move_type, time_to_move


def build_features(states):
    """Pure function: states DataFrame (record_states schema) -> features DataFrame."""
    df = states
    if not df["seq"].is_monotonic_increasing:
        df = df.sort_values("seq")
    df = df.reset_index(drop=True)
    ts_ns = _to_ns(df["ts_event"])

    out = pd.DataFrame({
        "ts_event": ts_ns,
        "seq": df["seq"].to_numpy(np.int64),
        "best_bid": df["best_bid"].to_numpy(np.int64),
        "best_ask": df["best_ask"].to_numpy(np.int64),
        "mid": df["mid"].to_numpy(np.int64),
        "bid_size_1": df["bid_size_1"].to_numpy(np.int64),
        "ask_size_1": df["ask_size_1"].to_numpy(np.int64),
        "imbalance": df["imbalance"].to_numpy(np.float64),
    })
    out["spread_ticks"] = (out["best_ask"] - out["best_bid"]) / TICK
    out["crossed"] = out["best_ask"] <= out["best_bid"]

    bid_cols = [f"bid_sz_{i}" for i in DEPTH_LEVELS if f"bid_sz_{i}" in df]
    ask_cols = [f"ask_sz_{i}" for i in DEPTH_LEVELS if f"ask_sz_{i}" in df]
    deep_bid = df[bid_cols].sum(axis=1).to_numpy(np.int64) if bid_cols else np.zeros(len(df), np.int64)
    deep_ask = df[ask_cols].sum(axis=1).to_numpy(np.int64) if ask_cols else np.zeros(len(df), np.int64)
    tot = deep_bid + deep_ask
    out["deep_bid"], out["deep_ask"] = deep_bid, deep_ask
    out["deep_imb"] = np.where(tot > 0, deep_bid / np.maximum(tot, 1), 0.5)

    del df
    out["rth"] = rth_mask(ts_ns)

    seg_id, next_mid, is_up, move_type, ttm = label_first_passage(
        out["mid"].to_numpy(), out["best_bid"].to_numpy(), out["best_ask"].to_numpy(), ts_ns)
    out["seg_id"], out["next_mid"], out["is_up"] = seg_id, next_mid, is_up
    out["next_move_type"], out["time_to_move_ns"] = move_type, ttm
    return out


def _read_states(path):
    """Core columns plus depth columns, accumulated one level at a time to limit memory."""
    import pyarrow.parquet as pq
    have = set(pq.ParquetFile(path).schema.names)
    df = pd.read_parquet(path, columns=CORE_COLS)
    for side in ("bid", "ask"):
        acc = np.zeros(len(df), dtype=np.int64)
        found = False
        for i in DEPTH_LEVELS:
            c = f"{side}_sz_{i}"
            if c in have:
                acc += pd.read_parquet(path, columns=[c])[c].to_numpy(np.int64)
                found = True
        if found:
            df[f"{side}_sz_2"] = acc          # build_features sums whatever is present
    return df


def load_features(date, columns=None, base=None, labeled_only=False):
    df = pd.read_parquet(features_path(date, base), columns=columns)
    if labeled_only and "is_up" in df:
        df = df[df["is_up"].notna()]
    return df


def check_against_labeled(feat, date, base=None):
    """Compare is_up with the existing MNQ_labeled_{date}.parquet (label 1/-1), by seq."""
    path = os.path.join(base or data_dir(), f"MNQ_labeled_{date}.parquet")
    if not os.path.exists(path):
        print(f"  check: {os.path.basename(path)} not found, skipped")
        return None
    old = pd.read_parquet(path, columns=["seq", "label"])
    lab = feat.loc[feat["is_up"].notna(), ["seq", "is_up"]]
    m = lab.merge(old, on="seq", how="outer", indicator=True)
    only_new = int((m["_merge"] == "left_only").sum())
    only_old = int((m["_merge"] == "right_only").sum())
    both = m[m["_merge"] == "both"]
    mismatch = int(((both["label"] == 1).astype(float) != both["is_up"]).sum())
    ok = only_new == 0 and only_old == 0 and mismatch == 0
    print(f"  check vs {os.path.basename(path)}: rows only here={only_new:,}  only there={only_old:,}"
          f"  label mismatches={mismatch:,}  -> {'IDENTICAL' if ok else 'DIFFERENT'}")
    if not ok:
        print("    (different seq numbering is expected if the labeled file came from batch.py on")
        print("     a different recording run; compare row counts and up fraction instead)")
    return ok


def summarize(feat, date):
    lab = feat["is_up"].notna()
    sp = feat.loc[~feat["crossed"], "spread_ticks"]
    mt = feat.loc[lab, "next_move_type"].value_counts(normalize=True)
    print(f"{date}: {len(feat):,} states, {int(lab.sum()):,} labeled, up={feat.loc[lab, 'is_up'].mean():.3f}")
    print(f"  crossed/locked: {100 * feat['crossed'].mean():.4f}%   rth share: {100 * feat['rth'].mean():.1f}%")
    print(f"  spread 1 tick: {100 * np.isclose(sp, 1).mean():.1f}%   2 ticks: {100 * np.isclose(sp, 2).mean():.1f}%"
          f"   >2: {100 * (sp > 2).mean():.1f}%")
    print(f"  next move: cleared {100 * mt.get(MOVE_CLEARED, 0):.1f}%   inside-spread {100 * mt.get(MOVE_INSIDE, 0):.1f}%"
          f"   both {100 * mt.get(MOVE_BOTH, 0):.1f}%")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--dates", nargs="+", default=SESSIONS)
    p.add_argument("--check", action="store_true", help="compare labels with MNQ_labeled_* files")
    args, _ = p.parse_known_args()       # --data-dir is handled by src.paths

    for d in args.dates:
        src = states_path(d)
        if not os.path.exists(src):
            print(f"{d}: MISSING {src}\n  run: python -m src.record_states --date {d}")
            continue
        feat = build_features(_read_states(src))
        feat.to_parquet(features_path(d), index=False, compression="zstd")
        summarize(feat, d)
        if args.check:
            check_against_labeled(feat, d)
        print(f"  saved -> {features_path(d)}")


if __name__ == "__main__":
    main()
