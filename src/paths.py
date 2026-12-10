"""
Where the data lives.

Every script reads its data folder from, in order of priority:
  1. --data-dir on the command line
  2. the ORDERFLOW_DATA_DIR environment variable
  3. the folder that contains this repository (the layout used for the original runs:
     data files sit next to the repo folder, raw MBO files in <data-dir>/MNQ_c_0/)

Single-session scripts also take --date YYYYMMDD (default 20260521).

Unknown command-line arguments are ignored, so these helpers are safe to call when a
module is imported by pytest.
"""

import argparse
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATE = "20260521"


def _args():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--data-dir",
                   default=os.environ.get("ORDERFLOW_DATA_DIR", str(REPO_ROOT.parent)))
    p.add_argument("--date", default=DEFAULT_DATE)
    args, _ = p.parse_known_args()
    return args


def data_dir():
    """Folder holding raw MBO files (in MNQ_c_0/) and derived parquet files."""
    return _args().data_dir


def session_date():
    """Session date (YYYYMMDD) for single-day scripts."""
    return _args().date
