import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from socialperf import analysis, data  # noqa: E402


def test_load_and_validate():
    raw = data.load()
    rep = data.validate(raw)
    assert rep["rows"] == 500 and rep["columns"] == 19
    assert rep["duplicate_rows"] == 0
    assert rep["interactions_mismatch"] == 0


def test_clean_has_no_missing_kpis():
    df = data.clean(data.load())
    assert df[["paid", "likes", "shares", "engagement_rate"]].isna().sum().sum() == 0
    assert (df["likes"] + df["shares"] + df["comments"] == df["interactions"]).all()
    assert df["engagement_rate"].between(0, 1).all()


def test_bootstrap_ratio_recovers_known_ratio():
    rng = np.random.default_rng(0)
    a, b = rng.normal(20, 1, 400), rng.normal(10, 1, 400)
    r, lo, hi = analysis.bootstrap_median_ratio(a, b, n=500)
    assert 1.9 < r < 2.1 and lo < r < hi


def test_segment_table_counts():
    df = data.clean(data.load())
    t = analysis.segment_table(df, "type")
    assert t["posts"].sum() == len(df)
    assert set(t["type"]) == {"Photo", "Status", "Link", "Video"}


def test_results_file_matches_rerun():
    import json
    res = json.loads((Path(__file__).resolve().parents[1] / "outputs" / "results.json").read_text())
    df = data.clean(data.load())
    assert abs(res["totals"]["median_engagement_rate"] - df["engagement_rate"].median()) < 1e-12
