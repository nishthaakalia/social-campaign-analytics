"""Load, validate and enrich the UCI Facebook Metrics dataset (500 posts, 2014)."""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "dataset_Facebook.csv"

RENAME = {
    "Page total likes": "page_likes", "Type": "type", "Category": "category", "Post Month": "month",
    "Post Weekday": "weekday", "Post Hour": "hour", "Paid": "paid",
    "Lifetime Post Total Reach": "reach", "Lifetime Post Total Impressions": "impressions",
    "Lifetime Engaged Users": "engaged_users", "Lifetime Post Consumers": "consumers",
    "Lifetime Post Consumptions": "consumptions",
    "Lifetime Post Impressions by people who have liked your Page": "impressions_fans",
    "Lifetime Post reach by people who like your Page": "reach_fans",
    "Lifetime People who have liked your Page and engaged with your post": "engaged_fans",
    "comment": "comments", "like": "likes", "share": "shares", "Total Interactions": "interactions",
}
CATEGORY = {1: "Action (offers)", 2: "Product", 3: "Inspiration"}
# Weekday is coded 1..7 in the source file; we keep the code and label it neutrally.
PRE_PUBLICATION = ["page_likes", "type", "category", "month", "weekday", "hour", "paid"]


def load(path: Path = RAW) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";").rename(columns=RENAME)
    return df


def validate(df: pd.DataFrame) -> dict:
    """Data-quality checks; returns a report dict (counts of each issue)."""
    rep = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "missing_values": {k: int(v) for k, v in df.isna().sum().items() if v},
        "duplicate_rows": int(df.duplicated().sum()),
        "interactions_mismatch": int(((df["likes"].fillna(0) + df["shares"].fillna(0) + df["comments"])
                                      != df["interactions"]).sum()),
        "reach_gt_impressions": int((df["reach"] > df["impressions"]).sum()),
        "engaged_gt_reach": int((df["engaged_users"] > df["reach"]).sum()),
        "hour_out_of_range": int((~df["hour"].between(0, 23)).sum()),
    }
    return rep


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Impute the handful of missing values and add campaign KPIs."""
    out = df.copy()
    out["paid"] = out["paid"].fillna(0).astype(int)
    # likes/shares: recover from the total where possible (interactions = likes + shares + comments)
    miss_like = out["likes"].isna()
    out.loc[miss_like, "likes"] = out.loc[miss_like, "interactions"] - out.loc[miss_like, "comments"] - out.loc[miss_like, "shares"].fillna(0)
    miss_share = out["shares"].isna()
    out.loc[miss_share, "shares"] = out.loc[miss_share, "interactions"] - out.loc[miss_share, "comments"] - out.loc[miss_share, "likes"]
    out[["likes", "shares"]] = out[["likes", "shares"]].clip(lower=0)
    out["category_name"] = out["category"].map(CATEGORY)
    out["engagement_rate"] = out["engaged_users"] / out["reach"]
    out["interactions_per_1k_reach"] = 1000 * out["interactions"] / out["reach"]
    out["fan_reach_share"] = out["reach_fans"] / out["reach"]
    out["frequency"] = out["impressions"] / out["reach"]
    out["daypart"] = pd.cut(out["hour"], bins=[-1, 5, 11, 16, 23], labels=["Night (0-5)", "Morning (6-11)", "Afternoon (12-16)", "Evening (17-23)"])
    out["log_interactions"] = np.log1p(out["interactions"])
    return out
