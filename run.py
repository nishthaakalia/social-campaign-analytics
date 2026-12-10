"""One-command pipeline: validate -> clean -> analyse -> figures -> results.json -> web/data.js."""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from socialperf import analysis, data, nkstyle  # noqa: E402

OUT, FIG = ROOT / "outputs", ROOT / "outputs" / "figures"


def figures(df, seg, pvo, model):
    nkstyle.apply()
    t = seg["type"].sort_values("median_engagement_rate", ascending=False)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.bar(t["type"], 100 * t["median_engagement_rate"], color=[nkstyle.ROYAL, nkstyle.AMBER, nkstyle.NAVY, nkstyle.RED][:len(t)])
    for i, (v, n) in enumerate(zip(t["median_engagement_rate"], t["posts"])):
        ax.text(i, 100 * v + 0.3, f"{v:.1%}\n(n={n})", ha="center", fontsize=9, color=nkstyle.NAVY)
    ax.set_ylabel("Median engagement rate (%)"); ax.set_title("Engagement rate by content type")
    ax.set_ylim(0, 100 * t["median_engagement_rate"].max() * 1.3)
    nkstyle.save(fig, FIG / "engagement_by_type.png")

    piv = df.pivot_table(index="weekday", columns="daypart", values="engagement_rate", aggfunc="median", observed=False)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    im = ax.imshow(100 * piv.values, cmap=nkstyle.cmap(), aspect="auto")
    ax.set_xticks(range(piv.shape[1]), [str(c).split(" ")[0] for c in piv.columns]); ax.set_yticks(range(piv.shape[0]), [f"Day {d}" for d in piv.index])
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{100*v:.1f}", ha="center", va="center", fontsize=8, color="white" if v > np.nanpercentile(piv.values, 60) else nkstyle.NAVY)
    fig.colorbar(im, ax=ax, label="Median engagement rate (%)"); ax.set_title("When posts engage: weekday x daypart (evening n=10)"); ax.grid(False)
    nkstyle.save(fig, FIG / "timing_heatmap.png")

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ms = ["reach", "impressions", "engaged_users", "interactions", "engagement_rate"]
    r = [pvo[m]["ratio"] for m in ms]; lo = [pvo[m]["ratio"] - pvo[m]["ci_low"] for m in ms]; hi = [pvo[m]["ci_high"] - pvo[m]["ratio"] for m in ms]
    ax.errorbar(r, range(len(ms)), xerr=[lo, hi], fmt="o", color=nkstyle.ROYAL, ecolor=nkstyle.AMBER, elinewidth=3, capsize=4)
    ax.axvline(1, color=nkstyle.RED, ls="--", lw=1); ax.set_yticks(range(len(ms)), [m.replace("_", " ") for m in ms])
    ax.set_xlabel("Paid / organic ratio of medians (95% bootstrap CI)"); ax.set_title("Paid vs organic uplift")
    nkstyle.save(fig, FIG / "paid_uplift.png")

    imp = model["permutation_importance_auc"]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.barh([d["feature"] for d in imp][::-1], [d["importance"] for d in imp][::-1], color=nkstyle.ROYAL)
    ax.set_xlabel("Permutation importance (drop in ROC-AUC)"); ax.set_title("What predicts a top-quartile post")
    nkstyle.save(fig, FIG / "feature_importance.png")


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
    raw = data.load()
    quality = data.validate(raw)
    df = data.clean(raw)
    seg = {k: analysis.segment_table(df, k) for k in ["type", "category_name", "daypart", "weekday", "paid", "month"]}
    pvo = analysis.paid_vs_organic(df)
    model = analysis.engagement_model(df)
    recs = analysis.recommendations(df, seg, pvo)
    figures(df, seg, pvo, model)
    df.to_csv(OUT / "posts_enriched.csv", index=False)
    for k, v in seg.items():
        v.to_csv(OUT / f"segment_{k}.csv", index=False)
    results = {
        "dataset": "UCI Facebook Metrics (doi:10.24432/C5QK55), CC BY 4.0",
        "quality": quality,
        "totals": {"posts": int(len(df)), "total_reach": int(df.reach.sum()), "total_interactions": int(df.interactions.sum()),
                   "median_engagement_rate": float(df.engagement_rate.median()),
                   "interactions_per_1k_reach": float(1000 * df.interactions.sum() / df.reach.sum()),
                   "paid_share": float(df.paid.mean())},
        "segments": {k: json.loads(v.to_json(orient="records")) for k, v in seg.items()},
        "paid_vs_organic": pvo, "model": model, "recommendations": recs,
        "runtime_seconds": round(time.time() - t0, 2),
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    cols = ["type", "category_name", "month", "weekday", "hour", "paid", "reach", "impressions", "engaged_users", "likes", "comments", "shares", "interactions", "engagement_rate"]
    posts = json.loads(df[cols].round(4).to_json(orient="values"))
    (ROOT / "web" / "data.js").write_text("const RESULTS = " + json.dumps(results) + ";\nconst POSTS_COLS = " + json.dumps(cols) + ";\nconst POSTS = " + json.dumps(posts) + ";\n")
    print(json.dumps({"posts": len(df), "median_engagement_rate": round(results["totals"]["median_engagement_rate"], 4),
                      "classifier_auc": round(model["classifier_auc"], 3), "baseline_auc": round(model["baseline_auc"], 3),
                      "paid_reach_ratio": round(pvo["reach"]["ratio"], 2), "runtime_s": results["runtime_seconds"]}, indent=1))
    for r in recs:
        print("-", r)


if __name__ == "__main__":
    main()
