"""Campaign performance analysis: segment KPIs, paid vs organic uplift, engagement model."""
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import PRE_PUBLICATION

SEED = 42


def segment_table(df: pd.DataFrame, by: str) -> pd.DataFrame:
    g = df.groupby(by, observed=True)
    t = pd.DataFrame({
        "posts": g.size(),
        "median_reach": g["reach"].median(),
        "median_engagement_rate": g["engagement_rate"].median(),
        "median_interactions": g["interactions"].median(),
        "interactions_per_1k_reach": g["interactions"].sum() / g["reach"].sum() * 1000,
    })
    return t.reset_index()


def bootstrap_median_ratio(a, b, n=5000, seed=SEED):
    """Ratio of medians a/b with a percentile bootstrap CI."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    point = np.median(a) / np.median(b)
    boots = np.array([np.median(rng.choice(a, a.size)) / np.median(rng.choice(b, b.size)) for _ in range(n)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def paid_vs_organic(df: pd.DataFrame) -> dict:
    out = {}
    for metric in ["reach", "impressions", "engaged_users", "interactions", "engagement_rate"]:
        paid, org = df.loc[df.paid == 1, metric], df.loc[df.paid == 0, metric]
        r, lo, hi = bootstrap_median_ratio(paid, org)
        p = mannwhitneyu(paid, org, alternative="two-sided").pvalue
        out[metric] = {"median_paid": float(paid.median()), "median_organic": float(org.median()),
                       "ratio": r, "ci_low": lo, "ci_high": hi, "mannwhitney_p": float(p),
                       "n_paid": int(paid.size), "n_organic": int(org.size)}
    return out


def _prep():
    cat = ["type", "category"]
    num = ["page_likes", "month", "weekday", "hour", "paid"]
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat), ("num", StandardScaler(), num)])


def engagement_model(df: pd.DataFrame) -> dict:
    """Predict post outcomes from pre-publication features only (5-fold CV)."""
    X = df[PRE_PUBLICATION]
    y = df["log_interactions"].values
    kf = KFold(5, shuffle=True, random_state=SEED)
    models = {
        "Baseline (mean)": DummyRegressor(),
        "Ridge regression": Pipeline([("p", _prep()), ("m", Ridge(alpha=1.0))]),
        "Gradient boosting": Pipeline([("p", _prep()), ("m", GradientBoostingRegressor(random_state=SEED, max_depth=2, n_estimators=200, learning_rate=0.05))]),
    }
    reg = {}
    for name, m in models.items():
        pred = cross_val_predict(m, X, y, cv=kf)
        reg[name] = {"mae_log": float(mean_absolute_error(y, pred)), "r2": float(r2_score(y, pred)),
                     "mae_interactions": float(mean_absolute_error(np.expm1(y), np.expm1(pred)))}
    # classification: will a post land in the top quartile of engagement rate?
    thr = df["engagement_rate"].quantile(0.75)
    yc = (df["engagement_rate"] >= thr).astype(int).values
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    clf = Pipeline([("p", _prep()), ("m", RandomForestClassifier(n_estimators=400, min_samples_leaf=5, random_state=SEED))])
    proba = cross_val_predict(clf, X, yc, cv=skf, method="predict_proba")[:, 1]
    base = cross_val_predict(DummyClassifier(strategy="prior"), X, yc, cv=skf, method="predict_proba")[:, 1]
    # importance on a full fit (descriptive)
    clf.fit(X, yc)
    pi = permutation_importance(clf, X, yc, n_repeats=20, random_state=SEED, scoring="roc_auc")
    imp = sorted(({"feature": f, "importance": float(v)} for f, v in zip(PRE_PUBLICATION, pi.importances_mean)), key=lambda d: -d["importance"])
    return {"regression": reg, "top_quartile_threshold": float(thr),
            "classifier_auc": float(roc_auc_score(yc, proba)), "baseline_auc": float(roc_auc_score(yc, base)),
            "permutation_importance_auc": imp}


def recommendations(df: pd.DataFrame, seg: dict, pvo: dict) -> list:
    """Data-driven recommendations, each derived from a computed number."""
    recs = []
    t = seg["type"].query("posts >= 20").sort_values("median_engagement_rate", ascending=False)
    best, worst = t.iloc[0], t.iloc[-1]
    recs.append(f"Prioritise {best['type']} posts: median engagement rate {best['median_engagement_rate']:.1%} vs "
                f"{worst['median_engagement_rate']:.1%} for {worst['type']} (types with at least 20 posts).")
    c = seg["category_name"].sort_values("interactions_per_1k_reach", ascending=False)
    recs.append(f"Lead with '{c.iloc[0]['category_name']}' content: {c.iloc[0]['interactions_per_1k_reach']:.0f} interactions per 1k reach "
                f"vs {c.iloc[-1]['interactions_per_1k_reach']:.0f} for '{c.iloc[-1]['category_name']}'.")
    d = seg["daypart"].query("posts >= 20").sort_values("median_engagement_rate", ascending=False)
    spread = d.iloc[0]["median_engagement_rate"] - d.iloc[-1]["median_engagement_rate"]
    if spread < 0.015:
        recs.append(f"Do not over-invest in timing: across dayparts with at least 20 posts, median engagement rate varies by only "
                    f"{100 * spread:.1f} percentage points ({d.iloc[-1]['median_engagement_rate']:.1%} to {d.iloc[0]['median_engagement_rate']:.1%}); "
                    f"content type and category move results far more.")
    else:
        recs.append(f"Schedule in the {d.iloc[0]['daypart']} window: median engagement rate {d.iloc[0]['median_engagement_rate']:.1%} "
                    f"vs {d.iloc[-1]['median_engagement_rate']:.1%} for {d.iloc[-1]['daypart']}.")
    r = pvo["reach"]
    sig = "statistically clear" if r["ci_low"] > 1 else "not statistically clear"
    recs.append(f"Paid promotion lifts median reach by {r['ratio']:.2f}x (95% CI {r['ci_low']:.2f}-{r['ci_high']:.2f}, {sig}); "
                f"engagement-rate ratio {pvo['engagement_rate']['ratio']:.2f}x, so boost posts that already engage organically.")
    return recs
