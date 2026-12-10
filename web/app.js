/* Social Campaign Performance Analytics: dashboard logic (data from web/data.js, produced by run.py). */
const R = RESULTS, C = ["#1F3A8A", "#E8B04A", "#0F1B3D", "#9E1B32", "#2E4FA8", "#C9962F", "#7A8BB8"];
kpis($("#kpis"), [
  { label: "posts analysed", value: fmtInt(R.totals.posts) },
  { label: "total reach", value: fmtInt(R.totals.total_reach) },
  { label: "median engagement rate", value: fmtPct(R.totals.median_engagement_rate) },
  { label: "interactions per 1k reach", value: fmt(R.totals.interactions_per_1k_reach, 1) },
  { label: "posts with paid promotion", value: fmtPct(R.totals.paid_share) },
]);
const SEG = [["type", "Content type"], ["category_name", "Category"], ["daypart", "Daypart"], ["weekday", "Weekday code"], ["month", "Month"], ["paid", "Paid"]];
let segKey = "type";
function drawSeg() {
  const m = $("#segMetric").value, rows = R.segments[segKey], isPct = m === "median_engagement_rate";
  const lab = r => segKey === "paid" ? (r.paid ? "Paid" : "Organic") : String(r[segKey]);
  vbars($("#segChart"), rows.map((r, i) => ({ label: lab(r), value: r[m], color: C[i % C.length], text: isPct ? fmtPct(r[m]) : fmt(r[m], m.includes("1k") ? 1 : 0) })),
    { yfmt: v => isPct ? fmtPct(v, 0) : fmtInt(v), title: "segment chart" });
  table($("#segTable"), ["Segment", "Posts", "Median reach", "Median engagement rate", "Median interactions", "Interactions / 1k reach"],
    rows.map(r => [lab(r), r.posts, fmtInt(r.median_reach), fmtPct(r.median_engagement_rate), fmt(r.median_interactions, 1), fmt(r.interactions_per_1k_reach, 1)]));
}
tabs($("#segTabs"), SEG.map(s => s[1]), i => { segKey = SEG[i][0]; drawSeg(); });
$("#segMetric").onchange = drawSeg;
table($("#paidTable"), ["Metric", "Median paid", "Median organic", "Ratio", "95% CI", "Mann-Whitney p"],
  Object.entries(R.paid_vs_organic).map(([k, v]) => [k.replace(/_/g, " "), k === "engagement_rate" ? fmtPct(v.median_paid) : fmtInt(v.median_paid), k === "engagement_rate" ? fmtPct(v.median_organic) : fmtInt(v.median_organic),
    `<b>${fmt(v.ratio, 2)}×</b>`, `${fmt(v.ci_low, 2)} – ${fmt(v.ci_high, 2)}`, v.mannwhitney_p < 0.001 ? "< 0.001" : fmt(v.mannwhitney_p, 3)]));
const M = R.model;
kpis($("#modelKpis"), [
  { label: "ROC-AUC, top-quartile engagement classifier", value: fmt(M.classifier_auc, 3), note: `baseline ${fmt(M.baseline_auc, 2)}; top quartile = engagement rate ≥ ${fmtPct(M.top_quartile_threshold)}` },
  { label: "R², log interactions (gradient boosting)", value: fmt(M.regression["Gradient boosting"].r2, 3), note: "Post outcomes are only partly predictable before publishing." },
]);
table($("#regTable"), ["Model (5-fold CV)", "MAE (log scale)", "R²", "MAE (interactions)"],
  Object.entries(M.regression).map(([k, v]) => [k, fmt(v.mae_log, 3), fmt(v.r2, 3), fmt(v.mae_interactions, 1)]));
const imp = M.permutation_importance_auc;
vbars($("#impChart"), imp.map((d, i) => ({ label: d.feature, value: Math.max(0, d.importance), text: fmt(d.importance, 3), color: i ? "#1F3A8A" : "#E8B04A" })), { yd: 2, h: 260 });
$("#recList").innerHTML = R.recommendations.map(r => `<li>${r}</li>`).join("");
// post explorer
const uniq = i => [...new Set(POSTS.map(p => p[i]))].sort();
uniq(0).forEach(v => $("#fType").appendChild(el("option", { value: v }, v)));
uniq(1).forEach(v => $("#fCat").appendChild(el("option", { value: v }, v)));
function drawPosts() {
  const t = $("#fType").value, c = $("#fCat").value, p = $("#fPaid").value, s = +$("#fSort").value;
  const rows = POSTS.filter(r => (!t || r[0] === t) && (!c || r[1] === c) && (p === "" || String(r[5]) === p)).sort((a, b) => b[s] - a[s]);
  $("#fCount").textContent = rows.length + " posts";
  table($("#postTable"), ["Type", "Category", "Month", "Weekday", "Hour", "Paid", "Reach", "Engaged", "Likes", "Comments", "Shares", "Interactions", "Engagement rate"],
    rows.slice(0, 40).map(r => [r[0], r[1], r[2], r[3], r[4], r[5] ? '<span class="pill ok">paid</span>' : "organic", fmtInt(r[6]), fmtInt(r[8]), fmtInt(r[9]), fmtInt(r[10]), fmtInt(r[11]), fmtInt(r[12]), fmtPct(r[13])]), 2);
}
["#fType", "#fCat", "#fPaid", "#fSort"].forEach(s => $(s).onchange = drawPosts); drawPosts();
