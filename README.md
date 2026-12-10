<div align="center">

# Social Campaign Performance Analytics

### Engagement, timing, paid vs organic uplift and a cross-validated engagement model on 500 real brand posts

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.0-150458?logo=pandas)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Data](https://img.shields.io/badge/data-UCI%20Facebook%20Metrics%20(CC%20BY%204.0)-success)
![License](https://img.shields.io/badge/license-MIT-blue)

[![Live dashboard](https://img.shields.io/badge/Live-dashboard-2E4FA8?style=for-the-badge&logo=githubpages&logoColor=white)](https://nishthaakalia.github.io/social-campaign-analytics/)
[![Portfolio website](https://img.shields.io/badge/Portfolio-nishthaakalia.github.io-E8B04A?style=for-the-badge&logo=googlechrome&logoColor=0F1B3D)](https://nishthaakalia.github.io/)
[![GitHub profile](https://img.shields.io/badge/GitHub-nishthaakalia-0F1B3D?style=for-the-badge&logo=github)](https://github.com/nishthaakalia)

[![Screenshot of the live dashboard](docs/screenshots/site_top.png)](https://nishthaakalia.github.io/social-campaign-analytics/)

</div>

> **Industry Experience Series.** Built to demonstrate the campaign-performance and audience-trend analysis work from my role as **Social Media Manager Intern at Social Zappy**. This is an independent project on a public dataset; it uses no client or employer data.

## What I built
- A **validation and cleaning** step for the 500-post UCI Facebook Metrics dataset (19 attributes): missing-value recovery from the interaction identity, consistency checks and campaign KPIs (engagement rate, interactions per 1k reach, frequency, fan-reach share).
- **Segment analysis** by content type, category, daypart, weekday, month and paid status.
- **Paid vs organic uplift** as ratios of medians with 5,000-resample bootstrap CIs and Mann-Whitney U tests.
- An **engagement model** that uses pre-publication features only (5-fold CV), plus permutation importance.
- **Data-driven recommendations**, each generated from a computed number.
- An [interactive dashboard](https://nishthaakalia.github.io/social-campaign-analytics/) with segment tabs, a paid vs organic table, model results and a filterable explorer for all 500 posts.

## Key results (from `python run.py`)
| Metric | Result |
|---|---|
| Posts / total reach | 500 / 6,951,680 |
| Median engagement rate | 12.2% |
| Paid vs organic median reach | **1.46×** (95% CI 1.09–2.31) |
| Paid vs organic median engagement rate | 0.96× (95% CI 0.78–1.09) |
| Top-quartile engagement classifier (random forest, 5-fold CV) | ROC-AUC **0.752** (baseline 0.50) |

| Regression on log interactions (5-fold CV) | MAE (log) | R² |
|---|---|---|
| Baseline (mean) | 0.844 | -0.001 |
| Ridge regression | 0.820 | 0.142 |
| Gradient boosting | 0.777 | 0.191 |

Post outcomes are only partly predictable before publishing (R² about 0.19). `page_likes` ranks first in importance largely because it tracks the page's growth through 2014.

### Recommendations
1. Prioritise Status posts: median engagement rate 15.5% vs 2.3% for Link (types with at least 20 posts).
2. Lead with 'Product' content: 27 interactions per 1k reach vs 8 for 'Action (offers)'.
3. Do not over-invest in timing: across dayparts with at least 20 posts, median engagement rate varies by only 0.4 percentage points (11.9% to 12.2%); content type and category move results far more.
4. Paid promotion lifts median reach by 1.46x (95% CI 1.09-2.31, statistically clear); engagement-rate ratio 0.96x, so boost posts that already engage organically.

![Segment performance](docs/screenshots/segments.png)

## Quickstart
```bash
git clone https://github.com/nishthaakalia/social-campaign-analytics
cd social-campaign-analytics
pip install -r requirements.txt
python run.py      # about 8 s: writes outputs/ (CSV, figures, results.json) and web/data.js
pytest -q          # 5 tests
python web/build_site.py   # optional: regenerate index.html
```

## Project structure
```
data/            UCI Facebook Metrics CSV + original notes (CC BY 4.0)
src/socialperf/  data.py (load, validate, clean), analysis.py (segments, uplift, model, recommendations)
run.py           one-command pipeline
outputs/         results.json, segment CSVs, enriched posts, figures/
tests/           pytest suite
index.html, web/ static dashboard (GitHub Pages)
```

## Data and licence
Facebook Metrics, UCI Machine Learning Repository, [doi:10.24432/C5QK55](https://doi.org/10.24432/C5QK55), CC BY 4.0. Source study: [doi:10.1016/j.jbusres.2016.02.010](https://doi.org/10.1016/j.jbusres.2016.02.010). Code: MIT © 2026 Nishtha Kalia.

**Topics:** social media analytics · campaign performance · engagement rate · paid vs organic · bootstrap confidence intervals · marketing analytics · content strategy · pandas · scikit-learn · data visualisation

## Related projects: Industry Experience Series

Independent projects I built to demonstrate the skills from each role on my resume. Each one runs end to end on public or clearly labelled synthetic data.

| Project | Skills demonstrated | Live |
|---|---|---|
| [Publisher Revenue & Commission Intelligence](https://github.com/nishthaakalia/publisher-revenue-intelligence) | SQL KPI analysis, commission reconciliation, executive dashboards, Advanced Excel | [▶ live demo](https://nishthaakalia.github.io/publisher-revenue-intelligence/) |
| [Client Portfolio Analytics](https://github.com/nishthaakalia/client-portfolio-analytics) | Pandas data cleaning and validation, client segmentation, portfolio health dashboards | [▶ live demo](https://nishthaakalia.github.io/client-portfolio-analytics/) |
| [Market & Competitor Trend Intelligence](https://github.com/nishthaakalia/market-trend-intelligence) | market trend analysis, competitor benchmarking, audience behaviour, research briefs | [▶ live demo](https://nishthaakalia.github.io/market-trend-intelligence/) |

More of my work: **[GitHub profile](https://github.com/nishthaakalia)** · **[Portfolio website](https://nishthaakalia.github.io/)**
