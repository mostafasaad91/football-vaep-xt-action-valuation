# Football Action Valuation — Markov xT, VAEP & Pass Risk-Reward Engine

<div align="center">
  <img src="assets/social-preview.png" alt="Football Action Valuation — Markov xT, VAEP & xPass Banner" width="100%" />

  <br/><br/>

  <a href="https://mostafasaad91.github.io/football-vaep-xt-action-valuation/">
    <img src="https://img.shields.io/badge/▶_Live_Interactive_Web_App-xT_Pitch_Simulator_&_VAEP-10B981?style=for-the-badge&labelColor=090D16" alt="Live Interactive Dashboard" />
  </a>
  <a href="docs/PROJECT_STORY.md">
    <img src="https://img.shields.io/badge/📖_Project_Story-English_&_Arabic-00E5FF?style=for-the-badge&labelColor=090D16" alt="Bilingual Project Story" />
  </a>
  <img src="https://img.shields.io/badge/pytest-2%2F2_Passing-10B981?style=for-the-badge&labelColor=090D16" alt="pytest Passing" />
  <img src="https://img.shields.io/badge/Data-543,651_Official_StatsBomb_Events-8B5CF6?style=for-the-badge&labelColor=090D16" alt="StatsBomb Scale" />
</div>

---

## Executive Summary

Shots represent **less than 1% of all on-ball actions** in football (`3,750` shots out of `543,651` real events). Traditional `xG` models are blind to the **99.3% of passes, carries, dribbles, interceptions, and clearances** that construct or prevent goals.

This club-grade football data science engine values **every single on-ball action** across **149 official StatsBomb Open Data matches** (**FIFA World Cup 2022**, **UEFA Euro 2024**, and **Bayer Leverkusen's Invincible 2023/24 Bundesliga season**) by uniting **three complementary mathematical frameworks**:

1. **Exact 12×8 Markov Chain Expected Threat (`xT`)** solved from scratch via **Bellman Value Iteration** (`30` iterations across `291,907` passes & carries; `max_zone_xt = 0.1840`, `min_zone_xt = 0.0034`).
2. **Zero-Leakage Match-Grouped VAEP (`Valuing Actions by Estimating Probabilities`, Decroos et al., KDD 2019)** trained with strict `GroupShuffleSplit(match_id)` (`104` Train / `22` Val / `23` Test matches), dead-ball/post-goal state resets, LightGBM vs Logistic Regression benchmarks, 95% bootstrap CIs, and **TreeSHAP explainability** (`P(Score)` Test ROC-AUC = **`0.7839`**, Brier = **`0.00916`**).
3. **Expected Pass Completion (`xPass`) & Risk-Reward Engine** over **`161,617` real passes** (`83.56%` completion) measuring **Pass Completion Over Expected (`PCOE / 100`)** vs **Expected Threat Added per 100 Passes** (**LightGBM Test ROC-AUC = `0.9308`**, `95% CI [0.9267, 0.9345]`, Brier = **`0.0720`**).

> **▶ Launch the Live Interactive Web App:** [mostafasaad91.github.io/football-vaep-xt-action-valuation](https://mostafasaad91.github.io/football-vaep-xt-action-valuation/)
> *(Interactive 12×8 Click-to-Simulate xT Pitch, TreeSHAP chart, searchable 358-player VAEP/xT/xPass leaderboard, EN/AR bilingual toggle, AMOLED/Light switcher & 10-Visual Gallery.)*

---

## Verified Quantitative Results (`outputs/metrics.json`)

| Pillar | Metric | Verified Value | Engineering Guardrail |
|---|---|---:|---|
| **StatsBomb Scale** | Official Matches / Raw Events | **149 / 543,651** | WC 2022 (64) + Euro 2024 (51) + Leverkusen 23/24 (34) |
| **Markov Chain `xT`** | 12×8 Bellman Convergence | **30 iters** (`0.0034 → 0.1840`) | `291,907` passes & carries; exact transition matrix $T$ |
| **VAEP `P(Score)`** | LightGBM Test ROC-AUC | **0.7839** `[0.764, 0.803]` | Strict `GroupShuffleSplit(match_id)` + dead-ball state reset |
| **VAEP `P(Score)`** | Test PR-AUC / Brier | **0.2097 / 0.00916** | Beats Naive (`0.0107` PR-AUC) & Logistic (`0.7744` AUC) |
| **`xPass` Completion** | LightGBM Test ROC-AUC | **0.9308** `[0.927, 0.935]` | `161,617` passes; beats Logistic (`0.8883` AUC, `0.0914` Brier) |
| **#1 Player VAEP/90** | Lionel Messi (Argentina, 731') | **1.054 VAEP/90** (`0.389 xT/90`) | `358` eligible outfield players (`270+ min` gate, GKs excluded) |
| **#1 Creator `xT/90`** | Raphinha (Brazil) · Lamine Yamal (Spain) | **0.603 · 0.549 xT/90** | Decomposed into Pass `xT/90` vs Carry `xT/90` |
| **#1 Team VAEP/Match** | Bayer Leverkusen (34 Invincible Matches) | **3.025 VAEP/M** (`2.216 xT/M`) | Followed by Germany (`2.866`) & Spain (`2.320`) |

### Top-10 On-Ball Action Valuations (`VAEP / 90` & `xT / 90`, 270+ Min Outfield)

| Rank | Top VAEP / 90 Players | Team | Min | VAEP/90 | xT/90 | | Top Open-Play `xT / 90` Creators | Team | Total xT/90 | Pass xT | Carry xT |
|---:|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|
| 1 | **Lionel Messi** | Argentina | 731 | **1.054** | 0.389 | | **Raphinha** | Brazil | **0.603** | 0.422 | 0.180 |
| 2 | **Xherdan Shaqiri** | Switzerland | 298 | **0.894** | 0.242 | | **Vladimír Coufal** | Czech Rep. | **0.572** | 0.536 | 0.036 |
| 3 | **Ritsu Doan** | Japan | 398 | **0.768** | 0.234 | | **Lamine Yamal** | Spain | **0.549** | 0.249 | **0.300** |
| 4 | **Bruno Fernandes** | Portugal | 764 | **0.701** | 0.379 | | **Toni Kroos** | Germany | **0.510** | 0.454 | 0.056 |
| 5 | **Salem Al Dawsari** | Saudi Arabia | 297 | **0.692** | 0.327 | | **Jérémy Doku** | Belgium | **0.461** | 0.174 | **0.287** |
| 6 | **Wout Weghorst** | Netherlands | 409 | **0.669** | -0.005 | | **Ousmane Dembélé** | France | **0.443** | 0.260 | 0.183 |
| 7 | **Ferran Torres** | Spain | 375 | **0.656** | 0.137 | | **Ángel Di María** | Argentina | **0.429** | 0.274 | 0.155 |
| 8 | **Ivan Schranz** | Slovakia | 328 | **0.630** | 0.034 | | **Dušan Tadić** | Serbia | **0.418** | 0.379 | 0.039 |
| 9 | **Kylian Mbappé** | France | 1,110 | **0.618** | 0.286 | | **Christian Eriksen** | Denmark | **0.412** | 0.353 | 0.059 |
| 10 | **Georges Mikautadze** | Georgia | 351 | **0.615** | 0.063 | | **Kevin De Bruyne** | Belgium | **0.391** | 0.289 | 0.101 |

---

## Complete 10-Visual True AMOLED (`#000000`) Analytical Suite

Every dimension of the dataset is covered across **10 publication-grade figures** generated directly from the verified SQLite mart and model outputs:

### 01 · Learned 12×8 Markov Chain Expected Threat (`xT`) Surface & Bellman Convergence
![Markov xT Pitch Surface](outputs/figures/01_markov_xt_pitch_surface.png)

### 02 · Match-Grouped VAEP Reliability Calibration & TreeSHAP Action Drivers
![VAEP Calibration & TreeSHAP](outputs/figures/02_vaep_model_benchmark_shap.png)

### 03 · Top-15 VAEP/90 Leaderboard & Pass vs Carry Creator DNA
![VAEP Player Leaderboard](outputs/figures/03_vaep_player_leaderboard.png)

### 04 · `xPass` Calibration (`0.9308` AUC) & Pass Risk-Reward Decision Matrix (`PCOE` vs `xT/100`)
![xPass Calibration & Risk-Reward](outputs/figures/04_xpass_calibration_risk_reward.png)

### 05 · Tactical Pitch Threat Profiles — Top-3 Highest `xT/90` Creators (Pass Arrows vs Carry Vectors)
![Elite Playmaker xT Maps](outputs/figures/05_elite_playmaker_xt_heatmaps.png)

### 06 · Team-Level Progression (`Pass xT` + `Carry xT`) & VAEP Architecture
![Team Action Value Profiles](outputs/figures/06_team_action_value_profile.png)

### 07 · Positional Action Valuation Blueprint (Center Backs → Strikers)
![Positional Valuation Blueprint](outputs/figures/07_positional_vaep_xt_distributions.png)

### 08 · Pass Mechanics — Ground/Low/High Height, Pressure Penalty, Crosses & Through-Balls
![Pass Mechanics & Pressure](outputs/figures/08_pass_type_height_pressure_impact.png)

### 09 · Action-Type Value Economics — Completion Rate & Avg VAEP Across All 9 On-Ball Actions
![Action Type Breakdown](outputs/figures/09_vaep_action_type_breakdown.png)

### 10 · Cross-Competition Tempo & Threat Benchmark (World Cup 2022 vs Euro 2024 vs Bundesliga 23/24)
![Competition Comparison](outputs/figures/10_competition_comparison_wc_euro_bl.png)

---

## Engineering Architecture & Reproducibility

```text
football-vaep-xt-action-valuation/
├── scripts/
│   ├── fetch_statsbomb_events.py     # Official StatsBomb Open Data fetcher (149 matches, 543,651 events)
│   └── export_dashboard_data.py      # Exports compact verified JSON (81.7 KB) for live web app
├── src/
│   ├── run_pipeline.py               # Markov xT + Match-Grouped VAEP + xPass + SQLite Mart + Figs 01–06
│   └── render_extra_visuals.py       # Deep-dive positional, mechanics, action & league Figs 07–10
├── outputs/
│   ├── metrics.json                  # Exact verified metrics, 12×8 xT grid & leaderboards
│   ├── player_vaep_xt_leaderboard.csv# 358 eligible outfield players (270+ min)
│   ├── team_action_value_summary.csv # 45 teams (3+ matches)
│   └── figures/01..10_*.png          # Full 10-figure True AMOLED (#000000) suite
├── docs/
│   ├── index.html, styles.css, app.js# Live 3-page Interactive xT Simulator & VAEP Dashboard (EN/AR)
│   ├── dashboard_data.json           # Verified static payload served on GitHub Pages
│   └── PROJECT_STORY.md              # Full Bilingual English & Arabic engineering write-up
└── tests/
    └── test_pipeline.py              # Automated pytest verification (convergence, AUC & artifact checks)
```

### Run Locally
```bash
pip install -r requirements.txt
python scripts/fetch_statsbomb_events.py
python src/run_pipeline.py
python src/render_extra_visuals.py
python scripts/export_dashboard_data.py
pytest -v tests/test_pipeline.py
```

---

## Author

**Mostafa Saad** — Data Analyst, Analytics Engineer & Football Data Scientist (FA · PFSA · FP Academy)
- 🌐 **Live Portfolio:** [mostafasaad91.github.io/?track=football](https://mostafasaad91.github.io/?track=football)
- 💼 **LinkedIn:** [mostafa-saad-171086191](https://www.linkedin.com/in/mostafa-saad-171086191/)
- 𝕏 **Tactical Analytics:** [@TacTical_41](https://x.com/TacTical_41)
- ✍️ **Substack:** [mostafasaad.substack.com](https://mostafasaad.substack.com/)
