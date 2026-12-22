# MLB Prediction Market Model

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![XGBoost](https://img.shields.io/badge/Model-XGBoost-orange)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Live-brightgreen)

An end-to-end MLB prediction market system running in production since August 2026.
It ingests live FanGraphs, Statcast, and closing-line odds data; trains an XGBoost
classifier to estimate game win probabilities; detects positive-EV edges against the
market; sizes bets via fractional Kelly criterion; and logs everything for daily tracking.

> **Stats update automatically** on every daily run via `generate_readme.py` — no manual
> editing required.

---

## Pipeline

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Daily Pipeline                               │
│                                                                     │
│  MLB API       FanGraphs     Statcast      The Odds API             │
│  (schedule) ──► (team stats) ──► (pitch/exit) ──► (closing lines)  │
│       │              │               │                  │           │
│       └──────────────┴───────────────┘                  │           │
│                      │                                  │           │
│              Feature Engineering                        │           │
│         (bullpen load, park factors,                    │           │
│          rolling form, matchup stats)                   │           │
│                      │                                  │           │
│              XGBoost Classifier                         │           │
│             (trained 2015–2022,                         │           │
│              tested 2023–2024)                          │           │
│                      │                                  │           │
│                      ▼                                  ▼           │
│                Edge Detection ◄────────────────────────┘           │
│           (model_prob − market_prob)                                │
│                      │                                              │
│              Quality Filters                                        │
│         (min 9% edge, no mkt-prob floor,                            │
│          min 33% team win pct)                                      │
│                      │                                              │
│           Fractional Kelly Sizing                                   │
│         (40% Kelly, 7.5% bankroll cap)                             │
│                      │                                              │
│              bets_log.csv  +  Excel tracker                         │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Live Performance

> Tracking since **2026-08-06** &nbsp;|&nbsp; 22 games pending results &nbsp;|&nbsp; *Updated 2026-12-22 11:21*
> Model trained: **2026-09-25** &nbsp;|&nbsp; Odds fetched: **not yet today**

| | Model Results |
|---|---|
| **Bets** | 173 |
| **Win Rate** | 46.8% |
| **P&L** | +$83.28 |
| **ROI** | +3.3% |
| **Wagered** | $2520.04 |

### Recent Daily P&L

| Date | Bets | P&L |
|---|---|---|
| 2026-09-24 | 5 | -$56.32 |
| 2026-09-23 | 3 | +$10.54 |
| 2026-09-21 | 1 | +$24.09 |
| 2026-09-19 | 7 | -$27.18 |
| 2026-09-17 | 3 | -$31.84 |
| 2026-09-16 | 9 | +$45.21 |
| 2026-09-15 | 8 | +$19.58 |
| 2026-09-14 | 4 | -$7.14 |
| 2026-09-13 | 5 | +$35.94 |
| 2026-09-12 | 6 | +$19.65 |

---

## Backtest Results (2023–2024 holdout)

Holdout data: 4,859 MLB games not used in training.
Historical closing lines from SportsBookReview (sportsbook vig ~4.5% removed to get
the fair market price used as the edge input — separate from the Kalshi fee below).
Starting bankroll $1,000, 40% fractional Kelly.

| Filter | Bets | Win Rate | ROI (no fees) | ROI (real Kalshi fee) |
|---|---|---|---|---|
| ≥9% edge (production) | 443 | 47.4% | +4.7% | +0.8% |
| ≥10% edge | 330 | 45.5% | +2.7% | -1.3% |

> Kalshi charges no bookmaker-style vig — the "real Kalshi fee" column applies
> Kalshi's actual per-contract trading fee (7% × price × (1-price), charged on
> both wins and losses) instead of theoretical zero-cost odds. Real fills would
> also have to cross Kalshi's live bid-ask spread, which isn't modeled here.

Simulated P&L +$1134.76 (bankroll $1,000 → $2,134.67) with a **75% peak-to-trough max drawdown**. By year (real Kalshi fee): 2023: 217 bets, +4.1% ROI (+$2745.11); 2024: 226 bets, -2.0% ROI (-$1610.35).

> **Caveat:** results are modest and noisy. The aggregate ROI is close to zero and the
> year split above shows it is driven by the first holdout season; the simulated
> bankroll path is extremely volatile (compounding Kelly sizing with a deep drawdown).
> The model's edge has not been validated against anything more recent than 2024-09-30
> (no 2025/2026 season data in the training set yet).

---

## How It Works

### 1. Feature Engineering

Each game is represented by ~40 features built from multiple sources:

| Source | Features |
|---|---|
| FanGraphs | wRC+, xFIP, BABIP, K%, BB%, team batting/pitching ratings |
| Statcast | Exit velocity, barrel rate, spin rate, hard-hit % |
| MLB API | Lineup, starting pitcher, rest days, home/away |
| Custom | 45-day rolling bullpen load, park factor adjustments, last-20-game form |

### 2. XGBoost Classifier

- Trained on 2015–2022 regular seasons (~18,000 games)
- Held out 2023–2024 for backtesting (never seen during training)
- Predicts home-team win probability (calibrated with Platt scaling)
- Features selected via SHAP importance analysis

### 3. Edge Detection

```
edge = model_prob − market_implied_prob
```

The market probability is derived from The Odds API closing lines after vig removal.
A positive edge means the model believes the home team is underpriced on Kalshi.

### 4. Quality Filters

Before recommending a bet, quality gates run:

- **Min edge ≥ 9%** — current default threshold. A 3% floor looked Monte
  Carlo-optimal before Kalshi's real per-contract trading fee was modeled (2026-09-21);
  once that fee is priced in, thin-edge/high-volume bets can't absorb the ~3.5%-of-stake
  average cost and 3% turns unprofitable. After removing a train/serve-skewed
  `market_home_prob` model feature (2026-09-25), 7–8% became marginal and 9% was the
  most robust point that was still profitable (443 holdout bets, calibration p≈0.046);
  11–12% scores higher in Monte Carlo but on a much thinner sample. 9% is a
  judgment call, not a proven optimum — the backtest edge is small (see the table
  and caveat above) and varies a lot by season. Games just under the threshold
  are still shown in a watchlist section of the daily output for manual review,
  but are not auto-bet.
- **Bet-team market prob floor: off by default** — an earlier analysis found the
  38–40% market-prob zone catastrophically underperforms (−28.6% ROI) in isolation,
  which is why a 40% floor used to be standard; a later Monte Carlo run found removing
  the floor entirely still nets positive overall, so it's disabled by default now
  (restore it with `--min-bet-mkt-prob 0.40`)
- **Team last-20 win pct ≥ 33%** — avoids collapsing rosters whose stats lag reality
- **No NO/away bets vs. a home favorite ≥ 60%** — Monte Carlo shows this filter helps
  at every edge threshold tested

### 5. Kelly Criterion Sizing

```
Kelly fraction  =  (p × b − q) / b
  where  p = model_prob,  q = 1 − p
         b = net win odds at Kalshi price m = market_prob, after Kalshi's real
             per-contract trading fee (Kalshi charges no bookmaker vig):
               b = (1 − m) / m  −  0.07 × (1 − m)

Bet size = 40% × Kelly fraction × bankroll
         (capped at 7.5% of bankroll per bet)
```

Fractional Kelly (40%) provides ~95% of the theoretical growth rate of full Kelly
while dramatically reducing variance and drawdown.

---

## Tech Stack

| Layer | Tools |
|---|---|
| Model | XGBoost, scikit-learn, SHAP |
| Data | pandas, pybaseball, requests |
| APIs | FanGraphs, MLB Stats API, The Odds API, Kalshi API |
| Tracking | CSV log, openpyxl Excel export |
| Automation | Windows Task Scheduler / cron, auto-updating README |

---

## Project Structure

```
update.py           # One-command daily entry point
record_bet.py       # Record an actual bet: python record_bet.py TEAM DOLLARS
backtest.py         # Replay strategy over historical data
pipeline.py         # Rebuild full feature matrix and retrain model
export_excel.py     # Regenerate Excel picks tracker
generate_readme.py  # Auto-generate this README from live stats
src/
  data/             # API clients: FanGraphs, Statcast, MLB API, Kalshi, odds
  features/         # Feature engineering: bullpen load, park factors, game context
  models/           # XGBoost training, inference, calibration
  edge/             # Kelly criterion sizing and edge detection
  tracking/         # Bet log read/write and P&L calculation
data/
  bets_log.csv      # Live log of every prediction and bet result
  backtest_nb_9pct.csv  # Holdout backtest results at 9% edge threshold (current default)
reports/            # Analysis: edge-vs-return correlation, market efficiency tests
```

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add API keys
cp .env.example .env
# Edit .env with your ODDS_API_KEY and KALSHI_API_KEY

# 3. Build features and train model
python pipeline.py

# 4. Run the first daily update
python update.py --bankroll 100
```

### Daily Usage

```bash
# Every morning — fills results, fetches odds, scores games, exports tracker
python update.py --bankroll 125

# Force fresh odds (costs 1 API call; default reuses cache if < 4 hrs old)
python update.py --fresh-odds --bankroll 125

# Record an actual bet placed on Kalshi
python record_bet.py CIN 9.50
```

---

## Analysis

The [`reports/`](reports/) directory contains exploratory analysis done during development:

- **Edge vs. return correlation** — statistical test of whether model edge predicts
  actual wins (evidence against a perfectly efficient market)
- **Market blend analysis** — comparing pure model vs. market-blended probabilities
- **Threshold backtesting** — grid search over edge thresholds and filters

---

## Disclaimer

This project is for educational and research purposes. Prediction markets involve
real financial risk. Past backtest performance does not guarantee future results.
