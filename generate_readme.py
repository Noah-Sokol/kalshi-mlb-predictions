"""
Generates README.md with live model performance stats pulled from bets_log.csv.
Called automatically by update.py after each daily run.
"""
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import os; os.chdir(Path(__file__).parent)

TRACKING_START  = pd.Timestamp("2026-08-06")
LOG_PATH        = Path("data/bets_log.csv")
BACKTEST_PATH   = Path("data/backtest_nb_9pct.csv")
README_PATH     = Path("README.md")


def _load_live() -> pd.DataFrame:
    df = pd.read_csv(LOG_PATH)
    df["date"] = pd.to_datetime(df["date"])
    for col in ["theoretical_pnl", "actual_pnl", "suggested_dollars", "actual_dollars", "market_home_prob", "edge"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df[df["date"] >= TRACKING_START].copy()


def _live_stats(df: pd.DataFrame) -> dict:
    settled = df.dropna(subset=["home_win"])
    rec = settled[settled["recommended_side"].isin(["home", "away", "YES", "NO"])]
    placed = settled[settled["actual_side"].isin(["home", "away", "YES", "NO"])]

    theo_pnl     = rec["theoretical_pnl"].fillna(0).sum()
    theo_wagered = rec["suggested_dollars"].fillna(0).sum()
    theo_wins    = int((rec["theoretical_pnl"].fillna(0) > 0).sum())
    theo_n       = len(rec)

    act_pnl     = placed["actual_pnl"].fillna(0).sum()
    act_wagered = placed["actual_dollars"].fillna(0).sum()
    act_wins    = int((placed["actual_pnl"].fillna(0) > 0).sum())
    act_n       = len(placed)

    # Daily breakdown (actual, last 10 days with results, newest first)
    daily = (
        placed.groupby(placed["date"].dt.date)
        .agg(pnl=("actual_pnl", "sum"), n=("actual_pnl", "count"))
        .sort_index(ascending=False)
        .head(10)
    )

    return {
        "theo_n":        theo_n,
        "theo_wins":     theo_wins,
        "theo_win_rate": theo_wins / theo_n if theo_n > 0 else 0,
        "theo_pnl":      theo_pnl,
        "theo_roi":      theo_pnl / theo_wagered if theo_wagered > 0 else 0,
        "theo_wagered":  theo_wagered,
        "act_n":         act_n,
        "act_wins":      act_wins,
        "act_win_rate":  act_wins / act_n if act_n > 0 else 0,
        "act_pnl":       act_pnl,
        "act_roi":       act_pnl / act_wagered if act_wagered > 0 else 0,
        "act_wagered":   act_wagered,
        "daily":         daily,
        "start_date":    TRACKING_START.strftime("%Y-%m-%d"),
        "pending":       int(df["home_win"].isna().sum()),
    }


def _pnl_no_fee(subset: pd.DataFrame) -> float:
    """
    Theoretical P&L with zero trading costs, for comparison against the real
    fee-inclusive `pnl` column already in the saved backtest (which now uses
    Kalshi's actual per-contract fee -- see src/edge/kelly.py -- not a
    sportsbook-style vig; Kalshi doesn't charge one).
    """
    total = 0.0
    for _, row in subset.iterrows():
        mkt     = float(row["market_prob"])
        dollars = float(row["bet_dollars"])
        home_bet = row["bet_side"] in ("YES", "home")
        won      = bool(row["won"])
        p = mkt if home_bet else (1 - mkt)
        raw_b = (1 - p) / p if p > 0 else 1.0
        total += dollars * raw_b if won else -dollars
    return total


def _backtest_stats() -> list[dict]:
    if not BACKTEST_PATH.exists():
        return []
    bt   = pd.read_csv(BACKTEST_PATH)
    bets = bt[bt["bet_side"].notna() & (bt["bet_dollars"] > 0)].copy()
    bets["won"] = np.where(
        bets["bet_side"].isin(["YES", "home"]),
        bets["outcome_home_win"] == 1,
        bets["outcome_home_win"] == 0,
    )

    all_bets = bets
    hi10     = bets[bt.loc[bets.index, "edge"].abs() >= 0.10]

    rows = []
    for label, subset in [
        ("≥9% edge (production)", all_bets),
        ("≥10% edge",                       hi10),
    ]:
        n = len(subset)
        if n == 0:
            continue
        wagered     = subset["bet_dollars"].sum()
        pnl_fee     = subset["pnl"].sum()
        pnl_nofee   = _pnl_no_fee(subset)
        rows.append({
            "label":     label,
            "n":         n,
            "win_rate":  subset["won"].mean(),
            "roi_nofee": pnl_nofee / wagered if wagered > 0 else 0,
            "roi_fee":   pnl_fee   / wagered if wagered > 0 else 0,
        })
    return rows


def _backtest_extras() -> dict:
    """Per-year split, max drawdown and P&L for the saved 9% holdout backtest."""
    if not BACKTEST_PATH.exists():
        return {}
    bt   = pd.read_csv(BACKTEST_PATH)
    bets = bt[bt["bet_side"].notna() & (bt["bet_dollars"] > 0)].copy()
    if bets.empty:
        return {}
    bets["year"] = bets["date"].astype(str).str[:4]
    years = {}
    for yr, g in bets.groupby("year"):
        wagered = g["bet_dollars"].sum()
        years[yr] = {
            "n":   len(g),
            "pnl": g["pnl"].sum(),
            "roi": g["pnl"].sum() / wagered if wagered > 0 else 0,
        }
    bk = bt["bankroll"]
    return {
        "years":    years,
        "pnl":      bets["pnl"].sum(),
        "max_dd":   float(((bk.cummax() - bk) / bk.cummax()).max()),
        "final":    float(bk.iloc[-1]),
    }


def _pct(val: float, decimals: int = 1) -> str:
    sign = "+" if val >= 0 else ""
    return f"{sign}{val*100:.{decimals}f}%"


def _dollar(val: float) -> str:
    sign = "+" if val >= 0 else "-"
    return f"{sign}${abs(val):.2f}"


def _model_trained_at() -> str:
    """Return the model's trained_at timestamp, or 'unknown' if not available."""
    from src.models.win_probability import get_trained_at
    ts = get_trained_at()
    if ts:
        try:
            return datetime.fromisoformat(ts).strftime("%Y-%m-%d")
        except Exception:
            pass
    return "unknown"


def _odds_fetched_at() -> str:
    """Return when today's odds cache was fetched, or 'not yet today' if missing."""
    from src.data.odds_api import odds_cache_path
    cache_path = odds_cache_path()  # default sportsbook feed (us / draftkings)
    if not cache_path.exists():
        return "not yet today"
    try:
        with open(cache_path) as f:
            data = json.load(f)
        ts = data.get("fetched_at")
        if ts:
            return datetime.fromisoformat(ts).strftime("%Y-%m-%d %H:%M")
        # Fall back to file mtime for old cache files without fetched_at
        mtime = cache_path.stat().st_mtime
        return datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M") + " (file mtime)"
    except Exception:
        return "unknown"


def generate() -> None:
    df  = _load_live()
    s   = _live_stats(df)
    bt  = _backtest_stats()
    bx  = _backtest_extras()
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    model_trained = _model_trained_at()
    odds_fetched  = _odds_fetched_at()

    # Daily P&L rows
    daily_rows = ""
    for d, row in s["daily"].iterrows():
        pnl_str = _dollar(row["pnl"])
        daily_rows += f"| {d} | {int(row['n'])} | {pnl_str} |\n"

    # Backtest rows
    bt_rows = ""
    for r in bt:
        bt_rows += (
            f"| {r['label']} | {r['n']:,} | {r['win_rate']:.1%} | "
            f"{_pct(r['roi_nofee'])} | {_pct(r['roi_fee'])} |\n"
        )

    if bx:
        year_txt = "; ".join(
            f"{yr}: {v['n']} bets, {_pct(v['roi'])} ROI ({_dollar(v['pnl'])})"
            for yr, v in sorted(bx["years"].items())
        )
        bt_summary = (
            f"Simulated P&L {_dollar(bx['pnl'])} (bankroll $1,000 → ${bx['final']:,.2f}) "
            f"with a **{bx['max_dd']:.0%} peak-to-trough max drawdown**. "
            f"By year (real Kalshi fee): {year_txt}."
        )
    else:
        bt_summary = ""

    readme = f"""\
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

> Tracking since **{s['start_date']}** &nbsp;|&nbsp; {s['pending']} games pending results &nbsp;|&nbsp; *Updated {now}*
> Model trained: **{model_trained}** &nbsp;|&nbsp; Odds fetched: **{odds_fetched}**

| | Model Results |
|---|---|
| **Bets** | {s['theo_n']} |
| **Win Rate** | {s['theo_win_rate']:.1%} |
| **P&L** | {_dollar(s['theo_pnl'])} |
| **ROI** | {_pct(s['theo_roi'])} |
| **Wagered** | ${s['theo_wagered']:.2f} |

### Recent Daily P&L

| Date | Bets | P&L |
|---|---|---|
{daily_rows}
---

## Backtest Results (2023–2024 holdout)

Holdout data: 4,859 MLB games not used in training.
Historical closing lines from SportsBookReview (sportsbook vig ~4.5% removed to get
the fair market price used as the edge input — separate from the Kalshi fee below).
Starting bankroll $1,000, 40% fractional Kelly.

| Filter | Bets | Win Rate | ROI (no fees) | ROI (real Kalshi fee) |
|---|---|---|---|---|
{bt_rows}
> Kalshi charges no bookmaker-style vig — the "real Kalshi fee" column applies
> Kalshi's actual per-contract trading fee (7% × price × (1-price), charged on
> both wins and losses) instead of theoretical zero-cost odds. Real fills would
> also have to cross Kalshi's live bid-ask spread, which isn't modeled here.

{bt_summary}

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
"""

    README_PATH.write_text(readme, encoding="utf-8")
    print(f"  README.md updated ({len(readme):,} chars)")


if __name__ == "__main__":
    generate()
