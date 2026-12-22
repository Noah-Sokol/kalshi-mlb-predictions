"""
Backtesting framework -- evaluates model edge against real sportsbook closing lines.

Always uses real historical SBR closing lines (2021-2025) from the feature matrix.
Games with no odds data are skipped (no bet placed).

Usage:
    python backtest.py                              # production settings
    python backtest.py --min-edge 0.10             # higher edge threshold
    python backtest.py --flat-bet 10               # flat $10 per bet instead of Kelly
    python backtest.py --starting-bankroll 90      # set starting bankroll
    python backtest.py --test-seasons 2            # holdout window (default 2 seasons)

Quality-gate filters:
    --min-bet-mkt-prob 0.0    No market-prob floor (default; Monte Carlo shows removing it adds +$619/2yr).
    --min-team-win-pct 0.33   Skip bets on teams with season win%%<33%%.
    (restore floor with: --min-bet-mkt-prob 0.40)

Historical odds data:
    Source  : SportsBookReview closing lines (2021-2025)
    Avg vig : ~4.49%% (removed before edge calculation; this is the sportsbook vig
              baked out of the SBR/DK closing lines to get the fair market_home_prob
              input -- it is NOT the cost model used below.)

Payout / cost model:
    P&L is computed with Kalshi's real per-contract trading fee, applied to the
    vig-free market_home_prob (fair market price) -- NOT a DraftKings posted
    moneyline (see src/edge/kelly.py). fee_$ = 7%% * contracts * P * (1-P), charged
    once at trade execution regardless of outcome, so it is subtracted from wins
    AND added to losses. This fee peaks near a 50c price -- the opposite shape of
    the old flat American-odds haircut this backtest used to apply -- which is why
    edge that looked profitable under the old approximation can be wiped out here.

    Caveat: Kalshi does not charge a bookmaker-style vig -- this fee is the only
    *documented* cost modeled here. What's NOT modeled is the bid-ask spread on
    Kalshi's actual order book: this backtest assumes you transact at the fair,
    vig-free consensus price, but a real fill means crossing whatever spread
    exists on Kalshi at that moment, which may be wider than a liquid sportsbook's
    two-sided line. No historical Kalshi order-book data exists in this repo to
    quantify that gap, so real results could still run worse than this backtest.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

import os; os.chdir(Path(__file__).parent)

from src.models.win_probability import load, predict
from src.edge.kelly import fractional_kelly, bet_recommendation, kalshi_win_odds, kalshi_loss_mult
from src.edge.filters import excluded_month, quality_gate


def load_features(path: str = "data/processed/game_features.csv") -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        sys.exit(f"Feature matrix not found at {path}. Run python pipeline.py first.")
    feat = pd.read_csv(p, low_memory=False)
    if "suspicious" in feat.columns:
        feat["suspicious"] = feat["suspicious"].fillna(False).infer_objects(copy=False).astype(bool)
    if "home_win" not in feat.columns:
        sys.exit("Feature matrix missing 'home_win' column.")
    return feat


def temporal_split(feat: pd.DataFrame, test_seasons: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same split logic as win_probability.py — train on older seasons, test on newer."""
    if "date" not in feat.columns:
        sys.exit("Feature matrix missing 'date' column.")
    feat = feat.copy()
    feat["_year"] = pd.to_datetime(feat["date"]).dt.year
    years = sorted(feat["_year"].unique())
    if len(years) <= test_seasons:
        sys.exit(f"Only {len(years)} seasons available; cannot hold out {test_seasons}.")
    cutoff = years[-test_seasons]
    train = feat[feat["_year"] < cutoff].drop(columns=["_year"])
    test  = feat[feat["_year"] >= cutoff].drop(columns=["_year"])
    return train, test


def calibration_bins(probs: np.ndarray, actuals: np.ndarray, n_bins: int = 10):
    """Returns a DataFrame of calibration bin statistics."""
    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi)
        if mask.sum() == 0:
            continue
        rows.append({
            "bin_center": round((lo + hi) / 2, 2),
            "n_games": int(mask.sum()),
            "mean_pred": round(float(probs[mask].mean()), 3),
            "actual_rate": round(float(actuals[mask].mean()), 3),
            "error": round(float(probs[mask].mean() - actuals[mask].mean()), 3),
        })
    return pd.DataFrame(rows)


def simulate_pnl(
    test: pd.DataFrame,
    probs: np.ndarray,
    market_probs: np.ndarray,
    kelly_frac: float = 0.40,
    min_edge: float = 0.09,
    max_pct: float = 0.075,
    starting_bankroll: float = 1000.0,
    flat_bet: float = None,
    min_bet_mkt_prob: float = 0.0,
    min_team_win_pct: float = 0.33,
) -> pd.DataFrame:
    """
    Walk forward through test games day-by-day, betting when model edge > min_edge.
    Tracks bankroll over time (using fractional Kelly sizing).

    IMPORTANT -- day-batched bankroll (matches live daily_update.py exactly, fixed
    2026-09-25): every bet placed on the same calendar date is sized against that
    day's STARTING bankroll (not updated bet-by-bet within the day), and all of that
    day's P&L is applied at once before moving to the next date. This mirrors real
    life -- daily_update.py scores and sizes an entire day's slate in one pass off a
    single morning bankroll value; you don't get to see game 1's result before sizing
    game 5's bet. The previous version of this function updated `bankroll` after each
    individual row even within the same date, which implicitly (and unrealistically)
    let a bad early result on a multi-game day shrink the size of that day's later
    bets. Measured impact on the 2023-2024 holdout was small (max drawdown moved
    ~0.5-1pp) but it's a real correctness fix, not just cosmetic -- multi-game days
    are exactly the scenario that produced the 2026-09-24 "got crushed" loss.

    Quality gate filters (applied after edge check):
      min_bet_mkt_prob : skip the bet when the market assigns the bet-team a win
                         probability below this threshold (default 0.0 = off).
                         Monte Carlo analysis showed removing the 0.40 floor adds +$619 P&L/2yr.
      min_team_win_pct : skip the bet when the bet-team''s current-season rolling
                         win% is below this threshold (default 0.33).
                         Prevents over-betting clearly collapsing teams (CHW, OAK)
                         whose prior-season stats no longer reflect reality.
    Set either to 0.0 to disable the corresponding filter.

    Returns a row-per-game DataFrame with columns:
      date, home_team_fg, away_team_fg, model_prob, market_prob, edge,
      bet_side, kelly_pct, bet_dollars, outcome, pnl, bankroll
    """
    test = test.copy().reset_index(drop=True)
    test["model_prob"]  = probs
    test["market_prob"] = market_probs

    bankroll = starting_bankroll
    rows = []

    test_sorted = test.sort_values("date")
    for _day, day_games in test_sorted.groupby(test_sorted["date"], sort=True):
        day_start_bankroll = bankroll   # every bet today is sized off THIS value
        day_pnl = 0.0

        for _, row in day_games.iterrows():
            mp  = float(row["model_prob"])
            mkt = float(row["market_prob"])
            actual = row.get("home_win")
            if pd.isna(actual) or pd.isna(mkt):
                continue

            # Month exclusion: April only (thin rolling stats, historical WR 35-40%).
            # September removed from block: playoff pressure features (h/a_games_back_playoff)
            # now capture the load-management signal that previously caused underperformance.
            if excluded_month(row["date"]) is not None:
                continue

            rec = bet_recommendation(mp, mkt, day_start_bankroll,
                                      min_edge=min_edge,
                                      kelly_frac=kelly_frac,
                                      max_pct_bankroll=max_pct)
            edge = mp - mkt
            pnl  = 0.0

            # -- Quality gate filters (shared with daily_update.py via src/edge/filters.py) --
            rec, _ = quality_gate(rec, row, mkt, min_team_win_pct, min_bet_mkt_prob)

            if rec["bet_side"] is not None:
                dollars = flat_bet if flat_bet is not None else rec["bet_dollars"]
                if rec["bet_side"] in ("YES", "home"):
                    won = float(actual) == 1.0
                else:  # "NO" / away
                    won = float(actual) == 0.0
                    edge = (1 - mp) - (1 - mkt)

                # Kalshi's real per-contract fee model, applied to the vig-free market
                # price (mkt) -- NOT a DraftKings posted moneyline. Fee is owed upfront
                # at purchase, so it is netted out of wins and added on top of losses.
                win_odds  = kalshi_win_odds(mkt, rec["bet_side"])
                loss_mult = kalshi_loss_mult(mkt, rec["bet_side"])

                pnl = dollars * win_odds if won else dollars * loss_mult
                day_pnl += pnl

            rows.append({
                "date":          row.get("date"),
                "home_team_fg":  row.get("home_team_fg"),
                "away_team_fg":  row.get("away_team_fg"),
                "model_prob":    round(mp, 4),
                "market_prob":   round(mkt, 4),
                "edge":          round(edge, 4),
                "bet_side":      rec["bet_side"],
                "kelly_pct":     round(rec.get("kelly_pct", 0), 4),
                "bet_dollars":   round(rec.get("bet_dollars", 0), 2),
                "outcome_home_win": int(actual),
                "pnl":           round(pnl, 2),
                "bankroll":      None,  # filled in below once the day's total P&L is known
            })

        # Apply the WHOLE day's P&L at once, then stamp every row from today with
        # the resulting end-of-day bankroll (rows within a day never see each
        # other's outcome -- this is what makes it "day-batched").
        bankroll = max(bankroll + day_pnl, 0.01)
        for r in reversed(rows):
            if r["bankroll"] is not None:
                break
            r["bankroll"] = round(bankroll, 2)

    return pd.DataFrame(rows)


def print_report(test: pd.DataFrame, probs: np.ndarray, market_probs: np.ndarray,
                 pnl_df: pd.DataFrame, kelly_frac: float, market_mode: str = "historical",
                 min_bet_mkt_prob: float = 0.0, min_team_win_pct: float = 0.0,
                 starting_bankroll: float = 1000.0):
    actuals = test["home_win"].values.astype(float)
    mask = ~np.isnan(actuals)
    probs_clean = probs[mask]
    actuals_clean = actuals[mask]

    brier  = brier_score_loss(actuals_clean, probs_clean)
    logloss = float(-np.mean(
        actuals_clean * np.log(np.clip(probs_clean, 1e-9, 1 - 1e-9))
        + (1 - actuals_clean) * np.log(np.clip(1 - probs_clean, 1e-9, 1 - 1e-9))
    ))
    naive_brier = brier_score_loss(actuals_clean, np.full_like(actuals_clean, 0.54))

    print(f"\n{'='*60}")
    print(f"  BACKTEST RESULTS  [{market_mode.upper()} MARKET]")
    print(f"{'='*60}")
    print(f"  Test games       : {len(probs_clean):,}")
    print(f"  Brier score      : {brier:.4f}  (naive 54%: {naive_brier:.4f})")
    print(f"  Log-loss         : {logloss:.4f}")
    acc = float(((probs_clean > 0.5) == actuals_clean.astype(bool)).mean())
    print(f"  Model accuracy   : {acc:.3f}")

    print(f"\n{'-'*60}")
    print("  CALIBRATION  (mean predicted vs actual win rate per decile)")
    cal = calibration_bins(probs_clean, actuals_clean)
    print(cal.to_string(index=False))

    # Real odds quality report
    if "odds_source" in test.columns:
        n_real_t = int((test["odds_source"] == "real").sum())
        n_pyth_t = int((test["odds_source"] != "real").sum())
        n_susp   = int(test["suspicious"].sum()) if "suspicious" in test.columns else 0
        avg_vig  = float(test["avg_vig"].dropna().mean()) if "avg_vig" in test.columns else None
        print(chr(10) + chr(45)*60)
        print(  "  MARKET ODDS QUALITY")
        print(f"  Real odds         : {n_real_t:,} games ({n_real_t/len(test):.1%})")
        print(f"  No odds (skipped) : {n_pyth_t:,} games ({n_pyth_t/len(test):.1%})")
        if n_susp:
            print(f"  Suspicious (>3%)  : {n_susp:,} games flagged")
        if avg_vig is not None:
            print(f"  Avg market vig    : {avg_vig:.2%}")

    if not pnl_df.empty:
        bets = pnl_df[pnl_df["bet_side"].notna() & (pnl_df["bet_dollars"] > 0)]
        filters_on = []
        if min_bet_mkt_prob > 0:
            filters_on.append(f"mkt>={min_bet_mkt_prob:.0%}")
        if min_team_win_pct > 0:
            filters_on.append(f"win%>={min_team_win_pct:.0%}")
        filter_str = ("  filters: " + ", ".join(filters_on)) if filters_on else "  no quality-gate filters"
        print(chr(10) + "-"*60)
        print(f"  P&L SIMULATION  (fractional Kelly = {kelly_frac:.0%})")
        print(f"  {filter_str}")
        print(f"  Total bets       : {len(bets):,} / {len(pnl_df):,} games")
        if not bets.empty:
            total_pnl = pnl_df["pnl"].sum()
            # Correct: YES/home bets win when home_win==1; NO/away bets win when home_win==0
            def _bet_won(r):
                if r["bet_side"] in ("YES", "home"): return int(r["outcome_home_win"]) == 1
                return int(r["outcome_home_win"]) == 0
            win_rate  = float(bets.apply(_bet_won, axis=1).mean())
            roi = total_pnl / bets["bet_dollars"].sum() if bets["bet_dollars"].sum() > 0 else 0
            final_br  = pnl_df["bankroll"].iloc[-1]
            print(f"  Bet win rate     : {win_rate:.3f}")
            print(f"  Total P&L        : ${total_pnl:+.2f}")
            print(f"  ROI on wagered   : {roi:+.3f}")
            print(f"  Final bankroll   : ${final_br:.2f}  (started: ${starting_bankroll:.0f})")

            # Monthly breakdown
            if "date" in pnl_df.columns:
                pnl_df["month"] = pd.to_datetime(pnl_df["date"]).dt.to_period("M")
                monthly = (
                    pnl_df.groupby("month")["pnl"]
                    .sum()
                    .reset_index()
                    .rename(columns={"pnl": "monthly_pnl"})
                )
                monthly["monthly_pnl"] = monthly["monthly_pnl"].round(2)
                print(f"\n  Monthly P&L:")
                for _, mrow in monthly.iterrows():
                    sign = "+" if mrow["monthly_pnl"] >= 0 else ""
                    print(f"    {mrow['month']}  {sign}${mrow['monthly_pnl']:.2f}")

    print()


def _historical_odds_market(test: pd.DataFrame, line_type: str = "closing") -> np.ndarray:
    """
    Use real SBR sportsbook lines as the market price.
    Games with no odds data are left as NaN — no bet is placed on them.
    line_type="closing" = closing line (default).
    line_type="opening" = opening line (~10am proxy).
    Priority: (1) closing already in feature matrix, else (2) on-the-fly merge from CSV.
    """
    hist_path = Path("data/processed/historical_odds_clean.csv")

    # Path 1: closing line already in feature matrix
    if line_type == "closing" and "market_home_prob" in test.columns:
        mprobs  = test["market_home_prob"].values.astype(float)
        n_real  = int((~pd.isna(mprobs)).sum())
        n_miss  = int(pd.isna(mprobs).sum())
        print(f"Historical odds (feature matrix): {n_real:,}/{len(test):,} games "
              f"({n_real/len(test):.1%}) real; {n_miss:,} missing -> skipped")
        return mprobs

    # Path 2: on-the-fly merge from CSV
    if not hist_path.exists():
        raise FileNotFoundError(
            "data/processed/historical_odds_clean.csv not found. Run pipeline.py first."
        )

    from src.data.historical_odds_parser import load_historical_odds
    odds_df = load_historical_odds()
    t2 = test.copy().reset_index(drop=True)
    t2["_ds"]      = pd.to_datetime(t2["date"]).dt.strftime("%Y-%m-%d")
    odds_df["_ds"] = pd.to_datetime(odds_df["date"]).dt.strftime("%Y-%m-%d")
    prob_col   = "market_home_prob" if line_type == "closing" else "open_home_prob"
    merge_cols = ["_ds", "home_team_fg", "away_team_fg", prob_col]
    if "open_avg_vig" in odds_df.columns and line_type == "opening":
        merge_cols.append("open_avg_vig")
    merged  = t2.merge(
        odds_df[[c for c in merge_cols if c in odds_df.columns]],
        on=["_ds", "home_team_fg", "away_team_fg"],
        how="left",
    )
    mprobs  = merged[prob_col].values.astype(float) if prob_col in merged.columns else merged["market_home_prob"].values.astype(float)
    n_real  = int((~pd.isna(mprobs)).sum())
    n_miss  = int(pd.isna(mprobs).sum())
    print(f"Historical odds (on-the-fly, {line_type}): {n_real:,}/{len(merged):,} games "
          f"({n_real/len(merged):.1%}) real; {n_miss:,} missing -> skipped")
    return mprobs.astype(float)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature-file",  default="data/processed/game_features.csv")
    ap.add_argument("--test-seasons",  type=int,   default=2)
    ap.add_argument("--kelly-frac",    type=float, default=0.40)
    ap.add_argument("--min-edge",      type=float, default=0.09,
                    help="Min edge threshold (default 0.09 -- best-supported threshold after "
                         "removing market_home_prob as a model feature 2026-09-25, which fixed a "
                         "train/serve skew that had inflated every prior threshold recommendation. "
                         "See reports/backtest_pipeline_audit_2026-09-25.md. 7-8%% is marginal, "
                         "9%% is the most robust profitable point (n=443/2yr, calibration p=0.046), "
                         "11-12%% score higher in Monte Carlo but on a much thinner sample.")
    ap.add_argument("--opening-line", action="store_true",
                    help="Use sportsbook OPENING lines instead of closing lines (~10am proxy)")
    ap.add_argument("--flat-bet",       type=float, default=None,
                    help="Fixed dollar amount per bet instead of Kelly sizing (e.g. 10)")
    ap.add_argument("--market-blend",    type=float, default=0.0,
                    help="Blend model with market: final_prob = (1-blend)*model + blend*market. "
                         "0=model only, 1=market only. Analysis suggests 0.5-0.8 is optimal.")
    ap.add_argument("--min-bet-mkt-prob", type=float, default=0.0,
                    help="Skip bets where bet-team market prob < this (0=off, default 0; restore old behavior with 0.40)")
    ap.add_argument("--min-team-win-pct",  type=float, default=0.33,
                    help="Skip bets on teams with current-season win%% < this (0=off, default 0.33)")
    ap.add_argument("--starting-bankroll", type=float, default=1000.0,
                    help="Starting bankroll in dollars (default: 1000)")
    ap.add_argument("--save-results",  default=None,
                    help="Optional path to save P&L DataFrame as CSV")
    args = ap.parse_args()

    feat = load_features(args.feature_file)

    # ── Merge real logged market prices if available ─────────────────────────
    market_log = Path("data/market_prices.csv")
    if market_log.exists() and "market_home_prob" not in feat.columns:
        try:
            prices = pd.read_csv(market_log)
            # Deduplicate: keep the pre-game price (closest to 0.5) per game.
            # In-game prices inflate toward 1.0 for the leading team and corrupt the backtest.
            prices["_prob_dist"] = (prices["market_home_prob"] - 0.5).abs()
            prices = (
                prices.sort_values("_prob_dist")
                .drop_duplicates(subset=["date", "home_team_fg", "away_team_fg"], keep="first")
                .drop(columns=["_prob_dist"])
            )
            prices["_date"] = pd.to_datetime(prices["date"]).dt.date.astype(str)
            feat["_date"] = pd.to_datetime(feat["date"]).dt.date.astype(str)
            feat = feat.merge(
                prices[["_date", "home_team_fg", "away_team_fg", "market_home_prob"]],
                on=["_date", "home_team_fg", "away_team_fg"],
                how="left",
            ).drop(columns=["_date"])
            n_matched = feat["market_home_prob"].notna().sum()
            if n_matched > 0:
                print(f"Merged {n_matched:,} real market prices from {market_log}")
        except Exception as e:
            print(f"  market_prices.csv merge failed: {e}")

    train, test = temporal_split(feat, args.test_seasons)

    print(f"Loading model artifacts...")
    try:
        artifacts = load()
    except FileNotFoundError:
        sys.exit("Model not found. Run python pipeline.py first.")

    print(f"Scoring {len(test):,} holdout games...")
    probs = predict(test, artifacts)

    # ── Real historical closing lines only ────────────────────────────────────
    _line = "opening" if args.opening_line else "closing"
    market_probs = _historical_odds_market(test, line_type=_line)
    # -- Market blend: mix model prob toward market to reduce compression.
    # Use --market-blend 0.0 (default) for pure model; 0.8 closely tracks market.
    if args.market_blend > 0:
        b = float(args.market_blend)
        probs = (1.0 - b) * probs + b * market_probs
        print(f"Market blend applied: {1-b:.0%} model + {b:.0%} market")

    pnl_df = simulate_pnl(
        test, probs, market_probs,
        kelly_frac=args.kelly_frac,
        min_edge=args.min_edge,
        flat_bet=args.flat_bet,
        starting_bankroll=args.starting_bankroll,
        min_bet_mkt_prob=args.min_bet_mkt_prob,
        min_team_win_pct=args.min_team_win_pct,
    )

    _mmode = "opening line" if args.opening_line else "historical (closing)"
    print_report(test, probs, market_probs, pnl_df, args.kelly_frac, market_mode=_mmode,
                 min_bet_mkt_prob=args.min_bet_mkt_prob,
                 min_team_win_pct=args.min_team_win_pct,
                 starting_bankroll=args.starting_bankroll)

    if args.save_results and not pnl_df.empty:
        pnl_df.to_csv(args.save_results, index=False)
        print(f"P&L results saved to {args.save_results}")


if __name__ == "__main__":
    main()
