"""
Daily automation script — runs at 9am to:
  1. Fill in yesterday's game results and compute P&L
  2. Fetch today's schedule and odds
  3. Run the model on today's games
  4. Log all predictions (theoretical bets) to data/bets_log.csv
  5. Print a summary of recent performance + today's picks

Run manually:
    python daily_update.py

Scheduled:
    Register this command with Windows Task Scheduler (or any scheduler)
    to run automatically every day, e.g. at 9:00 AM.
"""
import logging
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

os.chdir(Path(__file__).parent)

from dotenv import load_dotenv
load_dotenv()

# ── Logging setup ────────────────────────────────────────────────────────────
_LOG_DIR = Path("data/logs")
_LOG_DIR.mkdir(parents=True, exist_ok=True)
_log_file = _LOG_DIR / f"daily_update_{date.today()}.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(_log_file, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# Suppress noisy library loggers
for _lib in ("urllib3", "requests", "charset_normalizer"):
    logging.getLogger(_lib).setLevel(logging.WARNING)

from src.data.mlb_api import fetch_today_schedule, fetch_season_games
from src.data.fangraphs import fetch_team_batting, fetch_team_pitching, fetch_pitcher_stats, fetch_batter_stats
from src.data.mlb_boxscores import fetch_season_pitching_lines
from src.data.statcast import fetch_team_batting_sc, fetch_team_pitching_sc
from src.data.odds_api import OddsAPIClient
from src.features.bullpen import aggregate_team_bp_quality, compute_rolling_bp_load, compute_rolling_starter_stats
from src.features.game_features import build_game_features, FEATURE_COLS
from src.models.win_probability import load, predict
from src.edge.kelly import bet_recommendation, NOVIG_FEE_RATE
from src.edge.filters import excluded_month, quality_gate
from src.tracking.bet_tracker import log_predictions, fill_results, print_summary, load_log


def fill_yesterdays_results() -> None:
    """Pull yesterday's completed games from MLB API and update the bets log."""
    yesterday = date.today() - timedelta(days=1)
    print(f"Checking results for {yesterday}...")
    try:
        current_year = yesterday.year
        season_games = fetch_season_games(current_year)
        if season_games.empty:
            print("  No game data available.")
            return
        # Everything completed before today, not just yesterday: if a run was
        # skipped, that day's bets would otherwise never be settled (fill_results
        # skips rows that already have a result, so older dates are safe to resend).
        yesterday_games = season_games[
            (pd.to_datetime(season_games["date"]).dt.date <= yesterday) &
            (season_games["home_win"].notna())
        ]
        if yesterday_games.empty:
            print("  No completed games found for yesterday (off day or results not yet posted).")
            return
        n = fill_results(yesterday_games)
        print(f"  Updated {n} rows with results.")
    except Exception as e:
        print(f"  Could not fetch yesterday's results: {e}")


def build_features_for_today(today_games: pd.DataFrame, current_year: int) -> pd.DataFrame:
    """Build feature matrix including today's unplayed games."""
    prev_year = current_year - 1
    print(f"Loading {prev_year} season stats...")

    bat_prev = sp_prev = rp_prev = pit_prev = bat_indiv_prev = pd.DataFrame()
    for fn, kwargs, name in [
        (fetch_team_batting,   {"year": prev_year},               "batting"),
        (fetch_team_pitching,  {"year": prev_year, "role": "sp"}, "SP"),
        (fetch_team_pitching,  {"year": prev_year, "role": "rp"}, "RP"),
        (fetch_pitcher_stats,  {"year": prev_year},               "pitchers"),
        (fetch_batter_stats,   {"year": prev_year},               "batters"),
    ]:
        try:
            r = fn(**kwargs)
            if name == "batting":  bat_prev       = r
            elif name == "SP":     sp_prev        = r
            elif name == "RP":     rp_prev        = r
            elif name == "pitchers": pit_prev     = r
            else:                  bat_indiv_prev = r
        except Exception as e:
            print(f"  {prev_year} {name}: FAILED ({e})")

    bpq_prev = aggregate_team_bp_quality(pit_prev) if not pit_prev.empty else None

    print(f"Fetching {current_year} season-to-date games for rolling stats...")
    try:
        season_games = fetch_season_games(current_year)
        season_games = season_games[season_games["date"] < pd.Timestamp.now().normalize()]
    except Exception as e:
        print(f"  Season games: FAILED ({e})")
        season_games = pd.DataFrame(columns=["game_id", "date", "home_team_fg", "away_team_fg",
                                              "home_score", "away_score", "home_win", "home_sp", "away_sp"])

    bp_load = sp_rolling = None
    if not season_games.empty:
        try:
            # 45 days covers ~9 starts per pitcher — enough for sp_ip_avg_10g (10-start window)
            cutoff = pd.Timestamp.now().normalize() - pd.Timedelta(days=45)
            recent = season_games[season_games["date"] >= cutoff]
            if not recent.empty:
                lines = fetch_season_pitching_lines(recent, max_workers=4)
                bp_load   = compute_rolling_bp_load(lines)
                sp_rolling = compute_rolling_starter_stats(lines)
        except Exception as e:
            print(f"  Bullpen/starter rolling: FAILED ({e})")

    sc_bat = sc_pit = None
    try:
        sc_bat = fetch_team_batting_sc(
            prev_year,
            batters_fg=bat_indiv_prev if not bat_indiv_prev.empty else None,
        )
    except Exception as e:
        print(f"  Statcast bat: FAILED ({e})")
    try:
        sc_pit = fetch_team_pitching_sc(
            prev_year,
            pitchers_fg=pit_prev if not pit_prev.empty else None,
        )
    except Exception as e:
        print(f"  Statcast pit: FAILED ({e})")

    placeholder = today_games.copy()
    placeholder["home_score"] = None
    placeholder["away_score"] = None
    placeholder["home_win"]   = None
    placeholder["game_id"]    = pd.to_numeric(placeholder["game_id"], errors="coerce")

    all_games = pd.concat([season_games, placeholder], ignore_index=True)
    # Normalize date to string so sort_values("date") doesn't mix Timestamp and str
    all_games["date"] = pd.to_datetime(all_games["date"]).dt.strftime("%Y-%m-%d")
    return build_game_features(
        all_games, bat_prev, sp_prev, rp_prev, pit_prev,
        bp_quality_prev=bpq_prev,
        bp_load=bp_load,
        sc_bat_prev=sc_bat,
        sc_pit_prev=sc_pit,
        sp_rolling_stats=sp_rolling,
    )


def _american(prob: float) -> str:
    """
    Convert a bet-side probability to a vig-adjusted American odds string.

    Derived from src.edge.kelly._bet_win_odds() (same decimal win-odds used for
    Kelly sizing and P&L) so the displayed odds can never drift from the payout
    actually used elsewhere — e.g. decimal odds 1.12 -> "+112", 0.71 -> "-140".
    """
    from src.edge.kelly import _bet_win_odds
    if prob <= 0 or prob >= 1:
        return "N/A"
    b = _bet_win_odds(prob)
    if b >= 1:
        return f"+{round(b * 100)}"
    return f"-{round(100 / b)}"


def _format_game_time(game_time_str: str) -> str:
    """Convert UTC ISO game time to Eastern time string like '5:10 PM ET'."""
    if not game_time_str:
        return ""
    try:
        from datetime import datetime, timezone, timedelta
        dt = datetime.fromisoformat(game_time_str.replace("Z", "+00:00"))
        try:
            from zoneinfo import ZoneInfo
            et = dt.astimezone(ZoneInfo("America/New_York"))
        except Exception:
            et = dt.astimezone(timezone(timedelta(hours=-4)))  # fallback: EDT
        hour = int(et.strftime("%I"))
        return f"{hour}:{et.strftime('%M %p')} ET"
    except Exception:
        return ""


def score_and_log(today_games: pd.DataFrame, feat: pd.DataFrame,
                  market_probs: dict, artifacts: dict,
                  min_edge: float, kelly_frac: float,
                  bankroll: float = 121.0, market_blend: float = 0.0,
                  min_team_win_pct: float = 0.33,
                  novig_probs: dict = None,
                  market_mode: str = "dual_min",
                  watchlist_edge: float = 0.05) -> None:
    """Score today's games, print picks, and log to bet tracker."""
    novig_probs = novig_probs or {}
    today_feat = feat[feat["home_win"].isna()].copy()
    if today_feat.empty:
        print("No unplayed games in feature matrix.")
        return

    probs = predict(today_feat, artifacts)
    today_feat = today_feat.copy()
    today_feat["model_home_prob_raw"] = probs.round(4)
    today_feat["model_home_prob"] = probs.round(4)

    # Apply market blend if we have market odds
    if market_blend > 0 and market_probs:
        today_feat["game_id_str"] = today_feat["game_id"].astype(str)
        today_games_temp = today_games.copy()
        today_games_temp["game_id"] = today_games_temp["game_id"].astype(str)

        # Map market probs by home team
        market_lookup = {}
        for _, row in today_games_temp.iterrows():
            home_fg = row.get("home_team_fg")
            if home_fg in market_probs:
                market_lookup[row["game_id"]] = market_probs[home_fg]

        # Blend model with market for games where we have market data
        blended_probs = []
        for idx, row in today_feat.iterrows():
            gid = str(row["game_id"])
            model_p = row["model_home_prob_raw"]
            market_p = market_lookup.get(gid)

            if market_p is not None:
                # Blend: (1-blend)*model + blend*market
                blended = (1.0 - market_blend) * model_p + market_blend * market_p
                blended_probs.append(blended)
            else:
                # No market data, use pure model
                blended_probs.append(model_p)

        today_feat["model_home_prob"] = pd.Series(blended_probs, index=today_feat.index).round(4)
        print(f"Market blend applied: {1-market_blend:.0%} model + {market_blend:.0%} sportsbook odds")

    # Align with schedule by game_id and include rolling win% for quality filters
    today_games = today_games.copy()
    today_games["game_id"] = today_games["game_id"].astype(str)
    today_feat["game_id"]  = today_feat["game_id"].astype(str)

    # Merge model probs + rolling win% columns for quality filters
    merge_cols = ["game_id", "model_home_prob"]
    if "h_rolling_win_pct" in today_feat.columns:
        merge_cols.append("h_rolling_win_pct")
    if "a_rolling_win_pct" in today_feat.columns:
        merge_cols.append("a_rolling_win_pct")
    if "h_rolling_win_pct_last20" in today_feat.columns:
        merge_cols.append("h_rolling_win_pct_last20")
    if "a_rolling_win_pct_last20" in today_feat.columns:
        merge_cols.append("a_rolling_win_pct_last20")

    today_merged = today_games.merge(
        today_feat[merge_cols],
        on="game_id", how="left",
    )
    today_merged["model_home_prob"] = today_merged["model_home_prob"].fillna(0.5)
    today_merged["model_away_prob"] = (1 - today_merged["model_home_prob"]).round(4)

    # Build prediction rows with edge computed
    predictions = []
    for _, row in today_merged.iterrows():
        home_fg = row.get("home_team_fg", "?")
        away_fg = row.get("away_team_fg", "?")
        mp      = float(row["model_home_prob"])
        dk_val    = market_probs.get(home_fg)
        novig_val = novig_probs.get(home_fg)
        dk_prob    = float(dk_val) if dk_val is not None else None
        novig_prob = float(novig_val) if novig_val is not None else None

        # ── Pre-bet Filter A0: game already started ─────────────────
        # Fixed 2026-09-29: fetch_today_schedule() now tags every game with
        # is_pregame (True only if MLB's abstractGameState == 'Preview'). The model
        # has zero awareness of in-game events, so scoring a live/finished game
        # produces a stale pregame-style probability that gets compared against a
        # market price that HAS already reacted to the real game -- this is not a
        # real edge, it's a temporal mismatch, and it can look like a huge (and
        # completely fake) opportunity. Caught in production 2026-09-29: model said
        # Houston 54.3% home-win with Houston already down 5-2 live, market
        # correctly said 13.9%, and the naive 40%+ "edge" would have bet real money
        # on a team already losing badly. Hard-blocked here, not just flagged.
        if row.get("is_pregame") is False:
            _status = row.get("game_status", "unknown")
            log.warning(
                f"FILTER-SKIP [Already started: {_status}] {away_fg} @ {home_fg} — "
                f"game is not in pregame state; model has no in-game information, "
                f"refusing to bet."
            )
            predictions.append({
                "date":             str(date.today()),
                "home_team_fg":     home_fg,
                "away_team_fg":     away_fg,
                "home_sp":          row.get("home_sp", "?"),
                "away_sp":          row.get("away_sp", "?"),
                "game_time":        _format_game_time(row.get("game_time", "")),
                "model_home_prob":  mp,
                "market_home_prob": dk_prob if dk_prob is not None else novig_prob,
                "edge":             None,
                "abs_edge":         -1,
                "recommended_side": "none",
                "kelly_pct":        0.0,
                "bet_dollars":      0.0,
                "market_mode":      None,
                "dk_home_prob":     None,
                "novig_home_prob":  None,
                "edge_dk":          None,
                "edge_novig":       None,
            })
            continue

        # ── Pre-bet Filter A: Month exclusion (April=4) ─────────────────────
        # April: rolling stats too thin for calibration (WR historically 35-40%).
        # September was previously blocked but playoff pressure features now capture
        # the load-management / tanking signal that caused the underperformance.
        # Use row["date"] when available (supports date-simulation contexts);
        # fall back to date.today() for the live daily run.
        _row_date = row.get("date")
        if pd.isna(_row_date):
            _row_date = row.get("game_date")
        if pd.isna(_row_date):
            _row_date = date.today()
        _excluded_month = excluded_month(_row_date)
        if _excluded_month is not None:
            _month_name = "April"
            log.info(
                f"FILTER-SKIP [Month={_excluded_month} {_month_name}] "
                f"{away_fg} @ {home_fg} — {_month_name} excluded "
                f"(rolling stats too thin in April, historical WR 35-40%)"
            )
            predictions.append({
                "date":             str(date.today()),
                "home_team_fg":     home_fg,
                "away_team_fg":     away_fg,
                "home_sp":          row.get("home_sp", "?"),
                "away_sp":          row.get("away_sp", "?"),
                "game_time":        _format_game_time(row.get("game_time", "")),
                "model_home_prob":  mp,
                "market_home_prob": dk_prob if dk_prob is not None else novig_prob,
                "edge":             None,
                "abs_edge":         -1,
                "recommended_side": "none",
                "kelly_pct":        0.0,
                "bet_dollars":      0.0,
                "market_mode":      None,
                "dk_home_prob":     None,
                "novig_home_prob":  None,
                "edge_dk":          None,
                "edge_novig":       None,
            })
            continue

        # ── Dual-quote decision (Task A) ────────────────────────────────────
        # edge_dk / edge_novig are computed whenever the respective book has a
        # line; either may be None (novig especially -- thin coverage).
        edge_dk    = (mp - dk_prob) if dk_prob is not None else None
        edge_novig = (mp - novig_prob) if novig_prob is not None else None

        rec = {}
        decision_edge = None       # the edge value that actually gated the decision
        skip_reason = None         # "[No dual-quote]" style skip, distinct from FILTER-SKIP
        exec_mkt = None            # the price a fired bet is actually sized/costed against (NoVig)

        if market_mode == "dual_min":
            if dk_prob is None or novig_prob is None:
                skip_reason = (
                    f"missing quote (dk={'yes' if dk_prob is not None else 'no'}, "
                    f"novig={'yes' if novig_prob is not None else 'no'})"
                )
            elif edge_dk * edge_novig < 0:
                skip_reason = f"signal conflict (edge_dk={edge_dk:+.1%}, edge_novig={edge_novig:+.1%})"
            else:
                # Take the more conservative (smaller-magnitude) of the two.
                decision_edge = edge_dk if abs(edge_dk) <= abs(edge_novig) else edge_novig
                if abs(decision_edge) >= min_edge:
                    exec_mkt = novig_prob
                # else: below threshold -- no bet, nothing to skip-log either.
        elif market_mode == "dk_signal":
            if dk_prob is None:
                skip_reason = "no DK quote"
            else:
                decision_edge = edge_dk
                if abs(decision_edge) >= min_edge:
                    if novig_prob is None:
                        skip_reason = "DK signal cleared threshold but no NoVig price to execute at"
                    else:
                        exec_mkt = novig_prob
        else:
            raise ValueError(f"Unknown market_mode: {market_mode!r}")

        if skip_reason is not None:
            log.info(f"[No dual-quote] {away_fg} @ {home_fg} — {skip_reason}")
        elif exec_mkt is not None:
            # effective_edge cleared the threshold -- size/cost the bet on NoVig.
            # min_edge=0.0 here: we already gated on decision_edge upstream, and
            # gating bet_recommendation on (model_prob - novig_prob) alone could
            # differ from decision_edge and double-gate incorrectly.
            rec = bet_recommendation(mp, exec_mkt, bankroll=bankroll,
                                      min_edge=0.0, kelly_frac=kelly_frac,
                                      max_pct_bankroll=0.075, fee_rate=NOVIG_FEE_RATE)

            # Apply the shared quality-gate filters (season win%, last-20 win%,
            # heavy-favorite NO-bet gate) against the executed (NoVig) price --
            # identical logic to backtest.py / research/novig_picks_today.py.
            rec, _reason = quality_gate(rec, row, exec_mkt, min_team_win_pct, 0.0)
            if _reason is not None:
                log.info(
                    f"FILTER-SKIP [{_reason}] {away_fg} @ {home_fg} — "
                    f"novig_home_prob={exec_mkt:.3f}"
                )

        # market_home_prob / "edge" (legacy columns): reflect the executed
        # (NoVig) price when we have one, else fall back to DK for display,
        # else None. decision_edge is whichever edge actually gated things.
        mkt_for_row = exec_mkt if exec_mkt is not None else (novig_prob if novig_prob is not None else dk_prob)
        edge_for_row = decision_edge

        predictions.append({
            "date":              str(date.today()),
            "home_team_fg":      home_fg,
            "away_team_fg":      away_fg,
            "home_sp":           row.get("home_sp", "?"),
            "away_sp":           row.get("away_sp", "?"),
            "game_time":         _format_game_time(row.get("game_time", "")),
            "model_home_prob":   mp,
            "market_home_prob":  mkt_for_row,
            "edge":              edge_for_row,
            "abs_edge":          abs(edge_for_row) if edge_for_row is not None else -1,
            "recommended_side":  rec.get("bet_side", "none") or "none",
            "kelly_pct":         rec.get("kelly_pct", 0.0),
            "bet_dollars":       rec.get("bet_dollars", 0.0),
            "market_mode":       market_mode,
            "dk_home_prob":      dk_prob,
            "novig_home_prob":   novig_prob,
            "edge_dk":           edge_dk,
            "edge_novig":        edge_novig,
        })

    # Sort: bets with market prices by absolute edge desc, no-price games last
    predictions.sort(key=lambda p: p["abs_edge"], reverse=True)

    bets      = [p for p in predictions if p["recommended_side"] not in ("none", None)]
    no_bet    = [p for p in predictions if p["recommended_side"] in ("none", None)]

    # ── Watchlist: games between --watchlist-edge and --min-edge -- informational
    # only, NOT bet or logged as a recommendation. Lets you eyeball the next tier
    # down without lowering the actual production threshold.
    watchlist = []
    if watchlist_edge < min_edge:
        for p in no_bet:
            if p["edge"] is None or p["market_home_prob"] is None:
                continue
            if watchlist_edge <= abs(p["edge"]) < min_edge:
                wrec = bet_recommendation(
                    p["model_home_prob"], p["market_home_prob"], bankroll,
                    min_edge=0.0, kelly_frac=kelly_frac, max_pct_bankroll=0.075,
                    fee_rate=NOVIG_FEE_RATE,
                )
                # Keep p's original decision_edge (don't let wrec's own model-vs-mkt
                # edge calc silently override the dual-quote edge already displayed
                # elsewhere for this game) -- only borrow wrec's sizing fields.
                watchlist.append({
                    **p,
                    "bet_side":   wrec["bet_side"],
                    "kelly_pct":  wrec["kelly_pct"],
                    "bet_dollars": wrec["bet_dollars"],
                })

    # Postseason warning (added 2026-09-29): fetch_today_schedule() now includes
    # Wild Card/Division/LCS/World Series games (it used to silently filter them out
    # entirely -- "no picks" during the playoffs looked identical to "no games
    # today"). But the model has NEVER been trained on a postseason game --
    # fetch_season_games() (the training data source) is still regular-season-only.
    # Worse: a/h_games_back_playoff, the #1 feature by importance, measures distance
    # from clinching a playoff spot -- it's 0 for BOTH teams once they've actually
    # made the playoffs, so it goes from the model's most informative signal to a
    # constant that tells it nothing, in exactly these games. Treat postseason picks
    # as meaningfully lower-confidence than the backtested regular-season numbers.
    if "is_postseason" in today_games.columns and today_games["is_postseason"].any():
        n_post = int(today_games["is_postseason"].sum())
        log.warning(
            f"  *** {n_post} POSTSEASON game(s) today -- model was trained ONLY on "
            f"regular-season games and its top feature (games back from a playoff "
            f"spot) is uninformative once teams have clinched. Treat these picks as "
            f"unvalidated / lower-confidence, not equivalent to a normal regular-season "
            f"edge. ***"
        )

    print(f"\n{'='*70}")
    print(f"  TODAY'S PICKS — {date.today()}")
    print(f"{'='*70}")

    if bets:
        print(f"\n  -- BETS ({len(bets)}) --")
        for p in bets:
            bet_team = p["home_team_fg"] if p["recommended_side"] == "YES" else p["away_team_fg"]
            bet_mkt  = p["market_home_prob"] if p["recommended_side"] == "YES" else 1.0 - p["market_home_prob"]
            time_str = f"  {p['game_time']}" if p.get("game_time") else ""
            print(
                f"\n  {p['away_team_fg']} @ {p['home_team_fg']}{time_str}  "
                f"({p['away_sp']} vs {p['home_sp']})"
            )
            print(
                f"  Model: {p['model_home_prob']:.1%} home  "
                f"Market: {p['market_home_prob']:.1%}  "
                f"Edge: {p['edge']:+.1%}  "
                f">>> BET {bet_team}  {_american(bet_mkt)}  ${p['bet_dollars']:.2f}"
            )
    else:
        print("\n  No bets meet the edge threshold today.")

    if watchlist:
        print(f"\n  -- WATCHLIST ({watchlist_edge:.0%}-{min_edge:.0%} edge, NOT bet) --")
        for p in watchlist:
            side = p.get("bet_side") or ("YES" if p["edge"] > 0 else "NO")
            watch_team = p["home_team_fg"] if side == "YES" else p["away_team_fg"]
            time_str = f"  {p['game_time']}" if p.get("game_time") else ""
            print(
                f"\n  {p['away_team_fg']} @ {p['home_team_fg']}{time_str}  "
                f"({p['away_sp']} vs {p['home_sp']})"
            )
            print(
                f"  Model: {p['model_home_prob']:.1%} home  "
                f"Market: {p['market_home_prob']:.1%}  "
                f"Edge: {p['edge']:+.1%}  "
                f"(would be {watch_team}, ${p.get('bet_dollars', 0):.2f} at {watchlist_edge:.0%} threshold)"
            )

    print(f"\n  -- ALL GAMES --")
    for p in no_bet:
        mkt_str  = f"  Market: {p['market_home_prob']:.1%}" if p["market_home_prob"] is not None else "  Market: N/A"
        edge_str = f"  Edge: {p['edge']:+.1%}" if p["edge"] is not None else ""
        time_str = f"  {p['game_time']}" if p.get("game_time") else ""
        print(
            f"\n  {p['away_team_fg']} @ {p['home_team_fg']}{time_str}  "
            f"({p['away_sp']} vs {p['home_sp']})"
        )
        print(f"  Model: {p['model_home_prob']:.1%} home{mkt_str}{edge_str}")

    print()
    log_predictions(
        [{k: v for k, v in p.items() if k not in ("abs_edge", "home_sp", "away_sp", "game_time")}
         for p in predictions]
    )


def _export_excel(logger) -> None:
    """Build and save the Excel picks tracker. Falls back to a dated backup if the file is locked."""
    try:
        from export_excel import load_log as _load, write_picks_sheet, write_stats_panel, write_running_pnl, freeze_and_filter
        import openpyxl as _xl
        _df = _load()
        if _df.empty:
            return
        _wb = _xl.Workbook()

        # Sheet 1: Filtered picks
        _ws_filtered = _wb.active
        _bets_filtered = write_picks_sheet(_ws_filtered, _df, filtered=True)
        write_stats_panel(_ws_filtered, _df, start_col=17)
        write_running_pnl(_ws_filtered, _bets_filtered, start_col=20, actual_df=_df)
        freeze_and_filter(_ws_filtered)

        # Sheet 2: All bets
        _ws_all = _wb.create_sheet(title="All Bets")
        _bets_all = write_picks_sheet(_ws_all, _df, filtered=False)
        write_stats_panel(_ws_all, _df, start_col=17)
        write_running_pnl(_ws_all, _bets_all, start_col=20, actual_df=_df)
        freeze_and_filter(_ws_all)

        primary = Path("data/picks_tracker.xlsx")
        try:
            _wb.save(primary)
            logger.info(f"Excel tracker updated: {primary}")
        except PermissionError:
            logger.warning(
                "picks_tracker.xlsx is open in Excel — close it and run again to update."
            )

        # Second copy, same layout, separate file -- lets the dual-quote/NoVig
        # comparison data (visible in bets_log.csv) be reviewed alongside a
        # picks tracker without touching the original file's structure.
        secondary = Path("data/novig_picks_tracker.xlsx")
        try:
            _wb.save(secondary)
            logger.info(f"NoVig Excel tracker updated: {secondary}")
        except PermissionError:
            logger.warning(
                "novig_picks_tracker.xlsx is open in Excel — close it and run again to update."
            )
    except Exception as e:
        logger.warning(f"Excel export failed: {e}")


_BANKROLL_LOG = Path("data/bankroll_log.csv")
_BANKROLL_DEFAULT = 100.0


def _read_last_bankroll() -> float:
    if not _BANKROLL_LOG.exists():
        return _BANKROLL_DEFAULT
    df = pd.read_csv(_BANKROLL_LOG)
    if df.empty:
        return _BANKROLL_DEFAULT
    return float(df.iloc[-1]["bankroll"])


def _append_bankroll(amount: float) -> None:
    row = pd.DataFrame([{"date": date.today().isoformat(), "bankroll": amount}])
    if _BANKROLL_LOG.exists():
        row.to_csv(_BANKROLL_LOG, mode="a", header=False, index=False)
    else:
        row.to_csv(_BANKROLL_LOG, index=False)


def _auto_bankroll() -> float:
    """Return today's starting bankroll = last logged anchor + P&L of every bet
    dated on/after the anchor's date and before today.

    A logged row is the bankroll at the START of its date (before that day's bets
    settle), so the anchor day's own bets are included. Summing everything since
    the anchor (not just yesterday) means a skipped day's P&L is still picked up.

    Today's value is only frozen into the log once every bet it depends on has
    settled; if any bet in the window still has no actual_pnl (late games not
    posted yet), the partial value is returned but NOT logged, so a later run
    recomputes it. Once logged for today (or set explicitly via --bankroll) the
    value is returned as-is, so same-day reruns don't double-count.
    """
    today_str = date.today().isoformat()

    anchor_date, base = None, _BANKROLL_DEFAULT
    if _BANKROLL_LOG.exists():
        df_bl = pd.read_csv(_BANKROLL_LOG)
        if not df_bl.empty:
            today_rows = df_bl[df_bl["date"] == today_str]
            if not today_rows.empty:
                br = float(today_rows.iloc[-1]["bankroll"])
                log.info(f"Bankroll: ${br:.2f} (already logged for today)")
                return br
            anchor_date = str(df_bl.iloc[-1]["date"])
            base = float(df_bl.iloc[-1]["bankroll"])

    try:
        df = load_log()
        d = pd.to_datetime(df["date"]).dt.date.astype(str)
        in_window = d < today_str
        if anchor_date is not None:
            in_window &= d >= anchor_date
        bets = df[in_window & df["actual_side"].isin(["home", "away", "YES", "NO"])]
        pnl = round(float(bets["actual_pnl"].fillna(0).sum()), 2)
        n_pending = int(bets["actual_pnl"].isna().sum())
        if pnl != 0:
            sign = "+" if pnl >= 0 else ""
            log.info(f"  Settled P&L since {anchor_date or 'start'}: {sign}${pnl:.2f}")
        new_br = round(base + pnl, 2)
    except Exception as e:
        # Can't tell what's settled -- return the anchor but don't freeze it
        log.warning(f"  Could not compute auto-bankroll from P&L: {e}")
        return base

    if n_pending:
        log.warning(
            f"  {n_pending} recorded bet(s) not settled yet -- bankroll ${new_br:.2f} "
            f"is provisional and NOT logged; it will be recomputed on the next run."
        )
        return new_br

    _append_bankroll(new_br)
    return new_br


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-edge",       type=float, default=0.09,
                    help="Min edge threshold (default 0.09). Two corrections went into this number "
                         "(2026-09-25): (1) Kalshi/NoVig's real 7% trading fee replaced an overly "
                         "generous flat-vig approximation, which made 3% unprofitable; (2) "
                         "market_home_prob was removed as a model training feature, fixing a "
                         "train/serve skew where the backtested model could see the market price but "
                         "the live model here never could. 9% is the most robust profitable point "
                         "post-fix (n=443 bets/2yr, calibration gap p=0.046); see "
                         "reports/backtest_pipeline_audit_2026-09-25.md. April is hard-blocked (thin "
                         "stats); September now uses playoff pressure features instead of a hard block.")
    ap.add_argument("--watchlist-edge", type=float, default=0.05,
                    help="Display-only edge threshold (default 0.05) for a secondary 'near miss' section "
                         "in the daily output -- games between this and --min-edge are shown but NOT bet.")
    ap.add_argument("--kelly-frac",  type=float, default=0.40)
    ap.add_argument("--bankroll",    type=float, default=None)
    ap.add_argument("--market-blend", type=float, default=0.0,
                    help="Blend model with sportsbook: (1-b)*model + b*sportsbook. Default 0.0 (no blend -- use 8% edge threshold instead; backtest validated).")
    ap.add_argument("--min-team-win-pct", type=float, default=0.33,
                    help="Skip bets on teams with current-season win%% < this (0=off, default 0.33)")
    ap.add_argument("--market-mode", choices=["dual_min", "dk_signal"], default="dual_min",
                    help="dual_min (default): compute edge vs both DraftKings and NoVig, only bet "
                         "when they agree in sign, sized against the smaller-magnitude (more "
                         "conservative) of the two, executed/costed on NoVig. dk_signal: simpler "
                         "fallback -- edge purely against DK, sized/costed against NoVig if "
                         "available else skip (no dual-agreement requirement).")
    ap.add_argument("--summary-days", type=int,  default=30)
    ap.add_argument("--fresh-odds",  action="store_true",
                    help="Bypass odds cache and fetch live prices now (costs 1 API call)")
    ap.add_argument("--results-only", action="store_true",
                    help="Skip odds/picks — just fill today's results and regenerate Excel (no API calls)")
    args = ap.parse_args()

    # Explicit --bankroll overrides auto-calculation; otherwise defer until after fill_results
    explicit_bankroll = args.bankroll is not None
    if explicit_bankroll:
        _append_bankroll(args.bankroll)
        log.info(f"Bankroll updated to ${args.bankroll:.2f} — logged to {_BANKROLL_LOG}")

    current_year = date.today().year
    log.info(f"=== Daily update started — {date.today()} ===")
    log.info(f"Log file: {_log_file}")

    # ── Results-only mode: fill results, show summary, regenerate Excel ──────
    if args.results_only:
        log.info("Results-only mode — skipping odds and picks.")
        fill_yesterdays_results()
        if not explicit_bankroll:
            args.bankroll = _auto_bankroll()
        print_summary(args.summary_days)
        _export_excel(log)
        try:
            from generate_readme import generate as _gen_readme
            _gen_readme()
        except Exception as e:
            log.warning(f"  README generation failed: {e}")
        log.info("Done.")
        return

    # ── 1. Fill yesterday's results ─────────────────────────────────────────
    fill_yesterdays_results()

    # ── Auto-bankroll: last logged + settled P&L since then ─────────────────
    if not explicit_bankroll:
        args.bankroll = _auto_bankroll()
        log.info(f"Bankroll: ${args.bankroll:.2f} (auto: last logged + settled actual P&L since)")

    # ── 2. Today's schedule ─────────────────────────────────────────────────
    # Fixed 2026-09-29 -- this call (and everything below it) used to be
    # completely unguarded. A single transient MLB Stats API hiccup here (or
    # anything downstream) crashed the whole run with an UNLOGGED traceback --
    # Python's default exception handler prints to stderr, which never reaches
    # the logging FileHandler, so the day's log file just silently stopped
    # mid-run with zero clue why. That happened for real on 2026-09-26/27/29 --
    # no bets got placed on real game days and there was no record of what
    # broke. One retry + a fully logged traceback on failure so this is
    # diagnosable (or self-heals) instead of silently going dark.
    log.info("Fetching today's schedule...")
    today_games = None
    for _sched_attempt in (1, 2):
        try:
            today_games = fetch_today_schedule()
            break
        except Exception as e:
            if _sched_attempt == 1:
                log.warning(f"  Schedule fetch failed ({e}); retrying once in 5s...")
                time.sleep(5)
            else:
                log.exception("  Schedule fetch failed twice -- aborting today's run.")
                print_summary(args.summary_days)
                return
    if today_games.empty:
        log.info("No games today.")
        print_summary(args.summary_days)
        return
    log.info(f"  {len(today_games)} games scheduled")

    # ── 3. Fetch live market odds ────────────────────────────────────────────
    market_probs = {}
    novig_probs = {}
    odds_client = OddsAPIClient()
    if odds_client.configured:
        cache_hours = 0.0 if args.fresh_odds else 4.0
        try:
            log.info("Fetching live odds from The Odds API (DraftKings)...")
            market_probs, requests_remaining = odds_client.get_home_win_probs_with_quota(cache_hours=cache_hours)
            log.info(f"  Got prices for {len(market_probs)} teams")
            if requests_remaining >= 0:
                log.info(f"  *** Odds API quota: {requests_remaining} / 500 requests remaining this month ***")
            else:
                log.info(f"  *** Odds API quota: served from cache (no request used) ***")
        except Exception as e:
            log.warning(f"  Odds API failed: {e}")
        try:
            odds_client.log_daily_prices(cache_hours=cache_hours)
        except Exception as e:
            log.warning(f"  Could not save market prices: {e}")

        # NoVig (exchange, regions=us_ex) -- separate fetch/cache from DraftKings.
        # Coverage is thin; failures here must not crash the run.
        try:
            log.info("Fetching live odds from The Odds API (NoVig)...")
            novig_probs, novig_remaining = odds_client.get_home_win_probs_with_quota(
                cache_hours=cache_hours, book_key="novig", regions="us_ex")
            log.info(f"  Got NoVig prices for {len(novig_probs)} teams")
        except Exception as e:
            log.warning(f"  NoVig odds fetch failed: {e}")
            novig_probs = {}
        try:
            odds_client.log_daily_prices(out_path="data/novig_prices_log.csv", book_key="novig",
                                          regions="us_ex", cache_hours=cache_hours)
        except Exception as e:
            log.warning(f"  Could not save NoVig market prices: {e}")
    else:
        log.warning("  No ODDS_API_KEY — market prices unavailable. Add it to .env")

    # ── 4. Load model ────────────────────────────────────────────────────────
    try:
        artifacts = load()
    except FileNotFoundError:
        sys.exit("Model not found. Run python pipeline.py first.")

    # ── 5. Build features and score ──────────────────────────────────────────
    # Also unguarded before 2026-09-29 (see the schedule-fetch comment above for
    # why that matters) -- this is the step that actually builds this morning's
    # feature matrix (FanGraphs/Statcast/boxscore fetches) and scores it, so a
    # failure here is the single highest-impact silent-crash point in the whole
    # script. No retry (feature building is slow and not obviously safe to
    # blindly repeat), but a full logged traceback either way.
    log.info("Building features and scoring today's games...")
    try:
        feat = build_features_for_today(today_games, current_year)

        score_and_log(today_games, feat, market_probs, artifacts,
                      min_edge=args.min_edge,
                      kelly_frac=args.kelly_frac,
                      bankroll=args.bankroll,
                      market_blend=args.market_blend,
                      min_team_win_pct=args.min_team_win_pct,
                      novig_probs=novig_probs,
                      market_mode=args.market_mode,
                      watchlist_edge=args.watchlist_edge)
    except Exception:
        log.exception("  Feature build / scoring failed -- no picks logged today.")
        print_summary(args.summary_days)
        return

    # ── 6. Performance summary ───────────────────────────────────────────────
    print_summary(args.summary_days)

    # ── 7. Regenerate Excel tracker ──────────────────────────────────────────
    _export_excel(log)

    # ── 8. Regenerate README with latest stats ────────────────────────────────
    try:
        from generate_readme import generate as _gen_readme
        _gen_readme()
    except Exception as e:
        log.warning(f"  README generation failed: {e}")

    log.info("Done.")
    log.info("  To record a bet: python record_bet.py TEAM DOLLARS")
    log.info(f"  Full log saved to: {_log_file}")


if __name__ == "__main__":
    main()
