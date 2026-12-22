"""
Shared pre-bet quality-gate filters, used identically by backtest.py (to validate
performance) and daily_update.py (to place live bets) so the two can't silently
drift apart.
"""
import pandas as pd

EXCLUDED_MONTH = 4          # April: rolling stats too thin (historical WR 35-40%)
HEAVY_FAVORITE_MKT = 0.60   # No NO/away bets vs a home favorite this strong or stronger


def excluded_month(row_date) -> int | None:
    """
    Return the calendar month of `row_date` if it falls in EXCLUDED_MONTH, else None.

    September was previously blocked too but playoff pressure features
    (h/a_games_back_playoff) now capture the load-management/tanking signal
    that caused the underperformance, so only April remains hard-blocked.
    """
    try:
        month = pd.to_datetime(row_date).month
        if pd.isna(month):
            return None
    except Exception:
        return None
    return int(month) if month == EXCLUDED_MONTH else None


def quality_gate(rec: dict, row, mkt: float,
                  min_team_win_pct: float = 0.33,
                  min_bet_mkt_prob: float = 0.0) -> tuple[dict, str | None]:
    """
    Apply the season-win%, last-20-game-win%, and heavy-favorite gates to a bet
    recommendation. Returns (possibly-nulled rec, reason) where `reason` is a
    short string naming which gate fired, or None if rec passed through as-is.
    """
    if rec.get("bet_side") in (None, "none"):
        return rec, None

    home_bet = rec["bet_side"] in ("YES", "home")
    bet_mkt  = mkt if home_bet else (1.0 - mkt)
    wpc_col   = "h_rolling_win_pct"        if home_bet else "a_rolling_win_pct"
    wpc20_col = "h_rolling_win_pct_last20" if home_bet else "a_rolling_win_pct_last20"
    wpc_val   = row.get(wpc_col)
    wpc20_val = row.get(wpc20_col)

    null_rec = {"bet_side": None, "kelly_pct": 0, "bet_dollars": 0}

    if min_bet_mkt_prob > 0 and bet_mkt < min_bet_mkt_prob:
        return null_rec, "market-side floor"
    if min_team_win_pct > 0 and pd.notna(wpc_val) and float(wpc_val) < min_team_win_pct:
        return null_rec, "season win% floor"
    if (min_team_win_pct > 0 and pd.notna(wpc20_val)
            and float(wpc20_val) < min_team_win_pct - 0.05):
        return null_rec, "last-20 win% floor"
    if rec["bet_side"] in ("NO", "away") and mkt >= HEAVY_FAVORITE_MKT:
        return null_rec, f"NO vs heavy favorite (mkt>={HEAVY_FAVORITE_MKT:.0%})"

    return rec, None
