"""
Record an actual bet you placed.

Usage:
    python record_bet.py TEAM [DOLLARS]          # record one bet (Kelly amount if DOLLARS omitted)
    python record_bet.py TEAM none               # mark a suggestion as skipped
    python record_bet.py --all                   # record ALL today at Kelly amounts
    python record_bet.py --all 25                # record ALL at flat $25 override
    python record_bet.py --all --except LAD NYY  # Kelly amounts, skip specific teams
    python record_bet.py --all 25 --except OAK   # flat $25, skip OAK
    python record_bet.py --top 3                 # record the 3 highest-edge suggestions, Kelly amounts
    python record_bet.py --top 3 25               # top 3 by edge, flat $25 override
    python record_bet.py --top 3 --except OAK     # top 3 by edge among teams other than OAK

Examples:
    python record_bet.py WSN             # Kelly amount (no dollar arg needed)
    python record_bet.py CHC 25          # override to flat $25
    python record_bet.py BAL none
    python record_bet.py --all                        # Kelly on everything today
    python record_bet.py --all --except WSN SDP MIN   # Kelly, skip three teams
    python record_bet.py --top 5                      # Kelly on the 5 highest-edge picks today

TEAM is the FanGraphs abbreviation of the team you bet on
(same as shown in daily_update output).
"""
import sys
import pandas as pd
from datetime import date
from pathlib import Path
import os; os.chdir(Path(__file__).parent)

from src.tracking.bet_tracker import record_actual_bet, print_summary, load_log


def _kelly_dollars(row) -> float:
    """Suggested Kelly stake for a row, falling back to $25 only when truly absent (not just $0)."""
    sd = row.get("suggested_dollars")
    return float(sd) if pd.notna(sd) else 25.0


def record_all(flat_dollars=None, exclude=None, top_n=None):
    """Record unrecorded suggestions from today, skipping teams in exclude set.

    If top_n is given, only the top_n suggestions by absolute edge (among
    those not excluded) are recorded — the rest are left unrecorded.
    """
    exclude = {t.upper() for t in (exclude or [])}
    today_str = str(date.today())
    df = load_log()
    df["date"] = df["date"].astype(str).str[:10]
    today = df[df["date"] == today_str]

    suggestions = today[today["recommended_side"].isin(["home", "away", "YES", "NO"])].copy()
    if suggestions.empty:
        print(f"No suggestions found for {today_str}. Run daily_update.py first.")
        return

    # Only record ones not already recorded
    already = suggestions["actual_side"].notna() & (suggestions["actual_side"] != "")
    unrecorded = suggestions[~already]

    if unrecorded.empty:
        print(f"All {len(suggestions)} suggestions for today are already recorded.")
        print_summary(n_days=9999)
        return

    unrecorded = unrecorded.copy()
    unrecorded["_bet_team"] = unrecorded.apply(
        lambda r: r["home_team_fg"] if r["recommended_side"] in ("YES", "home") else r["away_team_fg"],
        axis=1,
    )

    to_record = unrecorded[~unrecorded["_bet_team"].isin(exclude)]
    excluded_rows = unrecorded[unrecorded["_bet_team"].isin(exclude)]

    if top_n is not None:
        to_record = to_record.reindex(
            to_record["edge"].abs().sort_values(ascending=False).index
        ).head(top_n)

    print(f"\nRecording bets for {today_str}:")
    recorded = skipped = 0
    for _, row in excluded_rows.iterrows():
        print(f"  Skipping {row['_bet_team']} ({row['away_team_fg']} @ {row['home_team_fg']}) — excluded")
        skipped += 1

    if top_n is not None:
        left_out = unrecorded[
            ~unrecorded["_bet_team"].isin(exclude) & ~unrecorded.index.isin(to_record.index)
        ]
        for _, row in left_out.iterrows():
            print(f"  Skipping {row['_bet_team']} ({row['away_team_fg']} @ {row['home_team_fg']}) — outside top {top_n} by edge")
            skipped += 1

    for _, row in to_record.iterrows():
        rec_side = row["recommended_side"]
        side = "home" if rec_side in ("YES", "home") else "away"
        dollars = flat_dollars if flat_dollars is not None else _kelly_dollars(row)
        ok = record_actual_bet(row["home_team_fg"], row["away_team_fg"], side, dollars)
        if ok:
            recorded += 1

    print(f"\n  {recorded} bet(s) recorded, {skipped} skipped.")
    print_summary(n_days=9999)


def main():
    args = sys.argv[1:]

    if not args:
        print(__doc__)
        sys.exit(1)

    # --all / --top N mode
    if args[0] in ("--all", "--top"):
        top_n = None
        remaining = args[1:]
        if args[0] == "--top":
            if not remaining or not remaining[0].replace(".", "").isdigit():
                sys.exit("--top requires a number, e.g. python record_bet.py --top 3")
            top_n = int(float(remaining[0]))
            remaining = remaining[1:]

        flat = None
        exclude = []
        i = 0
        while i < len(remaining):
            if remaining[i] == "--except":
                i += 1
                while i < len(remaining) and not remaining[i].startswith("--"):
                    exclude.append(remaining[i])
                    i += 1
            else:
                try:
                    flat = float(remaining[i])
                except ValueError:
                    pass
                i += 1
        record_all(flat_dollars=flat, exclude=exclude, top_n=top_n)
        return

    team  = args[0].upper()
    notes = None
    skip  = False

    # Second arg is optional: if omitted, use Kelly; if "none", mark skipped; else treat as dollars
    if len(args) >= 2 and not args[1].replace(".", "").isdigit() and args[1].lower() != "none":
        notes = args[1]   # no dollar arg, this is a note
        dollars = None    # will use Kelly
    elif len(args) >= 2:
        amount = args[1]
        skip   = amount.lower() == "none"
        dollars = 0.0 if skip else float(amount)
        notes  = args[2] if len(args) > 2 else None
    else:
        dollars = None    # use Kelly amount from log

    # Find today's game for this team in the bets log
    today_str = str(date.today())
    df = load_log()
    df["date"] = df["date"].astype(str).str[:10]
    today = df[df["date"] == today_str]

    home_match = today[today["home_team_fg"] == team]
    away_match = today[today["away_team_fg"] == team]

    if not home_match.empty:
        row       = home_match.iloc[0]
        home_team = row["home_team_fg"]
        away_team = row["away_team_fg"]
        side      = "none" if skip else "home"
    elif not away_match.empty:
        row       = away_match.iloc[0]
        home_team = row["home_team_fg"]
        away_team = row["away_team_fg"]
        side      = "none" if skip else "away"
    else:
        sys.exit(
            f"No game found for {team} on {today_str} in the bets log. "
            "Run daily_update.py first to log today's predictions."
        )

    if dollars is None and not skip:
        dollars = _kelly_dollars(row)

    ok = record_actual_bet(home_team, away_team, side, dollars, notes=notes)
    if ok:
        print_summary(n_days=9999)


if __name__ == "__main__":
    main()
