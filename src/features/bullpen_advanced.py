"""
High-leverage bullpen fatigue features.

identify_top_relievers()  — identify each team's top N relievers by Games Finished
                            from FanGraphs pitcher stats. Closers rank highest.

compute_top_rp_load()     — pre-game fatigue for high-leverage arms only.
                            Produces top_rp_ip_1d/2d and closer_pitched_1d/2d.

Unlike bullpen.compute_rolling_bp_load() which sums all reliever IP, these features
isolate the elite bullpen arms — the ones teams actually can't afford to overuse.
"""
import numpy as np
import pandas as pd


def identify_top_relievers(pitchers_df: pd.DataFrame, top_n: int = 3) -> dict:
    """
    Identify each team's top-N high-leverage relievers by Games Finished (GF).

    GF correlates closely with closer/late-inning usage. The #1 GF pitcher on a
    team is typically the closer; #2-3 are the primary setup men.

    Parameters:
      pitchers_df : from fangraphs.fetch_pitcher_stats(year)
                    needs Name, Team, GF (or IP), is_sp columns
      top_n       : number of top relievers to track per team (default 3)

    Returns:
      {team_fg: [pitcher_name, ...]} ordered by GF descending.
      e.g. {"NYY": ["Clay Holmes", "Jonathan Loaisiga", "Lou Trivino"]}
    """
    if pitchers_df is None or pitchers_df.empty:
        return {}

    rp = pitchers_df[pitchers_df["is_sp"].fillna(True) == False].copy()
    if rp.empty:
        return {}

    team_col = next((c for c in ["Team", "teamName", "team"] if c in rp.columns), None)
    if team_col is None or "Name" not in rp.columns:
        return {}
    if team_col != "Team":
        rp = rp.rename(columns={team_col: "Team"})

    for col in ["GF", "IP"]:
        if col in rp.columns:
            rp[col] = pd.to_numeric(rp[col], errors="coerce").fillna(0)

    rp = rp.dropna(subset=["Team", "Name"])
    rp = rp[rp["IP"] > 0]

    sort_col = "GF" if "GF" in rp.columns else "IP"

    result = {}
    for team, grp in rp.groupby("Team"):
        top = grp.sort_values(sort_col, ascending=False).head(top_n)
        result[str(team)] = [str(n) for n in top["Name"].tolist()]

    return result


def compute_top_rp_load(
    pitching_lines: pd.DataFrame,
    top_relievers_by_team: dict,
) -> pd.DataFrame:
    """
    Compute per-team pre-game fatigue for high-leverage arms only.

    Only counts IP from pitchers in top_relievers_by_team, not all relievers.
    Uses the same pre-game date-shift logic as bullpen.compute_rolling_bp_load().

    Parameters:
      pitching_lines      : from mlb_boxscores.fetch_season_pitching_lines()
                            needs game_id, date, team_fg, pitcher_name, is_starter, ip
      top_relievers_by_team : {team_fg -> [pitcher names]} from identify_top_relievers()

    Returns one row per (game_id, team_fg):
      top_rp_ip_1d       — combined IP from top-N arms in previous 1 calendar day
      top_rp_ip_2d       — cumulative IP in previous 2 calendar days
      closer_pitched_1d  — 1 if the #1 GF reliever threw yesterday, else 0
      closer_pitched_2d  — 1 if the #1 GF reliever threw in either of the last 2 days, else 0
    """
    _cols = ["game_id", "team_fg",
             "top_rp_ip_1d", "top_rp_ip_2d",
             "closer_pitched_1d", "closer_pitched_2d"]
    _empty = pd.DataFrame(columns=_cols)

    if pitching_lines is None or pitching_lines.empty or not top_relievers_by_team:
        return _empty

    lines = pitching_lines.copy()
    lines["date"] = pd.to_datetime(lines["date"])
    lines["date_only"] = lines["date"].dt.normalize()

    # Build lookup structures from the top-reliever dict
    top_rp_set = {
        (team, name)
        for team, names in top_relievers_by_team.items()
        for name in names
    }
    closer_map = {
        team: names[0]
        for team, names in top_relievers_by_team.items()
        if names
    }

    # Vectorized filter: is this row a top-leverage reliever?
    lines["_key"] = list(zip(lines["team_fg"], lines["pitcher_name"]))
    rp_mask = ~lines["is_starter"].fillna(False)
    top_rp_lines = lines[lines["_key"].isin(top_rp_set) & rp_mask].copy()

    # Closer-specific filter
    lines["_is_closer"] = (
        rp_mask
        & lines.apply(
            lambda r: r["pitcher_name"] == closer_map.get(r["team_fg"], ""), axis=1
        )
    )
    closer_lines = lines[lines["_is_closer"]].copy()

    def _daily_ip(df):
        if df.empty:
            return pd.DataFrame(columns=["team_fg", "date", "ip"])
        return (
            df.groupby(["team_fg", "date_only"])["ip"]
            .sum()
            .reset_index()
            .rename(columns={"date_only": "date"})
        )

    daily_top_rp = _daily_ip(top_rp_lines)
    daily_closer_ip = _daily_ip(closer_lines)
    # Convert to binary: did the closer pitch at all that day?
    daily_closer = daily_closer_ip.copy()
    if not daily_closer.empty:
        daily_closer["pitched"] = (daily_closer["ip"] > 0).astype(int)

    # Unique (game_id, date, team_fg) anchor rows
    team_games = (
        lines[["game_id", "date_only", "team_fg"]]
        .rename(columns={"date_only": "date"})
        .drop_duplicates()
        .sort_values(["team_fg", "date"])
    )

    results = []
    for team, tg in team_games.groupby("team_fg"):
        tg = tg.sort_values("date").reset_index(drop=True)

        top_rp_daily = (
            daily_top_rp[daily_top_rp["team_fg"] == team]
            .set_index("date")["ip"]
            .to_dict()
        )
        closer_daily = (
            daily_closer[daily_closer["team_fg"] == team]
            .set_index("date")["pitched"]
            .to_dict()
        ) if not daily_closer.empty else {}

        for _, row in tg.iterrows():
            d = row["date"]
            ip_1d = float(top_rp_daily.get(d - pd.Timedelta(days=1), 0.0) or 0.0)
            ip_2d = ip_1d + float(top_rp_daily.get(d - pd.Timedelta(days=2), 0.0) or 0.0)

            c1d = int(bool(closer_daily.get(d - pd.Timedelta(days=1), 0)))
            c2d = int(bool(
                closer_daily.get(d - pd.Timedelta(days=1), 0)
                or closer_daily.get(d - pd.Timedelta(days=2), 0)
            ))

            results.append({
                "game_id":           row["game_id"],
                "team_fg":           team,
                "top_rp_ip_1d":      round(ip_1d, 2),
                "top_rp_ip_2d":      round(ip_2d, 2),
                "closer_pitched_1d": c1d,
                "closer_pitched_2d": c2d,
            })

    return pd.DataFrame(results)
