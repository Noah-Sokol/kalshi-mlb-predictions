"""
MLB Stats API client — free, no auth required.
Pulls regular-season game results and today's schedule with probable pitchers.
"""
import json
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

CACHE_DIR = Path("data/cache/mlb_api")
BASE_URL = "https://statsapi.mlb.com/api/v1"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}

# Maps MLB Stats API full team name -> FanGraphs abbreviation
TEAM_NAME_TO_FG = {
    "Arizona Diamondbacks": "ARI",
    "Atlanta Braves": "ATL",
    "Baltimore Orioles": "BAL",
    "Boston Red Sox": "BOS",
    "Chicago Cubs": "CHC",
    "Chicago White Sox": "CHW",
    "Cincinnati Reds": "CIN",
    "Cleveland Guardians": "CLE",
    "Cleveland Indians": "CLE",
    "Colorado Rockies": "COL",
    "Detroit Tigers": "DET",
    "Houston Astros": "HOU",
    "Kansas City Royals": "KCR",
    "Los Angeles Angels": "LAA",
    "Los Angeles Dodgers": "LAD",
    "Miami Marlins": "MIA",
    "Milwaukee Brewers": "MIL",
    "Minnesota Twins": "MIN",
    "New York Mets": "NYM",
    "New York Yankees": "NYY",
    "Oakland Athletics": "OAK",
    "Philadelphia Phillies": "PHI",
    "Pittsburgh Pirates": "PIT",
    "San Diego Padres": "SDP",
    "San Francisco Giants": "SFG",
    "Seattle Mariners": "SEA",
    "St. Louis Cardinals": "STL",
    "Tampa Bay Rays": "TBR",
    "Texas Rangers": "TEX",
    "Toronto Blue Jays": "TOR",
    "Washington Nationals": "WSN",
    "Athletics": "OAK",
}


def _get(endpoint: str, params: dict = None, cache_key: str = None,
         max_age_hours: float = None) -> dict:
    """
    max_age_hours: if set and the cache file is older than this, re-fetch.
                   Pass 0 to always bypass cache.
    """
    import time as _time
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if cache_key:
        path = CACHE_DIR / f"{cache_key}.json"
        if path.exists():
            age_hours = (_time.time() - path.stat().st_mtime) / 3600
            if max_age_hours is None or age_hours < max_age_hours:
                with open(path) as f:
                    return json.load(f)
    r = requests.get(f"{BASE_URL}/{endpoint}", params=params or {}, headers=HEADERS, timeout=30)
    r.raise_for_status()
    data = r.json()
    if cache_key:
        with open(CACHE_DIR / f"{cache_key}.json", "w") as f:
            json.dump(data, f)
    time.sleep(0.25)
    return data


def fetch_season_games(year: int) -> pd.DataFrame:
    """
    All regular-season games for a year with final scores and probable pitchers.
    Current year: refreshed every 6 hours so new results appear.
    Past years: cached permanently (scores don't change).
    """
    current_year = date.today().year
    max_age = 6.0 if year == current_year else None
    data = _get(
        "schedule",
        params={
            "sportId": 1, "season": year, "gameType": "R",
            "hydrate": "probablePitcher,linescore",
            "startDate": f"{year}-03-01", "endDate": f"{year}-11-01",
        },
        cache_key=f"schedule_{year}",
        max_age_hours=max_age,
    )

    rows = []
    for date_entry in data.get("dates", []):
        for game in date_entry.get("games", []):
            if game["status"]["abstractGameState"] != "Final":
                continue
            home = game["teams"]["home"]
            away = game["teams"]["away"]
            h_score = home.get("score")
            a_score = away.get("score")
            if h_score is None or a_score is None:
                continue

            rows.append({
                "game_id": game["gamePk"],
                "date": date_entry["date"],
                "home_team": home["team"]["name"],
                "away_team": away["team"]["name"],
                "home_team_fg": TEAM_NAME_TO_FG.get(home["team"]["name"], home["team"]["name"]),
                "away_team_fg": TEAM_NAME_TO_FG.get(away["team"]["name"], away["team"]["name"]),
                "home_score": int(h_score),
                "away_score": int(a_score),
                "home_win": int(int(h_score) > int(a_score)),
                "home_sp": home.get("probablePitcher", {}).get("fullName", ""),
                "away_sp": away.get("probablePitcher", {}).get("fullName", ""),
            })

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    print(f"  {year}: {len(df)} games loaded")
    return df.sort_values("date").reset_index(drop=True)


# MLB Stats API gameType codes we're willing to show/score. "R" = regular season;
# F/D/L/W = Wild Card / Division Series / League Championship / World Series.
# fetch_season_games() (the TRAINING data source, below) is still regular-season-only
# (gameType="R") -- the model has literally never seen a postseason game in training.
# See the "postseason" flag threaded through daily_update.py's score_and_log(): the
# model's #1 feature by importance, a/h_games_back_playoff, is 0 for BOTH teams once
# they've actually made the playoffs (it measures distance from clinching a spot,
# which is meaningless after clinching) -- so it degenerates into a constant,
# non-informative signal exactly in the games this filter now surfaces. Fixed
# 2026-09-29 to stop silently hiding these games (they were being excluded from the
# schedule fetch entirely, so "no picks" during playoffs looked identical to "no
# games today"), but the model's predictions on them should be treated with much
# lower confidence than regular-season picks until it's retrained with postseason
# data or the feature is fixed.
POSTSEASON_GAME_TYPES = {"F", "D", "L", "W"}


# Game states from MLB Stats API's status.abstractGameState that mean "hasn't
# thrown a pitch yet" -- the ONLY states it's safe to generate a pregame model
# probability for. Anything else (Live/In Progress, Final, Suspended, etc.) means
# real-world events have already happened that the model has zero awareness of,
# so comparing its pregame-style estimate against a live/closing market price
# produces a nonsense "edge" that looks like free money but is actually just a
# stale prediction vs. a market that has already reacted to the game itself.
# Fixed 2026-09-29 after this produced a real (caught before being placed) bad
# recommendation: model said Houston 54.3% home-win, market said 13.9%, a "40%
# edge" -- because the game was already live with Houston down 5-2 and the model
# had no idea.
PREGAME_STATES = {"Preview"}


def fetch_today_schedule() -> pd.DataFrame:
    """Today's games with probable pitchers. Never cached.

    Includes postseason games (see POSTSEASON_GAME_TYPES comment above) -- the
    returned DataFrame has an `is_postseason` column so callers can flag them.
    Also includes an `is_pregame` column (see PREGAME_STATES comment) -- callers
    MUST filter to is_pregame==True before generating any bet recommendation.
    Games that have already started/finished are still returned (not silently
    dropped) so they can be shown for context, just never bet.
    """
    data = _get(
        "schedule",
        params={
            "sportId": 1, "date": date.today().isoformat(),
            "hydrate": "probablePitcher,venue,linescore",
        },
        cache_key=None,
    )

    rows = []
    for date_entry in data.get("dates", []):
        for game in date_entry.get("games", []):
            game_type = game.get("gameType", "R")
            if game_type != "R" and game_type not in POSTSEASON_GAME_TYPES:
                continue  # skip Spring Training / All-Star / exhibition etc.
            home = game["teams"]["home"]
            away = game["teams"]["away"]
            status = game.get("status", {})
            rows.append({
                "game_id": game["gamePk"],
                "date": date_entry["date"],
                "home_team": home["team"]["name"],
                "away_team": away["team"]["name"],
                "home_team_fg": TEAM_NAME_TO_FG.get(home["team"]["name"], home["team"]["name"]),
                "away_team_fg": TEAM_NAME_TO_FG.get(away["team"]["name"], away["team"]["name"]),
                "home_sp": home.get("probablePitcher", {}).get("fullName", "TBD"),
                "away_sp": away.get("probablePitcher", {}).get("fullName", "TBD"),
                "venue": game.get("venue", {}).get("name", ""),
                "game_time": game.get("gameDate", ""),
                "is_postseason": game_type in POSTSEASON_GAME_TYPES,
                "game_status": status.get("detailedState", "Unknown"),
                "is_pregame": status.get("abstractGameState") == "Preview",
            })

    return pd.DataFrame(rows)
