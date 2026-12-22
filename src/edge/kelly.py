"""
Kelly criterion bet sizing for binary prediction markets (Kalshi yes/no contracts).

Full Kelly maximizes long-run log-wealth but has high variance.
Fractional Kelly (typically 0.25-0.5) reduces variance at the cost of slower growth.
"""
import numpy as np

# Both Kalshi and NoVig charge a per-contract trading fee shaped as
# fee_$ = ceil_cent(RATE * contracts * P * (1-P)), charged once at trade execution
# (not at settlement) -- neither is a bookmaker-style vig. Rates:
#   Kalshi: 0.07, same rate for both sides of the book.
#     Source: https://kalshi.com/docs/kalshi-fee-schedule.pdf (July 2026 update).
#   NoVig:  0.07 -- this is the rate the user actually pays on NoVig today (confirmed
#     2026-09-25), NOT the 0.03 "taker" rate previously assumed from a secondary source
#     (oddsassist.com). All real money is currently executed on NoVig, so this constant
#     drives live Kelly sizing in daily_update.py (score_and_log() passes
#     fee_rate=NOVIG_FEE_RATE) -- getting it right matters more than KALSHI_FEE_RATE,
#     which is only used for backtesting/Monte Carlo reference math right now.
KALSHI_FEE_RATE = 0.07
NOVIG_FEE_RATE  = 0.07


def _bet_fee_frac(p: float, rate: float = KALSHI_FEE_RATE) -> float:
    """
    Exchange trading fee as a fraction of stake, for a contract bought at price p (0-1).

    Derivation: buying `dollars` worth of a contract priced at p buys dollars/p contracts.
    fee_$ = RATE * contracts * p * (1-p) = RATE * (dollars/p) * p * (1-p) = RATE * dollars * (1-p).
    So fee as a fraction of the dollars staked is RATE * (1-p), independent of stake size.
    This fee is owed whether the contract wins or loses (it's paid upfront, at purchase).
    """
    if p <= 0 or p >= 1:
        return 0.0
    return rate * (1.0 - p)


def _bet_win_odds(p: float, rate: float = KALSHI_FEE_RATE) -> float:
    """
    Net win odds (profit per $1 staked) for an exchange contract bought at price p,
    after subtracting the real trading fee (see _bet_fee_frac). Replaces the old flat
    American-odds vig haircut, which understated the fee near 50c (where it's largest)
    and overstated it near the extremes.
    """
    if p <= 0 or p >= 1:
        return 1.0
    raw_b = (1.0 - p) / p
    return raw_b - _bet_fee_frac(p, rate)


def _bet_loss_mult(p: float, rate: float = KALSHI_FEE_RATE) -> float:
    """
    Net loss (as a negative multiple of $1 staked) for an exchange contract bought at
    price p that resolves against you. You lose the stake AND the fee already paid
    at purchase, so this is more negative than -1.
    """
    return -(1.0 + _bet_fee_frac(p, rate))


def kalshi_win_odds(market_home_prob: float, side: str) -> float:
    """
    Net win odds (profit per $1 wagered) for buying the given side's contract at
    the market's vig-free home-win probability, after Kalshi's real trading fee.
    """
    p = market_home_prob if side in ("home", "YES") else (1.0 - market_home_prob)
    return _bet_win_odds(p, KALSHI_FEE_RATE)


def kalshi_loss_mult(market_home_prob: float, side: str) -> float:
    """Net loss (negative multiple of $1 wagered) for the given side, fee included."""
    p = market_home_prob if side in ("home", "YES") else (1.0 - market_home_prob)
    return _bet_loss_mult(p, KALSHI_FEE_RATE)


def novig_win_odds(market_home_prob: float, side: str) -> float:
    """Same as kalshi_win_odds, but at NoVig's (lower) taker fee rate."""
    p = market_home_prob if side in ("home", "YES") else (1.0 - market_home_prob)
    return _bet_win_odds(p, NOVIG_FEE_RATE)


def novig_loss_mult(market_home_prob: float, side: str) -> float:
    """Same as kalshi_loss_mult, but at NoVig's (lower) taker fee rate."""
    p = market_home_prob if side in ("home", "YES") else (1.0 - market_home_prob)
    return _bet_loss_mult(p, NOVIG_FEE_RATE)


# Backwards-compatible alias — "dk" name is historical; this is the real Kalshi payout now.
dk_win_odds = kalshi_win_odds


def kelly_fraction(model_prob: float, market_prob: float, fee_rate: float = KALSHI_FEE_RATE) -> float:
    """
    Kelly fraction for a binary yes-contract bet.

    Exchange pays $1 per contract if you are right (cost = market_prob dollars).
    Win odds b are fee-adjusted via _bet_win_odds (mirrors the actual payout).
    Note: neither Kalshi nor NoVig charges a bookmaker vig -- this nets out the
    real trading fee for whichever venue's rate is passed (fee_rate), not a
    sportsbook-style asymmetric price.

    Kelly formula: f = (p * b - q) / b
      where b = net odds per dollar risked, p = model win prob, q = 1 - p.

    Returns a fraction of bankroll to bet (can be negative if no edge).
    """
    if market_prob <= 0 or market_prob >= 1:
        return 0.0
    b = _bet_win_odds(market_prob, fee_rate)
    p = model_prob
    q = 1.0 - p
    return (p * b - q) / b


def fractional_kelly(model_prob: float, market_prob: float, fraction: float = 0.25,
                      fee_rate: float = KALSHI_FEE_RATE) -> float:
    """Fractional Kelly - recommended for live betting due to lower variance."""
    return fraction * kelly_fraction(model_prob, market_prob, fee_rate)


def edge(model_prob: float, market_prob: float) -> float:
    """
    Simple edge = model probability - market-implied probability.
    Positive edge means the model thinks the Yes contract is underpriced.
    """
    return model_prob - market_prob


def bet_recommendation(
    model_prob: float,
    market_prob: float,
    bankroll: float,
    min_edge: float = 0.04,
    kelly_frac: float = 0.40,
    max_pct_bankroll: float = 0.075,
    fee_rate: float = KALSHI_FEE_RATE,
) -> dict:
    """
    Full bet recommendation for one game.

    Parameters:
      model_prob: calibrated model home-win probability
      market_prob: exchange-implied home-win probability (yes contract price / 100)
      bankroll: total available bankroll in dollars
      min_edge: minimum edge to recommend a bet (default 4%)
      kelly_frac: fractional Kelly multiplier (default 0.40)
      max_pct_bankroll: hard cap per bet (default 7.5% of bankroll)
      fee_rate: which venue's trading fee to size against -- KALSHI_FEE_RATE (default)
        or NOVIG_FEE_RATE, depending where the contract will actually be bought.

    Returns dict with: bet_side, edge, kelly_pct, bet_dollars, rationale.
    """
    e = edge(model_prob, market_prob)
    bet_side = "YES" if e > 0 else "NO"
    abs_e = abs(e)

    if abs_e < min_edge:
        return {
            "bet_side": None,
            "edge": round(e, 4),
            "kelly_pct": 0.0,
            "bet_dollars": 0.0,
            "rationale": f"No edge - {abs_e:.1%} below {min_edge:.1%} threshold",
        }

    if bet_side == "YES":
        fk = fractional_kelly(model_prob, market_prob, kelly_frac, fee_rate)
    else:
        fk = fractional_kelly(1.0 - model_prob, 1.0 - market_prob, kelly_frac, fee_rate)

    fk = max(0.0, fk)
    pct = min(fk, max_pct_bankroll)
    dollars = round(pct * bankroll, 2)

    return {
        "bet_side": bet_side,
        "edge": round(e, 4),
        "kelly_pct": round(pct, 4),
        "bet_dollars": dollars,
        "rationale": (
            f"Model: {model_prob:.1%}  |  Market: {market_prob:.1%}  |  "
            f"Edge: {e:+.1%}  |  {kelly_frac:.0%} Kelly -> {pct:.1%} of bankroll"
        ),
    }


def size_bets(predictions: list[dict], bankroll: float, **kwargs) -> list[dict]:
    """Apply bet sizing to a list of game prediction dicts."""
    results = []
    for pred in predictions:
        rec = bet_recommendation(
            pred["model_prob"], pred["market_prob"], bankroll, **kwargs
        )
        results.append({**pred, **rec})
    return results
