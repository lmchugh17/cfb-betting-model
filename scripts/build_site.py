"""Renders the static dashboard (docs/index.html) from the predictions table +
prediction_results view. Self-contained HTML/CSS, no build step, no external
assets -- deployable straight to GitHub Pages via a plain git push (see the
scheduled Claude Code session, task 11).
"""
import json
import sys
from collections import defaultdict
from html import escape as html_escape
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bet_sizing import (BANKROLL_RESTART_UTC, BLOWOUT_NO_BET_REASON, MAX_BET_FRACTION, break_even,
                             is_blowout_underdog_pick, size_bet)
from src.db import get_connection, init_db
from src.game_type import (GAME_TYPE_LABELS, GAME_TYPE_ORDER, classify, notes_from_raw, period_key,
                           period_label)

EASTERN = ZoneInfo("America/New_York")  # handles EDT/EST correctly across the DST transition

OUTPUT_PATH = Path(__file__).resolve().parent.parent / "docs" / "index.html"

STARTING_BANKROLL = 500.0
# Matches scripts/predict_games.py's FULL_SEASON_WINDOW (max of src.live_state's
# ROLLING_WINDOW=4 and ATS_WINDOW=5) -- below this many current-season games played, recent
# form/ATS%/opponent-SRS stats are quietly blending in games from a prior season.
FULL_SEASON_WINDOW = 5
# Fallback only -- used when a pick has no measured spread_price (src.spread_pricing had
# no per-book data for that game). Matches scripts/predict_games.py's own fallback.
ASSUMED_SPREAD_ODDS_AMERICAN = -110
# True ATS breakeven at standard -110 vig (need to win 110/210 = 52.4% of decided bets just
# to break even) -- the meaningful reference line for the ATS chart, not 50%. A spread market
# is deliberately set so both sides are close to a coin flip by design, so 50% ATS is actually
# a losing record once the vig is paid; unlike the moneyline chart's true-50% coin-flip line.
ATS_BREAKEVEN = 110 / 210
# Matches scripts/predict_games.py's LOW_SAMPLE_GAME_THRESHOLD -- see that file's comment for
# how this was measured against the real distribution of tracked games per team.
LOW_SAMPLE_GAME_THRESHOLD = 20

# Team-color theme picker (scripts/pull_team_colors.py writes this file). Every FBS team is
# offered except these two, per the site owner; Miami (OH) stays in.
TEAM_COLORS_PATH = Path(__file__).resolve().parent.parent / "data" / "team_colors.json"
EXCLUDED_THEME_TEAMS = {"Florida", "Miami"}
CARD_BG = "#171a21"  # matches --card below
# The accent colors small text (active tab labels, chart-free UI chrome), so it has to meet
# WCAG AA's 4.5:1 for normal-size text against the card background. Most primary colors are
# too dark for a dark page (e.g. Michigan's #00274c is ~1.3:1), so they get lightened.
MIN_TEXT_CONTRAST = 4.5

MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "extra_trees": "Extra Trees",
}


def _net_decimal_odds(odds: int) -> float:
    return 100 / abs(odds) if odds < 0 else odds / 100


def _hex_to_rgb(h: str) -> tuple:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _relative_luminance(rgb: tuple) -> float:
    def channel(c):
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (channel(c) for c in rgb)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(a: tuple, b: tuple) -> float:
    hi, lo = sorted((_relative_luminance(a), _relative_luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def _lighten_until_readable(rgb: tuple, bg: tuple) -> tuple[tuple, float]:
    """Mixes rgb toward white in 5% steps until it reaches MIN_TEXT_CONTRAST on bg.
    Returns (color, how much white was mixed in)."""
    for step in range(0, 101, 5):
        t = step / 100
        c = tuple(round(x + (255 - x) * t) for x in rgb)
        if _contrast(c, bg) >= MIN_TEXT_CONTRAST:
            return c, t
    return (255, 255, 255), 1.0


def _is_neutral(rgb: tuple) -> bool:
    """White, black, or gray -- says nothing about which team it is."""
    return max(rgb) - min(rgb) < 30


def _readable_accent(primary: str, alternate: str | None) -> tuple:
    """The team's primary color, lightened just enough to be readable -- unless that takes
    more than a 25% mix with white (navy washes out to gray, e.g. Michigan's #00274c), in which
    case a non-neutral alternate color is used if it gets there with less lightening
    (Michigan's maize). White/black/gray alternates are never used: they don't read as the team."""
    bg = _hex_to_rgb(CARD_BG)
    p, p_mix = _lighten_until_readable(_hex_to_rgb(primary), bg)
    if p_mix <= 0.25 or not alternate or _is_neutral(_hex_to_rgb(alternate)):
        return p
    a, a_mix = _lighten_until_readable(_hex_to_rgb(alternate), bg)
    return a if a_mix < p_mix else p


def load_team_themes() -> list[dict]:
    if not TEAM_COLORS_PATH.exists():
        return []
    themes = []
    for school, c in json.loads(TEAM_COLORS_PATH.read_text()).items():
        if school in EXCLUDED_THEME_TEAMS or not c.get("color"):
            continue
        accent = _readable_accent(c["color"], c.get("alternate_color"))
        themes.append({
            "school": school,
            "accent": "#%02x%02x%02x" % accent,
            "accentBg": "rgba(%d,%d,%d,0.14)" % accent,
            # The stripe uses the teams' exact colors -- it's decorative, carries no text.
            "stripe1": c["color"],
            "stripe2": c.get("alternate_color") or c["color"],
        })
    return sorted(themes, key=lambda t: t["school"])


def fetch_upcoming(conn) -> list[dict]:
    rows = conn.execute("""
        SELECT p.game_id, p.year, p.week, p.season_type, p.start_date, p.home_team, p.away_team,
               p.predicted_margin, p.win_prob_home, p.market_spread, p.pick_team,
               p.edge, p.confidence_tier, p.highlights_json, p.tldr, p.bullets_json,
               p.model_breakdown_json, p.cover_probability, p.kelly_fraction,
               p.moneyline_pick, p.moneyline_win_prob, p.moneyline_confidence_tier,
               p.spread_price, p.spread_price_source, p.spread_price_book_count,
               p.min_current_season_games, p.low_sample_team, p.low_sample_team_games,
               g.home_conference, g.away_conference
        FROM predictions p
        JOIN games g ON p.game_id = g.id
        WHERE g.home_points IS NULL
        ORDER BY p.start_date
    """).fetchall()
    cols = ["game_id", "year", "week", "season_type", "start_date", "home_team", "away_team",
            "predicted_margin", "win_prob_home", "market_spread", "pick_team",
            "edge", "confidence_tier", "highlights_json", "tldr", "bullets_json",
            "model_breakdown_json", "cover_probability", "kelly_fraction",
            "moneyline_pick", "moneyline_win_prob", "moneyline_confidence_tier",
            "spread_price", "spread_price_source", "spread_price_book_count",
            "min_current_season_games", "low_sample_team", "low_sample_team_games",
            "home_conference", "away_conference"]
    return _with_game_types(conn, [dict(zip(cols, r)) for r in rows])


def fetch_results(conn) -> list[dict]:
    rows = conn.execute("""
        SELECT game_id, year, week, season_type, start_date, home_team, away_team, predicted_margin,
               win_prob_home, market_spread, actual_margin, home_points, away_points, pick_team,
               edge, confidence_tier, highlights_json, tldr, bullets_json,
               ats_pick_won_straight_up, pick_covered, model_breakdown_json, cover_probability, kelly_fraction,
               moneyline_pick, moneyline_win_prob, moneyline_confidence_tier, moneyline_pick_won,
               spread_price, spread_price_source, spread_price_book_count, min_current_season_games,
               low_sample_team, low_sample_team_games
        FROM prediction_results ORDER BY start_date DESC
    """).fetchall()
    cols = ["game_id", "year", "week", "season_type", "start_date", "home_team", "away_team", "predicted_margin",
            "win_prob_home", "market_spread", "actual_margin", "home_points", "away_points", "pick_team",
            "edge", "confidence_tier", "highlights_json", "tldr", "bullets_json",
            "ats_pick_won_straight_up", "pick_covered", "model_breakdown_json", "cover_probability", "kelly_fraction",
            "moneyline_pick", "moneyline_win_prob", "moneyline_confidence_tier", "moneyline_pick_won",
            "spread_price", "spread_price_source", "spread_price_book_count", "min_current_season_games",
            "low_sample_team", "low_sample_team_games"]
    return _with_game_types(conn, [dict(zip(cols, r)) for r in rows])


def fetch_game_types(conn) -> dict:
    """{game_id: game_type} for every predicted game, from CFBD's own `notes` (see
    src/game_type.py). Label only -- nothing here changes a pick."""
    rows = conn.execute("""
        SELECT g.id, g.season_type, g.raw_json, g.home_team, g.away_team
        FROM games g WHERE g.id IN (SELECT game_id FROM predictions)
    """).fetchall()
    return {gid: classify(st, notes_from_raw(raw), home, away) for gid, st, raw, home, away in rows}


def _with_game_types(conn, rows: list[dict]) -> list[dict]:
    types = fetch_game_types(conn)
    for r in rows:
        r["game_type"] = types.get(r["game_id"], "regular")
    return rows


def period_for(row: dict, cutoffs: dict) -> tuple:
    """Site grouping key for one game: its display week, or its own group for conference
    championships, Army-Navy, bowls and the playoff (see src.game_type.period_key)."""
    dw = display_week_for(row["year"], row["week"], row["start_date"], cutoffs)
    return period_key(row["year"], dw, row.get("game_type", "regular"))


def fetch_ap_rankings(conn) -> dict:
    """{chrono_key: {team: rank}}, one entry per AP poll pulled. _ranked_name looks up the
    most recent poll at or before this game's own week, so ranks carry forward until a
    fresher poll is pulled, rather than flickering to unranked every week a new poll hasn't
    landed yet (CFBD itself often lags a few days behind the real Sunday release, and
    results_refresh.yml only checks for a new poll a few times a week -- this is expected,
    not a bug to work around upstream, so the display layer carries forward instead).
    Carry-forward is per POLL, not per team: a team missing from that poll is unranked
    (an earlier per-team version kept Virginia at No. 25 for weeks after it dropped out).
    chrono_key orders regular season before postseason within a year (season_type alone
    doesn't sort correctly against week -- postseason week 1 is chronologically AFTER every
    regular week, not before regular week 2)."""
    rows = conn.execute("SELECT year, week, season_type, team, rank FROM ap_rankings").fetchall()
    polls = defaultdict(dict)
    for year, week, season_type, team, rank in rows:
        chrono = (year, 0 if season_type == "regular" else 1, week)
        polls[chrono][team] = rank
    return dict(sorted(polls.items()))


def _ranked_name(team: str, year, week, season_type, rankings: dict) -> str:
    chrono = (year, 0 if season_type == "regular" else 1, week)
    poll = None
    for c, teams in rankings.items():
        if c <= chrono:
            poll = teams
        else:
            break
    rank = poll.get(team) if poll else None
    return f"No. {rank} {team}" if rank else team


def _week_zero_cutoff(dates: list[str]) -> str | None:
    """CFBD bundles a small slate of early season-opener games (what broadcasters/fans
    already call 'Week 0') into the same week=1 as the following week's main slate --
    confirmed 2026-09-02: week 1 spans Aug 29 - Sep 7, but games only actually happen on
    Aug 29-30 and Sep 3-7, a clean 3-day gap in between. Finds that gap generically (the
    largest gap between distinct game dates) rather than hardcoding a calendar date, so it
    still works correctly in a season where the split falls on a different date. Returns
    the first date that should stay in week 1, or None if week 1 has no real gap to split."""
    if len(dates) < 2:
        return None
    parsed = sorted(date.fromisoformat(d) for d in set(dates))
    gaps = [(parsed[i + 1] - parsed[i]).days for i in range(len(parsed) - 1)]
    max_gap = max(gaps)
    if max_gap < 2:
        return None
    return parsed[gaps.index(max_gap) + 1].isoformat()


def compute_week0_cutoffs(conn) -> dict:
    """{year: cutoff_date | None}, see _week_zero_cutoff -- computed once and shared by
    fetch_weekly_performance (aggregation) and group_results_by_week (per-game display_week
    for the Past Picks tab), so both agree on which games count as "week 0" vs "week 1".
    The week-0/week-1 gap only shows up once you look at the WHOLE week-1 span, not just
    completed games -- early in the season prediction_results (completed only) might only
    contain the small week-0 slate so far, with no visible gap yet. Pull all week=1 dates
    from `predictions` (upcoming + completed) instead, purely to find the split point."""
    week1_dates_by_year = defaultdict(list)
    for year, week, d in conn.execute("SELECT year, week, DATE(start_date) FROM predictions WHERE week = 1 AND season_type = 'regular'"):
        week1_dates_by_year[year].append(d)
    return {year: _week_zero_cutoff(dates) for year, dates in week1_dates_by_year.items()}


def display_week_for(year: int, week: int, start_date: str, cutoffs: dict) -> int:
    d = start_date[:10]
    if week == 1 and cutoffs.get(year) and d < cutoffs[year]:
        return 0
    return week


def fetch_weekly_performance(conn, cutoffs: dict) -> list[dict]:
    """One row per (year, display_week) with that week's moneyline record, ATS record,
    and a same-week 'always take the market favorite' straight-up baseline -- lets the
    season-long summary tiles be checked against week-by-week form, and the model's own
    moneyline record against a trivial baseline that needs no model at all, instead of
    only a single cumulative number. display_week splits CFBD's week=1 into a true week 0
    (see _week_zero_cutoff) when that week actually bundles two slates."""
    rows = conn.execute("""
        SELECT pr.game_id, pr.year, pr.week, DATE(pr.start_date), pr.home_team, pr.away_team, pr.market_spread,
               pr.actual_winner, pr.moneyline_pick_won, pr.pick_covered, pr.pick_team, pr.actual_margin,
               ABS(pr.predicted_margin - pr.actual_margin) AS margin_error,
               pr.win_prob_home, pr.home_points, pr.away_points, po.home_prob
        FROM prediction_results pr
        LEFT JOIN polymarket_odds po ON po.game_id = pr.game_id
    """).fetchall()

    buckets = defaultdict(lambda: {"n": 0, "ml_wins": 0, "ml_decided": 0, "ats_wins": 0,
                                    "ats_losses": 0, "ats_pushes": 0, "fav_wins": 0, "fav_decided": 0,
                                    "margin_errors": [], "market_margin_errors": [],
                                    "model_briers": [], "poly_briers": []})
    game_types = fetch_game_types(conn)
    for (game_id, year, week, d, home, away, spread, winner, ml_won, covered, pick_team, actual_margin,
         margin_err, win_prob_home, home_points, away_points, poly_home_prob) in rows:
        display_week = display_week_for(year, week, d, cutoffs)
        b = buckets[period_key(year, display_week, game_types.get(game_id, "regular"))]
        b["n"] += 1
        if ml_won is not None:
            b["ml_decided"] += 1
            b["ml_wins"] += ml_won
        if covered == 1:
            b["ats_wins"] += 1
        elif covered == 0:
            b["ats_losses"] += 1
        elif covered is None and pick_team is not None:
            b["ats_pushes"] += 1
        if spread is not None and spread != 0:
            favorite = home if spread < 0 else away
            b["fav_decided"] += 1
            b["fav_wins"] += int(winner == favorite)
        if margin_err is not None:
            b["margin_errors"].append(margin_err)
        # Market's own implied margin is -market_spread (home-signed, same convention as
        # predicted_margin) -- its error against the actual result is the same "how far off
        # was this number" measure as the model's own margin_error, just for Vegas's number
        # instead of ours. Lets the site show whether the model is closing the gap on the
        # market's own accuracy over time, week by week (see render_margin_accuracy_chart).
        if spread is not None and actual_margin is not None:
            b["market_margin_errors"].append(abs(-spread - actual_margin))
        # Brier score: squared error between a pre-game win probability and the actual
        # binary outcome (1=home won, 0=away won) -- the standard proper scoring rule for
        # comparing two probabilistic predictions, same "lower is better" spirit as margin
        # error but for win probability instead of point margin. Post-hoc only: both
        # probabilities were fixed before the game, this just grades them against it.
        # Only counted when Polymarket ALSO had a number for this game, so both averages
        # are computed over the exact same games -- otherwise a week where Polymarket
        # covered only the marquee matchups would compare an apples-to-oranges game set.
        if (home_points is not None and away_points is not None
                and win_prob_home is not None and poly_home_prob is not None):
            actual_home_win = 1.0 if home_points > away_points else 0.0
            b["model_briers"].append((win_prob_home - actual_home_win) ** 2)
            b["poly_briers"].append((poly_home_prob - actual_home_win) ** 2)

    result = []
    for key, b in buckets.items():
        year, week = key[0], key[2]
        avg_err = sum(b["margin_errors"]) / len(b["margin_errors"]) if b["margin_errors"] else None
        market_avg_err = (sum(b["market_margin_errors"]) / len(b["market_margin_errors"])
                           if b["market_margin_errors"] else None)
        model_brier = sum(b["model_briers"]) / len(b["model_briers"]) if b["model_briers"] else None
        poly_brier = sum(b["poly_briers"]) / len(b["poly_briers"]) if b["poly_briers"] else None
        result.append({"period": key, "label": period_label(key), "year": year, "week": week, "n": b["n"], "ml_wins": b["ml_wins"],
                        "ml_decided": b["ml_decided"], "ats_wins": b["ats_wins"], "ats_losses": b["ats_losses"],
                        "ats_pushes": b["ats_pushes"], "fav_wins": b["fav_wins"], "fav_decided": b["fav_decided"],
                        "avg_err": avg_err, "market_avg_err": market_avg_err,
                        "model_brier": model_brier, "poly_brier": poly_brier,
                        "poly_n": len(b["poly_briers"])})
    result.sort(key=lambda r: r["period"], reverse=True)
    return result


def fetch_conference_performance(conn) -> list[dict]:
    """Moneyline and spread records per conference. A game counts once for EACH distinct
    conference involved (Big Ten vs SEC counts toward both; a conference game counts once),
    so the rows don't sum to the overall record. Pushes counted the same way as
    fetch_weekly_performance: no cover result but a spread pick was made."""
    rows = conn.execute("""
        SELECT pr.moneyline_pick_won, pr.pick_covered, pr.pick_team, g.home_conference, g.away_conference
        FROM prediction_results pr JOIN games g ON g.id = pr.game_id
    """).fetchall()
    buckets = defaultdict(lambda: {"n": 0, "ml_wins": 0, "ml_decided": 0,
                                    "ats_wins": 0, "ats_losses": 0, "ats_pushes": 0})
    for ml_won, covered, pick_team, home_conf, away_conf in rows:
        for conf in {c for c in (home_conf, away_conf) if c}:
            b = buckets[conf]
            b["n"] += 1
            if ml_won is not None:
                b["ml_decided"] += 1
                b["ml_wins"] += ml_won
            if covered == 1:
                b["ats_wins"] += 1
            elif covered == 0:
                b["ats_losses"] += 1
            elif pick_team is not None:
                b["ats_pushes"] += 1
    result = [{"conference": conf, **b} for conf, b in buckets.items()]
    result.sort(key=lambda r: (-r["n"], r["conference"]))
    return result


def fetch_game_type_performance(conn) -> list[dict]:
    """Moneyline and spread records per game type (regular season, conference championships,
    Army-Navy, bowls, playoff). Each game counts once, so rows add up to the overall record.
    Same push rule as fetch_conference_performance."""
    rows = conn.execute("""
        SELECT game_id, moneyline_pick_won, pick_covered, pick_team FROM prediction_results
    """).fetchall()
    game_types = fetch_game_types(conn)
    buckets = defaultdict(lambda: {"n": 0, "ml_wins": 0, "ml_decided": 0,
                                    "ats_wins": 0, "ats_losses": 0, "ats_pushes": 0})
    for game_id, ml_won, covered, pick_team in rows:
        b = buckets[game_types.get(game_id, "regular")]
        b["n"] += 1
        if ml_won is not None:
            b["ml_decided"] += 1
            b["ml_wins"] += ml_won
        if covered == 1:
            b["ats_wins"] += 1
        elif covered == 0:
            b["ats_losses"] += 1
        elif pick_team is not None:
            b["ats_pushes"] += 1
    return [{"conference": GAME_TYPE_LABELS[t], **buckets[t]} for t in GAME_TYPE_ORDER if t in buckets]


def compute_current_bankroll(conn) -> float:
    """Chronological paper-bankroll replay: starts at STARTING_BANKROLL and compounds through
    every settled (non-push) pick whose game kicked off at or after BANKROLL_RESTART_UTC, in
    date order. Each bet is sized with src.bet_sizing (calibrated cover probability, 25% Kelly,
    capped, no bet below break-even) from that pick's own edge and spread_price (real per-book
    price when it had one, else the standing -110 assumption), and pays out at that same price.
    The bankroll restarted at $500 on 2026-09-19 when this sizing replaced the original one;
    picks before the restart keep their stored values but don't count toward it. Upcoming picks
    size their recommended wager off this running total."""
    rows = conn.execute("""
        SELECT edge, pick_covered, spread_price, market_spread FROM prediction_results
        WHERE edge IS NOT NULL AND pick_covered IS NOT NULL AND start_date >= ?
        ORDER BY start_date ASC
    """, (BANKROLL_RESTART_UTC,)).fetchall()
    bankroll = STARTING_BANKROLL
    for edge, covered, spread_price, market_spread in rows:
        price = spread_price if spread_price is not None else ASSUMED_SPREAD_ODDS_AMERICAN
        _, fraction = size_bet(edge, price, market_spread)
        wager = bankroll * fraction
        bankroll += wager * _net_decimal_odds(price) if covered else -wager
    return bankroll


def fetch_summary(conn) -> dict:
    row = conn.execute("""
        SELECT COUNT(*),
               SUM(CASE WHEN moneyline_pick_won = 1 THEN 1 ELSE 0 END),
               SUM(CASE WHEN moneyline_pick IS NOT NULL THEN 1 ELSE 0 END),
               SUM(CASE WHEN pick_covered = 1 THEN 1 ELSE 0 END),
               SUM(CASE WHEN pick_covered = 0 THEN 1 ELSE 0 END),
               SUM(CASE WHEN pick_covered IS NULL AND pick_team IS NOT NULL THEN 1 ELSE 0 END),
               AVG(ABS(predicted_margin - actual_margin))
        FROM prediction_results
    """).fetchone()
    n, ml_wins, ml_decided, ats_wins, ats_losses, ats_pushes, avg_err = row
    ml_decided = ml_decided or 0
    return {
        "n": n or 0, "ml_wins": ml_wins or 0, "ml_losses": ml_decided - (ml_wins or 0), "ml_decided": ml_decided,
        "ats_wins": ats_wins or 0, "ats_losses": ats_losses or 0, "ats_pushes": ats_pushes or 0,
        "avg_err": avg_err,
    }


def fmt_kickoff(iso_str: str) -> str:
    dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00")).astimezone(EASTERN)
    return dt.strftime(f"%a %b %-d, %-I:%M %p {dt.tzname()}")


def tier_badge(tier: str | None, low_data: bool = False) -> str:
    if not tier:
        return ""
    if tier == "nobet":
        return '<span class="tier tier-nobet">NO BET</span>'
    if tier == "nobet-breakeven":
        return '<span class="tier tier-nobet-breakeven">NO BET</span>'
    # A dagger, not an asterisk -- the price line already uses * for a different footnote
    # (assumed vs. measured spread price); reusing the same mark for two different caveats
    # on one card would make it ambiguous which one applies.
    mark = "&dagger;" if low_data else ""
    return f'<span class="tier tier-{tier}">{tier.upper()} Confidence{mark}</span>'


def render_model_breakdown(breakdown_json: str | None) -> str:
    if not breakdown_json:
        return ""
    breakdown = json.loads(breakdown_json)
    rows_html = "".join(
        f'<div class="model-row"><span class="model-name">{MODEL_LABELS.get(name, name)}</span>'
        f'<span class="model-prob">{prob:.0%}</span></div>'
        for name, prob in breakdown.items()
    )
    return (
        '<details class="model-breakdown"><summary>Per-model breakdown (home win probability)</summary>'
        f'{rows_html}</details>'
    )


def render_wager_line(p: dict, bankroll: float | None) -> str:
    if bankroll is None or p.get("cover_probability") is None:
        return ""
    fraction = p.get("kelly_fraction") or 0.0
    if fraction <= 0:
        if is_blowout_underdog_pick(p.get("edge"), p.get("market_spread")):
            reason = BLOWOUT_NO_BET_REASON.format(spread=p["market_spread"])
            return f'<div class="wager-line">No bet &middot; {reason}</div>'
        price = p.get("spread_price") if p.get("spread_price") is not None else ASSUMED_SPREAD_ODDS_AMERICAN
        return (
            f'<div class="wager-line">No bet &middot; cover probability {p["cover_probability"]:.0%} '
            f'doesn&rsquo;t clear the {break_even(price):.1%} break-even at this price</div>'
        )
    wager = bankroll * fraction
    return (
        f'<div class="wager-line">Recommended wager: <strong>${wager:.2f}</strong> '
        f'({fraction:.1%} of ${bankroll:.2f} paper bankroll, 25% Kelly capped at {MAX_BET_FRACTION:.0%}) '
        f'&middot; cover probability {p["cover_probability"]:.0%}</div>'
    )


def render_pick_card(p: dict, result: dict | None = None, bankroll: float | None = None,
                      rankings: dict | None = None) -> str:
    highlights = json.loads(p["highlights_json"]) if p.get("highlights_json") else []
    bullets = json.loads(p["bullets_json"]) if p.get("bullets_json") else []
    tldr = p.get("tldr")

    market_line = "no line"
    if p["market_spread"] is not None:
        fav = p["home_team"] if p["market_spread"] < 0 else p["away_team"]
        market_line = f"{fav} by {abs(p['market_spread']):.1f}"

    low_data = (p.get("min_current_season_games") is not None
                and p["min_current_season_games"] < FULL_SEASON_WINDOW)

    ml_html = ""
    if p.get("moneyline_pick"):
        ml_html = (
            f'<div class="pick-line">Moneyline pick: <strong>{p["moneyline_pick"]}</strong> '
            f'({p["moneyline_win_prob"]:.0%} win prob) '
            f'{tier_badge(p["moneyline_confidence_tier"], low_data)}</div>'
        )
    pick_html = ""
    if p.get("pick_team"):
        # The pick's own spread, signed from ITS perspective (not always the home-signed
        # market_spread) -- e.g. the underdog pick shows a positive number (points received),
        # the favorite pick shows negative (points given). Odds shown are the real per-book
        # median price when a recent live_odds pull has one; otherwise the standing -110
        # assumption, marked with a footnote asterisk so it's clear which one it is.
        pick_spread_html = ""
        if p["market_spread"] is not None:
            pick_spread = p["market_spread"] if p["pick_team"] == p["home_team"] else -p["market_spread"]
            price = p.get("spread_price") if p.get("spread_price") is not None else ASSUMED_SPREAD_ODDS_AMERICAN
            is_measured = p.get("spread_price_source") == "measured"
            price_label = f"{price}" + ("" if is_measured else "*")
            pick_spread_html = f' {pick_spread:+.1f} <span class="odds">({price_label})</span>'
        # A red "NO BET" badge, not the usual confidence tier, on a pick flagged no-bet for the
        # blowout rule -- showing "HIGH Confidence" right above a line explaining the pick is
        # staked at zero reads as a direct contradiction (see src.bet_sizing's module docstring
        # for why this pattern is currently disabled). It's also a clearer eye-catcher than the
        # wager line's prose alone for someone scanning the card quickly.
        # Same idea in gray for a pick staked at zero because its calibrated cover probability
        # doesn't clear break-even (every LOW pick, and MEDIUM picks under ~5 points at -110):
        # the edge tiers predate bet sizing and don't line up with it. Only where the wager
        # line is shown (upcoming cards) -- past cards keep their tier as shown pre-kickoff.
        # Red stays reserved for the blowout rule's override, also upcoming cards only.
        spread_tier = p["confidence_tier"]
        if result is None and is_blowout_underdog_pick(p.get("edge"), p.get("market_spread")):
            spread_tier = "nobet"
        elif (bankroll is not None and p.get("cover_probability") is not None
              and not (p.get("kelly_fraction") or 0.0) > 0):
            spread_tier = "nobet-breakeven"
        pick_html = (
            f'<div class="pick-line">Spread pick: <strong>{p["pick_team"]}{pick_spread_html}</strong> '
            f'{tier_badge(spread_tier, low_data)}</div>'
        )
    wager_html = render_wager_line(p, bankroll)
    model_breakdown_html = render_model_breakdown(p.get("model_breakdown_json"))

    # Dedicated, always-current callout -- deliberately NOT folded into the bullets/tldr text,
    # since those are only regenerated when a game is re-predicted and can go stale (bullets_json
    # takes precedence over highlights_json below once written). This ties directly to the edge,
    # same reasoning as scripts/predict_games.py's version of this sentence.
    low_sample_html = ""
    if (p.get("low_sample_team") and p.get("low_sample_team_games") is not None
            and p["low_sample_team_games"] < LOW_SAMPLE_GAME_THRESHOLD and p.get("edge") is not None):
        low_sample_html = (
            f'<div class="callout">{p["low_sample_team"]} has only {p["low_sample_team_games"]:.0f} '
            f'tracked games in our database (a recent FBS entrant, or a rarely-tracked crossover '
            f'opponent -- our data only covers games involving an FBS team) -- its recent-form stats '
            f'are a small, possibly unrepresentative sample, likely contributing to the '
            f'{abs(p["edge"]):.1f}-point gap between the model\'s margin and the market\'s line.</div>'
        )

    body_bullets = bullets or highlights
    bullets_html = "".join(f"<li>{b}</li>" for b in body_bullets)

    result_html = ""
    if result:
        ml_result = {1: "correct", 0: "incorrect"}.get(result["moneyline_pick_won"], "n/a")
        cover = {1: "covered", 0: "did not cover", None: "push"}[result["pick_covered"]]
        result_html = (
            f'<div class="result-line">Final: {result["home_team"]} {result["home_points"]:.0f} - '
            f'{result["away_points"]:.0f} {result["away_team"]} &mdash; moneyline pick was {ml_result}, '
            f'spread pick {cover} the spread</div>'
        )

    rankings = rankings or {}
    week_key = (p["year"], p["week"], p["season_type"])
    away_display = _ranked_name(p["away_team"], *week_key, rankings)
    home_display = _ranked_name(p["home_team"], *week_key, rankings)
    is_ranked_matchup = away_display != p["away_team"] or home_display != p["home_team"]

    # Team/conference/Top-25 filter hooks -- only meaningful (and only present) on upcoming
    # picks; fetch_results doesn't join in conference, so these are quietly absent on result
    # cards, which is fine since the filter only ever queries within #upcoming-list.
    filter_attrs = ""
    if p.get("home_conference") is not None or p.get("away_conference") is not None:
        teams_val = f'{_esc_attr(p["home_team"])}|{_esc_attr(p["away_team"])}'
        confs_val = f'{_esc_attr(p.get("home_conference"))}|{_esc_attr(p.get("away_conference"))}'
        filter_attrs = f' data-teams="{teams_val}" data-confs="{confs_val}" data-ranked="{1 if is_ranked_matchup else 0}"'

    return f"""
    <div class="card"{filter_attrs}>
      <div class="matchup">{away_display} @ {home_display}</div>
      <div class="kickoff">{fmt_kickoff(p["start_date"])}</div>
      <div class="prediction-line">Model: {p["home_team"]} by {p["predicted_margin"]:+.1f} ({p["win_prob_home"]:.0%} win prob) &middot; Market: {market_line}</div>
      {ml_html}
      {pick_html}
      {low_sample_html}
      {wager_html}
      {f'<div class="tldr">{tldr}</div>' if tldr else ""}
      <ul class="bullets">{bullets_html}</ul>
      {model_breakdown_html}
      {result_html}
    </div>"""


def _esc_attr(s: str | None) -> str:
    return (s or "").replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


def render_stat_tile(label: str, value: str, marker: str = "") -> str:
    marker_html = f'<sup class="stat-marker">{marker}</sup>' if marker else ""
    return f'<div class="stat-tile"><div class="stat-value">{value}{marker_html}</div><div class="stat-label">{label}</div></div>'


def _week_label(w: dict) -> str:
    """Includes the year, e.g. "2026 Week 13" or "2026 Conference Championships"."""
    return w["label"]


def render_weekly_table(weekly: list[dict]) -> str:
    """Week-by-week moneyline and spread records, side by side -- kept to just these two
    columns for now (games/favorite-baseline/avg-error dropped from the table itself,
    though favorite-baseline and avg-error are still tracked in their own Weekly Trends
    charts below) so the table reads as a quick per-week scoreboard, not a data dump."""
    if not weekly:
        return '<p class="empty">No completed weeks tracked yet.</p>'
    rows_html = ""
    for w in weekly:
        ml_pct = f"{w['ml_wins']}-{w['ml_decided'] - w['ml_wins']} ({w['ml_wins']/w['ml_decided']:.0%})" if w["ml_decided"] else "n/a"
        ats_pct = f"{w['ats_wins']}-{w['ats_losses']}-{w['ats_pushes']}"
        rows_html += (
            f"<tr><td>{_week_label(w)}</td>"
            f"<td>{ml_pct}</td><td>{ats_pct}</td></tr>"
        )
    return f"""<div class="table-wrap"><table class="weekly-table">
      <thead><tr><th>Week</th><th>Moneyline</th><th>Spread</th></tr></thead>
      <tbody>{rows_html}</tbody>
    </table></div>"""


def render_conference_table(conf_rows: list[dict], first_header: str = "Conference") -> str:
    """Same moneyline/spread scoreboard as render_weekly_table, one row per conference."""
    if not conf_rows:
        return '<p class="empty">No completed games tracked yet.</p>'
    rows_html = ""
    for c in conf_rows:
        ml = (f"{c['ml_wins']}-{c['ml_decided'] - c['ml_wins']} "
              f"<span class=\"pct\">({c['ml_wins']/c['ml_decided']:.0%})</span>"
              if c["ml_decided"] else "n/a")
        ats_decided = c["ats_wins"] + c["ats_losses"]
        ats = f"{c['ats_wins']}-{c['ats_losses']}-{c['ats_pushes']}"
        if ats_decided:
            ats += f" <span class=\"pct\">({c['ats_wins']/ats_decided:.0%})</span>"
        rows_html += (f"<tr><td>{c['conference']}</td><td>{c['n']}</td>"
                      f"<td>{ml}</td><td>{ats}</td></tr>")
    return f"""<div class="table-wrap"><table class="weekly-table conf-table">
      <thead><tr><th>{first_header}</th><th>Games</th><th>Moneyline</th><th>Spread</th></tr></thead>
      <tbody>{rows_html}</tbody>
    </table></div>"""


BAR_TRACK_HEIGHT_PX = 120  # matches .bar-track { height: 120px } below
BASELINE_LABEL_BASE_OFFSET_PX = 7  # ~0.75em at the label's own 0.6rem font-size
# How far (in px) render_bar_value's own label extends from the bar's pct line -- the
# baseline label needs at least this much clearance from that line to never collide with it.
VALUE_LABEL_CLEARANCE_PX = 22


def _baseline_label_style(pct: float, fav_pct: float) -> str:
    """Positions a favorite-baseline % label above or below its own marker line, far
    enough to clear this bar's OWN value label (render_bar_value, anchored at the pct
    line) even when pct and fav_pct are close together. A fixed em-offset only works when
    the two lines are far apart -- e.g. 82% vs a 75% baseline are just 7 points (8.4px on
    the 120px track) apart, well inside the ~20px zone the value label actually occupies,
    so a static offset collided regardless of which side it was placed on. This scales the
    offset up dynamically (in real pixel terms against the track's fixed height) whenever
    the two lines are close, rather than a one-size-fits-all constant."""
    gap_px = abs(pct - fav_pct) * BAR_TRACK_HEIGHT_PX
    offset_px = max(BASELINE_LABEL_BASE_OFFSET_PX, VALUE_LABEL_CLEARANCE_PX - gap_px)
    side = "top" if fav_pct >= pct else "bottom"
    return f"{side}: -{offset_px:.0f}px;"


def render_bar_value(pct: float, min_pct_for_inside: float = 0.15) -> str:
    """The bar's own %-value label, shared by every weekly bar chart. Sits just inside the
    top of the bar (dark text directly on the bar's own green/red fill) when there's enough
    height for it to read cleanly -- floats just above a very short bar instead, where
    "inside" would look cramped. Anchored the same way as any other track-relative marker
    (bottom:{pct}%), never a fixed spot at the top of the whole column regardless of height.
    Placing it inside the bar (rather than floating above it) is what actually fixes bar
    values colliding with a reference/baseline line drawn near the same height -- floating
    labels compete for the same space above the bar; a label inside the bar's own colored
    area never can, regardless of where any line on the chart happens to sit."""
    variant = "bar-value-inside" if pct >= min_pct_for_inside else "bar-value-above"
    return f'<div class="bar-value {variant}" style="bottom: {pct * 100:.1f}%">{pct:.0%}</div>'


def render_weekly_win_pct_chart(weekly: list[dict]) -> str:
    """Moneyline win% per week as a simple CSS bar chart -- oldest week first (left to
    right) so it reads as a trend, opposite of the table's newest-first order. Bar height
    is win% of vertical space. No plain 50% coin-flip line here on purpose -- it's not the
    meaningful threshold for straight-up picks (even blindly picking the favorite clears
    50% easily, our own favorite-baseline data shows 75%), so a bare 50% line next to the
    baseline marker was redundant and confusing. The favorite-baseline marker on each bar
    is the real comparison: a bar that doesn't clear its OWN week's baseline is a genuine
    red flag, not just a bad week."""
    decided = [w for w in weekly if w["ml_decided"]]
    if not decided:
        return '<p class="empty">No completed weeks tracked yet.</p>'
    bars_html = ""
    for w in reversed(decided):  # weekly is newest-first; chart wants oldest-first
        pct = w["ml_wins"] / w["ml_decided"]
        css_class = "above" if pct >= 0.5 else "below"
        baseline_html = ""
        if w["fav_decided"]:
            fav_pct = w["fav_wins"] / w["fav_decided"]
            baseline_html = (
                f'<div class="baseline-marker" style="bottom: {fav_pct * 100:.1f}%" '
                f'title="Favorite baseline: {fav_pct:.0%}">'
                f'<span class="baseline-label" style="{_baseline_label_style(pct, fav_pct)}">'
                f'{fav_pct:.0%}</span></div>'
            )
        bars_html += (
            '<div class="bar-col">'
            f'<div class="bar-track">{render_bar_value(pct)}<div class="bar-fill {css_class}" style="height: {pct * 100:.1f}%"></div>'
            f'{baseline_html}</div>'
            f'<div class="bar-label">{_week_label(w)}</div>'
            "</div>"
        )
    return (f'<div class="bar-chart">{bars_html}</div>'
            '<div class="bar-legend"><span class="legend-swatch legend-model"></span>Model moneyline win%'
            '<span class="legend-swatch legend-baseline"></span>Favorite baseline (same week)</div>')


def render_ats_win_pct_chart(weekly: list[dict]) -> str:
    """Against-the-spread win% per week -- same bar-chart shape as the moneyline chart,
    but keeps a reference line at ATS_BREAKEVEN (52.4%), unlike the moneyline chart's
    dropped 50% line: this one is a real wagering threshold (the actual break-even rate
    against standard -110 vig), not a redundant coin-flip marker, so it earns its place.
    Styled as a dashed neutral line (not the solid amber "baseline strategy" color) to keep
    the visual language consistent: dashed = a threshold to clear, solid amber = a real
    competing strategy's own results (used on the moneyline chart)."""
    decided = [w for w in weekly if (w["ats_wins"] + w["ats_losses"])]
    if not decided:
        return '<p class="empty">No completed weeks tracked yet.</p>'
    bars_html = ""
    for w in reversed(decided):
        n = w["ats_wins"] + w["ats_losses"]
        pct = w["ats_wins"] / n
        css_class = "above" if pct >= ATS_BREAKEVEN else "below"
        bars_html += (
            '<div class="bar-col">'
            f'<div class="bar-track">{render_bar_value(pct)}<div class="bar-fill {css_class}" style="height: {pct * 100:.1f}%"></div>'
            f'<div class="ref-line-marker" style="bottom: {ATS_BREAKEVEN * 100:.1f}%"></div></div>'
            f'<div class="bar-label">{_week_label(w)}</div>'
            "</div>"
        )
    # The threshold's own text label is a fixed corner annotation, deliberately NOT tied to
    # any bar's height -- a per-bar label at the line's exact position collided with that
    # bar's own value label whenever a week's result happened to land close to the
    # threshold (a common, not edge-case, scenario -- results cluster near breakeven).
    return (f'<div class="bar-chart"><div class="ref-line-corner-label">Breakeven {ATS_BREAKEVEN:.1%}</div>{bars_html}</div>'
            f'<div class="bar-legend"><span class="legend-swatch legend-model"></span>ATS win% '
            f'<span class="legend-swatch legend-ref"></span>Breakeven at -110 ({ATS_BREAKEVEN:.1%})</div>')


def render_margin_accuracy_chart(weekly: list[dict]) -> str:
    """Model's avg margin error vs. the market's own avg margin error, per week -- paired
    bars on a shared points scale (lower is better for both). Unlike the win% charts there's
    no natural 0-100% cap, so each bar's height is relative to the largest error seen across
    all weeks shown, not a fixed scale. Same comparison as the 2025 holdout eval (regressor
    MAE 12.87 vs. the market's own 11.90, see scripts/train_model.py) -- not shown elsewhere
    on the live site itself, this is the first place that comparison is tracked in-season."""
    decided = [w for w in weekly if w["avg_err"] is not None or w["market_avg_err"] is not None]
    if not decided:
        return '<p class="empty">No completed weeks tracked yet.</p>'
    all_errs = [w["avg_err"] for w in decided if w["avg_err"] is not None]
    all_errs += [w["market_avg_err"] for w in decided if w["market_avg_err"] is not None]
    max_err = max(all_errs) if all_errs else 1
    bars_html = ""
    for w in reversed(decided):
        model_err, market_err = w["avg_err"], w["market_avg_err"]
        model_pct = (model_err / max_err * 100) if model_err is not None else 0
        market_pct = (market_err / max_err * 100) if market_err is not None else 0
        model_label = f"{model_err:.1f}" if model_err is not None else "n/a"
        market_label = f"{market_err:.1f}" if market_err is not None else "n/a"
        bars_html += (
            '<div class="pair-col">'
            f'<div class="pair-values"><span class="pair-model-text">{model_label}</span> vs '
            f'<span class="pair-market-text">{market_label}</span></div>'
            '<div class="pair-tracks">'
            f'<div class="bar-track pair-track"><div class="bar-fill pair-model-fill" style="height: {model_pct:.1f}%"></div></div>'
            f'<div class="bar-track pair-track"><div class="bar-fill pair-market-fill" style="height: {market_pct:.1f}%"></div></div>'
            "</div>"
            f'<div class="bar-label">{_week_label(w)}</div>'
            "</div>"
        )
    return (f'<div class="bar-chart">{bars_html}</div>'
            '<div class="bar-legend"><span class="legend-swatch legend-model"></span>Model avg error (pts)'
            '<span class="legend-swatch legend-market-sw"></span>Market avg error (pts) &middot; lower is better</div>')


def render_polymarket_accuracy_chart(weekly: list[dict]) -> str:
    """Model's avg Brier score vs. Polymarket's avg Brier score on the SAME games, per
    week -- a post-game accuracy check only, not a live pick (see src/polymarket_client.py's
    docstring for that scope decision; this project's own spread/moneyline picks already
    cover the "generate an actionable pick" role). Brier score is the squared error between
    a pre-game win probability and the actual 0/1 outcome -- the standard proper scoring
    rule for comparing probabilistic predictions, same paired-bar shape as the margin
    accuracy chart above, just for win probability instead of point margin. Scale is fixed
    0-0.25 (a Brier score can't exceed 0.25 when both predictions sit on the same side of
    50%, which is true for essentially every graded game here), not relative to the week's
    own max like the margin chart -- keeps week-to-week bars comparable at a glance."""
    decided = [w for w in weekly if w.get("poly_n")]
    if not decided:
        return '<p class="empty">No Polymarket-matched completed games yet.</p>'
    max_brier = 0.25
    bars_html = ""
    for w in reversed(decided):
        model_b, poly_b = w["model_brier"], w["poly_brier"]
        model_pct = min(model_b / max_brier * 100, 100) if model_b is not None else 0
        poly_pct = min(poly_b / max_brier * 100, 100) if poly_b is not None else 0
        model_label = f"{model_b:.3f}" if model_b is not None else "n/a"
        poly_label = f"{poly_b:.3f}" if poly_b is not None else "n/a"
        bars_html += (
            '<div class="pair-col">'
            f'<div class="pair-values"><span class="pair-model-text">{model_label}</span> vs '
            f'<span class="pair-market-text">{poly_label}</span></div>'
            '<div class="pair-tracks">'
            f'<div class="bar-track pair-track"><div class="bar-fill pair-model-fill" style="height: {model_pct:.1f}%"></div></div>'
            f'<div class="bar-track pair-track"><div class="bar-fill pair-market-fill" style="height: {poly_pct:.1f}%"></div></div>'
            "</div>"
            f'<div class="bar-label">{_week_label(w)} ({w["poly_n"]})</div>'
            "</div>"
        )
    return (f'<div class="bar-chart">{bars_html}</div>'
            '<div class="bar-legend"><span class="legend-swatch legend-model"></span>Model Brier score'
            '<span class="legend-swatch legend-market-sw"></span>Polymarket Brier score &middot; lower is better</div>')


def group_games_by_week(games: list[dict], cutoffs: dict, newest_first: bool) -> list[tuple]:
    """Buckets a list of game/pick dicts (each game keeps its existing relative order
    within its group) into (year, display_week) groups -- shared by both the Past Picks
    tab (newest week first) and the upcoming list (nearest/current week first, so a
    bettor sees this week before next week's already-lined games). Mirrors
    fetch_weekly_performance's own bucketing (same cutoffs dict) so a per-week record
    shown anywhere else on the page always agrees with this grouping."""
    buckets = defaultdict(list)
    for r in games:
        buckets[period_for(r, cutoffs)].append(r)
    return sorted(buckets.items(), key=lambda kv: kv[0], reverse=newest_first)


def render_history_tab(results: list[dict], cutoffs: dict, weekly: list[dict], rankings: dict) -> str:
    """Past Picks tab: one collapsible <details> group per week (most recent open by
    default, older weeks collapsed) instead of one long flat list of every completed game
    -- history only grows from here, so this keeps the page from turning into an endless
    scroll once a few weeks have piled up. Each group's <summary> shows the same ML/ATS
    record as its row in the Weekly Performance table, so the record is visible without
    expanding the group at all."""
    if not results:
        return '<p class="empty">No completed games yet.</p>'
    weekly_by_key = {w["period"]: w for w in weekly}
    groups_html = ""
    for i, (key, games) in enumerate(group_games_by_week(results, cutoffs, newest_first=True)):
        w = weekly_by_key.get(key)
        record_html = ""
        if w:
            ml_pct = f"{w['ml_wins']}-{w['ml_decided'] - w['ml_wins']}" if w["ml_decided"] else "n/a"
            ats_pct = f"{w['ats_wins']}-{w['ats_losses']}-{w['ats_pushes']}"
            record_html = f'<span class="week-record">ML {ml_pct} &middot; ATS {ats_pct}</span>'
        cards_html = "".join(render_pick_card(g, result=g, rankings=rankings) for g in games)
        open_attr = " open" if i == 0 else ""
        groups_html += (
            f'<details class="week-group"{open_attr}>'
            f'<summary><span class="week-title">{period_label(key)}</span>{record_html}</summary>'
            f'<div class="week-cards">{cards_html}</div></details>'
        )
    return groups_html


def render_upcoming_tab(upcoming: list[dict], cutoffs: dict, bankroll: float | None, rankings: dict) -> str:
    """This week's games and any already-lined games from next week (CFBD posts lines
    before a week's own display-week boundary closes -- e.g. Tue/Wed games after a
    Sun/Mon slate) were previously one flat undifferentiated list. Same collapsible
    <details>-per-week treatment as render_history_tab, but nearest/current week first
    and open by default -- a bettor cares about this week before next week's games,
    the opposite priority from Past Picks looking backward at the most recent result."""
    if not upcoming:
        return '<p class="empty">No upcoming games with picks right now.</p>'
    groups_html = ""
    for i, (key, games) in enumerate(group_games_by_week(upcoming, cutoffs, newest_first=False)):
        n = len(games)
        record_html = f'<span class="week-record">{n} game{"s" if n != 1 else ""}</span>'
        cards_html = "".join(render_pick_card(g, bankroll=bankroll, rankings=rankings) for g in games)
        open_attr = " open" if i == 0 else ""
        groups_html += (
            f'<details class="week-group"{open_attr}>'
            f'<summary><span class="week-title">{period_label(key)}</span>{record_html}</summary>'
            f'<div class="week-cards">{cards_html}</div></details>'
        )
    return groups_html


def render_upcoming_filters(upcoming: list[dict]) -> str:
    """Team/conference dropdowns for narrowing 'Upcoming Picks' to one team or conference
    at a glance -- client-side only (options + data-teams/data-confs on each card, see
    render_pick_card), since there's no backend to query against on a static GitHub Pages
    site. Deliberately scoped to the upcoming-picks list only (#upcoming-list), not the
    stats/trends sections above it -- this is a "find this weekend's games" convenience,
    not a historical-performance filter."""
    teams = sorted({t for p in upcoming for t in (p.get("home_team"), p.get("away_team")) if t})
    confs = sorted({c for p in upcoming for c in (p.get("home_conference"), p.get("away_conference")) if c})
    if not teams:
        return ""
    team_options = "".join(f'<option value="{_esc_attr(t)}">{t}</option>' for t in teams)
    conf_options = "".join(f'<option value="{_esc_attr(c)}">{c}</option>' for c in confs)
    return f"""<div class="filter-row">
      <label>Team <select id="team-filter"><option value="">All Teams</option>{team_options}</select></label>
      <label>Conference <select id="conf-filter"><option value="">All Conferences</option>{conf_options}</select></label>
      <label class="checkbox-label"><input type="checkbox" id="top25-filter"> Top 25 Only</label>
      <span id="filter-count" class="filter-count"></span>
    </div>
    <p id="filter-empty" class="empty" style="display:none">No games match this filter.</p>"""


def build_html(upcoming: list[dict], results: list[dict], summary: dict, bankroll: float,
                weekly: list[dict], cutoffs: dict, rankings: dict, conferences: list[dict],
                game_type_rows: list[dict],
                themes: list[dict]) -> str:
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    theme_options = "".join(
        f'<option value="{html_escape(t["school"])}">{html_escape(t["school"])}</option>' for t in themes)
    themes_json = json.dumps(themes).replace("</", "<\\/")

    ml_pct = f"{summary['ml_wins']}/{summary['ml_decided']}" if summary["ml_decided"] else "0/0"
    ats_pct = (f"{summary['ats_wins']}-{summary['ats_losses']}-{summary['ats_pushes']}"
               if summary["n"] else "0-0-0")
    avg_err = f"{summary['avg_err']:.1f} pts" if summary["avg_err"] is not None else "n/a"

    stat_tiles = "".join([
        render_stat_tile("Picks Tracked", str(summary["n"])),
        render_stat_tile("Moneyline (Straight-Up)", ml_pct),
        render_stat_tile("Against the Spread", ats_pct),
        render_stat_tile("Avg. Margin Error", avg_err, marker="&sect;"),
        render_stat_tile("Paper Bankroll (since Sep 19)", f"${bankroll:.2f}"),
    ])

    upcoming_html = render_upcoming_tab(upcoming, cutoffs, bankroll, rankings)
    upcoming_filters_html = render_upcoming_filters(upcoming)
    history_html = render_history_tab(results, cutoffs, weekly, rankings)
    weekly_html = render_weekly_table(weekly)
    conf_html = render_conference_table(conferences)
    game_type_html = render_conference_table(game_type_rows, first_header="Game type")
    ml_chart_html = render_weekly_win_pct_chart(weekly)
    ats_chart_html = render_ats_win_pct_chart(weekly)
    margin_chart_html = render_margin_accuracy_chart(weekly)
    poly_chart_html = render_polymarket_accuracy_chart(weekly)

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CFB Betting Model</title>
<style>
  :root {{
    --bg: #0f1115; --card: #171a21; --border: #262b36; --text: #e8eaed;
    --text-dim: #9aa1ac; --accent: #4f8cff; --green: #3ddc84; --red: #ff6161; --amber: #ffb84f;
    /* --accent/--accent-bg/--stripe* are swapped by the team-color picker; --market is the chart
       color for the market's own numbers and never changes, so a team theme can't blur it with
       the model's green. */
    --accent-bg: rgba(79,140,255,0.12); --stripe1: #4f8cff; --stripe2: #4f8cff; --market: #4f8cff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 0 1rem 4rem; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  }}
  .wrap {{ max-width: 900px; margin: 0 auto; }}
  header {{ padding: 2.5rem 0 1rem; }}
  h1 {{ font-size: 1.6rem; margin: 0 0 0.25rem; }}
  .tagline {{ color: var(--text-dim); font-size: 0.9rem; margin: 0; }}
  .stats-row {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 0.75rem; margin: 1.5rem 0 2.5rem; }}
  .stat-tile {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 1rem; text-align: center; }}
  .stat-value {{ font-size: 1.4rem; font-weight: 600; }}
  .stat-marker {{ font-size: 0.75rem; font-weight: 400; color: var(--text-dim); margin-left: 0.1rem; }}
  .stat-label {{ font-size: 0.75rem; color: var(--text-dim); margin-top: 0.25rem; text-transform: uppercase; letter-spacing: 0.03em; }}
  h2 {{ font-size: 1.1rem; border-bottom: 1px solid var(--border); padding-bottom: 0.5rem; margin: 2.5rem 0 1rem; }}
  h3 {{ font-size: 0.85rem; color: var(--text-dim); text-transform: uppercase; letter-spacing: 0.03em; margin: 1.5rem 0 0.6rem; }}
  h3:first-of-type {{ margin-top: 0.5rem; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 1.25rem; margin-bottom: 1rem; }}
  .matchup {{ font-size: 1.05rem; font-weight: 600; }}
  .kickoff {{ color: var(--text-dim); font-size: 0.8rem; margin-bottom: 0.6rem; }}
  .prediction-line {{ font-size: 0.9rem; margin-bottom: 0.4rem; }}
  .pick-line {{ font-size: 0.9rem; margin-bottom: 0.6rem; }}
  .odds {{ font-weight: 400; color: var(--text-dim); }}
  .tier {{ font-size: 0.7rem; padding: 0.1rem 0.5rem; border-radius: 999px; margin-left: 0.4rem; white-space: nowrap; display: inline-block; }}
  .tier-high {{ background: rgba(61,220,132,0.15); color: var(--green); }}
  .tier-medium {{ background: rgba(255,184,79,0.15); color: var(--amber); }}
  .tier-low {{ background: rgba(154,161,172,0.15); color: var(--text-dim); }}
  .tier-nobet {{ background: rgba(255,97,97,0.15); color: var(--red); letter-spacing: 0.03em; }}
  .tier-nobet-breakeven {{ background: rgba(154,161,172,0.18); color: var(--text-dim); letter-spacing: 0.03em; }}
  .wager-line {{ font-size: 0.85rem; color: var(--text-dim); margin-bottom: 0.6rem; }}
  .callout {{ font-size: 0.85rem; color: var(--amber); background: rgba(255,184,79,0.1); border: 1px solid rgba(255,184,79,0.25); border-radius: 8px; padding: 0.6rem 0.8rem; margin-bottom: 0.6rem; }}
  .tldr {{ font-style: italic; color: var(--text-dim); font-size: 0.88rem; margin-bottom: 0.6rem; }}
  .bullets {{ margin: 0; padding-left: 1.1rem; font-size: 0.85rem; color: var(--text-dim); }}
  .bullets li {{ margin-bottom: 0.25rem; }}
  .model-breakdown {{ margin-top: 0.7rem; font-size: 0.8rem; color: var(--text-dim); }}
  .model-breakdown summary {{ cursor: pointer; }}
  .model-row {{ display: flex; justify-content: space-between; padding: 0.2rem 0 0.2rem 1rem; }}
  .result-line {{ margin-top: 0.7rem; padding-top: 0.6rem; border-top: 1px solid var(--border); font-size: 0.85rem; }}
  .empty {{ color: var(--text-dim); font-size: 0.9rem; }}
  .bar-chart {{ position: relative; display: flex; align-items: flex-end; gap: 0.75rem; background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 1.25rem 1rem 1rem; margin-bottom: 1rem; overflow-x: auto; }}
  .ref-line-marker {{ position: absolute; left: -3px; right: -3px; height: 0; border-top: 1px dashed var(--text-dim); }}
  .ref-line-corner-label {{ position: absolute; top: 0.5rem; left: 1rem; font-size: 0.65rem; color: var(--text-dim); }}
  .bar-col {{ display: flex; flex-direction: column; align-items: center; flex: 0 0 auto; width: 52px; }}
  .bar-track {{ position: relative; width: 32px; height: 120px; background: rgba(255,255,255,0.05); border-radius: 4px; display: flex; align-items: flex-end; margin-top: 1.4rem; }}
  .bar-fill {{ position: relative; width: 100%; border-radius: 3px 3px 0 0; }}
  .bar-fill.above {{ background: var(--green); }}
  .bar-fill.below {{ background: var(--red); }}
  .bar-value {{ position: absolute; left: 50%; font-size: 0.72rem; white-space: nowrap; z-index: 1; }}
  .bar-value-inside {{ transform: translate(-50%, 0.35rem); color: #fff; font-weight: 700; text-shadow: 0 1px 2px rgba(0,0,0,0.5); }}
  .bar-value-above {{ transform: translate(-50%, -100%); margin-bottom: 0.25rem; color: var(--text); background: var(--card); padding: 0 3px; border-radius: 3px; }}
  .baseline-marker {{ position: absolute; left: -3px; right: -3px; height: 2px; background: var(--amber); }}
  .baseline-label {{ position: absolute; right: 2px; font-size: 0.6rem; color: var(--amber); white-space: nowrap; background: var(--card); padding: 0 2px; border-radius: 2px; }}
  .bar-label {{ font-size: 0.68rem; color: var(--text-dim); margin-top: 0.4rem; text-align: center; width: 100%; }}
  .bar-legend {{ display: flex; align-items: center; gap: 0.4rem; font-size: 0.75rem; color: var(--text-dim); margin: 0.6rem 0 1rem; flex-wrap: wrap; }}
  .legend-swatch {{ display: inline-block; width: 12px; height: 12px; border-radius: 2px; margin-left: 0.6rem; }}
  .legend-swatch:first-child {{ margin-left: 0; }}
  .legend-model {{ background: var(--green); }}
  .legend-baseline {{ background: var(--amber); height: 2px; width: 12px; border-radius: 0; align-self: center; }}
  .legend-ref {{ background: none; border-top: 1px dashed var(--text-dim); height: 0; width: 12px; border-radius: 0; align-self: center; }}
  .legend-market-sw {{ background: var(--market); }}
  .pair-col {{ display: flex; flex-direction: column; align-items: center; flex: 0 0 auto; width: 76px; }}
  .pair-values {{ font-size: 0.68rem; color: var(--text-dim); margin-bottom: 0.3rem; white-space: nowrap; }}
  .pair-model-text {{ color: var(--green); }}
  .pair-market-text {{ color: var(--market); }}
  .pair-tracks {{ display: flex; gap: 4px; }}
  .pair-track {{ width: 22px; }}
  .pair-model-fill {{ background: var(--green); }}
  .pair-market-fill {{ background: var(--market); }}
  .table-wrap {{ overflow-x: auto; margin-bottom: 1rem; }}
  .weekly-table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; background: var(--card); border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }}
  .weekly-table th, .weekly-table td {{ padding: 0.6rem 0.9rem; text-align: left; white-space: nowrap; }}
  .weekly-table th {{ color: var(--text-dim); font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.03em; border-bottom: 1px solid var(--border); }}
  .weekly-table tbody tr:not(:last-child) td {{ border-bottom: 1px solid var(--border); }}
  .filter-row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 1rem; margin: 0 0 1rem; font-size: 0.85rem; color: var(--text-dim); }}
  .filter-row label {{ display: flex; align-items: center; gap: 0.4rem; }}
  .filter-row select {{ background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 0.35rem 0.6rem; font-size: 0.85rem; max-width: 60vw; }}
  .checkbox-label {{ cursor: pointer; }}
  .checkbox-label input {{ width: 16px; height: 16px; accent-color: var(--accent); cursor: pointer; }}
  .filter-count {{ margin-left: auto; }}
  .tabs {{ display: flex; gap: 0.5rem; margin: 1rem 0 1.25rem; }}
  .tab-btn {{ background: var(--card); color: var(--text-dim); border: 1px solid var(--border); border-radius: 8px; padding: 0.5rem 1rem; font-size: 0.85rem; font-family: inherit; cursor: pointer; }}
  .tab-btn.active {{ color: var(--text); border-color: var(--accent); background: var(--accent-bg); }}
  .tab-panel[hidden] {{ display: none; }}
  .seg-toggle {{ display: flex; gap: 0.5rem; margin: 0 0 1rem; }}
  .seg-btn {{ background: var(--card); color: var(--text-dim); border: 1px solid var(--border); border-radius: 8px; padding: 0.4rem 0.9rem; font-size: 0.8rem; font-family: inherit; cursor: pointer; }}
  .seg-btn.active {{ color: var(--text); border-color: var(--accent); background: var(--accent-bg); }}
  .team-stripe {{ height: 5px; margin: 0 -1rem; background: linear-gradient(90deg, var(--stripe1) 0 70%, var(--stripe2) 70% 100%); }}
  .theme-picker {{ display: inline-flex; align-items: center; gap: 0.4rem; margin-top: 0.9rem; font-size: 0.8rem; color: var(--text-dim); }}
  .theme-picker select {{ background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 0.3rem 0.5rem; font-size: 0.8rem; font-family: inherit; max-width: 60vw; }}
  .theme-picker select:focus {{ outline: 2px solid var(--accent); outline-offset: 1px; }}
  h1 {{ border-left: 4px solid var(--accent); padding-left: 0.6rem; }}
  .perf-panel[hidden] {{ display: none; }}
  @media (max-width: 520px) {{
    .conf-table th, .conf-table td {{ padding: 0.5rem 0.5rem; }}
    .conf-table td:first-child {{ white-space: normal; }}
    .conf-table .pct {{ display: block; color: var(--text-dim); font-size: 0.75rem; }}
  }}
  .week-group {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; margin-bottom: 1rem; overflow: hidden; }}
  .week-group summary {{ cursor: pointer; list-style: none; padding: 0.9rem 1.1rem; font-weight: 600; font-size: 0.95rem; display: flex; align-items: center; justify-content: space-between; gap: 0.75rem; }}
  .week-group summary::-webkit-details-marker {{ display: none; }}
  .week-title {{ display: flex; align-items: center; }}
  .week-title::before {{ content: '\\25B8'; display: inline-block; margin-right: 0.6rem; color: var(--text-dim); transition: transform 0.15s; }}
  .week-group[open] .week-title::before {{ transform: rotate(90deg); }}
  .week-record {{ font-weight: 400; color: var(--text-dim); font-size: 0.78rem; white-space: nowrap; }}
  .week-cards {{ padding: 0 1.1rem 1.1rem; }}
  footer {{ margin-top: 3rem; padding-top: 1.5rem; border-top: 1px solid var(--border); color: var(--text-dim); font-size: 0.78rem; line-height: 1.5; }}
  .footnote {{ font-size: 0.72rem; opacity: 0.8; color: var(--text-dim); margin-top: -0.5rem; margin-bottom: 1.5rem; }}
</style>
</head>
<body>
<div class="team-stripe" aria-hidden="true"></div>
<div class="wrap">
  <header>
    <h1>CFB Betting Model</h1>
    <p class="tagline">Opponent-adjusted college football predictions vs. the market. Personal research project, not financial advice.</p>
    <label class="theme-picker">Team colors
      <select id="theme-select"><option value="">Default</option>{theme_options}</select>
    </label>
  </header>

  <div class="stats-row">{stat_tiles}</div>

  <h2>Record</h2>
  <div class="seg-toggle">
    <button type="button" class="seg-btn active" data-perf="week" aria-pressed="true">By week</button>
    <button type="button" class="seg-btn" data-perf="conf" aria-pressed="false">By conference</button>
    <button type="button" class="seg-btn" data-perf="type" aria-pressed="false">By game type</button>
  </div>
  <div id="perf-week" class="perf-panel">{weekly_html}</div>
  <div id="perf-conf" class="perf-panel" hidden>
    {conf_html}
    <p class="footnote">A game counts once for each conference involved (Big Ten vs. SEC counts toward
    both), so these rows add up to more than the overall record. Most conferences have only a few dozen
    games so far, too few to say the model is better or worse in one than another yet.</p>
  </div>
  <div id="perf-type" class="perf-panel" hidden>
    {game_type_html}
    <p class="footnote">Conference championships, Army&ndash;Navy, bowls and the playoff are tracked
    separately because they may need their own rules later. The model treats them like any other game
    for now. Each game counts once.</p>
  </div>

  <h2>Weekly Trends</h2>
  <h3>Moneyline Win %</h3>
  {ml_chart_html}
  <h3>Against the Spread Win %</h3>
  {ats_chart_html}
  <h3>Margin Accuracy: Model vs. Market</h3>
  {margin_chart_html}
  <p class="footnote">&sect; Margin error for one game is |predicted margin &minus; actual final margin|,
  in points -- e.g. picking a team to win by 10 when they win by 14 is a 4-point error. Averaging that
  across every graded game gives the "Avg. Margin Error" stat above and each week's bars in this chart.
  Lower is better for both the model's own number and the market's -- the real question this chart tracks
  is whether the model is closing the gap on the market's own accuracy over time, not just whether picks
  are winning.</p>
  <h3>Win Probability Accuracy: Model vs. Polymarket&para;</h3>
  {poly_chart_html}
  <p class="footnote">&para; A post-game accuracy check only -- Polymarket's pre-game win probability
  for each game is pulled and stored before kickoff, then graded afterward the same way the model's own
  is, using Brier score (squared error between the probability and the actual 0/1 outcome -- e.g.
  predicting 70% and winning scores (0.7&minus;1)&sup2;=0.09, losing scores (0.7&minus;0)&sup2;=0.49;
  lower is better). Nothing here feeds into the moneyline or spread picks above -- those are generated
  independently from the model's own features, same as always. The number in parentheses next to each
  week is how many of that week's games actually had a matching Polymarket market to grade against.</p>

  <h2>Picks</h2>
  <div class="tabs">
    <button type="button" class="tab-btn active" data-tab="upcoming">Upcoming Picks</button>
    <button type="button" class="tab-btn" data-tab="history">Past Picks</button>
  </div>

  <div id="tab-upcoming" class="tab-panel">
    {upcoming_filters_html}
    <div id="upcoming-list">{upcoming_html}</div>
  </div>

  <div id="tab-history" class="tab-panel" hidden>
    {history_html}
  </div>

  <footer>
    <p><strong>Methodology:</strong> 5-model stacked ensemble (logistic regression, random forest,
    XGBoost, LightGBM, extra trees) for win probability, plus a separate XGBoost regressor for
    predicted margin. Features: ELO ratings&Dagger;, opponent-adjusted SRS ratings (iterative strength-of-schedule
    solve), rolling 4-game team form, rolling ATS record, rest/bye-week, head-to-head history.
    Trained on 2011-2024 FBS seasons (pre-2021 games weighted at half the influence of 2021+ data, since
    NIL and the modern transfer portal changed how rosters get built), held out all of 2025 for evaluation
    (75.5% straight-up accuracy, appropriately trailing the market's own 76.8% -- landing behind the market,
    not matching or beating it, is the healthy sign of a real model rather than a leakage bug).</p>
    <p>Two separate picks are shown per game: a <strong>moneyline pick</strong> (whichever team the model
    gives &gt;50% win probability -- who wins outright, no spread) and a <strong>spread pick</strong> (which
    side has value against the market line). These are often different teams, deliberately -- a big
    underdog can be the correct spread pick (expected to lose, just by less than the market thinks) while
    still being the wrong moneyline pick. Market spread is deliberately excluded from model training and
    used only to compute the spread pick's edge. Both confidence tiers are first-pass, not statistically
    calibrated: spread tiers are based on |edge| in points, moneyline tiers on the picked side's win
    probability (&ge;75% high, &ge;60% medium, below that low).</p>
    <p>Model and market numbers can differ by a lot, especially on lopsided games -- that's expected, not
    a sign something's wrong. The model never sees the market line during training, so its number is an
    independent estimate from team-strength/form ratings alone; the market line reflects betting activity
    and each sportsbook's own risk-balancing, which isn't the same goal as pinning down the single most
    likely margin. Checked against the 2025 holdout: the model's spread picks covered at about the same
    rate on games with 28+ point market spreads (53.3%) as on more typical ones (53.2%) -- a wide gap on
    a lopsided game doesn't by itself mean the model is less reliable there.</p>
    <p>The Weekly Trends charts track three things separately: moneyline win% against that same week's
    "always take the market favorite" baseline (a plain 50% coin-flip line isn't the meaningful reference
    for straight-up picks -- even blindly picking favorites clears 50% easily), ATS win% against the real
    breakeven at standard -110 vig (52.4%, not 50% -- a spread market is deliberately set so both sides are
    close to a coin flip, so 50% ATS is actually a losing record once the vig is paid), and margin error&sect;
    -- the model's average margin error against the market's own average margin error on the same games,
    tracked week by week.</p>
    <p>Recommended wager is a paper amount only, sized with 25% fractional Kelly, capped at 2% of the
    bankroll per game, against a $500 bankroll that compounds through settled picks. Cover probability
    is calibrated against how often picks with the same size edge actually covered on the 2025 holdout
    season; when it doesn&rsquo;t clear the break-even for the pick&rsquo;s price, the card says
    &ldquo;No bet&rdquo;. The spread pick's price is the real median price across sportsbooks when a
    recent odds pull has one for that side.* Nothing here is real money or a recommendation to place
    a real bet.</p>
    <p>The paper bankroll restarted at $500 for games kicking off from 8&nbsp;pm ET on September 19,
    2026, when this sizing replaced the original one. The original treated the model&rsquo;s
    disagreement with the market as if the market knew nothing, which overstated cover chances
    (picks it rated 85% likely covered about 64% of the time on the 2025 holdout) and sized bets far
    too large. Picks before the restart keep their original records; they just don&rsquo;t count
    toward the new bankroll.</p>
    <p class="footnote">* No per-book pricing was available for this game (too far out for the ~2-week
    odds board, or a name-matching miss) -- falls back to the standard -110-both-sides assumption
    instead of a measured value.</p>
    <p class="footnote">&dagger; The less-experienced team in this matchup has played fewer than 5
    games so far this season -- recent-form, ATS%, and opponent-SRS-averaging stats (each computed
    over a trailing window) are including games from a prior season to fill that window, not just
    the current one. ELO and SRS handle this season boundary explicitly (regressed toward the mean);
    these rolling stats don't yet, so treat the confidence tier with extra caution early in the season.</p>
    <p class="footnote">&Dagger; <strong>ELO</strong> is a rating system (originally from chess) where
    every team starts at 1500 and gains or loses points after each game based on the result and how
    surprising it was -- beating a stronger team gains more than beating a weaker one, and the size of
    the swing scales with a K-factor (40 here, tuned for a ~13-game CFB season where each result carries
    more information than a longer season would give it). A team's ELO rating converts directly into a
    win probability against any opponent -- that conversion, not the raw rating number, is what actually
    drives the model. Home teams get a flat +65 rating bonus before that calculation, an unvalidated
    placeholder rather than a measured home-field value, same caveat as the confidence tiers above.</p>
    <p>Generated {generated_at}.</p>
  </footer>
</div>
<script>
(function() {{
  var teamSel = document.getElementById('team-filter');
  var confSel = document.getElementById('conf-filter');
  var top25Chk = document.getElementById('top25-filter');
  if (!teamSel || !confSel) return;  // no filter row rendered (no upcoming games this run)
  var cards = Array.prototype.slice.call(document.querySelectorAll('#upcoming-list .card'));
  var weekGroups = Array.prototype.slice.call(document.querySelectorAll('#upcoming-list .week-group'));
  // Remember each week's own default open/closed state (nearest week open, others closed)
  // so clearing the filters restores the normal page-load look instead of leaving whatever
  // state a previous filter forced groups into.
  var defaultOpen = weekGroups.map(function(g) {{ return g.open; }});
  var countEl = document.getElementById('filter-count');
  var emptyEl = document.getElementById('filter-empty');

  function applyFilters() {{
    var team = teamSel.value, conf = confSel.value, top25 = top25Chk && top25Chk.checked, visible = 0;
    var filterActive = !!(team || conf || top25);
    cards.forEach(function(card) {{
      var teams = (card.dataset.teams || '').split('|');
      var confs = (card.dataset.confs || '').split('|');
      var show = (!team || teams.indexOf(team) !== -1) && (!conf || confs.indexOf(conf) !== -1)
        && (!top25 || card.dataset.ranked === '1');
      card.style.display = show ? '' : 'none';
      if (show) visible++;
    }});
    // A card matching the filter inside a COLLAPSED week would otherwise stay invisible --
    // force each week open/closed based on whether it contains a match while a filter is
    // active; once cleared, go back to each week's own normal default state.
    weekGroups.forEach(function(group, i) {{
      if (filterActive) {{
        var hasMatch = Array.prototype.some.call(group.querySelectorAll('.card'), function(c) {{
          return c.style.display !== 'none';
        }});
        group.open = hasMatch;
      }} else {{
        group.open = defaultOpen[i];
      }}
    }});
    countEl.textContent = filterActive ? (visible + ' of ' + cards.length + ' shown') : '';
    emptyEl.style.display = (visible === 0 && cards.length > 0) ? '' : 'none';
  }}
  teamSel.addEventListener('change', applyFilters);
  confSel.addEventListener('change', applyFilters);
  if (top25Chk) top25Chk.addEventListener('change', applyFilters);
}})();
(function() {{
  var tabBtns = Array.prototype.slice.call(document.querySelectorAll('.tab-btn'));
  tabBtns.forEach(function(btn) {{
    btn.addEventListener('click', function() {{
      tabBtns.forEach(function(b) {{ b.classList.remove('active'); }});
      btn.classList.add('active');
      document.querySelectorAll('.tab-panel').forEach(function(p) {{ p.hidden = true; }});
      document.getElementById('tab-' + btn.dataset.tab).hidden = false;
    }});
  }});
}})();
(function() {{
  var THEMES = {themes_json};
  var sel = document.getElementById('theme-select');
  if (!sel) return;
  var root = document.documentElement;
  var KEY = 'cfb-team-theme';
  var VARS = {{'--accent': 'accent', '--accent-bg': 'accentBg', '--stripe1': 'stripe1', '--stripe2': 'stripe2'}};
  function apply(school) {{
    var theme = null;
    for (var i = 0; i < THEMES.length; i++) if (THEMES[i].school === school) theme = THEMES[i];
    Object.keys(VARS).forEach(function(v) {{
      if (theme) root.style.setProperty(v, theme[VARS[v]]); else root.style.removeProperty(v);
    }});
    sel.value = theme ? school : '';
  }}
  var saved = null;
  try {{ saved = localStorage.getItem(KEY); }} catch (e) {{}}
  if (saved) apply(saved);
  sel.addEventListener('change', function() {{
    apply(sel.value);
    try {{ if (sel.value) localStorage.setItem(KEY, sel.value); else localStorage.removeItem(KEY); }} catch (e) {{}}
  }});
}})();
(function() {{
  var segBtns = Array.prototype.slice.call(document.querySelectorAll('.seg-btn'));
  segBtns.forEach(function(btn) {{
    btn.addEventListener('click', function() {{
      segBtns.forEach(function(b) {{ b.classList.remove('active'); b.setAttribute('aria-pressed', 'false'); }});
      btn.classList.add('active');
      btn.setAttribute('aria-pressed', 'true');
      document.querySelectorAll('.perf-panel').forEach(function(p) {{ p.hidden = true; }});
      document.getElementById('perf-' + btn.dataset.perf).hidden = false;
    }});
  }});
}})();
</script>
</body>
</html>"""


def main():
    init_db()
    conn = get_connection()
    upcoming = fetch_upcoming(conn)
    # Size every upcoming pick with the current rule from its own edge and price, so picks
    # saved before the 2026-09-19 sizing change don't show a wager from the old formula.
    for p in upcoming:
        if p.get("edge") is not None:
            price = p["spread_price"] if p.get("spread_price") is not None else ASSUMED_SPREAD_ODDS_AMERICAN
            p["cover_probability"], p["kelly_fraction"] = size_bet(p["edge"], price, p.get("market_spread"))
    results = fetch_results(conn)
    summary = fetch_summary(conn)
    bankroll = compute_current_bankroll(conn)
    cutoffs = compute_week0_cutoffs(conn)
    weekly = fetch_weekly_performance(conn, cutoffs)
    rankings = fetch_ap_rankings(conn)
    conferences = fetch_conference_performance(conn)
    game_type_rows = fetch_game_type_performance(conn)
    themes = load_team_themes()

    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    OUTPUT_PATH.write_text(build_html(upcoming, results, summary, bankroll, weekly, cutoffs, rankings,
                                      conferences, game_type_rows, themes))
    print(f"Wrote {OUTPUT_PATH} ({len(upcoming)} upcoming, {len(results)} completed, "
          f"{len(weekly)} week(s) tracked, bankroll ${bankroll:.2f})")


if __name__ == "__main__":
    main()
