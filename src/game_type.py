"""Game type labels for the site: regular season, conference championships, Army-Navy,
bowls and the College Football Playoff.

Label only (added 2026-11-30): the model and the picks treat every game the same way.
This exists so the site can show championship weekend and the postseason under their own
headings, and so the record can be split by game type when testing future rules for these
games (off-season, see the 2026-11-30 schedule review).

CFBD has no game-type field. It does name these games in `notes` (games.raw_json), e.g.
"SEC Championship", "Edward Jones Big 12 Championship", "Pop-Tarts Bowl",
"College Football Playoff Semifinal at the Vrbo Fiesta Bowl". Postseason games come with
season_type='postseason' and restart at week 1, so the week number alone can't tell a bowl
from an opening-weekend game.
"""

import json

REGULAR = "regular"
CONF_CHAMPIONSHIP = "conf_championship"
ARMY_NAVY = "army_navy"
BOWL = "bowl"
PLAYOFF = "playoff"

# Display order for the "By game type" table.
GAME_TYPE_ORDER = [REGULAR, CONF_CHAMPIONSHIP, ARMY_NAVY, BOWL, PLAYOFF]
GAME_TYPE_LABELS = {
    REGULAR: "Regular season",
    CONF_CHAMPIONSHIP: "Conference championships",
    ARMY_NAVY: "Army–Navy",
    BOWL: "Bowls",
    PLAYOFF: "College Football Playoff",
}


def notes_from_raw(raw_json: str | None) -> str | None:
    if not raw_json:
        return None
    try:
        return json.loads(raw_json).get("notes")
    except (ValueError, AttributeError):
        return None


def classify(season_type: str | None, notes: str | None, home_team: str | None,
             away_team: str | None) -> str:
    notes = notes or ""
    if season_type == "postseason":
        return PLAYOFF if "College Football Playoff" in notes else BOWL
    if "Championship" in notes:
        return CONF_CHAMPIONSHIP
    if {home_team, away_team} == {"Army", "Navy"}:
        return ARMY_NAVY
    return REGULAR


def period_key(year: int, display_week: int, game_type: str) -> tuple:
    """Sortable (year, phase, week, sub) key used to group games on the site.
    Regular-season weeks keep their week number; championship games and Army-Navy get
    their own group within their week; bowls and the playoff come after every regular week."""
    if game_type == BOWL:
        return (year, 1, 0, 0)
    if game_type == PLAYOFF:
        return (year, 1, 1, 0)
    sub = {CONF_CHAMPIONSHIP: 1, ARMY_NAVY: 2}.get(game_type, 0)
    return (year, 0, display_week, sub)


def period_label(key: tuple) -> str:
    year, phase, week, sub = key
    if phase == 1:
        return f"{year} {GAME_TYPE_LABELS[PLAYOFF] if week == 1 else GAME_TYPE_LABELS[BOWL]}"
    if sub == 1:
        return f"{year} Conference Championships"
    if sub == 2:
        return f"{year} {GAME_TYPE_LABELS[ARMY_NAVY]}"
    return f"{year} Week {week}"
