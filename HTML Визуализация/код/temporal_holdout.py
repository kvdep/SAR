"""Выбирает независимый сезон для проверки temporal-фильтра."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

SEASON_ORDER = ("winter", "spring", "summer", "autumn")


def split_temporal_holdout(
    season_names: Sequence[str], target_season: str
) -> Tuple[list[str], Optional[str]]:
    """Исключает следующую доступную дату из входа фильтра и оставляет её для Judge 2."""
    names = list(season_names)
    if len(names) != len(set(names)):
        raise ValueError("season_names не должен содержать повторяющиеся даты")
    if target_season not in names or target_season not in SEASON_ORDER:
        return names, None

    target_index = SEASON_ORDER.index(target_season)
    reference_season = next(
        (
            SEASON_ORDER[(target_index + offset) % len(SEASON_ORDER)]
            for offset in range(1, len(SEASON_ORDER) + 1)
            if SEASON_ORDER[(target_index + offset) % len(SEASON_ORDER)] in names
            and SEASON_ORDER[(target_index + offset) % len(SEASON_ORDER)] != target_season
        ),
        None,
    )
    included = [name for name in names if name != reference_season] if reference_season else names
    return included, reference_season
