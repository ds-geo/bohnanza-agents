#!/usr/bin/env python3
"""Win-rate, confidence, and seat-effect statistics for batch summaries.

Reads one or more batch summary files produced by ``summarize_batch.py``
or ``run_llm_batch.py`` (each with a ``results`` list of per-game
``winner``/``final_scores`` entries), or tournament files produced by
``run_tournament.py`` (a ``pairs`` map of per-pairing game lists), and
reports, per file or per pairing:

- each seat label's win rate with a Wilson 95% interval
- each seat label's mean final score with a 95% interval
- seat effects: seat-1 win rate, and the paired seat1 - seat2 score
  difference, each with 95% intervals, so a small batch does not get
  over-read as evidence of a seat advantage

Tournament games marked ``"valid": false`` (mostly quota-fallback games)
are skipped. ``--pair NAME`` restricts a tournament file to one pairing,
e.g. ``--pair Agent2:Agent4``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys


def wilson(wins: int, games: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if games == 0:
        return 0.0, 0.0
    p = wins / games
    denom = 1 + z * z / games
    center = (p + z * z / (2 * games)) / denom
    margin = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games * games)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def mean_ci(values: list[float], z: float = 1.96) -> tuple[float, float]:
    """Normal-approximation interval for a mean."""
    if len(values) < 2:
        return (values[0], values[0]) if values else (0.0, 0.0)
    mean = statistics.mean(values)
    half = z * statistics.stdev(values) / math.sqrt(len(values))
    return mean - half, mean + half


def _seat_of(label: str, ordered: list[str]) -> int:
    return ordered.index(label) + 1 if label in ordered else -1


def _normalized_games(data: dict, pair: str | None = None) -> list[tuple]:
    """Yield ``(labels, final_scores, winner)`` tuples from either file format."""
    if "pairs" in data:
        out = []
        for pair_name, entry in (data.get("pairs") or {}).items():
            if pair and pair_name != pair:
                continue
            for game in entry.get("games") or []:
                if not game.get("valid", True):
                    continue
                seats = list(game.get("seats") or [])
                final = dict(zip(seats, game.get("scores_by_seat") or []))
                out.append((seats, final, game.get("winner_agent")))
        return out
    return [
        (list((game.get("final_scores") or {}).keys()),
         game.get("final_scores") or {},
         game.get("winner"))
        for game in data.get("results") or []
    ]


def _stats(games_list: list[tuple], matchup) -> dict:
    results = games_list
    games = len(results)

    labels: list[str] = []
    seat1_wins = seat2_wins = 0
    score_diffs: list[float] = []
    wins: dict[str, int] = {}
    scores: dict[str, list[float]] = {}
    seat_scores: list[list[float]] = [[], []]

    for ordered, final, winner in results:
        for label in ordered:
            if label not in scores:
                labels.append(label)
                scores[label] = []
                wins[label] = 0
        for label, score in final.items():
            scores[label].append(score)
        if winner in wins:
            wins[winner] += 1
        seat = _seat_of(winner, ordered)
        if seat == 1:
            seat1_wins += 1
        elif seat == 2:
            seat2_wins += 1
        for index, label in enumerate(ordered[:2]):
            seat_scores[index].append(final[label])
        if len(ordered) >= 2:
            score_diffs.append(final[ordered[0]] - final[ordered[1]])

    per_label = {
        label: {
            "wins": wins[label],
            "win_rate": wins[label] / games if games else 0.0,
            "win_rate_ci95": list(wilson(wins[label], games)),
            "mean_score": statistics.mean(scores[label]),
            "mean_score_ci95": list(mean_ci(scores[label])),
        }
        for label in labels
    }
    seat_games = seat1_wins + seat2_wins
    seat1_lo, seat1_hi = wilson(seat1_wins, seat_games)
    diff_lo, diff_hi = mean_ci(score_diffs)
    return {
        "matchup": matchup,
        "games": games,
        "per_label": per_label,
        "seat_effects": {
            "seat1_wins": seat1_wins,
            "seat2_wins": seat2_wins,
            "seat1_win_rate": seat1_wins / seat_games if seat_games else 0.0,
            "seat1_win_rate_ci95": [seat1_lo, seat1_hi],
            "mean_score_diff_seat1_minus_seat2": statistics.mean(score_diffs)
            if score_diffs else 0.0,
            "score_diff_ci95": [diff_lo, diff_hi],
            "seat_asymmetry_significant": bool(seat1_lo > 0.5 or seat1_hi < 0.5),
            "note": "seat is confounded with policy unless seats were randomized",
        },
    }


def report(path: Path, pair: str | None = None) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {"file": str(path)}
    if "pairs" in data:
        pair_names = [
            name for name in data.get("pairs") or {}
            if not pair or name == pair
        ]
        out["pairs"] = {
            name: _stats(
                _normalized_games({"pairs": {name: data["pairs"][name]}}, pair),
                list(name.split(":")),
            )
            for name in pair_names
        }
        return out
    return {**out, **_stats(_normalized_games(data), data.get("matchup"))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summaries", nargs="+", type=Path)
    parser.add_argument("--pair", default=None,
                        help="Tournament files only: report just this pairing")
    args = parser.parse_args()
    reports = [report(path, pair=args.pair) for path in args.summaries]
    print(json.dumps(reports[0] if len(reports) == 1 else reports,
                   indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
