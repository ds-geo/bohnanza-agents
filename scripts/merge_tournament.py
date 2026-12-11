#!/usr/bin/env python3
"""Combine tournament result files produced on different machines.

Splitting the round-robin across teammates lets each person use their own
provider quota. Every run shares the base seed, model, and game counts, so
the games combine into one tournament here: the summaries, win-rate matrix,
and standings are recomputed over all of them.

A mismatched model or seed means the files measure different things, so the
merge refuses rather than averaging them together.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_tournament import SCHEMA_VERSION, summarize

COMPARED_FIELDS = ("schema_version", "seed", "model")
"""Fields that must agree; anything else and the games are not comparable."""


class MergeError(RuntimeError):
    """The files cannot be combined into one tournament."""


def _game_identity(game: dict) -> tuple:
    """What makes two recordings of the same game the same result."""
    return (
        game.get("index"),
        game.get("seed"),
        tuple(game.get("seats", [])),
        game.get("winner_agent"),
        tuple(game.get("scores_by_seat", [])),
    )


def _check_pair_games(key: str, entry: dict, source: str) -> None:
    """Every game under a pair key must have been played by that pair."""
    expected = sorted(entry["pair"])
    for game in entry.get("games", []):
        if sorted(game.get("seats", [])) != expected:
            raise MergeError(
                f"{source} files a game with seats "
                f"{game.get('seats')} under pair {key}"
            )


def merge_documents(documents: list[dict], *, sources: list[str]) -> dict:
    """One tournament from several partial runs of the same configuration."""
    if not documents:
        raise MergeError("nothing to merge")
    first, first_source = documents[0], sources[0]
    if first.get("schema_version") != SCHEMA_VERSION:
        raise MergeError(
            f"{first_source} has schema_version "
            f"{first.get('schema_version')}, this script writes {SCHEMA_VERSION}"
        )
    for document, source in zip(documents[1:], sources[1:]):
        for field in COMPARED_FIELDS:
            if document.get(field) != first.get(field):
                raise MergeError(
                    f"{source} has {field}={document.get(field)!r} but "
                    f"{first_source} has {first.get(field)!r}; these runs "
                    "are not the same tournament"
                )

    merged: dict = {
        **{field: first.get(field) for field in COMPARED_FIELDS},
        "games_per_pair": first.get("games_per_pair"),
        "llm_games_per_pair": first.get("llm_games_per_pair"),
        "max_fallback_rate": first.get("max_fallback_rate"),
        "sources": list(sources),
        "pairs": {},
    }
    conflicts: list[str] = []
    for document, source in zip(documents, sources):
        for key, entry in document.get("pairs", {}).items():
            _check_pair_games(key, entry, source)
            existing = merged["pairs"].get(key)
            if existing is None:
                merged["pairs"][key] = {
                    "pair": entry["pair"],
                    "target_games": entry.get("target_games"),
                    "stopped_reason": entry.get("stopped_reason"),
                    "games": list(entry.get("games", [])),
                    "sources": [source],
                }
                continue
            if existing["target_games"] != entry.get("target_games"):
                raise MergeError(
                    f"pair {key} is {entry.get('target_games')} games in "
                    f"{source} but {existing['target_games']} elsewhere; the "
                    "seat schedule depends on the game count"
                )
            existing["sources"].append(source)
            existing["stopped_reason"] = (
                existing["stopped_reason"] or entry.get("stopped_reason")
            )
            by_index = {game["index"]: game for game in existing["games"]}
            for game in entry.get("games", []):
                seen = by_index.get(game["index"])
                if seen is None:
                    existing["games"].append(game)
                    by_index[game["index"]] = game
                elif _game_identity(seen) != _game_identity(game):
                    conflicts.append(
                        f"pair {key} game {game['index']} differs between "
                        f"{source} and an earlier file"
                    )
            existing["games"].sort(key=lambda game: game["index"])
    if conflicts:
        raise MergeError(
            "the same game was played differently in two files:\n  "
            + "\n  ".join(conflicts)
        )

    merged["summary"] = summarize(merged)
    merged["coverage"] = _coverage(merged)
    return merged


def _coverage(merged: dict) -> dict:
    """What is still missing, so the gaps are obvious before analysis."""
    pairs = merged["summary"]["pairs"]
    return {
        "pairs_merged": len(pairs),
        "games_merged": merged["summary"]["games_played"],
        "incomplete": {
            key: {
                "games_played": entry["games_played"],
                "target_games": entry["target_games"],
                "stopped_reason": entry["stopped_reason"],
            }
            for key, entry in sorted(pairs.items())
            if not entry["complete"]
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", type=Path,
                        help="Tournament result files to combine")
    parser.add_argument("--output", type=Path,
                        default=Path("results/tournament-merged.json"))
    args = parser.parse_args(argv)

    documents = [
        json.loads(path.read_text(encoding="utf-8")) for path in args.results
    ]
    try:
        merged = merge_documents(documents, sources=[str(p) for p in args.results])
    except MergeError as exc:
        raise SystemExit(f"Cannot merge: {exc}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    print(json.dumps({
        "output": str(args.output),
        "sources": merged["sources"],
        "coverage": merged["coverage"],
        "standings": merged["summary"]["standings"],
        "win_matrix": merged["summary"]["win_matrix"],
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
