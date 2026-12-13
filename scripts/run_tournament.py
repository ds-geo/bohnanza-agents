#!/usr/bin/env python3
"""Play every pairing of the built-in agents with a balanced random seat order.

Each pairing plays a fixed number of two-player games. Half of them seat the
first agent on the left and half seat it on the right, so a seat advantage
cannot be mistaken for a policy advantage. The schedule depends only on the
pair, the base seed, and the game count, so two people running different
``--pairs`` on different machines produce games that combine cleanly through
``merge_tournament.py``.

Matchups containing Agent3 or Agent4 call a model and cost money. They share
one ``LLMClient`` and one ``LLMBudget``, default to fewer games, and stop
early once the budget is gone or the model stops answering.
"""

from __future__ import annotations

import argparse
from collections import Counter
import itertools
import json
import os
from pathlib import Path
import random
import sys
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bohnanza import (
    LLMBudget,
    LLMClient,
    LLMConfig,
    configure_json_logging,
    disable_json_logging,
    play_game,
)
from bohnanza.llm import _dotenv_value
from bohnanza.sim import AGENT_TYPES, _result_labels

SCHEMA_VERSION = 1
"""Bumped whenever the result layout changes; merging refuses a mismatch."""

DEFAULT_AGENTS = ("Agent1", "Agent2", "Agent3", "Agent4")
LLM_AGENTS = frozenset({"Agent3", "Agent4"})

DEFAULT_GAMES_PER_PAIR = 100
"""Free matchups are cheap, so they get enough games to average out the deal."""

DEFAULT_LLM_GAMES_PER_PAIR = 25
"""Model matchups cost roughly a cent each and run for minutes, not seconds."""

DEFAULT_MAX_FALLBACK_RATE = 0.5
"""Above this share of rule-based fallbacks a game no longer measures the model."""


def setting(name: str) -> str | None:
    """Read a setting from the environment, then from a project ``.env``."""
    return os.environ.get(name) or _dotenv_value(name)


def pair_key(pair: tuple[str, str]) -> str:
    """A stable identifier so ``Agent4:Agent3`` and ``Agent3:Agent4`` agree."""
    return ":".join(pair)


def canonical_pair(first: str, second: str) -> tuple[str, str]:
    return tuple(sorted((first, second)))  # type: ignore[return-value]


def generate_pairs(
    agents: list[str], *, include_mirror: bool = False
) -> list[tuple[str, str]]:
    """Every unordered pairing, optionally including each agent against itself."""
    pairs = [canonical_pair(*pair) for pair in itertools.combinations(agents, 2)]
    if include_mirror:
        pairs.extend((agent, agent) for agent in agents)
    return sorted(set(pairs))


def uses_llm(pair: tuple[str, str]) -> bool:
    return any(agent in LLM_AGENTS for agent in pair)


def seat_schedule(
    pair: tuple[str, str], games: int, base_seed: int
) -> list[list[str]]:
    """Which agent sits first in each game, split evenly and then shuffled.

    The game count is part of the seed because balance depends on it: asking
    for 26 games is a different schedule, not the 25-game one with a game
    appended. Resuming checks the recorded target so a run cannot silently
    switch schedules midway.
    """
    if games < 0:
        raise ValueError("games cannot be negative")
    first, second = pair
    rng = random.Random(f"{pair_key(pair)}|{base_seed}|{games}")
    half = games // 2
    orders = [[first, second] for _ in range(half)]
    orders.extend([second, first] for _ in range(half))
    if games % 2:
        orders.append([first, second] if rng.random() < 0.5 else [second, first])
    rng.shuffle(orders)
    return orders


def parse_pair_argument(value: str) -> tuple[str, str]:
    """Accept ``Agent3:Agent4`` or ``Agent3,Agent4`` from the command line."""
    parts = [part.strip() for part in value.replace(",", ":").split(":")]
    parts = [part for part in parts if part]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"'{value}' is not a pair; write it as Agent3:Agent4"
        )
    for name in parts:
        if name not in AGENT_TYPES:
            raise argparse.ArgumentTypeError(
                f"Unknown agent '{name}'; choose from {', '.join(AGENT_TYPES)}"
            )
    return canonical_pair(*parts)


def event_counts(log_path: Path, start: int) -> Counter:
    """Count the events one game appended to the shared log."""
    counts: Counter = Counter()
    if not log_path.exists():
        return counts
    with log_path.open(encoding="utf-8") as handle:
        handle.seek(start)
        for line in handle:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            counts[event["event"]] += 1
            if event["event"] == "trade.record":
                if event.get("valid") is False:
                    counts["trade.invalid"] += 1
                elif event.get("outcome") == "accepted":
                    counts["trade.accepted"] += 1
    return counts


def fallback_rate(decisions: int, fallbacks: int) -> float | None:
    """Share of model decisions that the rule-based policy had to cover.

    ``None`` for a matchup that never calls a model, which has nothing to
    fall back from.
    """
    attempts = decisions + fallbacks
    return fallbacks / attempts if attempts else None


def build_seats(seats: list[str], client: LLMClient | None) -> list:
    """Agent instances for model seats, plain names for the built-in policies.

    Model agents are rebuilt for each game: an agent that gave up on the
    provider mid-game stays given up, and that state must not leak into the
    next one.
    """
    entries: list = []
    for name in seats:
        if name in LLM_AGENTS:
            if client is None:
                raise RuntimeError(f"{name} needs a configured LLM client")
            entries.append(AGENT_TYPES[name](client))
        else:
            entries.append(name)
    return entries


def summarize_pair(entry: dict) -> dict:
    """Wins, win rates, and scores for one pairing, counting valid games only."""
    first, second = entry["pair"]
    games = [game for game in entry["games"] if game.get("valid", True)]
    wins: Counter[str] = Counter()
    seat_wins = [0, 0]
    totals: Counter[str] = Counter()
    appearances: Counter[str] = Counter()
    turns = 0
    for game in games:
        wins[game["winner_agent"]] += 1
        seat_wins[game["winner_seat"]] += 1
        turns += game["total_turns"]
        for seat, (name, score) in enumerate(
            zip(game["seats"], game["scores_by_seat"])
        ):
            totals[name] += score
            appearances[name] += 1
    played = len(games)
    agents = [first] if first == second else [first, second]
    return {
        "pair": [first, second],
        "target_games": entry["target_games"],
        "games_played": played,
        "games_recorded": len(entry["games"]),
        "complete": played >= entry["target_games"],
        "stopped_reason": entry.get("stopped_reason"),
        "wins": {name: wins[name] for name in agents},
        "win_rates": {
            name: (wins[name] / played if played else 0.0) for name in agents
        },
        "average_scores": {
            name: (totals[name] / appearances[name] if appearances[name] else 0.0)
            for name in agents
        },
        "wins_by_seat": {"seat1": seat_wins[0], "seat2": seat_wins[1]},
        "average_turns": turns / played if played else 0.0,
    }


def summarize(document: dict) -> dict:
    """Per-pair stats plus a win-rate matrix and overall standings."""
    pairs = {
        key: summarize_pair(entry)
        for key, entry in sorted(document["pairs"].items())
    }
    agents = sorted({agent for entry in pairs.values() for agent in entry["pair"]})
    matrix: dict[str, dict[str, float | None]] = {
        row: {column: None for column in agents if column != row} for row in agents
    }
    wins: Counter[str] = Counter()
    played: Counter[str] = Counter()
    for entry in pairs.values():
        first, second = entry["pair"]
        if first == second:
            continue  # a mirror says nothing about one policy beating another
        matrix[first][second] = entry["win_rates"][first]
        matrix[second][first] = entry["win_rates"][second]
        for name in (first, second):
            wins[name] += entry["wins"][name]
            played[name] += entry["games_played"]
    standings = sorted(
        (
            {
                "agent": name,
                "wins": wins[name],
                "games": played[name],
                "win_rate": wins[name] / played[name] if played[name] else 0.0,
            }
            for name in agents
        ),
        key=lambda row: (-row["win_rate"], -row["wins"], row["agent"]),
    )
    return {
        "pairs": pairs,
        "win_matrix": matrix,
        "standings": standings,
        "games_played": sum(entry["games_played"] for entry in pairs.values()),
        "incomplete_pairs": sorted(
            key for key, entry in pairs.items() if not entry["complete"]
        ),
    }


def write_document(path: Path, document: dict) -> None:
    """Save the run, summaries included, so an interrupted run loses nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {**document, "summary": summarize(document)}
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def load_for_resume(path: Path, document: dict) -> dict:
    """Reuse finished games from an earlier run of the same configuration."""
    if not path.exists():
        return document
    previous = json.loads(path.read_text(encoding="utf-8"))
    for field in ("schema_version", "seed", "model"):
        if previous.get(field) != document[field]:
            raise SystemExit(
                f"Cannot resume {path}: it was written with {field}="
                f"{previous.get(field)!r}, this run uses {document[field]!r}"
            )
    for key, entry in previous.get("pairs", {}).items():
        if key not in document["pairs"]:
            # Another teammate's pairing; keep it so the file stays whole.
            document["pairs"][key] = entry
            continue
        target = document["pairs"][key]["target_games"]
        if entry.get("target_games") != target:
            raise SystemExit(
                f"Cannot resume pair {key}: it was played as "
                f"{entry.get('target_games')} games, this run wants {target}. "
                "The seat schedule depends on the game count."
            )
        document["pairs"][key]["games"] = entry.get("games", [])
    return document


def make_client(args: argparse.Namespace) -> LLMClient:
    """One client, and one budget, shared by every model seat in the run."""
    model = args.model or setting("LLM_MODEL")
    base_url = args.base_url or setting("LLM_BASE_URL")
    if not model or not base_url:
        raise SystemExit(
            "Matchups with Agent3 or Agent4 need --model and --base-url "
            "(or LLM_MODEL and LLM_BASE_URL in .env). Use --skip-llm to run "
            "only the matchups that cost nothing."
        )
    budget = None
    if args.budget_usd is not None or args.budget_calls is not None:
        budget = LLMBudget(max_cost_usd=args.budget_usd, max_calls=args.budget_calls)
    interval = setting("LLM_REQUEST_INTERVAL_SECONDS")
    try:
        return LLMClient(
            LLMConfig(
                model=model,
                base_url=base_url,
                input_cost_per_million_tokens=args.input_rate,
                output_cost_per_million_tokens=args.output_rate,
                min_request_interval_seconds=float(interval) if interval else 0.0,
            ),
            budget=budget,
        )
    except (RuntimeError, ValueError) as exc:
        # Fail before the first game rather than after an hour of fallbacks.
        raise SystemExit(
            f"Cannot reach the model: {exc}. Use --skip-llm to run only the "
            "matchups that cost nothing."
        ) from exc


def play_pair(
    pair: tuple[str, str],
    entry: dict,
    *,
    base_seed: int,
    log_path: Path,
    client: LLMClient | None,
    max_fallback_rate: float,
    on_game: Callable[[tuple[str, str], dict], None],
) -> None:
    """Play one pairing's remaining games, stopping if the model gives out."""
    target = entry["target_games"]
    schedule = seat_schedule(pair, target, base_seed)
    budget = client.budget if client is not None else None
    for index in range(len(entry["games"]), target):
        seats = schedule[index]
        seed = base_seed + index
        before = _client_totals(client)
        log_start = log_path.stat().st_size if log_path.exists() else 0

        result = play_game(build_seats(seats, client), seed=seed, labels=seats)

        after = _client_totals(client)
        counts = event_counts(log_path, log_start)
        labels = _result_labels(seats)
        winner_seat = labels.index(result.winner)
        rate = fallback_rate(counts["llm.decision"], counts["llm.fallback"])
        valid = rate is None or rate <= max_fallback_rate
        game = {
            "index": index,
            "seed": seed,
            "seats": seats,
            "winner": result.winner,
            "winner_seat": winner_seat,
            "winner_agent": seats[winner_seat],
            "final_scores": result.final_scores,
            "scores_by_seat": [result.final_scores[label] for label in labels],
            "total_turns": result.total_turns,
            "deck_exhaustions": result.deck_exhaustions,
            "valid": valid,
        }
        if client is not None:
            game.update({
                "llm_calls": after["calls"] - before["calls"],
                "llm_failed_calls": after["failed"] - before["failed"],
                "llm_decisions": counts["llm.decision"],
                "llm_fallbacks": counts["llm.fallback"],
                "fallback_rate": rate,
                "input_tokens": after["input"] - before["input"],
                "output_tokens": after["output"] - before["output"],
                "estimated_cost_usd": (
                    after["cost"] - before["cost"]
                    if after["cost"] is not None and before["cost"] is not None
                    else None
                ),
                "trades_accepted": counts["trade.accepted"],
                "invalid_offers": counts["trade.invalid"],
            })
        entry["games"].append(game)
        on_game(pair, game)

        if not valid:
            entry["stopped_reason"] = (
                f"game {index} fell back to the rule-based policy for "
                f"{rate:.0%} of its decisions; the provider is probably out "
                "of quota"
            )
            return
        if budget is not None and budget.exhausted:
            entry["stopped_reason"] = "the shared LLM budget is spent"
            return


def _client_totals(client: LLMClient | None) -> dict:
    if client is None:
        return {"calls": 0, "failed": 0, "input": 0, "output": 0, "cost": None}
    return {
        "calls": client.calls,
        "failed": client.failed_calls,
        "input": client.total_input_tokens,
        "output": client.total_output_tokens,
        "cost": client.total_estimated_cost_usd,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agents", nargs="+", default=list(DEFAULT_AGENTS),
                        choices=list(AGENT_TYPES),
                        help="Agents to pair off (default: all four)")
    parser.add_argument("--pairs", nargs="+", type=parse_pair_argument,
                        help="Run only these pairings, e.g. --pairs Agent3:Agent4")
    parser.add_argument("--include-mirror", action="store_true",
                        help="Also play each agent against itself")
    parser.add_argument("--skip-llm", action="store_true",
                        help="Run only the matchups that make no model calls")
    parser.add_argument("--games-per-pair", type=int, default=DEFAULT_GAMES_PER_PAIR,
                        help="Games for matchups without a model seat")
    parser.add_argument("--llm-games-per-pair", type=int,
                        default=DEFAULT_LLM_GAMES_PER_PAIR,
                        help="Games for matchups with Agent3 or Agent4")
    parser.add_argument("--seed", type=int, default=1,
                        help="Base seed; game i of every pairing uses seed + i")
    parser.add_argument("--max-fallback-rate", type=float,
                        default=DEFAULT_MAX_FALLBACK_RATE,
                        help="Drop a game and stop the pairing above this "
                             "share of rule-based fallbacks")
    parser.add_argument("--resume", action="store_true",
                        help="Keep finished games from an earlier run of the "
                             "same configuration and play the rest")
    parser.add_argument("--output", type=Path, default=Path("results/tournament.json"))
    parser.add_argument("--events", type=Path,
                        help="JSONL event log (defaults to OUTPUT with a "
                             ".jsonl suffix)")
    parser.add_argument("--model", default=None, help="Overrides LLM_MODEL")
    parser.add_argument("--base-url", default=None, help="Overrides LLM_BASE_URL")
    parser.add_argument("--input-rate", type=float, default=None,
                        help="USD per million input tokens")
    parser.add_argument("--output-rate", type=float, default=None,
                        help="USD per million output tokens")
    parser.add_argument("--budget-usd", type=float, default=None,
                        help="Shared spending cap for the whole run")
    parser.add_argument("--budget-calls", type=int, default=None,
                        help="Shared cap on successful model calls")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.games_per_pair <= 0 or args.llm_games_per_pair <= 0:
        parser.error("game counts must be positive")
    if not 0.0 <= args.max_fallback_rate <= 1.0:
        parser.error("--max-fallback-rate must be between 0 and 1")

    pairs = (
        sorted(set(args.pairs)) if args.pairs
        else generate_pairs(args.agents, include_mirror=args.include_mirror)
    )
    if args.skip_llm:
        pairs = [pair for pair in pairs if not uses_llm(pair)]
    if not pairs:
        parser.error("no pairings left to play")

    client = make_client(args) if any(uses_llm(pair) for pair in pairs) else None

    event_path = args.events or args.output.with_suffix(".jsonl")
    if event_path.resolve() == args.output.resolve():
        parser.error("--events and --output must be different files")
    event_path.parent.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        event_path.write_text("", encoding="utf-8")

    document = {
        "schema_version": SCHEMA_VERSION,
        "seed": args.seed,
        "model": client.config.model if client is not None else None,
        "games_per_pair": args.games_per_pair,
        "llm_games_per_pair": args.llm_games_per_pair,
        "max_fallback_rate": args.max_fallback_rate,
        "events_file": str(event_path),
        "pairs": {
            pair_key(pair): {
                "pair": list(pair),
                "target_games": (
                    args.llm_games_per_pair if uses_llm(pair)
                    else args.games_per_pair
                ),
                "stopped_reason": None,
                "games": [],
            }
            for pair in pairs
        },
    }
    if args.resume:
        document = load_for_resume(args.output, document)

    def on_game(pair: tuple[str, str], game: dict) -> None:
        entry = document["pairs"][pair_key(pair)]
        flag = "" if game["valid"] else " INVALID"
        print(
            f"{pair_key(pair)} game {game['index'] + 1}/{entry['target_games']} "
            f"seed={game['seed']} seats={'/'.join(game['seats'])} "
            f"winner={game['winner_agent']}{flag}",
            flush=True,
        )
        write_document(args.output, document)

    configure_json_logging(str(event_path))
    try:
        for pair in pairs:
            entry = document["pairs"][pair_key(pair)]
            if len(entry["games"]) >= entry["target_games"]:
                print(f"{pair_key(pair)}: already complete, skipping", flush=True)
                continue
            play_pair(
                pair, entry,
                base_seed=args.seed,
                log_path=event_path,
                client=client if uses_llm(pair) else None,
                max_fallback_rate=args.max_fallback_rate,
                on_game=on_game,
            )
            if entry["stopped_reason"]:
                print(f"{pair_key(pair)}: stopped because "
                      f"{entry['stopped_reason']}", flush=True)
    finally:
        disable_json_logging()
        write_document(args.output, document)

    summary = summarize(document)
    print(json.dumps({
        "results_file": str(args.output),
        "events_file": str(event_path),
        "games_played": summary["games_played"],
        "standings": summary["standings"],
        "win_matrix": summary["win_matrix"],
        "incomplete_pairs": summary["incomplete_pairs"],
        "total_estimated_cost_usd": (
            client.total_estimated_cost_usd if client is not None else None
        ),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
