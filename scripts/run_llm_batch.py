#!/usr/bin/env python3
"""Run a seeded batch of LLM-agent games with per-game token/cost logging.

Every game emits the standard JSON events to ``--log``; per-game token usage,
estimated cost, and fallback counts are written to ``--output``. If a game
makes zero successful LLM calls the batch stops early, since the quota is
gone and later games would only exercise the rule-based fallback.

Cost estimates use ``--input-rate``/``--output-rate`` (USD per million
tokens); check current model pricing before trusting the totals.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bohnanza import (
    LLMBudget,
    LLMClient,
    LLMConfig,
    LLMAgent,
    configure_json_logging,
    play_game,
)
from bohnanza.llm import _dotenv_value
from bohnanza.sim import _result_labels


def _setting(name: str) -> str | None:
    return os.environ.get(name) or _dotenv_value(name)


def _event_counts(log_path: Path, start: int) -> Counter:
    counts: Counter = Counter()
    with log_path.open(encoding="utf-8") as handle:
        handle.seek(start)
        for line in handle:
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            counts[event["event"]] += 1
            if event["event"] == "trade.responded":  # legacy event format
                if not event.get("valid"):
                    counts["trade.invalid"] += 1
                elif event.get("accepted"):
                    counts["trade.accepted"] += 1
            elif event["event"] == "trade.record":
                if event.get("valid") is False:
                    counts["trade.invalid"] += 1
                elif event.get("outcome") == "accepted":
                    counts["trade.accepted"] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opponent", default="Agent2", help="Built-in policy name")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--model", default=_setting("LLM_MODEL"))
    parser.add_argument("--base-url", default=_setting("LLM_BASE_URL"))
    parser.add_argument("--input-rate", type=float, default=None,
                        help="USD per million input tokens")
    parser.add_argument("--output-rate", type=float, default=None,
                        help="USD per million output tokens")
    parser.add_argument("--budget-usd", type=float, default=None,
                        help="Shared spending cap in USD for the whole batch")
    parser.add_argument("--budget-calls", type=int, default=None,
                        help="Shared cap on successful LLM calls for the batch")
    parser.add_argument("--log", type=Path, default=Path("results/llm-events.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("results/llm-batch.json"))
    args = parser.parse_args()
    if not args.model or not args.base_url:
        parser.error("--model and --base-url are required (or set LLM_MODEL/LLM_BASE_URL)")

    args.log.parent.mkdir(parents=True, exist_ok=True)
    configure_json_logging(str(args.log))

    budget = None
    if args.budget_usd is not None or args.budget_calls is not None:
        budget = LLMBudget(
            max_cost_usd=args.budget_usd, max_calls=args.budget_calls
        )
    interval = _setting("LLM_REQUEST_INTERVAL_SECONDS")
    client = LLMClient(
        LLMConfig(
            model=args.model,
            base_url=args.base_url,
            input_cost_per_million_tokens=args.input_rate,
            output_cost_per_million_tokens=args.output_rate,
            min_request_interval_seconds=float(interval) if interval else 0.0,
        ),
        budget=budget,
    )
    llm = LLMAgent(client)
    # Seat-qualified labels (e.g. LLMAgent#1/#2) when both seats share a name,
    # matching the labels play_game puts in final_scores.
    matchup = _result_labels([type(llm).__name__, args.opponent])

    games = []
    for offset in range(args.games):
        seed = args.seed + offset
        log_start = args.log.stat().st_size if args.log.exists() else 0
        before = (client.calls, client.failed_calls, client.total_input_tokens,
                  client.total_output_tokens, client.total_estimated_cost_usd)
        result = play_game([llm, args.opponent], seed=seed)
        after = (client.calls, client.failed_calls, client.total_input_tokens,
                 client.total_output_tokens, client.total_estimated_cost_usd)
        events = _event_counts(args.log, log_start)

        calls, failed = after[0] - before[0], after[1] - before[1]
        cost = None
        if after[4] is not None and before[4] is not None:
            cost = after[4] - before[4]
        games.append({
            "seed": seed,
            "winner": result.winner,
            "final_scores": result.final_scores,
            "total_turns": result.total_turns,
            "deck_exhaustions": result.deck_exhaustions,
            "llm_calls": calls,
            "llm_failed_calls": failed,
            "llm_fallbacks": events["llm.fallback"],
            "llm_decisions": events["llm.decision"],
            "trades_accepted": events["trade.accepted"],
            "invalid_offers": events["trade.invalid"],
            "input_tokens": after[2] - before[2],
            "output_tokens": after[3] - before[3],
            "estimated_cost_usd": cost,
        })
        print(f"game {offset + 1}/{args.games} seed={seed} "
              f"winner={result.winner} calls={calls} fallbacks={events['llm.fallback']}",
              flush=True)
        if budget is not None and budget.exhausted:
            print("shared LLM budget exhausted; stopping batch", flush=True)
            break
        if failed > calls:
            print("LLM calls mostly failing; stopping batch", flush=True)
            break

    wins = Counter(g["winner"] for g in games)
    n = len(games)
    summary = {
        "matchup": matchup,
        "model": args.model,
        "games": n,
        "wins": {name: wins[name] for name in matchup},
        "average_scores": {
            name: sum(g["final_scores"][name] for g in games) / n for name in matchup
        },
        "average_llm_calls": sum(g["llm_calls"] for g in games) / n,
        "average_llm_fallbacks": sum(g["llm_fallbacks"] for g in games) / n,
        "total_input_tokens": client.total_input_tokens,
        "total_output_tokens": client.total_output_tokens,
        "total_estimated_cost_usd": client.total_estimated_cost_usd,
        "average_cost_per_game_usd": (
            client.total_estimated_cost_usd / n
            if client.total_estimated_cost_usd is not None else None
        ),
        "budget": (
            {
                "max_cost_usd": budget.max_cost_usd,
                "max_calls": budget.max_calls,
                "spent_usd": budget.spent_usd,
                "calls": budget.calls,
                "exhausted": budget.exhausted,
            }
            if budget is not None else None
        ),
        "results": games,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "results"},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
