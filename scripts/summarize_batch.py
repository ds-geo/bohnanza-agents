#!/usr/bin/env python3
"""Run a seeded agent matchup and print win-rate and score summaries."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bohnanza.events import configure_json_logging, disable_json_logging
from bohnanza.sim import run_batch, summary_json


def _group_game_events(events: list[dict]) -> list[list[tuple[int, dict]]]:
    """Group ordered events between each game's start and finish markers."""
    games: list[list[tuple[int, dict]]] = []
    current: list[tuple[int, dict]] | None = None
    for index, event in enumerate(events, start=1):
        if event.get("event") == "game.started":
            if current:
                games.append(current)
            current = []
        if current is not None:
            current.append((index, event))
        if event.get("event") == "game.finished" and current is not None:
            games.append(current)
            current = None
    if current:
        games.append(current)
    return games


def _action_pattern(decision: str, action: dict) -> str:
    """Reduce an LLM action to a behavior category for aggregate reporting."""
    if decision == "propose":
        if action.get("pass"):
            return "pass"
        gives = bool(action.get("give"))
        takes = bool(action.get("take"))
        source = action.get("give_source", "hand")
        if gives and takes:
            return f"exchange_from_{source}"
        if gives:
            return f"give_only_from_{source}"
        if takes:
            return "request_only"
        return "empty_offer"
    if decision == "respond":
        return "accept" if action.get("accept") is True else "reject"
    if decision in {"plant", "harvest"}:
        field = action.get("field")
        return f"field_{field}" if isinstance(field, int) else "invalid_field"
    return "other"


def _summarize_behavior(indexed_events: list[tuple[int, dict]]) -> dict:
    """Summarize trades and model decisions without retaining prompts/replies."""
    events = [event for _, event in indexed_events]
    event_counts = Counter(event.get("event") for event in events)
    decisions_by_type: Counter[str] = Counter()
    action_patterns: dict[str, Counter[str]] = defaultdict(Counter)
    decisions_by_player: Counter[str] = Counter()
    player_action_patterns: dict[str, Counter[str]] = defaultdict(Counter)
    policy_decisions: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: {"decisions": Counter(), "reason_codes": Counter()}
    )
    for event in events:
        if event.get("event") == "agent.decision":
            policy = str(event.get("policy", "unknown"))
            decision = str(event.get("decision", "unknown"))
            reason = str(event.get("reason_code", "unspecified"))
            policy_decisions[policy]["decisions"][decision] += 1
            policy_decisions[policy]["reason_codes"][f"{decision}:{reason}"] += 1
        if event.get("event") != "llm.decision":
            continue
        decision = str(event.get("decision", "unknown"))
        action = event.get("action")
        if not isinstance(action, dict):
            action = {}
        decisions_by_type[decision] += 1
        action_patterns[decision][_action_pattern(decision, action)] += 1
        context = event.get("context")
        player = context.get("player", "unknown") if isinstance(context, dict) else "unknown"
        decisions_by_player[str(player)] += 1
        player_action_patterns[str(player)][_action_pattern(decision, action)] += 1

    completed = [event for event in events if event.get("event") == "llm.completed"]
    failed = [event for event in events if event.get("event") == "llm.failed"]
    costs = [event.get("estimated_cost_usd") for event in completed
             if event.get("estimated_cost_usd") is not None]
    llm_summary = {
        "models": sorted({event.get("model") for event in completed if event.get("model")}),
        "successful_responses": len(completed),
        "failed_client_calls": len(failed),
        "http_attempts": sum(event.get("attempts", 1) for event in completed + failed),
        "fallback_decisions": event_counts["llm.fallback"],
        "unavailable_events": event_counts["llm.unavailable"],
        "input_tokens": sum(event.get("input_tokens", 0) for event in completed),
        "output_tokens": sum(event.get("output_tokens", 0) for event in completed),
        "estimated_cost_usd": sum(costs) if costs else None,
        "failures_by_error": dict(Counter(event.get("error", "unknown") for event in failed)),
        "decisions_by_type": dict(decisions_by_type),
        "decisions_by_player": dict(decisions_by_player),
        "action_patterns_by_type": {
            decision: dict(patterns)
            for decision, patterns in sorted(action_patterns.items())
        },
        "action_patterns_by_player": {
            player: dict(patterns)
            for player, patterns in sorted(player_action_patterns.items())
        },
    }

    responses = [event for event in events if event.get("event") == "trade.record"]
    offers = [event for event in events if event.get("event") == "trade.proposed"]
    transfers = [
        transfer for event in responses for transfer in event.get("transfers", [])
    ]
    transferred_beans: Counter[str] = Counter()
    for event in transfers:
        transferred_beans.update(event.get("cards", []))

    accepted = [event for event in responses if event.get("outcome") == "accepted"]
    rejected = [event for event in responses if event.get("outcome") != "accepted"]
    started = next((event for event in events if event.get("event") == "game.started"), {})
    player_names = started.get("players", [])
    response_outcomes_by_player: dict[str, Counter[str]] = defaultdict(Counter)
    for event in responses:
        outcome = "accepted" if event.get("outcome") == "accepted" else "rejected"
        responder = event.get("responder", -1)
        responder_name = (
            player_names[responder]
            if isinstance(responder, int) and 0 <= responder < len(player_names)
            else str(responder)
        )
        response_outcomes_by_player[responder_name][outcome] += 1
    offers_by_proposer = Counter(
        player_names[event["proposer"]]
        if 0 <= event.get("proposer", -1) < len(player_names)
        else str(event.get("proposer", "unknown"))
        for event in offers
    )
    response_events = [
        (index, event) for index, event in indexed_events
        if event.get("event") == "trade.record"
    ]

    def example(index: int, event: dict) -> dict:
        return {
            "event_index": index,
            "proposer": player_names[event["proposer"]]
            if isinstance(event.get("proposer"), int)
            and 0 <= event["proposer"] < len(player_names)
            else event.get("proposer"),
            "responder": player_names[event["responder"]]
            if isinstance(event.get("responder"), int)
            and 0 <= event["responder"] < len(player_names)
            else event.get("responder"),
            "trade_id": event.get("trade_id"),
            "proposer_source": "face_up" if event.get("proposer_face_up") else "hand",
            "offered_cards": event.get("offered_cards", []),
            "requested_cards": event.get("requested_cards", []),
            "proposer_message": event.get("message"),
            "responder_message": event.get("response_message"),
            "valid": event.get("valid"),
            "accepted": event.get("outcome") == "accepted",
            "validation_error": event.get("validation_error"),
        }

    accepted_examples = [
        example(index, event) for index, event in response_events
        if event.get("outcome") == "accepted"
    ][:3]
    rejected_examples = [
        example(index, event) for index, event in response_events
        if event.get("outcome") != "accepted"
    ][:2]
    trade_examples = accepted_examples + rejected_examples
    if len(trade_examples) < 5:
        included_indices = {item["event_index"] for item in trade_examples}
        trade_examples.extend(
            example(index, event) for index, event in response_events
            if index not in included_indices
        )
        trade_examples = trade_examples[:5]
    trade_examples.sort(key=lambda item: item["event_index"])

    trade_summary = {
        "offers": len(offers),
        "responses": len(responses),
        "accepted": len(accepted),
        "rejected": len(rejected),
        "invalid": sum(event.get("valid") is False for event in responses),
        "acceptance_rate": len(accepted) / len(responses) if responses else None,
        "offers_by_source": {
            "hand": sum(event.get("proposer_face_up") is not True for event in offers),
            "face_up": sum(event.get("proposer_face_up") is True for event in offers),
        },
        "offers_by_proposer": dict(offers_by_proposer),
        "responses_by_player": {
            player: dict(outcomes)
            for player, outcomes in sorted(response_outcomes_by_player.items())
        },
        "cards_transferred": sum(sum(1 for _ in event.get("cards", [])) for event in transfers),
        "transferred_beans": dict(transferred_beans),
        "examples": trade_examples,
    }

    messages = [
        (index, event) for index, event in indexed_events
        if event.get("event") == "negotiation.message"
    ]
    message_sources = Counter(str(event.get("source", "unknown")) for _, event in messages)
    message_kinds = Counter(str(event.get("kind", "unknown")) for _, event in messages)
    llm_messages = [item for item in messages if item[1].get("source") == "llm"]
    template_messages = [item for item in messages if item[1].get("source") == "template"]
    message_examples = llm_messages[:5] + template_messages[:2]
    if len(message_examples) < 7:
        selected = {index for index, _ in message_examples}
        message_examples.extend(
            item for item in messages if item[0] not in selected
        )
        message_examples = message_examples[:7]
    message_examples.sort(key=lambda item: item[0])
    dialogue_summary = {
        "messages": len(messages),
        "messages_by_source": dict(message_sources),
        "messages_by_kind": dict(message_kinds),
        "total_words": sum(
            len(str(event.get("message", "")).split()) for _, event in messages
        ),
        "examples": [
            {
                "game_id": event.get("game_id"),
                "event_index": index,
                "message_id": event.get("message_id"),
                "turn_number": event.get("turn_number"),
                "speaker": event.get("speaker"),
                "policy": event.get("policy"),
                "target": event.get("target"),
                "kind": event.get("kind"),
                "source": event.get("source"),
                "message": event.get("message"),
            }
            for index, event in message_examples
        ],
    }
    return {
        "llm": llm_summary,
        "policy_decisions": {
            policy: {
                "decisions": dict(sorted(counts["decisions"].items())),
                "reason_codes": dict(sorted(counts["reason_codes"].items())),
            }
            for policy, counts in sorted(policy_decisions.items())
        },
        "trading": trade_summary,
        "dialogue": dialogue_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agents", nargs="+", default=["Agent1", "Agent2"])
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, help="Optional JSON results file")
    parser.add_argument(
        "--events", type=Path,
        help="Optional JSONL event file (defaults to OUTPUT with a .jsonl suffix)",
    )
    args = parser.parse_args()

    event_path = args.events
    if event_path is None and args.output is not None:
        event_path = args.output.with_suffix(".jsonl")
    if event_path is not None and args.output is not None:
        if event_path.resolve() == args.output.resolve():
            parser.error("--events and --output must be different files")
        event_path.parent.mkdir(parents=True, exist_ok=True)
        # Match the JSON result's replacement behavior when reusing its path.
        event_path.write_text("", encoding="utf-8")
        configure_json_logging(str(event_path))

    try:
        summary = run_batch(args.agents, games=args.games, seed=args.seed)
    finally:
        if event_path is not None:
            disable_json_logging()

    data = json.loads(summary_json(summary))
    behavior = {"llm": {}, "trading": {}, "dialogue": {}}
    if event_path is not None:
        events = [json.loads(line) for line in event_path.read_text(encoding="utf-8").splitlines()]
        grouped = _group_game_events(events)
        for result, game_events in zip(data["results"], grouped):
            result["behavior"] = _summarize_behavior(game_events)
        behavior = _summarize_behavior(list(enumerate(events, start=1)))
        data["behavior"] = behavior
    serialized = json.dumps(data, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    concise = {
        "matchup": summary.matchup,
        "games": summary.games,
        "wins": summary.wins,
        "win_rates": {name: count / summary.games for name, count in summary.wins.items()},
        "average_scores": summary.average_scores,
        "average_turns": summary.average_turns,
        "results_file": str(args.output) if args.output else None,
        "events_file": str(event_path) if event_path else None,
        "behavior": behavior,
    }
    print(json.dumps(concise, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
