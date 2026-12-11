#!/usr/bin/env python3
"""Play one game of Bohnanza against the built-in agents from a terminal.

Every session writes the same JSONL event log as the self-play batches, plus a
``human.session`` marker and an optional ``human.survey`` record, so games
played by people can be pulled out of the logs and analysed the same way.

Short games are the default, because a full game runs 80 turns or more.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Callable

# Checked before importing the game, because an older interpreter fails on the
# engine's dataclasses with a message that says nothing about the version.
if sys.version_info < (3, 10):
    raise SystemExit(
        "This game needs Python 3.10 or newer, but this is Python "
        f"{sys.version_info.major}.{sys.version_info.minor}.\n"
        "On many machines 'python' is an older version while 'python3' is not, "
        "so try:\n  python3 scripts/play.py\n"
    )

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bohnanza import (
    Agent,
    HumanAgent,
    HumanQuit,
    LLMBudget,
    LLMClient,
    LLMConfig,
    configure_json_logging,
    disable_json_logging,
    play_game,
)
from bohnanza.cli_view import RULES_SUMMARY, render_scores
from bohnanza.events import log_event
from bohnanza.human import MAX_REPROMPTS
from bohnanza.llm_agent import Agent3, Agent4
from bohnanza.player import Player
from bohnanza.sim import AGENT_TYPES
from bohnanza.trade import TradeOffer
from bohnanza.turn import Turn

SHORT_GAME_TURNS_PER_PLAYER = 12
"""Turns per seat in a short game, which keeps a session near 15 minutes."""

DEFAULT_SEED = 101
"""A fixed default so every tester meets the same opening hands."""

OPPONENT_CHOICES = {
    "1": ("Agent1", "cautious: never proposes a trade, accepts only free ones"),
    "2": ("Agent2", "solid: trades away beans stuck at the front of its hand"),
    "3": ("Agent3", "uses a language model to negotiate (needs an API key)"),
    "4": ("Agent4", "uses a language model for every move (needs an API key)"),
}

LLM_POLICIES = frozenset({"Agent3", "Agent4"})

SURVEY_QUESTIONS = [
    ("fairness", "scale",
     "How fair did your opponents feel? (1 = very unfair, 5 = very fair)"),
    ("exploitability", "scale",
     "How easy were they to take advantage of? (1 = impossible, 5 = very easy)"),
    ("strange_behaviour", "text",
     "Did an opponent do anything that looked buggy or strange?"),
    ("unreasonable_trades", "text",
     "Did any offer or reply feel unreasonable?"),
    ("other", "text", "Anything else worth telling us?"),
]


class AnnouncingAgent(Agent):
    """Wrap an agent so a person can see when it is waiting on a model.

    A language-model opponent can take seconds per decision and silently falls
    back to a rule-based policy once its quota is gone. Both of those are
    invisible from the other side of the table, so this says them out loud.
    """

    def __init__(self, inner: Agent, label: str) -> None:
        self.inner = inner
        self.label = label
        self.policy_name = getattr(inner, "policy_name", type(inner).__name__)
        self._reported_fallback = False

    def plant(self, player: Player, bean: str) -> int:
        return self._announce(self.inner.plant, player, bean)

    def harvest(self, player: Player) -> int | None:
        return self._announce(self.inner.harvest, player)

    def propose(self, turn: Turn, responder_index: int) -> TradeOffer | None:
        return self._announce(self.inner.propose, turn, responder_index)

    def respond(self, turn: Turn, offer: TradeOffer) -> bool:
        return self._announce(self.inner.respond, turn, offer)

    def wants_second_plant(self, player: Player) -> bool:
        return self.inner.wants_second_plant(player)

    def begin_turn(self, turn: Turn) -> None:
        self.inner.begin_turn(turn)

    def notify(self, message: str) -> None:
        self.inner.notify(message)

    def notify_phase(self, turn: Turn, phase: str) -> None:
        self.inner.notify_phase(turn, phase)

    def _announce(self, call: Callable, *args: object):
        print(f"  ...{self.label} is thinking", flush=True)
        result = call(*args)
        reason = getattr(self.inner, "api_unavailable", None)
        if reason and not self._reported_fallback:
            self._reported_fallback = True
            print(
                f"\n  !! {self.label} can no longer reach its language model and\n"
                f"     is playing as a rule-based agent for the rest of the game.\n"
                f"     Reason: {reason}\n",
                flush=True,
            )
        return result


def ask(
    label: str,
    options: str,
    parse: Callable[[str], object],
    *,
    input_func: Callable[[str], str] | None = None,
) -> object:
    """Prompt until the answer parses, using the in-game bracket convention."""

    reader = input_func if input_func is not None else input
    rejected = 0
    while rejected < MAX_REPROMPTS:
        try:
            text = reader(f"{label} [{options}]: ").strip()
        except EOFError:
            raise HumanQuit("input ended during setup") from None
        if text.lower() in {"q", "quit", "exit"}:
            raise HumanQuit("the player chose to stop")
        try:
            return parse(text)
        except ValueError as exc:
            rejected += 1
            print(f"  {exc}")
    raise HumanQuit(f"no usable answer after {MAX_REPROMPTS} attempts")


def _nonempty(text: str) -> str:
    if not text:
        raise ValueError("Please type something")
    return text


def _in_range(text: str, low: int, high: int) -> int:
    try:
        value = int(text)
    except ValueError:
        raise ValueError(f"Enter a number from {low} to {high}") from None
    if not low <= value <= high:
        raise ValueError(f"Enter a number from {low} to {high}")
    return value


def _opponent(text: str) -> str:
    if text in OPPONENT_CHOICES:
        return OPPONENT_CHOICES[text][0]
    for name, _ in OPPONENT_CHOICES.values():
        if text.lower() == name.lower():
            return name
    raise ValueError(f"Choose one of: {'/'.join(OPPONENT_CHOICES)}")


def build_llm_client(
    policies: list[str],
    *,
    budget_calls: int | None,
    budget_usd: float | None,
    input_rate: float | None,
    output_rate: float | None,
    skip_health_check: bool,
) -> LLMClient | None:
    """Build one shared client for the model seats, and check it answers once.

    One client for the whole table means one budget covers the whole table. The
    health check happens before the game so a tester is never told afterwards
    that the opponent they were studying had been a fallback policy all along.
    """

    if not any(policy in LLM_POLICIES for policy in policies):
        return None

    budget = None
    if budget_calls is not None or budget_usd is not None:
        budget = LLMBudget(max_cost_usd=budget_usd, max_calls=budget_calls)
    try:
        config = LLMConfig.from_env(
            input_cost_per_million_tokens=input_rate,
            output_cost_per_million_tokens=output_rate,
        )
    except RuntimeError as exc:
        raise SystemExit(
            f"\n{exc}\n"
            "Agent3 and Agent4 need LLM_API_KEY, LLM_MODEL and LLM_BASE_URL in\n"
            ".env or your shell. Pick Agent1 or Agent2 to play offline.\n"
        ) from None
    try:
        client = LLMClient(config, budget=budget)
    except RuntimeError as exc:
        raise SystemExit(f"\n{exc}\nPick Agent1 or Agent2 to play offline.\n")

    if not skip_health_check:
        print(f"\nChecking the language model ({config.model})...", flush=True)
        try:
            reply = client.complete('Reply with only this JSON object: {"ok": true}')
        except Exception as exc:  # the provider can fail in many ways
            log_event("human.llm_health_check", ok=False, model=config.model,
                      error=type(exc).__name__)
            print(
                f"  the model did not answer: {type(exc).__name__}: {exc}\n"
                "  Agent3 and Agent4 would spend the game on their rule-based\n"
                "  fallback, so this game is not worth logging as an LLM game.",
                flush=True,
            )
            answer = ask("  Play anyway?", "y/n", lambda text: _parse_yes_no(text))
            if not answer:
                raise SystemExit("Stopped before starting.")
        else:
            log_event("human.llm_health_check", ok=True, model=config.model,
                      latency_seconds=reply.latency_seconds)
            print(f"  ok, answered in {reply.latency_seconds:.1f}s", flush=True)

    return client


def _parse_yes_no(text: str) -> bool:
    lowered = text.lower()
    if lowered in {"y", "yes"}:
        return True
    if lowered in {"n", "no"}:
        return False
    raise ValueError("Answer y or n")


def run_survey(*, input_func: Callable[[str], str] | None = None) -> dict[str, object]:
    """Ask the short fairness questionnaire and return the answers."""

    print(
        "\nFive quick questions. Press Enter to skip any of them.\n"
        "Your answers go into the game log next to what you played."
    )
    answers: dict[str, object] = {}
    for key, kind, question in SURVEY_QUESTIONS:
        print(f"\n  {question}")
        if kind == "scale":
            answers[key] = ask(
                "  your answer", "1/2/3/4/5, or blank to skip",
                lambda text: None if not text else _in_range(text, 1, 5),
                input_func=input_func,
            )
        else:
            answers[key] = ask(
                "  your answer", "blank to skip",
                lambda text: text or None,
                input_func=input_func,
            )
    return answers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", help="Your name, as it appears in the log")
    parser.add_argument(
        "--opponents", nargs="+", metavar="AGENT",
        help="Skip the setup questions, e.g. --opponents Agent1 Agent2",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"Deck shuffle seed (default {DEFAULT_SEED})")
    parser.add_argument("--full", action="store_true",
                        help="Play a whole game instead of a short one")
    parser.add_argument("--max-turns", type=int, default=None,
                        help="Explicit turn limit, overriding --full/--short")
    parser.add_argument("--tester-id", help="Label for this tester in the log")
    parser.add_argument("--log", type=Path, default=None,
                        help="Event log path (default results/human/<id>-<time>.jsonl)")
    parser.add_argument("--seat", type=int, default=0,
                        help="Which seat you take, counting from 0")
    parser.add_argument("--no-survey", action="store_true",
                        help="Skip the post-game questions")
    parser.add_argument("--budget-calls", type=int, default=400,
                        help="Cap on successful model calls for this game")
    parser.add_argument("--budget-usd", type=float, default=None,
                        help="Cap on estimated model spend for this game")
    parser.add_argument("--input-rate", type=float, default=None,
                        help="USD per million input tokens, for cost estimates")
    parser.add_argument("--output-rate", type=float, default=None,
                        help="USD per million output tokens, for cost estimates")
    parser.add_argument("--skip-health-check", action="store_true",
                        help="Do not test the model before playing")
    args = parser.parse_args()

    print("\n" + "=" * 72)
    print("BOHNANZA - you against the agents")
    print("=" * 72)
    print(RULES_SUMMARY)
    print("\nType 'help' at any prompt for the commands, or 'q' to stop.\n")

    try:
        name = args.name or ask("Your name", "e.g. Annie", _nonempty)
        if args.opponents:
            unknown = [a for a in args.opponents if a not in AGENT_TYPES]
            if unknown:
                parser.error(
                    f"unknown agents: {', '.join(unknown)}; "
                    f"choose from {', '.join(sorted(AGENT_TYPES))}"
                )
            opponents = list(args.opponents)
        else:
            print("\nWho do you want to play against?")
            for key, (agent_name, blurb) in OPPONENT_CHOICES.items():
                print(f"  {key}) {agent_name} - {blurb}")
            count = ask("\nHow many opponents?", "1/2/3",
                        lambda text: _in_range(text, 1, 3))
            opponents = [
                ask(f"  opponent {index + 1}", "/".join(OPPONENT_CHOICES), _opponent)
                for index in range(count)
            ]

        seats = len(opponents) + 1
        if not 0 <= args.seat < seats:
            parser.error(f"--seat must be between 0 and {seats - 1}")

        max_turns = args.max_turns
        if max_turns is None and not args.full:
            max_turns = SHORT_GAME_TURNS_PER_PLAYER * seats
    except HumanQuit as exc:
        print(f"\nStopped: {exc}")
        return

    labels: list[str] = []
    waiting = list(opponents)
    for index in range(seats):
        labels.append(name if index == args.seat else waiting.pop(0))

    tester_id = args.tester_id or name
    log_path = args.log
    if log_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        safe_id = "".join(c if c.isalnum() or c in "-_" else "-" for c in tester_id)
        log_path = Path("results/human") / f"{safe_id}-{stamp}.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # The handler flushes each record, so an abandoned game still leaves a
    # readable log. Configure it before the health check so that result is
    # recorded too.
    configure_json_logging(str(log_path))

    print(f"\nLogging this game to {log_path}")
    print(f"Seats: {', '.join(f'{label}#{i + 1}' for i, label in enumerate(labels))}")
    print(
        f"Game length: {'full game' if max_turns is None else f'{max_turns} turns'}"
        f"   seed: {args.seed}"
    )

    log_event(
        "human.session",
        tester_id=tester_id,
        human_name=name,
        human_seat=args.seat,
        opponents=list(opponents),
        seat_labels=labels,
        seed=args.seed,
        max_turns=max_turns,
        started_at=datetime.now(timezone.utc).isoformat(),
    )

    try:
        client = build_llm_client(
            opponents,
            budget_calls=args.budget_calls,
            budget_usd=args.budget_usd,
            input_rate=args.input_rate,
            output_rate=args.output_rate,
            skip_health_check=args.skip_health_check,
        )
    except HumanQuit as exc:
        print(f"\nStopped: {exc}")
        disable_json_logging()
        return

    llm_types = {"Agent3": Agent3, "Agent4": Agent4}
    entries: list[Agent] = []
    for index, label in enumerate(labels):
        if index == args.seat:
            entries.append(HumanAgent(name, seat=args.seat))
            continue
        if label in LLM_POLICIES:
            # One agent per seat, so two model seats keep separate fallback
            # state, while the shared client keeps one budget for both.
            entries.append(AnnouncingAgent(
                llm_types[label](client), f"{label}#{index + 1}"
            ))
        else:
            entries.append(AGENT_TYPES[label]())

    result = None
    try:
        result = play_game(
            entries, seed=args.seed, labels=labels, max_turns=max_turns
        )
    except HumanQuit as exc:
        print(f"\nGame abandoned: {exc}")
        log_event("human.abandoned", tester_id=tester_id, reason=str(exc))
    except KeyboardInterrupt:
        print("\nGame interrupted.")
        log_event("human.abandoned", tester_id=tester_id, reason="keyboard interrupt")

    if result is not None:
        print()
        print(render_scores(result.final_scores, result.winner))
        print(f"\nPlayed {result.total_turns} turns.")

    if not args.no_survey:
        try:
            answers = run_survey()
            log_event("human.survey", tester_id=tester_id,
                      game_id=result.game_id if result else None,
                      completed=result is not None, answers=answers)
            print("\nThank you. Your answers are in the log.")
        except (HumanQuit, KeyboardInterrupt):
            print("\nSurvey skipped.")

    disable_json_logging()
    print(f"\nLog written to {log_path}")
    if result is not None:
        print(
            "Check it with:\n"
            f"  python3 scripts/check_game_log.py {log_path}"
        )


if __name__ == "__main__":
    main()
