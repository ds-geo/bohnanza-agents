"""Seeded simulation helpers for running agent matchups."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import json
from typing import Sequence

from .agents import Agent, Agent1, Agent2
from .events import log_event
from .game import Game, GameConfig, GameResult
from .llm_agent import Agent3, Agent4
from .player import Player
from .trade import TradeOffer, TradeValidator
from .turn import Turn


AGENT_TYPES: dict[str, type[Agent]] = {
    "Agent1": Agent1,
    "Agent2": Agent2,
    "Agent3": Agent3,
    "Agent4": Agent4,
}


def _template_offer_message(offer, turn: Turn) -> str:
    source = turn.face_up if offer.proposer_face_up else turn.players[offer.proposer].hand
    offered = [source[index] for index in offer.proposer_gives]
    requested = [
        turn.players[offer.responder].hand[index]
        for index in offer.responder_gives
    ]
    give_text = ", ".join(offered) or "no cards"
    take_text = ", ".join(requested) or "no cards"
    return f"I can offer {give_text} in exchange for {take_text}. Would that work for you?"


def _announce(agents: Sequence[Agent], turn: Turn, phase: str) -> None:
    """Tell every seat that the turn has entered a phase."""

    for agent in agents:
        agent.notify_phase(turn, phase)


def _report(agents: Sequence[Agent], actor_index: int | None, message: str) -> None:
    """Tell the seats other than ``actor_index`` what just happened.

    An agent acting on its own decision already knows what it chose, so the
    actor is skipped; pass ``None`` for events that belong to the whole table.
    Every built-in policy ignores this, which keeps batch runs unchanged.
    """

    for index, agent in enumerate(agents):
        if index != actor_index:
            agent.notify(message)


def _describe_field(player: Player, field_index: int) -> str:
    """A field's contents, named before a harvest empties it."""

    bean_field = player.fields[field_index]
    if bean_field.bean_type is None:
        return "empty"
    return f"{len(bean_field.beans)} {bean_field.bean_type}"


def _harvest_text(name: str, field_index: int, contents: str, earned: int) -> str:
    """One line reporting a harvest and what it paid."""

    return (
        f"{name} harvested field {field_index} ({contents}) for "
        f"{earned} coin{'' if earned == 1 else 's'}."
    )


def _trade_summary_text(
    turn: Turn,
    offer: TradeOffer,
    *,
    outcome: str,
) -> str:
    """One public line describing how a trade ended, for observing agents."""
    proposer = turn.players[offer.proposer].name
    responder = turn.players[offer.responder].name
    given = ", ".join(offer.offered_cards) or "nothing"
    taken = ", ".join(offer.requested_cards) or "nothing"
    source = " (face-up)" if offer.proposer_face_up else ""
    return (
        f"{proposer} offered {given}{source} to {responder} for {taken}: {outcome}."
    )


@dataclass
class BatchSummary:
    matchup: list[str]
    games: int
    wins: dict[str, int]
    average_scores: dict[str, float]
    average_turns: float
    results: list[dict]


def play_game(
    agent_names: Sequence[str | Agent],
    *,
    seed: int | None = None,
    labels: Sequence[str] | None = None,
    max_deck_exhaustions: int = 3,
    max_turns: int | None = None,
) -> GameResult:
    """Play one complete game using named built-in policies or agent instances.

    ``labels`` renames the seats for display and scoring, which lets a human
    player appear under their own name while ``policies`` in the event log
    still records which policy sat in each seat. ``max_turns`` ends the game
    early, which is what keeps an interactive session to a usable length.
    """
    if len(agent_names) < 2:
        raise ValueError("A matchup needs at least two agents")
    agents: list[Agent] = []
    policies: list[str] = []
    for entry in agent_names:
        if isinstance(entry, str):
            try:
                agents.append(AGENT_TYPES[entry]())
            except KeyError as exc:
                raise ValueError(f"Unknown agent: {exc.args[0]}") from exc
            policies.append(entry)
        else:
            agents.append(entry)
            # A policy may name itself, which keeps the log readable when an
            # agent is wrapped or when a person occupies the seat.
            policies.append(getattr(entry, "policy_name", type(entry).__name__))

    display_labels = list(labels) if labels is not None else list(policies)
    if len(display_labels) != len(agents):
        raise ValueError("labels must name every seat in the matchup")

    player_names = [f"{name}#{index + 1}" for index, name in enumerate(display_labels)]
    game = Game(GameConfig(
        player_names=player_names,
        seed=seed,
        max_deck_exhaustions=max_deck_exhaustions,
        max_turns=max_turns,
    ))
    log_event("game.started", game_id=game.game_id, players=player_names,
              policies=policies, labels=display_labels, seed=seed,
              max_deck_exhaustions=max_deck_exhaustions, max_turns=max_turns)
    while not game.is_over:
        turn = game.start_turn()
        player = turn.active_player
        agent = agents[turn.active_index]
        for observer in agents:
            observer.begin_turn(turn)

        _announce(agents, turn, "plant")
        planted = 0
        # Only the first card is compulsory; the second is the player's choice.
        while player.hand and planted < 2:
            if planted == 1 and not agent.wants_second_plant(player):
                _report(agents, turn.active_index,
                        f"{player.name} kept the next card in hand.")
                break
            bean = player.hand[0]
            if player.needs_harvest_to_plant(bean):
                field_index = agent.harvest(player)
                if field_index is None:
                    raise RuntimeError("Agent could not free a field for forced planting")
                harvested = _describe_field(player, field_index)
                earned = turn.harvest(turn.active_index, field_index)
                # The harvester hears this too: it chose the field, but the
                # coins it earned are news.
                _report(agents, None, _harvest_text(
                    player.name, field_index, harvested, earned))
            field_index = agent.plant(player, bean)
            turn.plant_from_hand(field_index)
            planted += 1
            _report(agents, turn.active_index,
                    f"{player.name} planted {bean} in field {field_index}.")
        turn.end_plant_phase()
        _announce(agents, turn, "trade")
        if turn.face_up:
            _report(agents, None,
                    f"face-up: {', '.join(turn.face_up)}.")

        # Each responder may receive at most one offer in this phase. Current
        # built-in policies make direct offers; validation guards future ones.
        for responder_index in range(len(game.players)):
            if responder_index == turn.active_index:
                continue
            offer = agent.propose(turn, responder_index)
            if offer is None:
                continue
            validator = TradeValidator(turn.players, turn.active_index, len(turn.face_up))
            valid, reason = validator.validate(offer)
            responder = agents[responder_index]
            proposer_source = (
                turn.face_up if offer.proposer_face_up
                else turn.players[offer.proposer].hand
                if 0 <= offer.proposer < len(turn.players)
                else []
            )
            offered_beans = [
                proposer_source[i] for i in offer.proposer_gives
                if 0 <= i < len(proposer_source)
            ]
            responder_hand = turn.players[responder_index].hand
            requested_beans = [
                responder_hand[i] for i in offer.responder_gives
                if 0 <= i < len(responder_hand)
            ]
            offer.validation_valid = valid
            offer.validation_error = reason or None
            offer.offered_cards = offered_beans
            offer.requested_cards = requested_beans
            offer.log_proposal(
                proposer_hand=list(turn.players[offer.proposer].hand)
                if 0 <= offer.proposer < len(turn.players) else None,
                responder_hand=list(responder_hand),
                face_up=list(turn.face_up),
            )
            transfers: list[dict[str, object]] = []
            accepted = False
            if valid:
                if not offer.message:
                    offer.message = _template_offer_message(offer, turn)
                    turn.add_negotiation_message(
                        offer.proposer,
                        offer.message,
                        target_index=offer.responder,
                        kind="offer",
                        source="template",
                        policy=policies[offer.proposer],
                        offer={
                            "proposer_source": "face_up" if offer.proposer_face_up else "hand",
                            "offered_indices": list(offer.proposer_gives),
                            "requested_indices": list(offer.responder_gives),
                        },
                    )
                accepted = responder.respond(turn, offer)
                if offer.response_message is None:
                    offer.response_message = (
                        "I accept this offer." if accepted
                        else "I decline this offer."
                    )
                    turn.add_negotiation_message(
                        offer.responder,
                        offer.response_message,
                        target_index=offer.proposer,
                        kind="acceptance" if accepted else "rejection",
                        source="template",
                        policy=policies[offer.responder],
                        offer={
                            "offered_cards": offered_beans,
                            "requested_cards": requested_beans,
                        },
                    )
            if not valid:
                offer.reject()
            elif accepted:
                offer.accept()
                if offer.proposer_gives:
                    moved = turn.transfer(
                        offer.proposer, offer.responder,
                        face_up_indices=offer.proposer_gives if offer.proposer_face_up else (),
                        hand_indices=() if offer.proposer_face_up else offer.proposer_gives,
                        trade_id=offer.trade_id,
                    )
                    transfers.append({
                        "from_player": turn.players[offer.proposer].name,
                        "to_player": turn.players[offer.responder].name,
                        "cards": moved,
                    })
                if offer.responder_gives:
                    moved = turn.transfer(
                        offer.responder, offer.proposer,
                        hand_indices=offer.responder_gives,
                        trade_id=offer.trade_id,
                    )
                    transfers.append({
                        "from_player": turn.players[offer.responder].name,
                        "to_player": turn.players[offer.proposer].name,
                        "cards": moved,
                    })
            else:
                offer.reject()
            offer.log_record(transfers)

            outcome = "rejected" if not valid else (
                "accepted" if accepted else "rejected"
            )
            if not valid:
                outcome = f"rejected as invalid ({reason})"
            # Both sides hear the outcome too: a proposer otherwise never
            # learns whether its offer was taken.
            summary = _trade_summary_text(turn, offer, outcome=outcome)
            _report(agents, None, summary)

        unclaimed = list(turn.face_up)
        turn.end_trade_phase()
        _announce(agents, turn, "plant_received")
        if unclaimed:
            _report(agents, None,
                    f"{player.name} keeps the unclaimed face-up "
                    f"{', '.join(unclaimed)}.")
        for index, pending in turn.pending.items():
            while pending:
                bean = pending[0]
                target = agents[index]
                owner = game.players[index]
                if owner.needs_harvest_to_plant(bean):
                    field_index = target.harvest(owner)
                    if field_index is None:
                        raise RuntimeError("Agent could not free a field for pending planting")
                    harvested = _describe_field(owner, field_index)
                    earned = turn.harvest(index, field_index)
                    _report(agents, None, _harvest_text(
                        owner.name, field_index, harvested, earned))
                field_index = target.plant(owner, bean)
                turn.plant_pending(index, 0, field_index)
                _report(agents, index,
                        f"{owner.name} planted {bean} in field {field_index}.")
        turn.end_plant_traded_phase()
        _announce(agents, turn, "draw")
        drawn = turn.draw_three()
        _report(agents, None,
                f"{player.name} drew {len(drawn)} "
                f"card{'' if len(drawn) == 1 else 's'} to the back of the hand.")
        game.end_turn()

    result = game.finalize()
    result_labels = _result_labels(display_labels)
    result.final_scores = {
        result_label: result.final_scores[player]
        for result_label, player in zip(result_labels, player_names)
    }
    result.winner = result_labels[player_names.index(result.winner)]
    log_event("game.finished", game_id=game.game_id, winner=result.winner,
              scores=result.final_scores,
              total_turns=result.total_turns, deck_exhaustions=result.deck_exhaustions)
    return result


def _result_labels(agent_names: Sequence[str]) -> list[str]:
    """Use policy names when unique and seat-qualified names for mirror games."""
    if len(set(agent_names)) == len(agent_names):
        return list(agent_names)
    return [f"{name}#{seat}" for seat, name in enumerate(agent_names, 1)]


def run_batch(
    matchup: Sequence[str] = ("Agent1", "Agent2"), *, games: int = 100,
    seed: int = 1,
) -> BatchSummary:
    """Run a reproducible batch; each game uses consecutive seeds."""
    if games <= 0:
        raise ValueError("games must be positive")
    totals: Counter[str] = Counter()
    wins: Counter[str] = Counter()
    results: list[dict] = []
    turn_total = 0
    result_labels = _result_labels(matchup)
    for offset in range(games):
        result = play_game(matchup, seed=seed + offset)
        wins[result.winner] += 1
        turn_total += result.total_turns
        totals.update(result.final_scores)
        results.append({"seed": seed + offset, **asdict(result)})
    return BatchSummary(
        matchup=list(matchup), games=games,
        wins={name: wins[name] for name in result_labels},
        average_scores={name: totals[name] / games for name in result_labels},
        average_turns=turn_total / games, results=results,
    )


def summary_json(summary: BatchSummary) -> str:
    """Serialize a batch summary as readable JSON."""
    return json.dumps(asdict(summary), indent=2, sort_keys=True)
