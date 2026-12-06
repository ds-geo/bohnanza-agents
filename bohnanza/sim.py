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
from .trade import TradeValidator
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


@dataclass
class BatchSummary:
    matchup: list[str]
    games: int
    wins: dict[str, int]
    average_scores: dict[str, float]
    average_turns: float
    results: list[dict]


def play_game(agent_names: Sequence[str | Agent], *, seed: int | None = None) -> GameResult:
    """Play one complete game using named built-in policies or agent instances."""
    if len(agent_names) < 2:
        raise ValueError("A matchup needs at least two agents")
    agents: list[Agent] = []
    labels: list[str] = []
    for entry in agent_names:
        if isinstance(entry, str):
            try:
                agents.append(AGENT_TYPES[entry]())
            except KeyError as exc:
                raise ValueError(f"Unknown agent: {exc.args[0]}") from exc
            labels.append(entry)
        else:
            agents.append(entry)
            labels.append(type(entry).__name__)

    player_names = [f"{name}#{index + 1}" for index, name in enumerate(labels)]
    game = Game(GameConfig(player_names=player_names, seed=seed))
    log_event("game.started", game_id=game.game_id, players=player_names,
              policies=labels, seed=seed)
    while not game.is_over:
        turn = game.start_turn()
        player = turn.active_player
        agent = agents[turn.active_index]

        planted = 0
        while player.hand and planted < 2:
            bean = player.hand[0]
            if player.needs_harvest_to_plant(bean):
                field_index = agent.harvest(player)
                if field_index is None:
                    raise RuntimeError("Agent could not free a field for forced planting")
                turn.harvest(turn.active_index, field_index)
            field_index = agent.plant(player, bean)
            turn.plant_from_hand(field_index)
            planted += 1
        turn.end_plant_phase()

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
                        policy=labels[offer.proposer],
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
                        policy=labels[offer.responder],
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

        turn.end_trade_phase()
        for index, pending in turn.pending.items():
            while pending:
                bean = pending[0]
                target = agents[index]
                if game.players[index].needs_harvest_to_plant(bean):
                    field_index = target.harvest(game.players[index])
                    if field_index is None:
                        raise RuntimeError("Agent could not free a field for pending planting")
                    turn.harvest(index, field_index)
                field_index = target.plant(game.players[index], bean)
                turn.plant_pending(index, 0, field_index)
        turn.end_plant_traded_phase()
        turn.draw_three()
        game.end_turn()

    result = game.finalize()
    result_labels = _result_labels(labels)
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
