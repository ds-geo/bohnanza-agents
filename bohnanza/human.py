"""An agent driven by a person at a terminal.

``HumanAgent`` implements the same interface as the rule-based and LLM
policies, so the existing game loop runs a human seat with no special cases.
Reading and writing go through injected callables, which lets tests script a
whole game without a terminal.

Every prompt lists its accepted answers in brackets so there is one convention
to learn, and a few words work at any prompt: ``help``, ``rules``, ``board``,
and ``quit``.
"""

from __future__ import annotations

import sys
from typing import Callable, Sequence, TextIO

from .agents import Agent, plantable_for_free
from .cli_view import (
    HELP_TEXT,
    RULES_SUMMARY,
    WIDTH,
    bean_label,
    bean_tag,
    format_card_list,
    render_fields,
    render_offer,
    render_phase,
    render_status,
    wrapped,
)
from .player import Player
from .trade import TradeOffer, TradeValidator
from .turn import Turn, TurnPhase

QUIT_WORDS = frozenset({"q", "quit", "exit"})
HELP_WORDS = frozenset({"help", "?"})
MAX_MESSAGE_LENGTH = 500
MAX_REPROMPTS = 50
"""Give up on a prompt rather than loop forever on an input that never parses."""


class HumanQuit(Exception):
    """The player asked to stop, or input ended before the game finished."""


def _parse_word(text: str, accepted: dict[str, str]) -> str:
    """Resolve one word against a map of accepted spellings to canonical values."""

    try:
        return accepted[text.lower()]
    except KeyError:
        raise ValueError(
            f"Answer one of: {', '.join(sorted(set(accepted.values())))}"
        ) from None


def _parse_field(text: str, allowed: Sequence[int]) -> int:
    """Resolve a field number, which must be one of the listed fields."""

    try:
        value = int(text)
    except ValueError:
        raise ValueError(f"Enter a field number: {_number_list(allowed)}") from None
    if value not in allowed:
        raise ValueError(f"Choose one of these fields: {_number_list(allowed)}")
    return value


def _parse_card_numbers(text: str, count: int) -> list[int]:
    """Resolve a possibly empty list of distinct card numbers."""

    if not text:
        return []
    chosen: list[int] = []
    for token in text.replace(",", " ").split():
        try:
            value = int(token)
        except ValueError:
            raise ValueError(f"{token!r} is not a card number") from None
        if not 0 <= value < count:
            raise ValueError(
                f"There is no card {value} here"
                + (f" (0 to {count - 1})" if count else " (no cards)")
            )
        if value in chosen:
            raise ValueError(f"Card {value} is listed twice")
        chosen.append(value)
    return chosen


def _parse_message(text: str) -> str | None:
    """Resolve an optional public message."""

    if not text:
        return None
    if len(text) > MAX_MESSAGE_LENGTH:
        raise ValueError(f"Keep it to {MAX_MESSAGE_LENGTH} characters or fewer")
    return text


def _choices(values: Sequence[int]) -> str:
    """Field numbers as bracket options, matching the ``y/n`` prompt style."""

    return "/".join(str(value) for value in values) or "none"


def _number_list(values: Sequence[int]) -> str:
    return ", ".join(str(value) for value in values) or "none"


def _or_list(values: Sequence[int]) -> str:
    """Field numbers as prose, e.g. ``0``, ``0 or 1``, ``0, 1 or 2``."""

    if not values:
        return "none"
    if len(values) == 1:
        return str(values[0])
    head = ", ".join(str(value) for value in values[:-1])
    return f"{head} or {values[-1]}"


class HumanAgent(Agent):
    """Ask a person at a terminal for every decision in their seat."""

    policy_name = "Human"

    def __init__(
        self,
        name: str = "You",
        *,
        seat: int | None = None,
        input_func: Callable[[str], str] | None = None,
        out: TextIO | None = None,
    ) -> None:
        self.name = name
        self._seat = seat
        # Both are resolved per call rather than captured here, so a caller
        # that redirects stdio after building the agent still gets heard.
        self._input = input_func
        self._out = out
        self._turn: Turn | None = None
        self._skip_rest_of_trade_phase = False
        self._board_shown_this_trade_phase = False

    # Observing the game.

    def begin_turn(self, turn: Turn) -> None:
        self._turn = turn
        self._skip_rest_of_trade_phase = False
        self._board_shown_this_trade_phase = False
        our_turn = turn.active_index == self._seat_index()
        whose = "YOUR TURN" if our_turn else f"{turn.active_player.name}'s turn"
        self._write("\n" + f"  {whose}  ".center(WIDTH, "#"))
        if our_turn:
            self._show_board(turn)

    def notify(self, message: str) -> None:
        self._write(wrapped(f"- {message}", indent="    ", hanging="      "))

    def notify_phase(self, turn: Turn, phase: str) -> None:
        self._turn = turn
        whose = (
            "your turn" if turn.active_index == self._seat_index()
            else f"{turn.active_player.name}'s turn"
        )
        self._write(render_phase(turn, phase, whose=whose))

    # Decisions.

    def wants_second_plant(self, player: Player) -> bool:
        self._remember_seat_of(player)
        bean = player.hand[0]
        self._write(f"\n  Next in your hand: {bean}")
        self._write(f"    {bean_tag(bean)}")
        if player.needs_harvest_to_plant(bean):
            self._write(
                "  No field accepts it, so planting it would force a harvest "
                "first."
            )
        else:
            legal = player.legal_fields(bean)
            self._write(f"  It would go in field {_or_list(legal)}.")
        self._write(
            "  The second plant is optional. Keeping the card leaves it at\n"
            "  the front of your hand for next turn."
        )
        return self._ask(
            "  Plant it as your optional second card?",
            "y/n",
            lambda text: _parse_word(text, {
                "y": "y", "yes": "y", "n": "n", "no": "n",
            }),
        ) == "y"

    def plant(self, player: Player, bean: str) -> int:
        self._remember_seat_of(player)
        legal = player.legal_fields(bean)
        if not legal:
            # The game loop harvests before planting, so this is a safety net.
            legal = list(range(len(player.fields)))

        from_pending = (
            self._turn is not None and self._turn.phase is TurnPhase.PLANT_TRADED
        )
        if from_pending:
            remaining = (
                len(self._turn.pending.get(self._seat_index()) or [])
                if self._turn is not None else 1
            )
            origin = (
                f"a card you received or nobody took ({remaining} left)"
            )
        else:
            origin = "the front of your hand"
        self._write(f"\n  Planting {bean}  {bean_tag(bean)}")
        self._write(f"  from {origin}.")
        self._write("  your fields:")
        self._write(render_fields(player))
        if len(legal) == 1:
            self._write(f"  only field {legal[0]} can take {bean}; planting there.")
            return legal[0]
        return self._ask(
            f"  Plant {bean} in which field?",
            _choices(legal),
            lambda text: _parse_field(text, legal),
        )

    def harvest(self, player: Player) -> int | None:
        self._remember_seat_of(player)
        occupied = [
            index for index, bean_field in enumerate(player.fields)
            if bean_field.beans
        ]
        if not occupied:
            return None
        self._write(
            "\n  No field can take the next bean, so a field must be harvested "
            "first.\n  Cards beyond the coins you earn are discarded."
        )
        self._write("  your fields:")
        self._write(render_fields(player))
        if len(occupied) == 1:
            self._write(f"  only field {occupied[0]} has beans; harvesting it.")
            return occupied[0]
        return self._ask(
            "  Harvest which field?",
            _choices(occupied),
            lambda text: _parse_field(text, occupied),
        )

    def propose(self, turn: Turn, responder_index: int) -> TradeOffer | None:
        self._turn = turn
        self._seat = turn.active_index
        if self._skip_rest_of_trade_phase:
            return None

        responder = turn.players[responder_index]
        # The face-up cards appeared since the turn opened, so the board is
        # worth one reprint here; later opponents in the same phase would only
        # see the same screen again, and "board" redraws it on request.
        if not self._board_shown_this_trade_phase:
            self._show_board(turn)
            self._board_shown_this_trade_phase = True
        answer = self._ask(
            f"  Offer a trade to {responder.name}?",
            "y/n/d",
            lambda text: _parse_word(text, {
                "y": "y", "yes": "y",
                "n": "n", "no": "n",
                "d": "d", "done": "d",
            }),
        )
        if answer == "d":
            self._skip_rest_of_trade_phase = True
            return None
        if answer == "n":
            return None

        offer = self._build_offer(turn, responder_index)
        if offer is None:
            return None

        message = self._ask(
            f"  Say something to {responder.name}?",
            "blank to skip",
            _parse_message,
        )
        if message:
            offer.message = message
            turn.add_negotiation_message(
                turn.active_index,
                message,
                target_index=responder_index,
                kind="offer",
                source="human",
                policy=self.policy_name,
                offer={
                    "proposer_source": "face_up" if offer.proposer_face_up else "hand",
                    "offered_indices": list(offer.proposer_gives),
                    "requested_indices": list(offer.responder_gives),
                },
            )
        return offer

    def respond(self, turn: Turn, offer: TradeOffer) -> bool:
        self._turn = turn
        self._seat = offer.responder
        responder = turn.players[offer.responder]
        source = (
            turn.face_up if offer.proposer_face_up
            else turn.players[offer.proposer].hand
        )
        incoming = [source[i] for i in offer.proposer_gives if 0 <= i < len(source)]

        if not self._board_shown_this_trade_phase:
            self._show_board(turn)
            self._board_shown_this_trade_phase = True
        self._write(render_offer(
            turn, offer,
            plantable_for_free=plantable_for_free(responder, incoming),
        ))
        accepted = self._ask(
            "  Accept this offer?",
            "a/r",
            lambda text: _parse_word(text, {
                "a": "a", "accept": "a", "y": "a", "yes": "a",
                "r": "r", "reject": "r", "n": "r", "no": "r",
            }),
        ) == "a"

        message = self._ask(
            f"  Say something back to {turn.players[offer.proposer].name}?",
            "blank to skip",
            _parse_message,
        )
        if message:
            offer.response_message = message
            turn.add_negotiation_message(
                offer.responder,
                message,
                target_index=offer.proposer,
                kind="acceptance" if accepted else "rejection",
                source="human",
                policy=self.policy_name,
                offer={
                    "offered_cards": incoming,
                    "requested_cards": [
                        responder.hand[i] for i in offer.responder_gives
                        if 0 <= i < len(responder.hand)
                    ],
                },
            )
        return accepted

    # Building a trade through the guided menu.

    def _build_offer(self, turn: Turn, responder_index: int) -> TradeOffer | None:
        """Collect, confirm, and validate one offer, or return ``None``."""

        proposer = turn.players[turn.active_index]
        responder = turn.players[responder_index]
        validator = TradeValidator(
            turn.players, turn.active_index, len(turn.face_up)
        )
        if not proposer.hand and not turn.face_up and not responder.hand:
            self._write(
                f"  neither you nor {responder.name} has a card to trade."
            )
            return None

        while True:
            from_face_up = False
            if turn.face_up:
                from_face_up = self._ask(
                    "  Give cards from your hand or the face-up cards?",
                    "h/f",
                    lambda text: _parse_word(text, {
                        "h": "h", "hand": "h",
                        "f": "f", "face": "f", "face-up": "f", "faceup": "f",
                    }),
                ) == "f"

            giveable = turn.face_up if from_face_up else proposer.hand
            where = "the face-up cards" if from_face_up else "your hand"
            self._write(f"  {where}:")
            self._write(format_card_list(giveable, indent="    "))
            if giveable:
                give = self._ask(
                    "  Which of those do you give away?",
                    "blank for none",
                    lambda text: _parse_card_numbers(text, len(giveable)),
                )
            else:
                self._write("  nothing to give from there; you can still ask.")
                give = []

            self._write(f"  {responder.name}'s hand:")
            self._write(format_card_list(responder.hand, indent="    "))
            if responder.hand:
                take = self._ask(
                    f"  Which of {responder.name}'s cards do you ask for?",
                    "blank for none",
                    lambda text: _parse_card_numbers(text, len(responder.hand)),
                )
            else:
                self._write(f"  {responder.name} has no cards to ask for.")
                take = []

            if not give and not take:
                self._write("  An offer has to involve at least one card.")
                retry = self._ask(
                    "  Try again?", "y/n",
                    lambda text: _parse_word(text, {
                        "y": "y", "yes": "y", "n": "n", "no": "n",
                    }),
                )
                if retry == "n":
                    return None
                continue

            given = ", ".join(giveable[i] for i in give) or "nothing"
            taken = ", ".join(responder.hand[i] for i in take) or "nothing"
            source = " (face-up)" if from_face_up else ""
            self._write("  your offer:")
            self._write(f"    you give:     {given}{source}")
            self._write(f"    you receive:  {taken}")
            if not take:
                self._write("    (giving cards away for nothing is allowed)")

            confirm = self._ask(
                "  Send this offer?",
                "y/e/c",
                lambda text: _parse_word(text, {
                    "y": "y", "yes": "y", "send": "y",
                    "e": "e", "edit": "e", "redo": "e",
                    "c": "c", "cancel": "c",
                }),
            )
            if confirm == "c":
                return None
            if confirm == "e":
                continue

            offer = TradeOffer(
                proposer=turn.active_index,
                responder=responder_index,
                proposer_gives=give,
                responder_gives=take,
                proposer_face_up=from_face_up,
            )
            valid, reason = validator.validate(offer)
            if valid:
                return offer
            self._write(f"  that offer is not legal: {reason}")

    # Terminal plumbing.

    def _ask(self, label: str, options: str, parse: Callable[[str], object]) -> object:
        """Prompt until the answer parses, handling the always-available words."""

        rejected = 0
        while rejected < MAX_REPROMPTS:
            raw = self._read(f"{label} [{options}]: ")
            text = raw.strip()
            lowered = text.lower()
            if lowered in QUIT_WORDS:
                raise HumanQuit("the player chose to stop")
            if lowered in HELP_WORDS:
                self._write(HELP_TEXT)
                continue
            if lowered == "rules":
                self._write(RULES_SUMMARY)
                continue
            if lowered == "board":
                self._show_board(self._turn)
                continue
            try:
                return parse(text)
            except ValueError as exc:
                rejected += 1
                self._write(f"  {exc}. Type help for the commands.")
        raise HumanQuit(f"no usable answer after {MAX_REPROMPTS} attempts")

    def _read(self, prompt: str) -> str:
        reader = self._input if self._input is not None else input
        try:
            return reader(prompt)
        except EOFError:
            raise HumanQuit("input ended before the game finished") from None

    def _write(self, text: str) -> None:
        print(text, file=self._out if self._out is not None else sys.stdout)

    def _show_board(self, turn: Turn | None) -> None:
        if turn is not None:
            self._write(render_status(turn, self._seat_index()))

    def _seat_index(self) -> int:
        return self._seat if self._seat is not None else 0

    def _remember_seat_of(self, player: Player) -> None:
        """Learn which seat this agent occupies from the player it is given."""

        if self._turn is None:
            return
        for index, seated in enumerate(self._turn.players):
            if seated is player:
                self._seat = index
                return
