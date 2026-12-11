"""Text rendering for the human command-line game.

Every function here returns a string and reads nothing but the state it is
given, which keeps the screen testable without a terminal and keeps prompting
and printing in :mod:`bohnanza.human`.

Hands are public information in Bohnanza, so a player may read every hand.
Cards carry two numbers a player needs while deciding: how many of that bean
are in the deck, which is how plentiful it is, and the card counts at which it
starts paying each coin.
"""

from __future__ import annotations

from textwrap import wrap

from .cards import BEAN_TYPES_BY_NAME, coins_for
from .player import Player
from .trade import TradeOffer
from .turn import Turn

WIDTH = 72
"""Screen width, chosen to fit a default terminal without wrapping."""

RECENT_MESSAGES_SHOWN = 6
"""How many public negotiation messages the status block keeps on screen."""

PHASE_TITLES = {
    "plant": "1. PLANT FROM HAND",
    "trade": "2. TRADE",
    "plant_received": "3. PLANT WHAT YOU RECEIVED",
    "draw": "4. DRAW AND END TURN",
}
"""The turn phases, numbered so the order of play is visible on screen."""

PHASE_HINTS = {
    "plant": "the front card of the hand must be planted; the second is optional",
    "trade": "two cards are face up; offer cards, then plant what nobody took",
    "plant_received": "cards from trades and unclaimed face-up cards get planted",
    "draw": "three cards go on the back of the hand",
}

CARD_LEGEND = "cards: position:Bean [in deck | 4->1c = 4 cards pay 1 coin]"

RULES_SUMMARY = """\
BOHNANZA IN ONE SCREEN

Goal: finish with the most coins. Coins come from harvesting a field of beans.

Your hand is ORDERED and you may never reorder it. Each turn:
  1. Plant the FRONT card of your hand, and optionally the next one too.
     A bean can only go in a field that is empty or already grows that bean.
     If no field accepts it, you must harvest a field first to make room.
  2. Two cards are turned face up. Now you trade: you may offer cards from
     your hand or those face-up cards, and ask for cards from another hand.
     Cards you receive, and face-up cards nobody takes, must all be planted.
  3. Draw three cards onto the BACK of your hand.

Harvesting converts a field to coins using that bean's beanometer: more cards
of one bean are worth more coins, so a field you keep feeding pays better than
several thin ones. Harvesting a field too early earns nothing.

Trading matters because your hand order is fixed: a bean you cannot plant will
eventually reach the front and force you to break up a good field.

READING THE CARDS
A card prints as "2:Chili [18 | 3->1c 6->2c 8->3c 9->4c]": it sits at position
2, there are 18 Chili in the 130-card deck, and a Chili field pays 1 coin at 3
cards, 2 at 6, 3 at 8, and 4 at 9. A high deck count means the bean is easy to
collect; a low one means a field of it may never fill, which is why the rare
beans pay out after only a few cards."""

HELP_TEXT = """\
COMMANDS AVAILABLE AT ANY PROMPT
  help, ?    show this list
  rules      show the one-screen rules summary
  board      redraw the current board
  quit, q    abandon the game (the log keeps what was played)

ANSWERING PROMPTS
  Every prompt shows its accepted answers in brackets, e.g. [y/n/d].
  Where a prompt asks for card numbers, give them separated by spaces or
  commas, e.g. "0 2" or "0,2". Press Enter alone to choose no cards.

READING THE CARDS
  A card prints as "2:Chili [18 | 3->1c 6->2c 8->3c 9->4c]": position 2, 18
  of that bean in the deck, and a field of it pays 1 coin at 3 cards, 2 at 6,
  3 at 8 and 4 at 9.

TRADING
  You propose on your own turn, once per opponent. Answer "d" to stop being
  asked about the rest of this turn. Opponents may offer you a trade on their
  turn, and you accept or reject it."""


def deck_count(bean: str) -> int:
    """How many cards of one bean variety the deck holds."""

    return BEAN_TYPES_BY_NAME[bean].card_count


def beanometer(bean: str) -> str:
    """The card counts at which one bean variety starts paying each coin."""

    thresholds = BEAN_TYPES_BY_NAME[bean].beanometer
    return " ".join(
        f"{count}->{coins}c"
        for coins, count in enumerate(thresholds, start=1)
        if count is not None
    )


def bean_tag(bean: str) -> str:
    """The deck count and payout steps for a bean, in brackets.

    The coin values are spelled out because the rare beans skip the first
    one: a Garden field pays 2 coins at 2 cards and never pays only 1.
    """

    return f"[{deck_count(bean)} | {beanometer(bean)}]"


def bean_label(bean: str) -> str:
    """A bean spelled out for a prompt about one particular card."""

    return (
        f"{bean} ({deck_count(bean)} in the deck; "
        f"pays {beanometer(bean)})"
    )


def format_cards(cards: list[str], *, front_marker: str | None = None) -> str:
    """Number a card list so a player can refer to its positions."""

    if not cards:
        return "(none)"
    parts = []
    for index, bean in enumerate(cards):
        label = f"{index}:{bean} {bean_tag(bean)}"
        if front_marker and index == 0:
            label += f" <-{front_marker}"
        parts.append(label)
    return "   ".join(parts)


def format_card_list(
    cards: list[str],
    *,
    indent: str = "      ",
    front_marker: str | None = None,
) -> str:
    """The same cards one per line, which stays readable for a long hand."""

    if not cards:
        return f"{indent}(none)"
    lines = []
    for index, bean in enumerate(cards):
        marker = (
            f"  <- {front_marker}" if front_marker and index == 0 else ""
        )
        lines.append(
            f"{indent}{index}: {bean:<11} {bean_tag(bean)}{marker}"
        )
    return "\n".join(lines)


def render_fields(player: Player, *, indent: str = "      ") -> str:
    """One line per field, with what it would pay if harvested right now."""

    lines = []
    for index, bean_field in enumerate(player.fields):
        if bean_field.bean_type is None:
            lines.append(f"{indent}{index}: (empty)")
            continue
        bean = bean_field.bean_type
        count = len(bean_field.beans)
        coins = coins_for(bean, count)
        lines.append(
            f"{indent}{index}: {bean:<11} x{count:<2} "
            f"worth {coins}c now   {bean_tag(bean)}"
        )
    return "\n".join(lines)


def render_player(
    turn: Turn,
    player_index: int,
    *,
    viewer_index: int,
) -> str:
    """One player's coins, fields, hand, and cards awaiting planting."""

    player = turn.players[player_index]
    markers = []
    if player_index == viewer_index:
        markers.append("you")
    if player_index == turn.active_index:
        markers.append("active")
    suffix = f"  ({', '.join(markers)})" if markers else ""
    coins = f"{player.coins} coin{'' if player.coins == 1 else 's'}"
    lines = [f"  {player.name}: {coins}{suffix}"]
    lines.append("    fields:")
    lines.append(render_fields(player))
    front = "next to plant" if player_index == viewer_index else None
    lines.append(f"    hand ({len(player.hand)}):")
    lines.append(format_card_list(player.hand, front_marker=front))
    pending = turn.pending.get(player_index) or []
    if pending:
        lines.append("    awaiting planting:")
        lines.append(format_card_list(pending))
    return "\n".join(lines)


def wrapped(text: str, *, indent: str, hanging: str | None = None) -> str:
    """Text broken to the screen width, so a long message never wraps raggedly."""

    body = hanging if hanging is not None else indent
    pieces = wrap(
        text, width=WIDTH, initial_indent=indent, subsequent_indent=body,
    )
    return "\n".join(pieces) if pieces else indent.rstrip()


def render_messages(turn: Turn, *, limit: int = RECENT_MESSAGES_SHOWN) -> str:
    """The most recent public negotiation messages, oldest first."""

    recent = turn.negotiation_history[-limit:]
    if not recent:
        return ""
    lines = ["  recent table talk:"]
    for entry in recent:
        target = entry.get("target")
        to = f" to {target}" if target else ""
        lines.append(wrapped(
            f"{entry.get('speaker')}{to}: {entry.get('message')}",
            indent="    ", hanging="      ",
        ))
    return "\n".join(lines)


def render_phase(turn: Turn, phase: str, *, whose: str) -> str:
    """A banner naming the phase the turn has just entered."""

    title = PHASE_TITLES.get(phase, phase.replace("_", " ").upper())
    heading = f" turn {turn.turn_number} - {whose} - {title} "
    hint = PHASE_HINTS.get(phase)
    lines = ["", heading.center(WIDTH, "-")]
    if hint:
        lines.append(f"  ({hint})")
    return "\n".join(lines)


def render_status(turn: Turn, viewer_index: int) -> str:
    """The whole board from one player's seat, that seat listed first."""

    deck = turn.deck
    header = (
        f" turn {turn.turn_number}  |  {turn.active_player.name} is active  "
        f"|  phase {turn.phase.value} "
    )
    deck_line = (
        f"  deck: {deck.draw_count} to draw, {deck.discard_count} discarded, "
        f"reshuffled {deck.times_exhausted}x"
    )
    blocks = ["=" * WIDTH, header.center(WIDTH, "="), "=" * WIDTH, deck_line]
    if turn.face_up:
        blocks.append("  face-up cards:")
        blocks.append(format_card_list(turn.face_up, indent="    "))
    blocks.append("-" * WIDTH)
    # The viewer reads their own seat most often, so it goes on top.
    seats = [viewer_index] + [
        index for index in range(len(turn.players)) if index != viewer_index
    ]
    for position, index in enumerate(seats):
        if position:
            blocks.append("")
        blocks.append(render_player(turn, index, viewer_index=viewer_index))
    messages = render_messages(turn)
    if messages:
        blocks.append("")
        blocks.append(messages)
    blocks.append("-" * WIDTH)
    blocks.append(f"  {CARD_LEGEND}")
    blocks.append("=" * WIDTH)
    return "\n".join(blocks)


def describe_offer(turn: Turn, offer: TradeOffer) -> str:
    """The cards an offer moves, named rather than numbered."""

    source = (
        turn.face_up if offer.proposer_face_up
        else turn.players[offer.proposer].hand
    )
    given = [source[i] for i in offer.proposer_gives if 0 <= i < len(source)]
    responder_hand = turn.players[offer.responder].hand
    taken = [
        responder_hand[i] for i in offer.responder_gives
        if 0 <= i < len(responder_hand)
    ]
    where = " from the face-up cards" if offer.proposer_face_up else ""
    return (
        f"gives {', '.join(given) or 'nothing'}{where} "
        f"and asks for {', '.join(taken) or 'nothing'}"
    )


def render_offer(turn: Turn, offer: TradeOffer, *, plantable_for_free: bool) -> str:
    """An incoming offer, with what it would do to the responder's fields."""

    proposer = turn.players[offer.proposer]
    responder = turn.players[offer.responder]
    source = (
        turn.face_up if offer.proposer_face_up
        else turn.players[offer.proposer].hand
    )
    incoming = [source[i] for i in offer.proposer_gives if 0 <= i < len(source)]
    outgoing = [
        responder.hand[i] for i in offer.responder_gives
        if 0 <= i < len(responder.hand)
    ]
    where = " (from the face-up cards)" if offer.proposer_face_up else ""
    positions = (
        f" (hand {', '.join(str(i) for i in offer.responder_gives)})"
        if offer.responder_gives else ""
    )
    lines = [
        f"  {proposer.name} offers you a trade:",
        f"    you receive:  {_named_cards(incoming)}{where}",
        f"    you give up:  {_named_cards(outgoing)}{positions}",
    ]
    if offer.message:
        lines.append(wrapped(
            f'{proposer.name} says: "{offer.message}"',
            indent="    ", hanging="      ",
        ))
    if incoming:
        lines.append(
            "    you can plant everything you receive without losing coins"
            if plantable_for_free
            else "    WARNING: planting what you receive would force a harvest"
        )
    return "\n".join(lines)


def _named_cards(cards: list[str]) -> str:
    """Cards named with their deck count and payout steps, or ``nothing``."""

    if not cards:
        return "nothing"
    return ", ".join(f"{bean} {bean_tag(bean)}" for bean in cards)


def render_scores(scores: dict[str, int], winner: str) -> str:
    """The final table, highest score first."""

    if not scores:
        return "No scores recorded."
    width = max(len(name) for name in scores)
    lines = ["FINAL SCORES", "-" * 28]
    for name, score in sorted(scores.items(), key=lambda item: -item[1]):
        mark = "  <- winner" if name == winner else ""
        lines.append(f"  {name:<{width}}  {score:>3} coins{mark}")
    return "\n".join(lines)
