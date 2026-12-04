#!/usr/bin/env python3
"""Check a Bohnanza JSONL game log for rule and consistency violations.

Reads the events emitted by ``configure_json_logging`` and flags, per game:

- cards appearing or disappearing outside a legal transition (hand order,
  pending order, harvest discard sets, draw appends, trade transfers)
- an invalid trade being accepted, or an accepted/rejected trade whose
  outcome event does not match the offer
- a responder receiving more than one offer in a single turn
- field contents that mix bean types
- coin totals that go down, or harvest payouts that do not match the
  beanometer for the harvested field
- turn numbers that do not match the enclosing ``turn.started`` span

Exit code is non-zero when any violation is found. Events from older log
versions that lack fields a check needs are skipped rather than flagged.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bohnanza.cards import coins_for


def _multiset(cards) -> Counter:
    return Counter(cards or [])


def _fields_beans(fields) -> Counter:
    beans: Counter = Counter()
    for bean_field in fields or []:
        beans.update(bean_field.get("beans") or [])
    return beans


def _same_fields(a, b) -> bool:
    """Two field snapshots describe the same fields."""

    def key(field):
        return (field.get("bean_type"), list(field.get("beans") or []))

    return [key(f) for f in a or []] == [key(f) for f in b or []]


class Checker:
    def __init__(self) -> None:
        self.violations: list[str] = []
        self.states: dict[str, dict] = {}
        self.offers_this_turn: Counter = Counter()
        self.current_turn: int | None = None
        self.game_open = False

    def flag(self, index: int, message: str) -> None:
        self.violations.append(f"line {index}: {message}")

    def _player_snapshot(self, raw: dict) -> dict:
        return {
            "hand": list(raw.get("hand") or []),
            "pending": list(raw.get("pending") or []),
            "fields": [
                {
                    "bean_type": f.get("bean_type"),
                    "beans": list(f.get("beans") or []),
                }
                for f in raw.get("fields") or []
            ],
            "coins": raw.get("coins", 0),
        }

    def _take_players(self, event: dict, index: int) -> dict[str, dict]:
        """Snapshots from player-list or single-player events, checked inline."""

        snapshots: dict[str, dict] = {}
        if "players" in event:
            for raw in event["players"]:
                if not isinstance(raw, dict) or "hand" not in raw:
                    continue
                name = raw.get("player") or raw.get("name")
                state = self._player_snapshot(raw)
                old = self.states.get(name)
                if "pending" not in raw and old:
                    state["pending"] = old["pending"]
                snapshots[name] = state
        elif "player" in event and "hand" in event:
            snapshots[event["player"]] = self._player_snapshot(event)
        for name, state in snapshots.items():
            for field_index, bean_field in enumerate(state["fields"]):
                mixed = {b for b in bean_field["beans"]} - {bean_field["bean_type"]}
                if bean_field["bean_type"] is None and bean_field["beans"]:
                    self.flag(index, f"{name} field {field_index} has beans but no type")
                elif mixed:
                    self.flag(index, f"{name} field {field_index} mixes beans {sorted(mixed)}")
            if state["coins"] < 0:
                self.flag(index, f"{name} coins went negative")
        return snapshots

    def _diff_hand(self, index, name, old, new, removed=(), added=(), where="hand"):
        expected = _multiset(old["hand"]) - _multiset(removed) + _multiset(added)
        if _multiset(new["hand"]) != expected:
            self.flag(
                index,
                f"{name} {where} changed unexpectedly: expected {sorted(expected)}, "
                f"got {sorted(new['hand'])}",
            )

    def check(self, index: int, event: dict) -> None:
        kind = event.get("event")
        turn = event.get("turn_number")
        if (
            turn is not None
            and self.current_turn is not None
            and turn != self.current_turn
            and kind not in ("turn.started", "game.scored", "game.finished",
                             "player.final_harvested")
        ):
            self.flag(index, f"{kind} has turn_number {turn} inside turn {self.current_turn}")

        snapshots = self._take_players(event, index)

        if kind == "game.started":
            violations = self.violations
            self.__init__()
            self.violations = violations
            self.game_open = True
            return

        if kind == "turn.started":
            self.current_turn = event.get("turn_number")
            self.offers_this_turn.clear()
            name = event.get("active_player")
            if name and "hand" in event:
                self.states[name] = {
                    **self.states.get(name, {"fields": [], "pending": [], "coins": 0}),
                    "hand": list(event["hand"]),
                }
            return

        if kind == "trade.offered":
            key = (self.current_turn, event.get("responder"))
            self.offers_this_turn[key] += 1
            if self.offers_this_turn[key] > 1:
                self.flag(
                    index,
                    f"responder {event.get('responder')} got a second offer "
                    f"in turn {self.current_turn}",
                )
            return

        if kind == "trade.responded":
            if event.get("valid") is False and event.get("accepted"):
                self.flag(index, "invalid trade was accepted")
            if event.get("validation_error") and event.get("valid") is not False:
                self.flag(index, "trade has validation_error but is marked valid")
            # Offer indices must resolve inside the snapshotted hands.
            players = {p.get("name"): self._player_snapshot(p)
                       for p in event.get("players") or []}
            proposer = players.get(event.get("proposer"))
            responder = players.get(event.get("responder"))
            if proposer and event.get("proposer_face_up") is False:
                expected = [proposer["hand"][i] for i in event.get("proposer_gives") or []
                            if 0 <= i < len(proposer["hand"])]
                if _multiset(expected) != _multiset(event.get("offered_beans")):
                    self.flag(index, "offered_beans do not match proposer hand indices")
            if responder:
                expected = [responder["hand"][i] for i in event.get("responder_gives") or []
                            if 0 <= i < len(responder["hand"])]
                if _multiset(expected) != _multiset(event.get("requested_beans")):
                    self.flag(index, "requested_beans do not match responder hand indices")
            for name, state in snapshots.items():
                self.states[name] = state
            return

        if kind == "trade.transferred":
            source = event.get("from_player")
            target = event.get("to_player")
            cards = _multiset(event.get("cards"))
            players = {p.get("player") or p.get("name"): self._player_snapshot(p)
                       for p in event.get("players") or []}
            new_source, new_target = players.get(source), players.get(target)
            old_source = self.states.get(source)
            old_target = self.states.get(target)
            if old_source and new_source:
                expected = _multiset(old_source["hand"]) - cards
                if _multiset(new_source["hand"]) not in (
                    expected, _multiset(old_source["hand"])
                ):
                    self.flag(index, f"{source} hand did not lose transferred cards")
            if old_target and new_target:
                old_pending, new_pending = old_target["pending"], new_target["pending"]
                if (new_pending[: len(old_pending)] != old_pending
                        or new_pending[len(old_pending):] != event.get("cards")):
                    self.flag(index, f"{target} pending did not gain transferred cards")
            for name, state in players.items():
                self.states[name] = state
            return

        if kind in ("player.planted", "player.planted_pending"):
            name = event.get("player")
            old = self.states.get(name)
            if old and snapshots:
                new = snapshots[name]
                if kind == "player.planted":
                    if old["hand"] and old["hand"][0] != event["bean"]:
                        self.flag(index, f"{name} planted {event['bean']} but front "
                                         f"card was {old['hand'][0]}")
                    self._diff_hand(index, name, old, new, removed=[event["bean"]])
                else:
                    if old["pending"] and old["pending"][0] != event["bean"]:
                        self.flag(index, f"{name} planted pending {event['bean']} but "
                                         f"queue head was {old['pending'][0]}")
                    if old["pending"]:
                        # Untraded face-up cards join pending silently at the end
                        # of the trade phase, so only the preserved prefix is
                        # checked.
                        remainder = old["pending"][1:]
                        if new["pending"][: len(remainder)] != remainder:
                            self.flag(index, f"{name} pending order changed unexpectedly")
                expected_fields = _fields_beans(old["fields"]) + _multiset([event["bean"]])
                if _fields_beans(new["fields"]) != expected_fields:
                    self.flag(index, f"{name} field beans changed unexpectedly on plant")
            for n, s in snapshots.items():
                self.states[n] = s
            return

        if kind in ("player.harvested", "player.final_harvested"):
            name = event.get("player")
            old = self.states.get(name)
            if old and snapshots:
                new = snapshots[name]
                field_index = event.get("field_index")
                if field_index is not None and field_index < len(old["fields"]):
                    old_field = old["fields"][field_index]
                    # Cards converted to coins leave play; the discard pile gets
                    # the rest of the harvested field.
                    earned = event.get("coins_earned") or 0
                    expected_discard = _multiset(old_field["beans"])
                    for _ in range(earned):
                        if old_field["bean_type"] in expected_discard:
                            expected_discard[old_field["bean_type"]] -= 1
                    expected_discard = +expected_discard
                    if expected_discard != _multiset(event.get("discarded")):
                        self.flag(index, f"{name} harvest discard set does not match "
                                         f"previous field contents")
                    if new["fields"][field_index]["beans"]:
                        self.flag(index, f"{name} harvested field {field_index} "
                                         f"is not empty")
                    expected = coins_for(
                        old_field["bean_type"] or "", len(old_field["beans"])
                    )
                    if expected != event.get("coins_earned"):
                        self.flag(index, f"{name} earned {event.get('coins_earned')} "
                                         f"coins, beanometer says {expected}")
                if new["coins"] - old["coins"] != event.get("coins_earned"):
                    self.flag(index, f"{name} coin delta does not match coins_earned")
            for n, s in snapshots.items():
                self.states[n] = s
            return

        if kind == "player.drew":
            # Drawing ends the turn; it also bounds the offer window in older
            # logs that have no turn.started events.
            self.offers_this_turn.clear()
            name = event.get("player")
            old = self.states.get(name)
            if old and snapshots:
                new = snapshots[name]
                cards = event.get("cards") or []
                if len(cards) > 3:
                    self.flag(index, f"{name} drew {len(cards)} cards")
                self._diff_hand(index, name, old, new, added=cards)
                if not _same_fields(old["fields"], new["fields"]):
                    self.flag(index, f"{name} fields changed during draw")
            for n, s in snapshots.items():
                self.states[n] = s
            return

        for name, state in snapshots.items():
            self.states[name] = state


def check_log(path: Path) -> list[str]:
    checker = Checker()
    violations: list[str] = []
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                violations.append(f"line {index}: unparseable JSON ({exc})")
                continue
            checker.check(index, event)
    return violations + checker.violations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    failed = False
    for log_path in args.logs:
        violations = check_log(log_path)
        if violations:
            failed = True
            print(f"{log_path}: {len(violations)} violation(s)")
            for violation in violations[:50]:
                print(f"  {violation}")
            if len(violations) > 50:
                print(f"  ... and {len(violations) - 50} more")
        else:
            print(f"{log_path}: OK")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
