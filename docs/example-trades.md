# Annotated example trades

Two trades taken verbatim from JSONL game logs (`play_game` with
`configure_json_logging`), trimmed to the fields that matter.

## 1. Accepted — Agent2 vs Agent2, seed 1, turn 1

`Agent2#1` has hand `[Chili, Wax, Chili]` and fields `Blue x1`, `Wax x1`.
Its front card `Chili` is blocked: neither field grows Chili, so planting
it would force a harvest. `Agent2#2` has hand
`[Green, Chili, Chili, Stink, Blue]` and two empty fields.

```json
{"event": "trade.offered", "proposer": 0, "responder": 1,
 "proposer_gives": [0], "responder_gives": [4], "proposer_face_up": false}
{"event": "trade.responded", "proposer": "Agent2#1", "responder": "Agent2#2",
 "offered_beans": ["Chili"], "requested_beans": ["Blue"],
 "valid": true, "accepted": true}
{"event": "trade.transferred", "from_player": "Agent2#1",
 "to_player": "Agent2#2", "cards": ["Chili"]}
{"event": "trade.transferred", "from_player": "Agent2#2",
 "to_player": "Agent2#1", "cards": ["Blue"]}
{"event": "player.planted_pending", "player": "Agent2#1", "bean": "Blue",
 "fields": [{"bean_type": "Blue", "beans": ["Blue", "Blue"]}, ...]}
```

Why it works, from both sides:

- Proposer (`Agent2#1`): gives hand index 0 — its most urgent blocked
  card — and asks for `Blue`, which extends an existing field for free.
- Responder (`Agent2#2`): gives hand index 4 (`Blue`, at the back of its
  hand so giving it up adds no urgency) and receives `Chili`, which
  plants into an empty field at no cost. Its accept rule passes:
  incoming plantable for free, and remaining hand urgency does not
  increase.

This is the exact trade pattern Agent 2's urgency heuristic is designed
to find.

## 2. Rejected — Agent1 vs Agent2, seed 42, early game

`Agent2#2` has fields `Wax x1`, `Green x1` and hand
`[Wax, Green, Red]`; `Red` at index 2 is blocked. `Agent1#1` has fields
`Chili`, `Cocoa` and a six-card hand with `Wax` at index 1.

```json
{"event": "trade.offered", "proposer": 1, "responder": 0,
 "proposer_gives": [2], "responder_gives": [1]}
{"event": "trade.responded", "proposer": "Agent2#2", "responder": "Agent1#1",
 "offered_beans": ["Red"], "requested_beans": ["Wax"],
 "valid": true, "accepted": false}
{"event": "trade.rejected", "proposer": 1, "responder": 0}
```

Why it fails:

- The offer is *valid* and would help both sides (`Agent2#2` sheds a
  blocked `Red` for a `Wax` matching its field; `Agent1#1` could plant
  `Red` for free). 
- But `Agent1#1`'s accept rule rejects any offer with non-empty
  `responder_gives` — it only accepts pure gifts. This is why the
  Agent1-vs-Agent2 batch logs 0 accepted trades out of ~40 offers per
  game, and part of why Agent 2 wins 150/150: Agent 1 cannot convert
  opponent generosity into value and never unblocks its own hand.

## Where these live in the log

- `trade.offered` — raw indices only; resolve them against the hands in
  the following `trade.responded` snapshot (`offered_beans`,
  `requested_beans` are pre-resolved copies).
- `trade.responded` — full public state of both players, plus
  `valid`/`validation_error` and `accepted`.
- `trade.accepted`/`trade.rejected`, then one `trade.transferred` event
  per direction, then `player.planted_pending` events as the pending
  traded cards are planted in order.
