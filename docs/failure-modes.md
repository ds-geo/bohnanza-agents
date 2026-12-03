# Failure modes

Notes for the Phase 5 preliminary runs. Event names refer to the JSONL
event log; per-game counts of each mode are recorded in
`results/llm-batch.json` (or `results/llm-vs-agent2.json`).

## LLM output failures (all recovered via `llm.fallback`)

`LLMAgent` never lets a bad model reply reach the engine: every failure
logs an `llm.fallback` event with the decision type and error, and the
move is delegated to the `RuleBasedAgent` fallback. Observed and
anticipated categories:

- **Unparseable reply** — prose, markdown chatter, or truncated output
  with no JSON object. `parse_action` raises `LLMParseError`
  (`error: "LLMParseError"` in the fallback event). `parse_action`
  tolerates code fences and a single embedded `{...}` span, so this only
  fires on genuinely malformed output.
- **Illegal plant/harvest index** — a `{"field": n}` that is out of
  range, empty (for harvest), or does not accept the bean (for plant).
  `error: "ValueError"` with a detail message.
- **Malformed offer shape** — `give`/`take` not lists, empty on both
  sides, unknown `give_source`, or indices out of range for the hand or
  face-up row. Raised as `ValueError` before a `TradeOffer` is built, so
  these never reach the trade stream.
- **Validator rejection** — an offer that is structurally fine but
  breaks trade rules lands in the log as `trade.responded` with
  `valid: false` and a `validation_error` string, then `trade.rejected`.
- **Hallucinated cards/hands** — the model offers or requests indices
  for cards that do not exist. Bounded by `_check_indices` (proposer
  side) and `TradeValidator` (both sides); any index past the end of the
  real hand or face-up row fails validation.

## Transport and quota failures

- `llm.failed` is logged when a call exhausts retries (HTTP 429/5xx,
  timeouts). The decision falls back the same way, so a game always
  finishes — but from that point on the "LLM" player is really playing
  the Agent 1 policy.
- The Gemini free-tier key used for the first batch has a low
  requests-per-day cap per model (`gemini-flash-latest` /
  `gemini-3.8-flash`: 20/day; the lite models are higher). A game needs
  roughly 150-300 calls, so the quota can run out mid-batch. The runner
  stops early when a game completes zero successful LLM calls, and the
  per-game `llm_calls`/`llm_fallbacks` fields show how much of each game
  was genuinely model-driven. Games with a high fallback count should
  be treated as degraded, not as clean LLM results.

## Policy-level failure modes (rule agents)

- **Agent 1 never trades.** It proposes nothing and auto-rejects any
  offer that asks for a card back, so every Agent2 offer in the
  150-game batch was rejected. Its losses are purely from planting and
  harvesting, not negotiation.
- **Forced 0-coin harvests.** The hand-order rule forces harvests of
  unripe fields; `player.harvested` events with `coins_earned: 0` are
  common early in games.
- **Wasteful pending planting.** Pending traded cards must be planted in
  order, which can force a harvest of a field that was just extended
  (e.g. plant traded Blue onto a Blue field, then immediately harvest
  both for 0 coins to make room for the next pending bean).

## How to check a log

```sh
# fallbacks by decision type
python3 -c "import json,collections
c=collections.Counter()
for l in open('results/llm-events.jsonl'):
    e=json.loads(l)
    if e['event']=='llm.fallback': c[(e['decision'],e['error'])]+=1
print(c)"

# invalid offers that survived shape checks
grep '"valid": false' results/llm-events.jsonl
```
