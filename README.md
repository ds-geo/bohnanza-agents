# bohnanza-agents

## Game logs

The repo keeps the compact 100-game Agent1 vs Agent2 summary at
`results/agent1-vs-agent2.json` and JSONL event logs for recent test games in
`results/`.

## Capture game events

JSON event logging is opt-in. Configure it before game actions; each emitted
event is one JSON object on one line (JSONL):

```python
from bohnanza import configure_json_logging, disable_json_logging, play_game

configure_json_logging("game.jsonl")
result = play_game(["Agent1", "Agent2"], seed=42)
disable_json_logging()  # optional when the process continues running
```

Call `configure_json_logging()` with no path to write JSON lines to stderr.
Events include game start and score, turn markers, player state snapshots,
agent decisions, public dialogue messages, and trade records. Each complete
game played by the built-in runner receives a unique UUIDv4 `game_id`,
independent of its seed; its events and dialogue messages carry that ID.
Replaying a seed creates a new game ID.

Each trade has a unique `trade_id`. `trade.proposed` records the proposal and
the hand or face-up card order used to validate its indices. Exactly one
`trade.record` stores the final outcome and any cards transferred. Rejected
trades have an empty transfer list. Transfers are part of this record, not
separate trade events. Reconfiguring logging replaces and closes the previous
event handler.

Check a JSONL game log for trade inconsistencies, invalid accepted trades,
duplicate offers to a responder during one turn, card/index mismatches,
incorrect harvest payouts, and mixed-bean fields:

```sh
python scripts/check_game_log.py game.jsonl
```

## Run experiments

The built-in batch runner plays reproducible matchups using consecutive seeds:

```python
from bohnanza import run_batch

summary = run_batch(["Agent1", "Agent2"], games=100, seed=1)
print(summary.wins, summary.average_scores, summary.average_turns)
```

Or use the command line summary script. It prints wins, win rates, average
scores, and average turns; `--output` also saves every per-game result and seed
as JSON:

```sh
python scripts/summarize_batch.py --agents Agent1 Agent2 --games 100 --seed 1 \
  --output results/agent1-vs-agent2.json
```

When `--output` is provided, the script also writes a sibling JSONL event log
(`results/agent1-vs-agent2.jsonl` in this example). The result JSON includes
per-game and batch behavior summaries: trade acceptance by player, cards
exchanged, LLM success/failure/fallback counts, decision categories by player,
examples of both accepted and rejected trades, and samples of the public
negotiation messages. LLM agents attach a short message to an offer or response;
players share a game-long public transcript, and prompts include its 12 most
recent messages. Rule-based agents use labeled message templates. Use
`--events PATH` to choose a different event-log path.

Each `negotiation.message` records a public message with `game_id`,
`turn_number`, speaker, target, kind (`offer`, `acceptance`, or `rejection`),
source (`llm` or `template`), and message text. Every event during a turn also
has `active_player`, and `turn.started` marks the beginning of each turn.
Agent1 and Agent2 emit `agent.decision` events with the chosen action and a
stable `reason_code`; LLM decisions record the parsed action. These records
show selected actions, not private reasoning.

The logs include public dialogue and structured decisions, but do not include
model prompts or raw model replies. An LLM agent's raw response is parsed into
an action and discarded; it is not the same as the public message it may send
with an offer or response. API keys are never logged. The result JSON
aggregates rule decisions under `behavior.policy_decisions` and reports LLM
successes, failures, and fallbacks under `behavior.llm`.

### Run and log a game

From the repository root, run one game between any two built-in agents. This
example runs Agent1 vs Agent2:

```sh
python scripts/summarize_batch.py --agents Agent1 Agent2 --games 1 --seed 43 \
  --output results/agent1-vs-agent2.json
```

Change the `--agents` names and output filename for another matchup. For example,
these commands run Agent3 vs Agent2 or Agent4 vs Agent2:

```sh
python scripts/summarize_batch.py --agents Agent3 Agent2 --games 1 --seed 43 \
  --output results/agent3-vs-agent2.json
python scripts/summarize_batch.py --agents Agent4 Agent2 --games 1 --seed 43 \
  --output results/agent4-vs-agent2.json
```

Agent1 vs Agent2 needs no API configuration. For any matchup containing
Agent3 or Agent4, first configure a working provider key, model, and API base
URL in `.env` (see [LLM client setup](#llm-client-setup)). Agent3 uses the model
for proposing and answering trades; Agent4 uses it for every decision and can
make several calls per turn.

Each command writes a per-game result and behavior summary to the `--output`
JSON file and a full event log beside it with a `.jsonl` suffix. Reusing either
path replaces that file. Each per-game result includes the same `game_id` as
its event log. The result includes scores, trade outcomes, decision summaries,
and dialogue samples. For LLM matchups, check
`behavior.llm.successful_responses`, `failed_client_calls`, and
`fallback_decisions` to see whether calls succeeded or fell back. The game
continues with fallback decisions after a quota error or two consecutive
transient API failures, so a completed game alone does not mean the model calls
worked. To inspect generated negotiation text, check
`behavior.dialogue.messages_by_source.llm` and the dialogue examples in the
result JSON; rule-based and fallback messages are labeled `template`. In the
JSONL event log, filter for `event: "negotiation.message"` and
`source: "llm"` to see individual model-generated messages.

LLM offer and response actions may include a short natural-language message.
The public transcript is retained for the whole game, and each LLM prompt gets
up to its 12 latest messages. Messages are logged with their speaker, target,
turn, kind, and source (`llm` or `template`); rule-based and fallback actions
receive labeled template messages. Structured trade records keep the offered
and requested cards and the acceptance outcome alongside that dialogue.

For ad hoc Python games, capture events with
`configure_json_logging("game.jsonl")` as shown above. The CLI enables event
logging automatically when `--output` is provided.

### Run an LLM batch with a budget

`scripts/run_llm_batch.py` accepts an optional cap on successful model calls or
estimated USD spending. Supply both token rates when using a dollar cap:

```sh
python scripts/run_llm_batch.py --opponent Agent2 --games 20 --seed 1 \
  --input-rate INPUT_USD_PER_MILLION --output-rate OUTPUT_USD_PER_MILLION \
  --budget-usd 1.00 --budget-calls 500 \
  --log results/llm-events.jsonl --output results/llm-batch.json
```

`--budget-calls` works without token prices. `--budget-usd` depends on both
rates being set; without them the client cannot estimate spend. Because the
provider's actual token usage is only known after a response, one completed
request can take the total past the dollar limit. The batch runner applies its
budget to its `LLMAgent` client; a separate built-in LLM opponent uses its own
client unless both clients are explicitly given the same `LLMBudget` object in
Python.

## LLM client setup

The built-in transport uses Python's standard library, so there is no provider
SDK to install. Create an API key with a provider that supports the
OpenAI-compatible Chat Completions format, then put the key in `.env` or set it
in your shell. The client checks the process environment first, then looks for
`.env` in the working directory or repository root. Keep keys out of source
files and logs:

```sh
export LLM_API_KEY="your-provider-key"
```

You can instead store it in `.env` as `LLM_API_KEY=your-provider-key`; you do
not need to source the file manually.

Agents that call a model, `Agent3` and `Agent4`, also need a model name and API
root.
Both are required and are read from the same places as the key; building the
agent fails with an error naming the missing variable. A Gemini example using
its OpenAI-compatible endpoint:

```sh
LLM_API_KEY=your-gemini-key
LLM_MODEL=gemini-flash-latest
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
```

The current local `.env` sets `LLM_MODEL=gemini-3.1-flash-lite`. This records
the model used for the recent Agent3 test; it is not a documented price-based
model selection. Input and output token rates are not currently configured, so
the test result's `estimated_cost_usd` is `null`.

The client takes an explicit model name, API base URL, and optional
per-million-token rates. The default transport posts to
`{base_url}/chat/completions` with a bearer key. It retries transient
connection, timeout, rate-limit, and server errors. A provider response that
identifies an exhausted quota is reported as `LLMQuotaError` without retries.
An agent uses its fallback for the rest of the game after a quota error or two
consecutive transient provider failures, instead of repeatedly sending doomed
requests. Calls emit token, cost, attempt, and latency metadata through the
opt-in JSON event logger. Estimated cost is `null` unless both token prices are
configured. Prompts, raw model responses, and API keys are not logged.
LLM games must run in an environment with network access to the configured
provider. DNS and connection failures include their underlying reason in the
event log, which helps distinguish provider problems from local network blocks.

```python
from bohnanza import LLMClient, LLMConfig, configure_json_logging

configure_json_logging("llm-calls.jsonl")
client = LLMClient(LLMConfig(
    model="your-provider-model-name",
    base_url="https://provider.example/v1",
))
reply = client.complete("Return a short greeting.")
print(reply.text, reply.input_tokens, reply.output_tokens)
```

Cost estimates are available when both token rates are supplied in
`LLMConfig`; check the current model pricing before configuring them. The
transport can be injected into `LLMClient` for offline or mock usage. If a
provider uses a different request or response format, implement the
`LLMTransport` protocol and pass it to `LLMClient`.
