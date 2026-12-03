# bohnanza-agents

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
Events include game start and score, player hand/field/coin snapshots after
actions, trade offers and responses, and cards transferred. Reconfiguring
logging replaces and closes the previous event handler.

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
`--events PATH` to choose a different event-log path. The JSONL retains the full
transcript with structured actions and game-state snapshots; it does not include
prompts, raw model replies, or API keys.

### Run one Agent3 vs Agent2 game

From the repository root, make sure `.env` contains a working provider key,
model, and API base URL (see [LLM client setup](#llm-client-setup)), then run:

```sh
python scripts/summarize_batch.py --agents Agent3 Agent2 --games 1 --seed 43 \
  --output results/agent3-vs-agent2.json
```

This writes the per-game result and behavior summary to
`results/agent3-vs-agent2.json`, and the full JSONL event log to
`results/agent3-vs-agent2.jsonl`. Reusing these paths replaces the prior files.
The JSON includes trade offers and outcomes, message examples, and an LLM
summary. Count a run as an LLM run only when
`behavior.llm.successful_responses` is greater than zero and
`behavior.dialogue.messages_by_source.llm` is greater than zero. Check
`failed_client_calls` and `fallback_decisions` too. The game currently completes
with fallback decisions after a quota error or two consecutive transient API
failures, so a completed game alone does not mean the model calls worked.

LLM offer and response actions may include a short natural-language message.
The public transcript is retained for the whole game, and each LLM prompt gets
up to its 12 latest messages. Messages are logged with their speaker, target,
turn, kind, and source (`llm` or `template`); rule-based and fallback actions
receive labeled template messages. Structured trade records keep the offered
and requested cards and the acceptance outcome alongside that dialogue.

Built-in policy names are `Agent1` through `Agent4`. `Agent3` plants and
harvests with the `Agent2` policy but asks a model to propose and answer
trades; `Agent4` asks a model for every decision and falls back to `Agent1`
when a reply is unusable. Both need the LLM setup below, and `Agent4` makes
several paid API calls per turn. For ad hoc Python games, capture events with
`configure_json_logging("game.jsonl")` as shown above. The CLI enables event
logging automatically when `--output` is provided.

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

The client takes an explicit model name, API base URL, and optional
per-million-token rates. The default transport posts to
`{base_url}/chat/completions` with a bearer key. It retries transient
connection, timeout, rate-limit, and server errors. A provider response that
identifies an exhausted quota is reported as `LLMQuotaError` without retries.
An agent uses its fallback for the rest of the game after a quota error or two
consecutive transient provider failures, instead of repeatedly sending doomed
requests. Calls emit token, cost, attempt, and latency metadata through the
opt-in JSON event logger; prompts, responses, and API keys are not logged.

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
