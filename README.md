# bohnanza-agents

## Play as a human

`scripts/play.py` puts a person in one seat and the built-in policies in the
others. You need **Python 3.10 or newer** and a shell whose current directory
is the repository root. There is no separate package install for the game
itself.

**Check your Python first.** If this prints 3.10 or higher, you are set:

```sh
python3 --version
```

On **Anaconda or Miniconda**, the default `(base)` environment often ships
Python 3.9 for both `python` and `python3`, so `python3 scripts/play.py` will
refuse to start even though the command name looks right. Use a 3.10+ interpreter
instead of upgrading your whole system Python:

```sh
# one-time: a dedicated env (recommended for testers on conda)
conda create -n bohnanza python=3.12 -y
conda activate bohnanza

python scripts/play.py
```

If you already have Python 3.10+ on your PATH (for example `python3.12`), you
can use a local virtual environment in the repo (`.venv` is not committed):

```sh
python3.12 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
python scripts/play.py
```

Or call the venv interpreter directly without activating:

```sh
.venv/bin/python scripts/play.py
```

The play script checks the version up front and prints a short message instead
of failing inside the engine.

It asks for your name and how many opponents you want (one to three), then
which agent sits in each seat, then plays. To skip the questions
(use the same `python` or `.venv/bin/python` that passed the version check):

```sh
python scripts/play.py --name Annie --opponents Agent2 --tester-id t1
```

Games are short by default, ending after 12 turns per seat, which takes about
15 minutes. Use `--full` for a whole game, which runs 80 turns or more, or
`--max-turns N` to pick a limit. A turn limit is what shortens a game: the
engine's usual end condition, three passes through the deck, arrives within a
few turns of each other whichever way you set it, so lowering that count would
barely shorten a game.

### The turn, step by step

A banner names each phase as the turn reaches it, so the order of play is
always on screen:

```
--------------- turn 1 - your turn - 1. PLANT FROM HAND ----------------
  (the front card of the hand must be planted; the second is optional)
```

1. **Plant from hand.** The front card is compulsory. You are then asked
   whether to plant the next one as well, which the rules leave optional;
   answering no keeps it at the front of your hand for next turn.
2. **Trade.** Two cards are turned face up, then you are asked once per
   opponent whether to offer them a trade.
3. **Plant what you received.** Cards from trades and the face-up cards nobody
   took are planted, and the prompt says which they are and how many are left.
4. **Draw and end turn.** Three cards go on the back of your hand.

Opponents' moves are reported as they happen, each on a `-` line, so a turn you
are not playing is no longer silent:

```
    - Agent2#2 planted Stink in field 0.
    - Agent2#2 harvested field 0 (2 Stink) for 0 coins.
    - Agent2#2 offered Soy to Annie#1 for Stink: accepted.
    - Agent2#2 drew 3 cards to the back of the hand.
```

### Reading the screen

Each step reprints the board: every player's fields with what they would pay if
harvested now, both hands, the face-up cards, and the recent table talk. Your
own seat is listed first. Hands are public in Bohnanza, so you can read your
opponents' hands.

Every card carries the two numbers that decide what it is worth to you:

```
      0: Chili       [18 | 3->1c 6->2c 8->3c 9->4c]  <- next to plant
```

That is hand position 0, a Chili, 18 of which are in the 130-card deck, and a
field of Chili pays 1 coin at 3 cards, 2 at 6, 3 at 8 and 4 at 9. The deck
count is the bean's rarity: a plentiful bean is easy to collect, while a rare
one may never fill a field, which is why the rare beans pay out after only a
few cards. A legend at the foot of every board repeats the format.

Every prompt lists its accepted answers in brackets, such as `[y/n/d]` or
`[0/1]`. Cards are numbered from zero, and card-number prompts take several
numbers separated by spaces or commas (`0 2` or `0,2`); press Enter alone to
choose no cards. These words work at any prompt:

| word | effect |
| --- | --- |
| `help`, `?` | list the commands and how to answer |
| `rules` | show the one-screen rules summary |
| `board` | redraw the board |
| `quit`, `q` | abandon the game, keeping the log |

Choosing a field only prompts when there is a real choice; with one legal
field the game says which field it used and moves on. The optional second plant
is always asked, because skipping it is your decision.

### Proposing and answering trades

On your turn you are asked once per opponent whether to offer them a trade.
Answer `d` for done to skip the remaining opponents this turn. Saying yes walks
through a short menu:

1. give cards from your hand or from the face-up cards
2. the card numbers you give away, or Enter for none
3. the card numbers you want from their hand, or Enter for none
4. a confirmation, where `e` edits the offer and `c` cancels it
5. an optional public message, which other players see

Giving cards away for nothing is allowed, and the offer is re-checked against
the rules before it is sent, so an illegal offer is explained rather than
accepted. When an opponent offers you a trade you see what each side gives and
whether you could plant what you receive without forfeiting coins, then answer
`a` to accept or `r` to reject. Every trade is reported once it resolves,
including your own, so you always learn whether an offer was taken.

This version keeps to the trades the engine already supports: you propose on
your own turn and answer offers made to you. There are no counter-offers, and
players other than the active one do not propose.

### Opponents

| name | behaviour |
| --- | --- |
| `Agent1` | never proposes a trade and accepts only cards it can plant for free |
| `Agent2` | trades away beans stuck near the front of its hand |
| `Agent3` | uses a language model to negotiate; plants and harvests as Agent2 |
| `Agent4` | uses a language model for every decision |

`Agent3` and `Agent4` need a configured provider key, model, and API base URL
(see [LLM client setup](#llm-client-setup)). Choosing either one makes the
script test the model with a single call before the game starts and report
whether it answered, because an agent whose provider fails falls back to
rule-based play for the rest of the game. If that happens mid-game the script
says so rather than letting a rule-based policy pass for the model. Model calls
are capped with `--budget-calls` (400 by default) and optionally `--budget-usd`.

### Logs and the post-game survey

Every session writes the same JSONL events as the self-play batches, by default
to `results/human/<tester-id>-<timestamp>.jsonl`. Each record is flushed as it
is written, so quitting or interrupting a game still leaves a readable log, and
the same tools apply:

```sh
python scripts/check_game_log.py results/human/Annie-20261210T184500Z.jsonl
```

Human games are identifiable in the log: `game.started` records
`"policies": ["Human", "Agent2"]` alongside the seat labels, and a
`human.session` event carries the tester ID, seat, opponents, seed, and turn
limit. Messages you type during a trade are logged with `"source": "human"`,
next to the `llm` and `template` messages from the other policies.

After the game five short questions ask how fair and how exploitable the
opponents felt and whether anything looked buggy or strange. The answers are
stored as a `human.survey` event in the same log, so they sit beside the game
they describe. Use `--no-survey` to skip them.

The default seed is fixed, so every tester meets the same opening hands; pass
`--seed` to vary it. Use `--seat` to sit somewhere other than first.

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

Matchups among Agent1 and Agent2 need no API configuration. For any
matchup containing Agent3 or Agent4, first configure a provider key, model, and API base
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

### Round-robin tournament

`scripts/run_tournament.py` plays every pairing of the four agents. Each
pairing is a set of two-player games, and the seat order is randomized: half
the games seat the first agent on the left and half on the right, so a seat
advantage cannot be mistaken for a policy advantage. The matchups that make no
model calls, Agent1 against Agent2, run offline:

```sh
python scripts/run_tournament.py --skip-llm --games-per-pair 100 --seed 1 \
  --output results/tournament-free.json
```

Drop `--skip-llm` to include the five pairings containing Agent3 or Agent4.
Those cost money and take hours, so they default to 25 games and should be
given a budget:

```sh
python scripts/run_tournament.py --pairs Agent3:Agent4 Agent1:Agent3 \
  --llm-games-per-pair 25 --seed 1 \
  --input-rate INPUT_USD_PER_MILLION --output-rate OUTPUT_USD_PER_MILLION \
  --budget-usd 2.00 --output results/tournament-a.json
```

Results go to the `--output` JSON, with the full event log beside it under a
`.jsonl` suffix. The file is rewritten after every game, so an interrupted run
keeps everything it finished. `--resume` plays only the games still missing
from an existing file; the seeds and seat order are unchanged, so a resumed
run gives the same games an uninterrupted one would have.

The event log is large, around 70 MB per 100 games, so `results/tournament*.jsonl`
is left out of version control; the result JSON holds the summaries, and any
run can be replayed from its seed. Only the result JSON needs sharing to
merge a split tournament.

Every game records the seat order, the seed, the winning agent, and the
winning seat. Per pairing the summary holds wins, win rates, average scores,
and wins by seat; across pairings it holds a win-rate matrix and standings.
Mirror matchups are off by default; `--include-mirror` adds them, and they are
reported but kept out of the matrix and standings, since an agent beating
itself says nothing about the other policies.

### Batch statistics

`scripts/batch_stats.py` reports per-label win rates and mean scores with 95%
intervals, plus seat effects: the seat-1 win rate and the paired seat1-minus-
seat2 score difference, each with an interval, so a small batch does not get
over-read as evidence of a seat advantage. It reads batch summaries from
`summarize_batch.py`/`run_llm_batch.py` and tournament files from
`run_tournament.py` (games marked invalid are skipped; `--pair` limits a
tournament file to one pairing):

```sh
python scripts/batch_stats.py results/agent1-vs-agent2.json
python scripts/batch_stats.py results/tournament-free.json --pair Agent1:Agent2
```

A matchup that falls back to its rule-based policy for more than
`--max-fallback-rate` of its decisions (half, by default) is recorded with
`"valid": false`, left out of every tally, and ends that pairing. This is
almost always an exhausted provider quota, and the games after it would
measure the fallback policy rather than the model.

#### Splitting the tournament across several API keys

Running all five model pairings on one key takes roughly 8 to 15 hours and may
run into a daily quota. Instead, each person runs some of the pairings on
their own key, and the files are combined afterwards. Provider quota is
granted per Google Cloud project rather than per key, so the keys have to come
from separate projects; one key per person does that.

Everyone uses the same `--seed`, the same `LLM_MODEL`, and the same game
counts. The seat order is derived from the pairing, the seed, and the game
count alone, so it does not matter who runs which pairing. A workable split:

```sh
# Person A
python scripts/run_tournament.py --pairs Agent3:Agent4 Agent1:Agent3 \
  --seed 1 --budget-usd 2.00 --output results/tournament-a.json
# Person B
python scripts/run_tournament.py --pairs Agent2:Agent4 \
  --seed 1 --budget-usd 2.00 --output results/tournament-b.json
# Person C
python scripts/run_tournament.py --pairs Agent1:Agent4 Agent2:Agent3 \
  --seed 1 --budget-usd 2.00 --output results/tournament-c.json
python scripts/run_tournament.py --skip-llm --games-per-pair 100 --seed 1 \
  --resume --output results/tournament-c.json
```

Then combine them into one tournament, with the summaries, matrix, and
standings recomputed over every game:

```sh
python scripts/merge_tournament.py results/tournament-[abc].json \
  --output results/tournament.json
```

The merge refuses files whose model, seed, or game count per pairing differ,
since those games are not measuring the same thing, and it refuses two files
that recorded the same game with different results. Its `coverage` section
lists any pairing that is short of its target, along with why it stopped.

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

The recorded Agent3 test ran against `gemini-3.1-flash-lite`; that was the
model in use at the time, not a documented price-based selection. The local
`.env` now sets `LLM_MODEL=gemini-flash-latest`, which is an alias that can
point at a different model over time. Set `LLM_MODEL` to an explicit version
before a tournament, and use the same one on every machine: results are
recorded with their model, and `merge_tournament.py` refuses to combine runs
that used different ones.

Input and output token rates are not set in `.env`, so `estimated_cost_usd` is
`null` unless a script is given `--input-rate` and `--output-rate`.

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
