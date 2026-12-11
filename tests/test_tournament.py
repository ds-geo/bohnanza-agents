"""Tests for the round-robin tournament driver and the result merger.

Nothing here reaches a provider: the free policies play real games, and the
model matchups run against a transport that always fails, which is what the
fallback guard is meant to catch.
"""

import json

import pytest

from bohnanza import llm
from bohnanza.events import configure_json_logging, disable_json_logging
from bohnanza.llm import LLMClient, LLMConfig, RetryableLLMError
from scripts.merge_tournament import MergeError, merge_documents
from scripts import run_tournament
from scripts.run_tournament import (
    SCHEMA_VERSION,
    build_seats,
    generate_pairs,
    main,
    pair_key,
    parse_pair_argument,
    play_pair,
    seat_schedule,
    summarize,
)

AGENTS = ["Agent1", "Agent2", "Agent3", "Agent4"]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Make any real HTTP request fail loudly instead of reaching a provider."""

    def forbidden(*args, **kwargs):
        raise AssertionError("the test suite must not make real API calls")

    monkeypatch.setattr(llm, "urlopen", forbidden)


class FailingTransport:
    """A provider that never answers, so every decision has to fall back."""

    def complete(self, prompt, *, model, timeout_seconds, max_output_tokens):
        raise RetryableLLMError("provider is unreachable")


def failing_client() -> LLMClient:
    return LLMClient(
        LLMConfig(model="mock-model", base_url="https://mock.test/v1"),
        transport=FailingTransport(),
        sleep=lambda _: None,
    )


def run(tmp_path, *extra):
    """Run the driver into a temporary directory and read the result back."""
    output = tmp_path / "tournament.json"
    main([*extra, "--output", str(output)])
    return output, json.loads(output.read_text(encoding="utf-8"))


class TestPairings:
    """Every pairing is covered, once, under a canonical name."""

    def test_four_agents_make_six_pairings(self):
        pairs = generate_pairs(AGENTS)
        assert len(pairs) == 6
        assert ("Agent1", "Agent2") in pairs
        assert ("Agent3", "Agent4") in pairs

    def test_mirror_flag_adds_one_pairing_per_agent(self):
        pairs = generate_pairs(AGENTS, include_mirror=True)
        assert len(pairs) == 10
        assert ("Agent2", "Agent2") in pairs

    def test_pair_order_does_not_matter(self):
        assert parse_pair_argument("Agent4:Agent3") == ("Agent3", "Agent4")
        assert parse_pair_argument("Agent4,Agent3") == ("Agent3", "Agent4")
        assert pair_key(("Agent3", "Agent4")) == "Agent3:Agent4"

    def test_unknown_agent_is_rejected(self):
        with pytest.raises(Exception, match="Unknown agent"):
            parse_pair_argument("Agent3:Agent9")


class TestSeatSchedule:
    """Seat order is random, balanced, and the same for everyone."""

    def test_same_inputs_give_the_same_schedule(self):
        first = seat_schedule(("Agent3", "Agent4"), 25, 1)
        second = seat_schedule(("Agent3", "Agent4"), 25, 1)
        assert first == second

    def test_schedule_does_not_depend_on_the_other_pairings(self):
        """A teammate running only one pairing must produce the same games."""
        alone = seat_schedule(("Agent3", "Agent4"), 25, 1)
        generate_pairs(AGENTS)  # whatever else the run covers
        assert seat_schedule(("Agent3", "Agent4"), 25, 1) == alone

    def test_different_pairs_and_seeds_differ(self):
        assert seat_schedule(("Agent1", "Agent2"), 20, 1) != seat_schedule(
            ("Agent3", "Agent4"), 20, 1
        )
        assert seat_schedule(("Agent1", "Agent2"), 20, 1) != seat_schedule(
            ("Agent1", "Agent2"), 20, 2
        )

    def test_even_counts_split_exactly_in_half(self):
        schedule = seat_schedule(("Agent1", "Agent2"), 100, 1)
        first_seat = [order[0] for order in schedule]
        assert first_seat.count("Agent1") == 50
        assert first_seat.count("Agent2") == 50

    def test_odd_counts_are_off_by_at_most_one(self):
        schedule = seat_schedule(("Agent1", "Agent2"), 25, 1)
        first_seat = [order[0] for order in schedule]
        assert abs(first_seat.count("Agent1") - first_seat.count("Agent2")) == 1

    def test_order_is_shuffled_rather_than_alternating(self):
        schedule = seat_schedule(("Agent1", "Agent2"), 40, 1)
        alternating = [
            ["Agent1", "Agent2"] if index % 2 == 0 else ["Agent2", "Agent1"]
            for index in range(40)
        ]
        assert schedule != alternating

    def test_every_game_seats_both_agents(self):
        for order in seat_schedule(("Agent1", "Agent2"), 11, 7):
            assert sorted(order) == ["Agent1", "Agent2"]


class TestOfflineRun:
    """A real, cost-free tournament of the two rule-based policies."""

    def test_run_records_games_and_summaries(self, tmp_path):
        output, data = run(
            tmp_path, "--skip-llm", "--games-per-pair", "4", "--seed", "5"
        )
        entry = data["pairs"]["Agent1:Agent2"]
        assert len(entry["games"]) == 4
        assert [game["seed"] for game in entry["games"]] == [5, 6, 7, 8]
        assert data["summary"]["pairs"]["Agent1:Agent2"]["complete"]
        assert data["summary"]["incomplete_pairs"] == []
        assert output.with_suffix(".jsonl").read_text(encoding="utf-8")

    def test_seats_are_balanced_across_the_recorded_games(self, tmp_path):
        _, data = run(tmp_path, "--skip-llm", "--games-per-pair", "4")
        games = data["pairs"]["Agent1:Agent2"]["games"]
        first_seat = [game["seats"][0] for game in games]
        assert first_seat.count("Agent1") == first_seat.count("Agent2") == 2

    def test_winner_is_attributed_to_the_agent_not_the_seat(self, tmp_path):
        _, data = run(tmp_path, "--skip-llm", "--games-per-pair", "4")
        for game in data["pairs"]["Agent1:Agent2"]["games"]:
            assert game["winner_agent"] == game["seats"][game["winner_seat"]]

    def test_selected_pairs_run_alone(self, tmp_path):
        _, data = run(
            tmp_path, "--pairs", "Agent1:Agent2", "--games-per-pair", "2"
        )
        assert list(data["pairs"]) == ["Agent1:Agent2"]

    def test_mirror_games_are_keyed_by_seat(self, tmp_path):
        _, data = run(
            tmp_path, "--pairs", "Agent2:Agent2", "--games-per-pair", "2"
        )
        game = data["pairs"]["Agent2:Agent2"]["games"][0]
        assert sorted(game["final_scores"]) == ["Agent2#1", "Agent2#2"]
        assert game["winner_agent"] == "Agent2"


class TestResume:
    """An interrupted run continues to the same games it would have played."""

    def test_resumed_run_matches_an_uninterrupted_one(self, tmp_path):
        _, complete = run(tmp_path / "full", "--skip-llm", "--games-per-pair", "4")

        partial_dir = tmp_path / "partial"
        output, data = run(partial_dir, "--skip-llm", "--games-per-pair", "4")
        data["pairs"]["Agent1:Agent2"]["games"] = (
            data["pairs"]["Agent1:Agent2"]["games"][:2]
        )
        output.write_text(json.dumps(data), encoding="utf-8")

        main(["--skip-llm", "--games-per-pair", "4", "--resume",
              "--output", str(output)])
        resumed = json.loads(output.read_text(encoding="utf-8"))
        assert (
            resumed["pairs"]["Agent1:Agent2"]["games"]
            == complete["pairs"]["Agent1:Agent2"]["games"]
        )

    def test_resume_refuses_a_different_game_count(self, tmp_path):
        output, _ = run(tmp_path, "--skip-llm", "--games-per-pair", "4")
        with pytest.raises(SystemExit, match="seat schedule depends"):
            main(["--skip-llm", "--games-per-pair", "6", "--resume",
                  "--output", str(output)])

    def test_resume_refuses_a_different_seed(self, tmp_path):
        output, _ = run(tmp_path, "--skip-llm", "--games-per-pair", "2")
        with pytest.raises(SystemExit, match="Cannot resume"):
            main(["--skip-llm", "--games-per-pair", "2", "--seed", "9",
                  "--resume", "--output", str(output)])

    def test_resume_keeps_a_teammates_pairings(self, tmp_path):
        output, data = run(tmp_path, "--pairs", "Agent1:Agent2",
                           "--games-per-pair", "2")
        data["pairs"]["Agent2:Agent2"] = {
            "pair": ["Agent2", "Agent2"], "target_games": 2,
            "stopped_reason": None, "games": [],
        }
        output.write_text(json.dumps(data), encoding="utf-8")
        main(["--pairs", "Agent1:Agent2", "--games-per-pair", "2",
              "--resume", "--output", str(output)])
        resumed = json.loads(output.read_text(encoding="utf-8"))
        assert "Agent2:Agent2" in resumed["pairs"]


class TestModelConfiguration:
    """A model matchup stops before the first game when it cannot be run."""

    @pytest.fixture(autouse=True)
    def no_settings(self, monkeypatch):
        # Ignore any real .env so a developer's own key cannot pass the test.
        monkeypatch.setattr(run_tournament, "_dotenv_value", lambda name: None)
        monkeypatch.setattr(llm, "_dotenv_value", lambda name: None)
        for name in ("LLM_MODEL", "LLM_BASE_URL", "LLM_API_KEY"):
            monkeypatch.delenv(name, raising=False)

    def test_a_missing_model_names_the_setting(self, tmp_path):
        with pytest.raises(SystemExit, match="LLM_MODEL"):
            run(tmp_path, "--pairs", "Agent3:Agent4")

    def test_a_missing_key_names_the_setting(self, tmp_path, monkeypatch):
        monkeypatch.setenv("LLM_MODEL", "mock-model")
        monkeypatch.setenv("LLM_BASE_URL", "https://mock.test/v1")
        with pytest.raises(SystemExit, match="LLM_API_KEY"):
            run(tmp_path, "--pairs", "Agent3:Agent4")

    def test_the_free_matchups_still_run(self, tmp_path):
        _, data = run(tmp_path, "--skip-llm", "--games-per-pair", "2")
        assert data["pairs"]["Agent1:Agent2"]["games"]

    def test_both_model_seats_share_one_client(self):
        """One budget can only cap a game if both seats bill against it."""
        client = failing_client()
        seats = build_seats(["Agent3", "Agent4"], client)
        assert [seat.client for seat in seats] == [client, client]


class TestFallbackGuard:
    """A game the model never answered is not evidence about the model."""

    @pytest.fixture
    def played(self, tmp_path):
        log_path = tmp_path / "events.jsonl"
        log_path.write_text("", encoding="utf-8")
        entry = {
            "pair": ["Agent2", "Agent4"], "target_games": 3,
            "stopped_reason": None, "games": [],
        }
        configure_json_logging(str(log_path))
        try:
            play_pair(
                ("Agent2", "Agent4"), entry,
                base_seed=1, log_path=log_path, client=failing_client(),
                max_fallback_rate=0.5, on_game=lambda pair, game: None,
            )
        finally:
            disable_json_logging()
        return entry

    def test_the_unanswered_game_is_marked_invalid(self, played):
        assert played["games"][0]["valid"] is False
        assert played["games"][0]["fallback_rate"] == 1.0

    def test_the_pairing_stops_instead_of_burning_the_rest(self, played):
        assert len(played["games"]) == 1
        assert "out of quota" in played["stopped_reason"]

    def test_invalid_games_are_left_out_of_the_tallies(self, played):
        summary = summarize({"pairs": {"Agent2:Agent4": played}})
        pair = summary["pairs"]["Agent2:Agent4"]
        assert pair["games_played"] == 0
        assert pair["games_recorded"] == 1
        assert pair["complete"] is False
        assert summary["incomplete_pairs"] == ["Agent2:Agent4"]


class TestSummary:
    """Standings and the matrix read the games, not the seats."""

    def _document(self):
        return {
            "pairs": {
                "Agent1:Agent2": {
                    "pair": ["Agent1", "Agent2"], "target_games": 2,
                    "stopped_reason": None,
                    "games": [
                        {"index": 0, "seats": ["Agent1", "Agent2"],
                         "winner_seat": 1, "winner_agent": "Agent2",
                         "scores_by_seat": [8, 20], "total_turns": 80,
                         "valid": True},
                        {"index": 1, "seats": ["Agent2", "Agent1"],
                         "winner_seat": 0, "winner_agent": "Agent2",
                         "scores_by_seat": [18, 10], "total_turns": 80,
                         "valid": True},
                    ],
                },
            }
        }

    def test_win_rates_combine_both_seat_orders(self):
        pair = summarize(self._document())["pairs"]["Agent1:Agent2"]
        assert pair["wins"] == {"Agent1": 0, "Agent2": 2}
        assert pair["win_rates"]["Agent2"] == 1.0
        assert pair["average_scores"] == {"Agent1": 9.0, "Agent2": 19.0}
        assert pair["wins_by_seat"] == {"seat1": 1, "seat2": 1}

    def test_standings_rank_by_win_rate(self):
        standings = summarize(self._document())["standings"]
        assert [row["agent"] for row in standings] == ["Agent2", "Agent1"]

    def test_matrix_holds_each_direction(self):
        matrix = summarize(self._document())["win_matrix"]
        assert matrix["Agent2"]["Agent1"] == 1.0
        assert matrix["Agent1"]["Agent2"] == 0.0

    def test_mirror_pairings_stay_out_of_the_standings(self):
        document = self._document()
        document["pairs"]["Agent2:Agent2"] = {
            "pair": ["Agent2", "Agent2"], "target_games": 1,
            "stopped_reason": None,
            "games": [
                {"index": 0, "seats": ["Agent2", "Agent2"], "winner_seat": 0,
                 "winner_agent": "Agent2", "scores_by_seat": [15, 12],
                 "total_turns": 80, "valid": True},
            ],
        }
        summary = summarize(document)
        assert summary["standings"][0]["games"] == 2
        assert "Agent2" not in summary["win_matrix"]["Agent2"]


class TestMerge:
    """Partial runs combine only when they measure the same tournament."""

    def _document(self, key, **overrides):
        document = {
            "schema_version": SCHEMA_VERSION, "seed": 1, "model": None,
            "games_per_pair": 2, "llm_games_per_pair": 2,
            "max_fallback_rate": 0.5,
            "pairs": {
                key: {
                    "pair": key.split(":"), "target_games": 2,
                    "stopped_reason": None,
                    "games": [
                        {"index": 0, "seed": 1, "seats": key.split(":"),
                         "winner_seat": 0, "winner_agent": key.split(":")[0],
                         "scores_by_seat": [20, 8], "total_turns": 80,
                         "valid": True},
                        {"index": 1, "seed": 2, "seats": key.split(":")[::-1],
                         "winner_seat": 1, "winner_agent": key.split(":")[0],
                         "scores_by_seat": [9, 21], "total_turns": 80,
                         "valid": True},
                    ],
                },
            },
        }
        document.update(overrides)
        return document

    def test_separate_pairings_combine_into_one_tournament(self):
        merged = merge_documents(
            [self._document("Agent1:Agent2"), self._document("Agent3:Agent4")],
            sources=["a.json", "b.json"],
        )
        assert sorted(merged["pairs"]) == ["Agent1:Agent2", "Agent3:Agent4"]
        assert merged["coverage"]["games_merged"] == 4
        assert merged["coverage"]["incomplete"] == {}

    def test_the_same_pairing_from_two_files_is_not_double_counted(self):
        merged = merge_documents(
            [self._document("Agent1:Agent2"), self._document("Agent1:Agent2")],
            sources=["a.json", "b.json"],
        )
        assert len(merged["pairs"]["Agent1:Agent2"]["games"]) == 2

    def test_a_different_model_is_refused(self):
        with pytest.raises(MergeError, match="not the same tournament"):
            merge_documents(
                [self._document("Agent1:Agent2"),
                 self._document("Agent3:Agent4", model="other-model")],
                sources=["a.json", "b.json"],
            )

    def test_a_different_seed_is_refused(self):
        with pytest.raises(MergeError, match="not the same tournament"):
            merge_documents(
                [self._document("Agent1:Agent2"),
                 self._document("Agent3:Agent4", seed=2)],
                sources=["a.json", "b.json"],
            )

    def test_a_different_game_count_is_refused(self):
        other = self._document("Agent1:Agent2")
        other["pairs"]["Agent1:Agent2"]["target_games"] = 4
        with pytest.raises(MergeError, match="seat schedule depends"):
            merge_documents(
                [self._document("Agent1:Agent2"), other],
                sources=["a.json", "b.json"],
            )

    def test_the_same_game_with_a_different_result_is_refused(self):
        other = self._document("Agent1:Agent2")
        other["pairs"]["Agent1:Agent2"]["games"][0]["winner_agent"] = "Agent2"
        other["pairs"]["Agent1:Agent2"]["games"][0]["winner_seat"] = 1
        with pytest.raises(MergeError, match="played differently"):
            merge_documents(
                [self._document("Agent1:Agent2"), other],
                sources=["a.json", "b.json"],
            )

    def test_a_game_filed_under_the_wrong_pairing_is_refused(self):
        other = self._document("Agent3:Agent4")
        other["pairs"]["Agent3:Agent4"]["games"][0]["seats"] = ["Agent1", "Agent2"]
        with pytest.raises(MergeError, match="files a game with seats"):
            merge_documents([other], sources=["b.json"])

    def test_missing_games_are_reported_as_incomplete(self):
        partial = self._document("Agent1:Agent2")
        partial["pairs"]["Agent1:Agent2"]["games"].pop()
        merged = merge_documents([partial], sources=["a.json"])
        assert merged["coverage"]["incomplete"]["Agent1:Agent2"] == {
            "games_played": 1, "target_games": 2, "stopped_reason": None,
        }
