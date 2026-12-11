"""Tests for the human command-line game.

``HumanAgent`` reads and writes through injected callables, so a whole game
can be played from a scripted list of answers with no terminal involved.
"""

import io
import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bohnanza import (
    Agent2,
    Deck,
    HumanAgent,
    HumanQuit,
    Player,
    TradeOffer,
    Turn,
    configure_json_logging,
    disable_json_logging,
    play_game,
)
from bohnanza.agents import Agent
from bohnanza.cli_view import (
    CARD_LEGEND,
    PHASE_TITLES,
    bean_label,
    format_cards,
    render_fields,
    render_offer,
    render_phase,
    render_scores,
    render_status,
)
from bohnanza.human import MAX_REPROMPTS
from bohnanza.sim import AGENT_TYPES
from scripts import play
from scripts.check_game_log import check_log


class Scripted:
    """Answer prompts from a list, recording what was asked."""

    def __init__(self, answers):
        self.answers = list(answers)
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if not self.answers:
            raise EOFError("script exhausted")
        return self.answers.pop(0)


class AutoPlayer:
    """Answer any prompt by reading the options its bracket hint lists.

    Every prompt ends in ``[...]: ``, which is the one convention a player has
    to learn, so an automatic player only needs to honour that same contract.
    """

    def __init__(self, *, propose_every=0, accept=False, second_plant=False):
        self.propose_every = propose_every
        self.accept = accept
        self.second_plant = second_plant
        self.prompts = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if len(self.prompts) > 5000:
            raise EOFError("runaway prompting")
        match = re.search(r"\[([^\]]+)\]: $", prompt)
        assert match, f"prompt without a bracket hint: {prompt!r}"
        options = match.group(1)
        # A repeated prompt means the last answer was rejected, so stop
        # insisting on it. This keeps a scripted game from looping forever.
        repeated = len(self.prompts) > 1 and self.prompts[-2] == prompt
        tokens = [token.strip() for token in options.split("/")]
        if tokens[:3] == ["y", "n", "d"]:
            propose = (
                self.propose_every
                and len(self.prompts) % self.propose_every == 0
            )
            return "y" if propose and not repeated else "n"
        if tokens[:2] == ["a", "r"]:
            return "a" if self.accept else "r"
        if tokens[:3] == ["y", "e", "c"]:
            return "y"
        if tokens[:2] == ["y", "n"]:
            if "second card" in prompt:
                return "y" if self.second_plant else "n"
            return "n"
        if "do you give away" in prompt and not repeated:
            # An offer must involve a card, so part with the first one.
            return "0"
        if "blank" in options:
            return ""
        return tokens[0]


def two_player_turn(active_index=0):
    """A turn parked in the trading phase, with two face-up cards."""

    players = [
        Player(name="Annie#1", hand=["Blue", "Red", "Wax"]),
        Player(name="Agent2#2", hand=["Blue", "Chili", "Soy"]),
    ]
    turn = Turn(
        players=players, deck=Deck(seed=3), active_index=active_index,
        turn_number=4,
    )
    turn.plant_from_hand(0)
    turn.end_plant_phase()
    return turn


class TestFullGame:
    """A scripted player finishes a game through the ordinary game loop."""

    def test_game_against_agent5_completes(self):
        out = io.StringIO()
        player = AutoPlayer()
        human = HumanAgent("Annie", seat=0, input_func=player, out=out)

        result = play_game(
            [human, "Agent2"], seed=11, labels=["Annie", "Agent2"], max_turns=24,
        )

        assert result.total_turns == 24
        assert set(result.final_scores) == {"Annie", "Agent2"}
        assert result.winner in result.final_scores
        assert player.prompts, "the player was never asked anything"

    def test_game_where_the_human_trades(self):
        out = io.StringIO()
        player = AutoPlayer(propose_every=3, accept=True)
        human = HumanAgent("Annie", seat=1, input_func=player, out=out)

        result = play_game(
            ["Agent2", human], seed=4, labels=["Agent2", "Annie"], max_turns=24,
        )

        assert result.total_turns == 24
        assert "Annie" in result.final_scores

    def test_three_players_with_the_human_in_the_middle(self):
        out = io.StringIO()
        player = AutoPlayer(propose_every=5, accept=True)
        human = HumanAgent("Annie", seat=1, input_func=player, out=out)

        result = play_game(
            ["Agent1", human, "Agent2"], seed=6,
            labels=["Agent1", "Annie", "Agent2"], max_turns=24,
        )

        assert result.total_turns == 24
        assert set(result.final_scores) == {"Agent1", "Annie", "Agent2"}
        # Actions by the two agents are reported to the human.
        assert "Agent2#3 planted" in out.getvalue()


class TestProposing:
    """The guided menu builds the offer the player described."""

    def test_face_up_donation_transfers_the_card(self):
        turn = two_player_turn()
        script = Scripted([
            "y",                       # offer a trade
            "f",                       # give from the face-up cards
            "0",                       # give face-up card 0
            "",                        # ask for nothing
            "y",                       # send it
            "Take it, I cannot use it.",
        ])
        human = HumanAgent("Annie", seat=0, input_func=script, out=io.StringIO())
        human.begin_turn(turn)

        offered_bean = turn.face_up[0]
        offer = human.propose(turn, 1)

        assert offer is not None
        assert offer.proposer_face_up is True
        assert offer.proposer_gives == [0]
        assert offer.responder_gives == []
        assert offer.message == "Take it, I cannot use it."

        moved = turn.transfer(0, 1, face_up_indices=offer.proposer_gives,
                              trade_id=offer.trade_id)
        assert moved == [offered_bean]
        assert turn.pending[1] == [offered_bean]

    def test_hand_exchange_uses_the_numbers_given(self):
        turn = two_player_turn()
        script = Scripted(["y", "h", "0 1", "2", "y", ""])
        human = HumanAgent("Annie", seat=0, input_func=script, out=io.StringIO())
        human.begin_turn(turn)

        offer = human.propose(turn, 1)

        assert offer.proposer_face_up is False
        assert offer.proposer_gives == [0, 1]
        assert offer.responder_gives == [2]
        assert offer.message is None

    def test_commas_separate_card_numbers_too(self):
        turn = two_player_turn()
        script = Scripted(["y", "h", "0,1", "", "y", ""])
        human = HumanAgent("Annie", seat=0, input_func=script, out=io.StringIO())
        human.begin_turn(turn)

        assert human.propose(turn, 1).proposer_gives == [0, 1]

    def test_declining_to_offer_returns_no_trade(self):
        turn = two_player_turn()
        script = Scripted(["n"])
        human = HumanAgent("Annie", seat=0, input_func=script, out=io.StringIO())
        human.begin_turn(turn)

        assert human.propose(turn, 1) is None

    def test_done_skips_the_remaining_opponents(self):
        players = [
            Player(name="Annie#1", hand=["Blue", "Red"]),
            Player(name="A#2", hand=["Blue"]),
            Player(name="B#3", hand=["Red"]),
        ]
        turn = Turn(players=players, deck=Deck(seed=3), active_index=0, turn_number=1)
        turn.plant_from_hand(0)
        turn.end_plant_phase()
        script = Scripted(["d"])
        human = HumanAgent("Annie", seat=0, input_func=script, out=io.StringIO())
        human.begin_turn(turn)

        assert human.propose(turn, 1) is None
        assert human.propose(turn, 2) is None
        # Only the first opponent produced a question.
        assert len(script.prompts) == 1

    def test_cancelling_at_the_confirmation_abandons_the_offer(self):
        turn = two_player_turn()
        script = Scripted(["y", "h", "0", "", "c"])
        human = HumanAgent("Annie", seat=0, input_func=script, out=io.StringIO())
        human.begin_turn(turn)

        assert human.propose(turn, 1) is None

    def test_editing_restarts_the_menu(self):
        turn = two_player_turn()
        script = Scripted([
            "y",
            "h", "0", "", "e",      # built one offer, then asked to redo it
            "h", "1", "0", "y", "",
        ])
        human = HumanAgent("Annie", seat=0, input_func=script, out=io.StringIO())
        human.begin_turn(turn)

        offer = human.propose(turn, 1)

        assert offer.proposer_gives == [1]
        assert offer.responder_gives == [0]

    def test_an_empty_offer_is_refused_and_asked_again(self):
        turn = two_player_turn()
        out = io.StringIO()
        script = Scripted([
            "y",
            "h", "", "",            # nothing either way
            "y",                    # try again
            "h", "0", "", "y", "",
        ])
        human = HumanAgent("Annie", seat=0, input_func=script, out=out)
        human.begin_turn(turn)

        offer = human.propose(turn, 1)

        assert "at least one card" in out.getvalue()
        assert offer.proposer_gives == [0]

    def test_an_empty_offer_can_be_abandoned(self):
        turn = two_player_turn()
        script = Scripted(["y", "h", "", "", "n"])
        human = HumanAgent("Annie", seat=0, input_func=script, out=io.StringIO())
        human.begin_turn(turn)

        assert human.propose(turn, 1) is None

    def test_a_dead_end_is_reported_without_prompting(self):
        players = [
            Player(name="Annie#1", hand=[]),
            Player(name="Agent2#2", hand=[]),
        ]
        turn = Turn(players=players, deck=Deck(seed=3), active_index=0)
        turn.end_plant_phase()
        turn.face_up = []
        out = io.StringIO()
        script = Scripted(["y"])
        human = HumanAgent("Annie", seat=0, input_func=script, out=out)
        human.begin_turn(turn)

        assert human.propose(turn, 1) is None
        assert "has a card to trade" in out.getvalue()
        assert len(script.prompts) == 1


class TestResponding:
    """Incoming offers are shown with their effect, then accepted or rejected."""

    @pytest.mark.parametrize(
        "answer, expected", [("a", True), ("accept", True), ("y", True),
                             ("r", False), ("reject", False), ("n", False)],
    )
    def test_answer_words(self, answer, expected):
        turn = two_player_turn(active_index=1)
        offer = TradeOffer(proposer=1, responder=0, proposer_gives=[0],
                           responder_gives=[0])
        script = Scripted([answer, ""])
        human = HumanAgent("Annie", seat=0, input_func=script, out=io.StringIO())
        human.begin_turn(turn)

        assert human.respond(turn, offer) is expected

    def test_a_reply_is_published_to_the_transcript(self):
        turn = two_player_turn(active_index=1)
        offer = TradeOffer(proposer=1, responder=0, proposer_gives=[0],
                           responder_gives=[0])
        script = Scripted(["a", "Deal, that fits my field."])
        human = HumanAgent("Annie", seat=0, input_func=script, out=io.StringIO())
        human.begin_turn(turn)

        assert human.respond(turn, offer) is True
        assert offer.response_message == "Deal, that fits my field."
        published = turn.negotiation_history[-1]
        assert published["speaker"] == "Annie#1"
        assert published["kind"] == "acceptance"
        assert published["source"] == "human"

    def test_the_offer_screen_warns_about_a_forced_harvest(self):
        players = [
            Player(name="Annie#1", hand=["Blue"]),
            Player(name="Agent2#2", hand=["Garden", "Garden"]),
        ]
        # Both of the responder's fields are full of mature beans, so an
        # incoming Garden cannot be planted without giving up coins.
        players[0].fields[0].beans = ["Red"] * 5
        players[0].fields[1].beans = ["Wax"] * 7
        turn = Turn(players=players, deck=Deck(seed=1), active_index=1)
        turn.plant_from_hand(0)
        turn.end_plant_phase()
        offer = TradeOffer(proposer=1, responder=0, proposer_gives=[0])
        out = io.StringIO()
        human = HumanAgent("Annie", seat=0, input_func=Scripted(["r", ""]), out=out)
        human.begin_turn(turn)
        human.respond(turn, offer)

        assert "WARNING" in out.getvalue()


class TestPlantingAndHarvesting:
    """Field choices are prompted only when there is a choice to make."""

    def test_the_only_legal_field_is_chosen_without_asking(self):
        player = Player(name="Annie#1", hand=["Blue"])
        player.fields[0].beans = ["Red", "Red"]
        script = Scripted([])
        human = HumanAgent("Annie", seat=0, input_func=script, out=io.StringIO())

        assert human.plant(player, "Blue") == 1
        assert script.prompts == []

    def test_a_real_choice_is_prompted(self):
        player = Player(name="Annie#1", hand=["Blue"])
        script = Scripted(["1"])
        human = HumanAgent("Annie", seat=0, input_func=script, out=io.StringIO())

        assert human.plant(player, "Blue") == 1
        assert "[0/1]" in script.prompts[0]

    def test_an_illegal_field_is_refused(self):
        player = Player(name="Annie#1", hand=["Blue"])
        player.fields[0].beans = ["Red", "Red"]
        player.fields[1].beans = ["Wax"]
        out = io.StringIO()
        # Field 0 grows Red and field 1 grows Wax, so neither accepts Blue and
        # the agent is asked which to harvest instead.
        human = HumanAgent("Annie", seat=0, input_func=Scripted(["5", "0"]), out=out)

        assert human.harvest(player) == 0
        assert "Choose one of these fields" in out.getvalue()

    def test_harvest_returns_none_with_no_planted_field(self):
        player = Player(name="Annie#1", hand=["Blue"])
        script = Scripted([])
        human = HumanAgent("Annie", seat=0, input_func=script, out=io.StringIO())

        assert human.harvest(player) is None
        assert script.prompts == []


class TestOptionalSecondPlant:
    """Only the first card is compulsory, and the choice is the player's."""

    def test_built_in_policies_still_plant_both_cards(self):
        for name, policy in AGENT_TYPES.items():
            agent = object.__new__(policy)

            assert Agent.wants_second_plant(agent, Player(name=name)) is True

    def test_declining_leaves_the_card_at_the_front_of_the_hand(self, tmp_path):
        log = tmp_path / "declined.jsonl"
        configure_json_logging(str(log))
        try:
            human = HumanAgent(
                "Annie", seat=0,
                # Plant the first card in field 0, then decline the second.
                input_func=AutoPlayer(),
                out=io.StringIO(),
            )
            play_game([human, "Agent2"], seed=11, labels=["Annie", "Agent2"],
                      max_turns=1)
        finally:
            disable_json_logging()

        planted = [
            json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()
            if json.loads(line)["event"] == "player.planted"
        ]
        # The turn planted once from hand, not twice: AutoPlayer answers "n"
        # to every yes-or-no question, which includes the optional plant.
        assert [event["player"] for event in planted] == ["Annie#1"]

    def test_accepting_plants_the_second_card_too(self, tmp_path):
        log = tmp_path / "accepted.jsonl"
        configure_json_logging(str(log))
        try:
            human = HumanAgent(
                "Annie", seat=0,
                input_func=AutoPlayer(second_plant=True),
                out=io.StringIO(),
            )
            play_game([human, "Agent2"], seed=11, labels=["Annie", "Agent2"],
                      max_turns=1)
        finally:
            disable_json_logging()

        planted = [
            json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()
            if json.loads(line)["event"] == "player.planted"
        ]
        assert len(planted) == 2

    def test_the_prompt_explains_the_card_and_where_it_would_go(self):
        out = io.StringIO()
        player = Player(name="Annie#1", hand=["Garden"])
        human = HumanAgent("Annie", seat=0, input_func=Scripted(["n"]), out=out)

        assert human.wants_second_plant(player) is False
        text = out.getvalue()
        assert "Next in your hand: Garden" in text
        assert "[6 | 2->2c 3->3c]" in text
        assert "field 0 or 1" in text
        assert "optional" in text

    def test_the_prompt_warns_when_planting_would_force_a_harvest(self):
        out = io.StringIO()
        player = Player(name="Annie#1", hand=["Garden"])
        player.fields[0].beans = ["Red"]
        player.fields[1].beans = ["Blue"]
        human = HumanAgent("Annie", seat=0, input_func=Scripted(["n"]), out=out)

        assert human.wants_second_plant(player) is False
        assert "force a harvest" in out.getvalue()


class TestTurnFlow:
    """The phases are announced in order, and the player sees what others do."""

    def test_the_phases_are_announced_in_order(self):
        out = io.StringIO()
        human = HumanAgent("Annie", seat=0, input_func=AutoPlayer(), out=out)

        play_game([human, "Agent2"], seed=11, labels=["Annie", "Agent2"],
                  max_turns=1)

        banners = [
            title for line in out.getvalue().splitlines()
            for title in PHASE_TITLES.values() if title in line
        ]
        assert banners == list(PHASE_TITLES.values())

    def test_planting_a_received_card_says_where_it_came_from(self):
        out = io.StringIO()
        human = HumanAgent(
            "Annie", seat=0,
            input_func=AutoPlayer(propose_every=3, accept=True),
            out=out,
        )

        play_game([human, "Agent2"], seed=11, labels=["Annie", "Agent2"],
                  max_turns=4)

        text = out.getvalue()
        assert "from the front of your hand" in text
        assert "a card you received or nobody took" in text
        assert "left)" in text

    def test_opponent_actions_are_reported(self):
        out = io.StringIO()
        human = HumanAgent("Annie", seat=0, input_func=AutoPlayer(), out=out)

        play_game([human, "Agent2"], seed=11, labels=["Annie", "Agent2"],
                  max_turns=6)

        text = out.getvalue()
        assert "Agent2#2 planted" in text
        assert "Agent2#2 drew" in text
        assert "face-up:" in text

    def test_the_player_hears_the_outcome_of_their_own_offer(self):
        out = io.StringIO()
        human = HumanAgent(
            "Annie", seat=0,
            input_func=AutoPlayer(propose_every=3, accept=True),
            out=out,
        )

        play_game([human, "Agent2"], seed=11, labels=["Annie", "Agent2"],
                  max_turns=4)

        assert re.search(r"Annie#1 offered .*: (accepted|rejected)", out.getvalue())

    def test_a_harvest_reports_the_coins_it_earned(self):
        out = io.StringIO()
        human = HumanAgent("Annie", seat=0, input_func=AutoPlayer(), out=out)

        play_game([human, "Agent2"], seed=11, labels=["Annie", "Agent2"],
                  max_turns=12)

        assert re.search(r"harvested field \d \(\d+ \w+\) for \d+ coins?\.",
                         out.getvalue())


class TestPromptHandling:
    """Bad answers are explained, and the helper words work everywhere."""

    def test_unparseable_answers_are_explained_and_reasked(self):
        turn = two_player_turn()
        out = io.StringIO()
        script = Scripted(["maybe", "n"])
        human = HumanAgent("Annie", seat=0, input_func=script, out=out)
        human.begin_turn(turn)

        assert human.propose(turn, 1) is None
        assert "Answer one of" in out.getvalue()
        assert len(script.prompts) == 2

    def test_card_numbers_outside_the_hand_are_refused(self):
        turn = two_player_turn()
        out = io.StringIO()
        script = Scripted(["y", "h", "99", "0", "", "y", ""])
        human = HumanAgent("Annie", seat=0, input_func=script, out=out)
        human.begin_turn(turn)

        offer = human.propose(turn, 1)

        assert "no card 99" in out.getvalue()
        assert offer.proposer_gives == [0]

    def test_a_repeated_card_number_is_refused(self):
        turn = two_player_turn()
        out = io.StringIO()
        script = Scripted(["y", "h", "0 0", "0", "", "y", ""])
        human = HumanAgent("Annie", seat=0, input_func=script, out=out)
        human.begin_turn(turn)

        human.propose(turn, 1)

        assert "listed twice" in out.getvalue()

    def test_help_and_rules_and_board_do_not_consume_the_answer(self):
        turn = two_player_turn()
        out = io.StringIO()
        script = Scripted(["help", "rules", "board", "n"])
        human = HumanAgent("Annie", seat=0, input_func=script, out=out)
        human.begin_turn(turn)

        assert human.propose(turn, 1) is None
        text = out.getvalue()
        assert "COMMANDS AVAILABLE" in text
        assert "BOHNANZA IN ONE SCREEN" in text
        assert len(script.prompts) == 4

    @pytest.mark.parametrize("word", ["q", "quit", "exit", "QUIT"])
    def test_quitting_raises(self, word):
        turn = two_player_turn()
        human = HumanAgent(
            "Annie", seat=0, input_func=Scripted([word]), out=io.StringIO()
        )
        human.begin_turn(turn)

        with pytest.raises(HumanQuit):
            human.propose(turn, 1)

    def test_end_of_input_raises(self):
        turn = two_player_turn()
        human = HumanAgent(
            "Annie", seat=0, input_func=Scripted([]), out=io.StringIO()
        )
        human.begin_turn(turn)

        with pytest.raises(HumanQuit, match="input ended"):
            human.propose(turn, 1)

    def test_a_wedged_input_source_gives_up_instead_of_looping(self):
        turn = two_player_turn()
        human = HumanAgent(
            "Annie", seat=0,
            input_func=Scripted(["nonsense"] * (MAX_REPROMPTS + 5)),
            out=io.StringIO(),
        )
        human.begin_turn(turn)

        with pytest.raises(HumanQuit, match="no usable answer"):
            human.propose(turn, 1)

    def test_an_over_long_message_is_refused(self):
        turn = two_player_turn()
        out = io.StringIO()
        script = Scripted(["y", "h", "0", "", "y", "x" * 501, "fine"])
        human = HumanAgent("Annie", seat=0, input_func=script, out=out)
        human.begin_turn(turn)

        offer = human.propose(turn, 1)

        assert "500 characters" in out.getvalue()
        assert offer.message == "fine"


class TestRendering:
    """The screen names the things a player needs in order to answer."""

    def test_status_shows_both_hands_and_the_face_up_cards(self):
        turn = two_player_turn()
        screen = render_status(turn, 0)

        assert "turn 4" in screen
        assert "Annie#1" in screen and "(you, active)" in screen
        assert "Agent2#2" in screen
        assert "face-up cards:" in screen
        # Hands are public in Bohnanza, so the opponent's is listed too.
        assert "0: Blue" in screen
        assert "next to plant" in screen

    def test_status_includes_recent_table_talk(self):
        turn = two_player_turn()
        turn.add_negotiation_message(
            1, "Want a Chili?", target_index=0, kind="offer", source="template",
        )

        assert "Want a Chili?" in render_status(turn, 0)

    def test_fields_show_what_a_harvest_would_pay(self):
        player = Player(name="Annie#1")
        player.fields[0].beans = ["Blue"] * 6

        rendered = render_fields(player)

        assert "Blue        x6" in rendered
        assert "worth 2c now" in rendered
        assert "[20 | 4->1c 6->2c 8->3c 10->4c]" in rendered
        assert "(empty)" in rendered

    def test_cards_are_numbered_from_zero(self):
        rendered = format_cards(["Blue", "Red"])

        assert rendered.startswith("0:Blue")
        assert "1:Red" in rendered
        assert format_cards([]) == "(none)"
        assert "<-next" in format_cards(["Blue"], front_marker="next")

    def test_an_offer_names_both_sides(self):
        turn = two_player_turn()
        offer = TradeOffer(proposer=1, responder=0, proposer_gives=[0],
                           responder_gives=[0])
        offer.message = "Straight swap?"

        rendered = render_offer(turn, offer, plantable_for_free=True)

        assert "you receive:  Blue" in rendered
        assert "you give up:  Red" in rendered
        assert "Straight swap?" in rendered
        assert "without losing coins" in rendered

    def test_a_card_shows_its_deck_count_and_payout_steps(self):
        rendered = format_cards(["Garden"])

        # Garden is the rarest bean at 6 cards, and it never pays just 1 coin.
        assert "[6 | 2->2c 3->3c]" in rendered
        assert "6 in the deck" in bean_label("Garden")
        assert "pays 2->2c 3->3c" in bean_label("Garden")

    def test_the_status_screen_explains_how_to_read_a_card(self):
        screen = render_status(two_player_turn(), 0)

        assert CARD_LEGEND in screen

    def test_the_viewers_own_seat_is_listed_first(self):
        screen = render_status(two_player_turn(), 1)
        seats = [line for line in screen.splitlines() if "coins" in line]

        assert "(you" in seats[0]
        assert "Agent2#2" in seats[0]

    def test_a_phase_banner_names_the_phase_and_its_place_in_the_turn(self):
        rendered = render_phase(two_player_turn(), "plant_received", whose="your turn")

        assert "turn 4" in rendered
        assert "3. PLANT WHAT YOU RECEIVED" in rendered
        assert "your turn" in rendered

    def test_scores_are_ordered_and_mark_the_winner(self):
        rendered = render_scores({"Annie": 9, "Agent2": 14}, "Agent2")
        lines = [line for line in rendered.splitlines() if "coins" in line]

        assert "Agent2" in lines[0] and "winner" in lines[0]
        assert "Annie" in lines[1]


class TestHumanGameLog:
    """A human game produces the same log format as the self-play batches."""

    def test_the_log_passes_the_consistency_checker(self, tmp_path):
        log = tmp_path / "human-game.jsonl"
        configure_json_logging(str(log))
        try:
            human = HumanAgent(
                "Annie", seat=0,
                input_func=AutoPlayer(propose_every=3, accept=True),
                out=io.StringIO(),
            )
            play_game([human, "Agent2"], seed=21, labels=["Annie", "Agent2"],
                      max_turns=24)
        finally:
            disable_json_logging()

        assert check_log(log) == []

    def test_the_human_seat_is_identifiable_in_the_log(self, tmp_path):
        log = tmp_path / "human-game.jsonl"
        configure_json_logging(str(log))
        try:
            human = HumanAgent(
                "Annie", seat=0,
                input_func=AutoPlayer(propose_every=3, accept=True),
                out=io.StringIO(),
            )
            play_game([human, "Agent2"], seed=21, labels=["Annie", "Agent2"],
                      max_turns=24)
        finally:
            disable_json_logging()

        events = [
            json.loads(line)
            for line in log.read_text(encoding="utf-8").splitlines()
        ]
        started = next(e for e in events if e["event"] == "game.started")
        assert started["policies"] == ["Human", "Agent2"]
        assert started["players"] == ["Annie#1", "Agent2#2"]
        assert started["max_turns"] == 24

    def test_a_human_message_is_logged_as_a_human_source(self, tmp_path):
        log = tmp_path / "message.jsonl"
        configure_json_logging(str(log))
        try:
            turn = two_player_turn()
            human = HumanAgent(
                "Annie", seat=0,
                input_func=Scripted(["y", "h", "0", "0", "y", "Fancy a swap?"]),
                out=io.StringIO(),
            )
            human.begin_turn(turn)
            human.propose(turn, 1)
        finally:
            disable_json_logging()

        messages = [
            json.loads(line)
            for line in log.read_text(encoding="utf-8").splitlines()
            if json.loads(line)["event"] == "negotiation.message"
        ]
        assert [m["source"] for m in messages] == ["human"]
        assert messages[0]["message"] == "Fancy a swap?"
        assert messages[0]["policy"] == "Human"


class TestShortGames:
    """A turn limit is what makes a session short enough to sit through."""

    def test_the_turn_limit_ends_the_game(self):
        result = play_game(["Agent1", "Agent2"], seed=42, max_turns=24)

        assert result.total_turns == 24

    def test_a_full_game_is_much_longer(self):
        result = play_game(["Agent1", "Agent2"], seed=42)

        assert result.total_turns > 60

    def test_capping_deck_exhaustions_barely_shortens_a_game(self):
        # The discard pile is reshuffled until both piles run dry, so all three
        # exhaustions land within a few turns of each other. This is why short
        # games use a turn limit instead.
        full = play_game(["Agent1", "Agent2"], seed=42)
        capped = play_game(["Agent1", "Agent2"], seed=42, max_deck_exhaustions=1)

        assert abs(full.total_turns - capped.total_turns) <= 3

    def test_a_turn_limit_must_be_positive(self):
        with pytest.raises(ValueError, match="max_turns"):
            play_game(["Agent1", "Agent2"], seed=1, max_turns=0)


class TestSetupScript:
    """The launcher resolves opponents, seats, and the survey answers."""

    def test_opponents_accept_a_number_or_a_name(self):
        assert play._opponent("2") == "Agent2"
        assert play._opponent("Agent2") == "Agent2"
        assert play._opponent("agent2") == "Agent2"
        with pytest.raises(ValueError, match="Choose one of"):
            play._opponent("Agent9")

    def test_every_offered_opponent_is_a_real_policy(self):
        for name, _ in play.OPPONENT_CHOICES.values():
            assert name in AGENT_TYPES

    def test_a_short_game_is_bounded_per_seat(self):
        assert play.SHORT_GAME_TURNS_PER_PLAYER * 2 < 40

    def test_the_survey_records_scores_and_free_text(self):
        script = Scripted(["4", "2", "Agent2 donated oddly", "", "no"])

        answers = play.run_survey(input_func=script)

        assert answers["fairness"] == 4
        assert answers["exploitability"] == 2
        assert answers["strange_behaviour"] == "Agent2 donated oddly"
        assert answers["unreasonable_trades"] is None
        assert answers["other"] == "no"

    def test_the_survey_refuses_a_score_outside_the_scale(self):
        script = Scripted(["9", "3", "", "", "", ""])

        answers = play.run_survey(input_func=script)

        assert answers["fairness"] == 3, "the 9 was rejected and re-asked"
        assert "Enter a number from 1 to 5" not in script.prompts[0]

    def test_setup_prompts_can_be_quit(self):
        with pytest.raises(HumanQuit):
            play.ask("Your name", "e.g. Annie", play._nonempty,
                     input_func=Scripted(["q"]))

    def test_an_announcing_agent_keeps_its_policy_name(self):
        wrapped = play.AnnouncingAgent(Agent2(), "Agent2#2")

        assert wrapped.policy_name == "Agent2"

    def test_an_announcing_agent_delegates_every_decision(self, capsys):
        turn = two_player_turn()
        wrapped = play.AnnouncingAgent(Agent2(), "Agent2#2")

        wrapped.begin_turn(turn)
        wrapped.propose(turn, 1)

        assert "is thinking" in capsys.readouterr().out


class TestBaselinesUnchanged:
    """The hooks added for human play must not move the agent baselines."""

    def test_agent1_vs_agent2_matches_the_committed_result(self):
        committed = json.loads(
            (Path(__file__).resolve().parents[1]
             / "results" / "agent1-vs-agent2.json").read_text(encoding="utf-8")
        )
        results = {
            entry["seed"]: entry for entry in committed["results"][:10]
        }

        for seed, entry in results.items():
            result = play_game(["Agent1", "Agent2"], seed=seed)
            assert result.final_scores == entry["final_scores"]
            assert result.total_turns == entry["total_turns"]
            assert result.winner == entry["winner"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
