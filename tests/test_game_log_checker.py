from scripts.check_game_log import check_events


def _valid_trade_events():
    return [
        {"event": "game.started", "players": ["A", "B"]},
        {
            "event": "trade.proposed", "trade_id": "t1", "turn_number": 1,
            "proposer": 0, "responder": 1, "proposer_gives": [0],
            "responder_gives": [0], "proposer_face_up": False,
            "proposer_hand": ["Blue"], "responder_hand": ["Red"],
            "face_up": [], "offered_cards": ["Blue"],
            "requested_cards": ["Red"],
        },
        {
            "event": "trade.record", "trade_id": "t1", "turn_number": 1,
            "proposer": 0, "responder": 1, "proposer_gives": [0],
            "responder_gives": [0], "proposer_face_up": False,
            "outcome": "accepted", "valid": True,
            "offered_cards": ["Blue"], "requested_cards": ["Red"],
            "transfers": [
                {"from_player": "A", "to_player": "B", "cards": ["Blue"]},
                {"from_player": "B", "to_player": "A", "cards": ["Red"]},
            ],
        },
        {"event": "game.finished"},
    ]


def test_checker_accepts_one_complete_canonical_trade_record():
    assert check_events(_valid_trade_events()) == []


def test_checker_flags_missing_trade_cards_and_invalid_acceptance():
    events = _valid_trade_events()
    record = events[2]
    record["valid"] = False
    record["transfers"] = []
    errors = check_events(events)
    assert any("invalid trade was accepted" in error for error in errors)
    assert any("trade cards do not match transfers" in error for error in errors)


def test_checker_flags_multiple_offers_to_one_responder_in_a_turn():
    events = _valid_trade_events()
    second_proposal = dict(events[1], trade_id="t2")
    events.insert(2, second_proposal)
    errors = check_events(events)
    assert any("more than one offer in a turn" in error for error in errors)


def test_checker_flags_harvest_payout_and_mixed_field_errors():
    events = [
        {
            "event": "player.drew", "_line": 7, "player": "A", "hand": [],
            "pending": [], "coins": 0,
            "fields": [{"bean_type": "Blue", "beans": ["Blue", "Red"]}],
        },
        {
            "event": "player.harvested", "_line": 8, "player": "A", "hand": [],
            "pending": [], "coins": 2,
            "fields": [{"bean_type": None, "beans": []}],
            "field_index": 0, "discarded": ["Blue", "Red"], "coins_earned": 2,
        },
    ]
    errors = check_events(events)
    assert any("mixes beans" in error for error in errors)
    assert any("beanometer says 0" in error for error in errors)
