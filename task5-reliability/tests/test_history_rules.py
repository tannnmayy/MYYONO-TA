"""The history's rules (Task 1), kept in every later task: what reached the user, joining, marking, folding."""

from app.history import History


def test_a_message_with_no_reply_in_between_joins_the_open_turn():
    h = History()
    h.add_user("Remind me at 6 PM.")
    turn, joined = h.add_user("Actually, 7 PM.")
    assert joined and len(h.turns) == 1
    assert h.open_request() == "Remind me at 6 PM.\nActually, 7 PM."


def test_a_cut_off_reply_is_marked_for_the_model():
    h = History()
    h.add_user("Tell me a story.")
    h.add_assistant("Once upon a time", "cut_off", reply=1)
    assert h.messages()[-1] == ("assistant", "Once upon a time [the user interrupted here]")


def test_voice_keeps_only_what_was_heard():
    h = History()
    h.add_user("Describe Jaipur.")
    h.add_assistant("Jaipur is the pink city of Rajasthan.", reply=3)
    h.cut_heard(3, 9)
    assert (h.turns[-1].text, h.turns[-1].status) == ("Jaipur is", "cut_off")


def test_folding_takes_whole_old_exchanges_and_never_the_newest():
    h = History(budget_tokens=40, keep_recent=2)
    for i in range(4):
        h.add_user("question %d " % i + "x" * 60)
        h.add_assistant("answer %d " % i + "y" * 60)
    old = h.foldable()
    assert old and old[0].role == "user" and old[-1].role == "assistant"
    assert h.turns[-2] not in old and h.turns[-1] not in old
    h.fold([t.id for t in old], "summary")
    assert h.turns[0].role == "user" and h.summary == "summary"
