"""The routing rules and the checks on the small model's plans, checked directly (no model)."""

from __future__ import annotations

import datetime as dt

from app.history import History
from app.router import (clean_task, complexity, confirm, decide, keyword_score, resolve_time, sensitive, spoken,
                        vet, reply_ok)

NOON = dt.datetime(2026, 12, 2, 12, 30)


def d(text, private=False, local=True, cloud=True):
    return decide(text, private_mode=private, local_up=local, cloud_up=cloud)


# -- the decision ------------------------------------------------------------------------------------
def test_simple_requests_go_to_the_device_first():
    for text in ("hi there!", "thanks, that's all", "What is the capital of Japan?",
                 "Remind me to call Rahul at 7 PM", "what reminders do I have?"):
        assert d(text).where == "local", text


def test_complex_requests_go_to_the_cloud_with_a_reason():
    cases = {"Explain how compound interest works": "explanation", "Should I buy or rent in Pune?": "advice",
             "Write a short poem about the monsoon": "writing", "Compare Python and Go": "comparison",
             "Change my 7 PM reminder to 8": "changes", "Text Rahul that I'm late": "another person",
             "What's the latest news?": "current"}
    for text, why in cases.items():
        got = d(text)
        assert got.where == "cloud" and why in got.why, (text, got)


def test_a_new_reminder_stays_on_device_whatever_verbs_its_task_has():
    for text in ("Remind me to text mom at 7 PM", "Remind me to cancel my subscription at 5 PM",
                 "Remind me to write the report at 9 AM"):
        assert d(text).where == "local", text


def test_privacy_comes_first_and_never_falls_back_to_the_cloud():
    assert d("My OTP is 482913").private and d("My OTP is 482913").where == "local"
    assert d("Explain diabetes diets", private=True).where == "local"          # complex, but private
    down = d("hi", private=True, local=False)
    assert down.where == "none" and down.private, "no device model: nothing, rather than the cloud"


def test_health_routes_around_a_dead_model():
    assert d("Explain gravity", cloud=False).where == "local" and d("Explain gravity", cloud=False).degraded
    assert d("hi", local=False).where == "cloud"
    assert d("hi", local=False, cloud=False).where == "none"


def test_sensitive_data_is_recognised():
    assert sensitive("my card is 4111 1111 1111 1111") == "a card number"
    assert sensitive("aadhaar 1234 5678 9012")
    assert sensitive("PAN ABCDE1234F") == "a PAN number"
    assert sensitive("my password is hunter2") and sensitive("I was diagnosed with diabetes")
    assert sensitive("remind me to call Rahul at 7") == ""


def test_long_or_multi_question_messages_go_to_the_cloud():
    assert complexity("word " * 45)
    assert complexity("Is it raining? Should I take an umbrella?")


# -- vetting the small model's plans -----------------------------------------------------------------------
def test_the_last_time_said_wins_and_the_task_is_cleaned():
    ok, why, args = vet("set_reminder", {"text": "Remind me to call Rahul at 6 PM, no wait, 7 PM.", "time": "7 PM"},
                        "Remind me to call Rahul at 6 PM, no wait, 7 PM.", NOON)
    assert ok, why
    assert args == {"text": "Call Rahul", "time": "19:00"}


def test_a_plan_with_the_superseded_time_is_refused():
    ok, why, _ = vet("set_reminder", {"text": "Call Rahul", "time": "18:00"},
                     "Remind me to call Rahul at 6 PM, no wait, 7 PM.", NOON)
    assert not ok and "last time" in why


def test_questions_drops_and_changes_are_refused():
    assert not vet("set_reminder", {"text": "x", "time": "19:00"}, "Should I set a reminder for 7 PM?", NOON)[0]
    assert vet("set_reminder", {"text": "Stretch", "time": "19:00"}, "Can you remind me to stretch at 7 PM?", NOON)[0]
    assert not vet("set_reminder", {"text": "x", "time": "19:00"}, "Remind me at 7, actually never mind", NOON)[0]
    assert not vet("set_reminder", {"text": "x", "time": "20:00"}, "make it 8", NOON)[0]
    assert not vet("send_message", {"to": "Rahul"}, "text Rahul", NOON)[0], "only cheap-to-undo actions on-device"


def test_a_time_without_am_or_pm_means_the_next_one():
    assert resolve_time(7, 0, None, "remind me at 7", NOON) == "19:00"              # 12:30 now: 7 means 7 PM
    assert resolve_time(7, 0, None, "remind me at 7", dt.datetime(2026, 12, 2, 6, 0)) == "07:00"
    assert resolve_time(7, 0, None, "at 7 in the morning", NOON) == "07:00"
    assert resolve_time(7, 30, "pm", "7:30 pm", NOON) == "19:30"


def test_an_invented_task_is_replaced_by_the_users_words():
    ok, _, args = vet("set_reminder", {"text": "Go jogging", "time": "18:00"}, "remind me to buy milk at 6 pm", NOON)
    assert ok and args["text"] == "Buy milk"


def test_replies_that_claim_actions_are_refused():
    assert reply_ok("I've set your reminder for 7.") != ""
    assert reply_ok("Hi! How can I help?") == ""
    assert reply_ok("") != ""


def test_confirmations_come_from_the_result():
    assert confirm("set_reminder", "done", {"reminder": {"text": "Call Rahul", "time": "19:00"}}) == \
        "Done. I'll remind you: Call Rahul at 7 PM."
    assert confirm("list_reminders", "done", {"reminders": []}) == "You have no reminders."
    assert spoken("07:30") == "7:30 AM" and spoken("00:00") == "12 AM"


def test_clean_task():
    assert clean_task("Please remind me to water the plants tomorrow at 8 am") == "Water the plants"


# -- privacy in the history -------------------------------------------------------------------------------
def test_private_turns_are_redacted_for_the_cloud_but_kept_for_the_device():
    h = History()
    h.add_user("My OTP is 482913")
    h.mark_private()
    h.add_assistant("Got it, kept on this device.", private=True)
    h.add_user("What is an OTP?")
    cloud = " ".join(text for _, text in h.messages(redact=True))
    device = " ".join(text for _, text in h.messages())
    assert "482913" not in cloud and "private" in cloud
    assert "482913" in device


def test_keyword_scoring_for_on_device_memory():
    assert keyword_score("what should I cook for dinner", "diet: vegetarian") == 0
    assert keyword_score("when is my sister's birthday", "sister birthday: 21 March") > 0


def test_a_reply_that_echoes_the_user_is_refused():
    from app.router import echoes
    said = "Just got back from the gym, legs are sore! What's a good stretch for sore legs? One line."
    assert reply_ok(said.replace("What's", "What is"), said) != ""
    assert reply_ok("The capital of France is Paris.", "what is the capital of France?") == ""
    assert not echoes("Hello! How can I help?", "hi there!")


def test_asking_for_a_good_something_is_advice():
    assert d("What's a good stretch for sore legs?").where == "cloud"
