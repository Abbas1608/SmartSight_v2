import time

from conftest import FakeTTS
from smartsight_voice.arbiter import AudioArbiter
from smartsight_voice.models import P0, P1, P2, Utterance


def make(dur=0.3):
    tts = FakeTTS(dur)
    arb = AudioArbiter(tts)
    arb.start()
    return tts, arb


def test_p0_preempts_p2_and_p2_is_requeued():
    tts, arb = make(0.4)
    arb.say(Utterance("long answer", P2))
    time.sleep(0.1)
    arb.say(Utterance("Stop! Stairs", P0))
    assert arb.wait_idle(5)
    arb.stop()
    assert tts.events[0] == ("long answer", "cancelled")
    assert tts.events[1] == ("Stop! Stairs", "done")
    assert tts.events[2] == ("long answer", "done")           # resumed once after the warning
    assert tts.stops >= 1


def test_same_priority_does_not_interrupt():
    tts, arb = make(0.2)
    arb.say(Utterance("first", P1, tag="a"))
    time.sleep(0.05)
    arb.say(Utterance("second", P1, tag="b"))
    arb.wait_idle(5); arb.stop()
    assert [e for e in tts.events] == [("first", "done"), ("second", "done")]


def test_latest_wins_for_same_tag():
    tts, arb = make(0.25)
    arb.say(Utterance("busy", P1, tag="x"))
    time.sleep(0.05)
    arb.say(Utterance("old hazard", P1, tag="nav:table"))
    arb.say(Utterance("new hazard", P1, tag="nav:table"))
    arb.wait_idle(5); arb.stop()
    assert "old hazard" not in tts.started and "new hazard" in tts.started


def test_stale_utterance_is_dropped():
    tts, arb = make(0.3)
    arb.say(Utterance("busy", P1, tag="x"))
    time.sleep(0.05)
    arb.say(Utterance("too late", P1, tag="y", ttl=0.1))
    arb.wait_idle(5); arb.stop()
    assert "too late" not in tts.started


def test_priority_order_when_queued():
    tts, arb = make(0.15)
    arb.say(Utterance("busy", P0, tag="x"))
    time.sleep(0.03)
    arb.say(Utterance("p3", 3, tag="3"))
    arb.say(Utterance("p2", P2, tag="2"))
    arb.say(Utterance("p1", P1, tag="1"))
    arb.wait_idle(5); arb.stop()
    assert tts.started == ["busy", "p1", "p2", "p3"]


def test_quiet_mode_blocks_chatty_but_not_p0():
    tts, arb = make(0.05)
    arb.set_quiet(True)
    assert not arb.say(Utterance("path clear", P1, chatty=True))
    assert not arb.say(Utterance("assistant", P2))
    assert arb.say(Utterance("Stop!", P0))
    arb.wait_idle(5); arb.stop()
    assert tts.started == ["Stop!"]


def test_barge_in_stops_assistant_not_warning():
    tts, arb = make(0.4)
    arb.say(Utterance("assistant talking", P2))
    time.sleep(0.1)
    arb.interrupt()
    arb.wait_idle(5)
    assert tts.events == [("assistant talking", "cancelled")]
    arb.say(Utterance("Stop!", P0))
    time.sleep(0.1)
    arb.interrupt()                       # PTT during a safety warning must NOT cut it
    arb.wait_idle(5); arb.stop()
    assert tts.events[-1] == ("Stop!", "done")


def test_tts_exception_does_not_kill_worker():
    class Boom(FakeTTS):
        def speak(self, text, cancel):
            if text == "boom":
                raise RuntimeError("audio device gone")
            return super().speak(text, cancel)
    tts = Boom(0.05)
    arb = AudioArbiter(tts)
    arb.start()
    arb.say(Utterance("boom", P1, tag="1"))
    arb.say(Utterance("after", P1, tag="2"))
    arb.wait_idle(5); arb.stop()
    assert ("after", "done") in tts.events
