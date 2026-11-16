"""The heat band while a reply is being written: the prompt's next chunk waits, the reply's rounds go on.

The scheduler's real ``_iterate`` on CPU over test_multi_cancelled_fills' shell, with a stand-in band."""

from types import SimpleNamespace

import conftest  # noqa: F401
from test_multi_cancelled_fills import admit, prompt, shell


def hot_shell(hot):
    dec = shell()
    dec.heat = SimpleNamespace(hold=lambda: hot[0])
    return dec


def test_hot_and_a_reply_being_written_decode_goes_on_the_chunk_waits():
    hot = [True]
    dec = hot_shell(hot)
    lead = admit(dec, prompt(12, 9), 50)
    lead.decoding = True
    filling = admit(dec, prompt(300, 1), 2)
    for _ in range(6):
        dec._iterate()
    assert dec.log and all(e[0] == "round" for e in dec.log), dec.log          # rounds only: no chunk while hot
    assert filling.st.pos == 0 and len(lead.s.out) == 6
    hot[0] = False
    dec.log.clear()
    for _ in range(4):
        dec._iterate()
    assert any(e[0] == "fill" and e[1] == filling.sid for e in dec.log), dec.log    # cooled: the prompt fills on
    assert any(e[0] == "round" for e in dec.log)


def test_hot_and_nobody_decoding_the_chunk_waits(monkeypatch):
    import time

    slept = []
    monkeypatch.setattr(time, "sleep", lambda s: slept.append(s))
    hot = [True]
    dec = hot_shell(hot)
    filling = admit(dec, prompt(300, 1), 2)
    assert dec._iterate() == [] and dec.log == [] and slept == [0.25] and filling.st.pos == 0
    hot[0] = False
    dec._iterate()
    assert dec.log and dec.log[0][0] == "fill"


def test_a_kept_heads_replay_is_never_held():
    hot = [True]
    dec = hot_shell(hot)
    lane = admit(dec, prompt(40, 1), 2)
    lane.head = object()                                   # a replay: no rows to compute
    dec._iterate()
    assert dec.log and dec.log[0][0] == "fill"
