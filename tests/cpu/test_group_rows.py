"""TF_GLM_PF_GROUP_ROWS: only short waiting prompts share a prompt chunk; longer ones fill alone.

The scheduler's real code (``MultiDecoder._iterate``, ``_fill_turn``, ``_short_first``, ``_group``, ``_stop``) on CPU
over test_multi_cancelled_fills' shell, whose forwards are stand-ins: which stream's rows each chunk holds, in order.
Every stream must still get its own prompt whole, in order, and its own tokens."""

import pytest

import conftest  # noqa: F401
from test_multi_cancelled_fills import ENGINE_CHUNK, admit, prompt, run, shell, token

SHORT = 64                                  # TF_GLM_PF_GROUP_ROWS of the shell (the engine's chunk is 256 rows)


def grouping(rows=SHORT, **kw):
    dec = shell(group=True, **kw)
    dec.group_rows, dec.passed, dec.unit, dec.grid, dec.heat = rows, 0, 64, 0, None
    dec.grouped = {"chunks": 0, "pieces": 0, "rows": 0}

    def fill_many(group, layers=None):
        dec.log.append(("mfill", tuple((l.sid, l.st.pos, stop) for l, stop in group)))
        firsts = []
        for l, stop in group:
            l.st.pos = stop
            if stop < len(l.s.prompt):
                firsts.append(None)
            else:
                l.decoding = True
                firsts.append(token(l.s.prompt, 0))
        return firsts

    dec._fill_many = fill_many
    return dec


def fills(dec):
    return [e for e in dec.log if e[0] in ("fill", "mfill")]


def check_streams(dec, streams):
    """Each stream's prompt was filled whole, in order, once; its reply is its own."""
    for s in streams:
        at = 0
        for e in fills(dec):
            parts = [e[1:]] if e[0] == "fill" else e[1]
            for sid, lo, hi in parts:
                if sid == s.sid:
                    assert lo == at and hi > lo, (s.sid, dec.log)
                    at = hi
        assert at == len(s.prompt), (s.sid, at, dec.log)
        assert s.out == [token(s.prompt, k) for k in range(len(s.out))] and s.done


def test_long_prompts_fill_alone_oldest_first():
    dec = grouping()
    streams = run(dec, {0: [(prompt(600, 1), 2, {}), (prompt(500, 2), 2, {})]})
    f = fills(dec)
    assert all(e[0] == "fill" for e in f), f                          # never a shared chunk
    assert [e[1] for e in f[:3]] == [0, 0, 0] and f[0][3] - f[0][2] <= ENGINE_CHUNK
    check_streams(dec, streams)


def test_short_prompts_share_one_chunk():
    dec = grouping()
    streams = run(dec, {0: [(prompt(40 + i, i), 2, {}) for i in range(4)]})
    assert fills(dec)[0] == ("mfill", ((0, 0, 40), (1, 0, 41), (2, 0, 42), (3, 0, 43)))
    assert len(fills(dec)) == 1
    check_streams(dec, streams)


def test_short_ones_go_before_a_long_one_then_the_long_one_gets_its_turn():
    dec = grouping()
    streams = run(dec, {0: [(prompt(700, 1), 2, {}), (prompt(30, 2), 2, {}), (prompt(50, 3), 2, {})]})
    f = fills(dec)
    assert f[0] == ("mfill", ((1, 0, 30), (2, 0, 50)))               # the short ones first, together
    assert f[1][0] == "fill" and f[1][1] == 0                         # then the long one, alone
    check_streams(dec, streams)


def test_one_short_goes_alone_before_the_long_one():
    dec = grouping()
    streams = run(dec, {0: [(prompt(700, 1), 2, {}), (prompt(30, 2), 2, {})]})
    f = fills(dec)
    assert f[0] == ("fill", 1, 0, 30) and f[1][:2] == ("fill", 0)
    check_streams(dec, streams)


def test_a_run_of_short_prompts_does_not_hold_a_long_one_back():
    dec = grouping()
    arrivals = {0: [(prompt(900, 1), 1, {}), (prompt(20, 2), 1, {})]}
    for i in range(1, 40):
        arrivals[i] = [(prompt(20 + i % 5, 10 + i), 1, {})]           # a new short prompt every iteration
    streams = run(dec, arrivals)
    f = fills(dec)
    turns = [i for i, e in enumerate(f) if e[0] == "fill" and e[1] == 0]
    assert len(turns) == 4 and all(b - a <= 3 for a, b in zip(turns, turns[1:])), f     # every third chunk at worst
    check_streams(dec, streams)


def test_a_shorter_prompt_goes_before_the_rest_of_a_long_one():
    """Fewest rows left first, also between prompts that fill alone; the oldest is passed twice in a row at most."""
    dec = grouping()
    streams = run(dec, {0: [(prompt(900, 1), 1, {}), (prompt(100, 2), 1, {}), (prompt(120, 3), 1, {}),
                            (prompt(130, 4), 1, {})]})
    f = fills(dec)
    assert f[:4] == [("fill", 1, 0, 100), ("fill", 2, 0, 120), ("fill", 0, 0, 256), ("fill", 3, 0, 130)], f
    assert all(e[1] == 0 for e in f[4:])
    check_streams(dec, streams)


def test_prompts_of_like_size_keep_their_order():
    """A prompt with more than half the oldest's rows left does not pass it: the first whole, then the second."""
    dec = grouping()
    streams = run(dec, {0: [(prompt(600, 1), 1, {}), (prompt(500, 2), 1, {})]})
    assert [e[1] for e in fills(dec)] == [0, 0, 0, 1, 1], fills(dec)
    check_streams(dec, streams)


def test_short_prompts_get_their_tails_before_the_long_one_goes_on():
    """Short prompts with a kept point need two shared chunks (to the point, then the tails): both come before the
    long prompt's next chunk."""
    dec = grouping()
    long = admit(dec, prompt(900, 1), 2)
    shorts = [admit(dec, prompt(60 + i, 2 + i), 2) for i in range(3)]
    for l in shorts:
        l.stops, l.point = [32], 32
    for _ in range(4):
        dec._iterate()
    f = fills(dec)
    assert f[0] == ("mfill", ((1, 0, 32), (2, 0, 32), (3, 0, 32))), f
    assert f[1] == ("mfill", ((1, 32, 60), (2, 32, 61), (3, 32, 62))), f
    assert f[2] == ("fill", 0, 0, 256), f


def test_zero_keeps_the_old_rule():
    two = {0: [(prompt(100, 1), 2, {}), (prompt(120, 2), 2, {})]}      # both past SHORT, together within a chunk
    dec = grouping(rows=0)
    streams = run(dec, two)
    assert fills(dec) == [("mfill", ((0, 0, 100), (1, 0, 120)))]       # everything shares, as before
    check_streams(dec, streams)
    dec = grouping()
    streams = run(dec, two)
    assert fills(dec) == [("fill", 0, 0, 100), ("fill", 1, 0, 120)]    # with the setting: one after the other
    check_streams(dec, streams)


def test_beside_a_decoding_stream():
    """While a stream decodes, short prompts still share (within TF_GLM_FILL_ROWS) and a long one fills alone."""
    dec = grouping()
    lead = admit(dec, prompt(12, 9), 30)
    lead.decoding = True
    streams = run(dec, {0: [(prompt(300, 1), 2, {}), (prompt(30, 2), 2, {}), (prompt(20, 3), 2, {})]})
    f = fills(dec)
    assert f[0] == ("mfill", ((3, 0, 20), (2, 0, 30)))                # the shortest first, both in the 64-row budget
    assert all(e[0] == "fill" and e[1] == 1 for e in f[1:]) and len(f) > 2, f
    check_streams(dec, streams)


def test_busy_rows():
    """TF_GLM_PF_BUSY_ROWS: a foreground prompt's chunk while another stream decodes, with sliced fills only; a
    background prompt keeps TF_GLM_FILL_ROWS; the pf switch overrides the start's value."""
    from tensorfold.families.glm5_next.cuda import multi as M
    from test_multi_cancelled_fills import FILL

    dec = grouping(budget=5)
    lead = admit(dec, prompt(12, 9), 30)
    lead.decoding = True
    long = admit(dec, prompt(900, 1), 2)
    bg = admit(dec, prompt(900, 2), 2, background=True)
    assert dec._busy_rows() == FILL and dec._stop(long) == FILL                  # unset: TF_GLM_FILL_ROWS
    dec.busy_rows = 192
    assert dec._busy_rows() == 192 and dec._stop(long) == 192 and dec._stop(bg) == FILL
    dec.fill_budget = 0
    assert dec._busy_rows() == FILL and dec._stop(long) == FILL                  # unsliced fills keep the short chunk
    dec.fill_budget = 5
    try:
        M.RT_BUSY_ROWS = 100                                                     # the switch: down to the unit's grid
        assert dec._busy_rows() == 64
        M.RT_BUSY_ROWS = 10 ** 6                                                 # never past the engine's chunk
        assert dec._busy_rows() == ENGINE_CHUNK
        M.RT_BUSY_ROWS = 0                                                       # 0: the short chunk again
        assert dec._busy_rows() == FILL
    finally:
        M.RT_BUSY_ROWS = -1
    lead.decoding = False                                                        # nobody decodes: the engine's chunk
    lead.s.done = True
    assert dec._stop(long) == ENGINE_CHUNK


def test_settings_and_switch_file(tmp_path, monkeypatch):
    import json

    from tensorfold.families.glm5_next.cuda import multi as M
    from tensorfold.families.glm5_next.cuda import pf_switches

    assert M.group_rows(64, "") == 0 and M.group_rows(64, "1536") == 1536
    assert M.busy_rows(12288, 64, "") == 0 and M.busy_rows(12288, 64, "12288") == 12288
    for bad in ("100", "-64", "x"):
        with pytest.raises(ValueError):
            M.group_rows(64, bad)
    for bad in ("100", "12352", "x"):
        with pytest.raises(ValueError):
            M.busy_rows(12288, 64, bad)
    f = tmp_path / "pf-switches.json"
    monkeypatch.setattr(pf_switches, "PATH", str(f))
    monkeypatch.setattr(pf_switches, "_last", None)
    try:
        f.write_text(json.dumps({"no_reuse": 0, "busy_rows": 4096, "fill_budget_ms": 80}))
        pf_switches.refresh()
        assert M.RT_BUSY_ROWS == 4096 and M.RT_FILL_BUDGET_MS == 80.0
        f.write_text(json.dumps({"no_reuse": 0, "shared_whole": 0}))                 # keys gone: the start's values
        pf_switches.refresh()
        assert M.RT_BUSY_ROWS == -1 and M.RT_FILL_BUDGET_MS == 0.0
    finally:
        M.RT_BUSY_ROWS, M.RT_FILL_BUDGET_MS = -1, 0.0
