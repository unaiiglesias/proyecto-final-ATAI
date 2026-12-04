"""Tests for NStepReplayBuffer.

Usage from the notebook, in a cell after the class definition:

    from test_nstep_buffer import run_tests
    run_tests(NStepReplayBuffer)

Expected interface:
    NStepReplayBuffer(capacity, n_step=..., gamma=...)
    .push(state, action, reward, next_state, done)
    .sample(batch_size), len(buffer), .n_step
    .buffer holds (state, action, reward, next_state, done), oldest first,
    with state and next_state of shape (1, state_dim)
"""

import inspect
import random

import numpy as np

STATE_DIM = 4


def _state(t):
    """A fake state that can be identified by its value."""
    return np.full(STATE_DIM, t, dtype=np.float32)


def _episode(length, first_id=0):
    """Steps of one episode; only the last one has done=True."""
    return [
        (
            _state(first_id + t),
            t % 2,
            float(t + 1),  # distinct rewards expose wrong discount order
            _state(first_id + t + 1),
            t == length - 1,
        )
        for t in range(length)
    ]


def _expected(episode, n, gamma, finished=True):
    """Brute-force reference, computed with the whole episode available."""
    result = []
    for start in range(len(episode)):
        window = episode[start : start + n]
        if len(window) < n and not finished:
            break
        reward = sum(gamma**i * step[2] for i, step in enumerate(window))
        result.append(
            (window[0][0], window[0][1], reward, window[-1][3], window[-1][4])
        )
    return result


def _check(buf, expected):
    actual = list(buf.buffer)
    assert len(actual) == len(expected), (
        f"stored {len(actual)} transitions, expected {len(expected)}"
    )
    for i, (got, want) in enumerate(zip(actual, expected)):
        s, a, r, s2, d = got
        ws, wa, wr, ws2, wd = want
        where = f"transition {i} (starting at state {ws[0]:g})"

        assert np.shape(s) == (1, STATE_DIM), f"{where}: state shape {np.shape(s)}"
        assert np.shape(s2) == (1, STATE_DIM), (
            f"{where}: next_state shape {np.shape(s2)}"
        )
        assert np.array_equal(s[0], ws), f"{where}: state {s[0][0]:g}"
        assert a == wa, f"{where}: action {a}, expected {wa}"
        assert np.isclose(r, wr), f"{where}: reward {r}, expected {wr}"
        assert np.array_equal(s2[0], ws2), (
            f"{where}: next_state {s2[0][0]:g}, expected {ws2[0]:g}"
        )
        assert bool(d) == wd, f"{where}: done {d}, expected {wd}"


def _feed(buf, steps):
    for step in steps:
        buf.push(*step)


def test_nothing_stored_before_n_steps(cls):
    buf = cls(100, n_step=3, gamma=0.5)
    _feed(buf, _episode(10)[:2])
    assert len(buf) == 0, f"len is {len(buf)} after 2 steps with n_step=3"


def test_sliding_window_mid_episode(cls):
    buf = cls(100, n_step=3, gamma=0.5)
    steps = _episode(10)[:6]  # episode still running
    _feed(buf, steps)
    _check(buf, _expected(steps, 3, 0.5, finished=False))


def test_hand_computed_example(cls):
    buf = cls(10, n_step=3, gamma=0.5)
    for i in range(4):
        buf.push(_state(i), 0, 1.0, _state(i + 1), i == 3)
    got = [(s[0][0], r, s2[0][0], bool(d)) for s, _, r, s2, d in buf.buffer]
    want = [(0, 1.75, 3, False), (1, 1.75, 4, True), (2, 1.5, 4, True), (3, 1.0, 4, True)]
    assert got == want, f"got {got}"


def test_episode_shorter_than_n(cls):
    for length in (1, 2):
        buf = cls(100, n_step=5, gamma=0.9)
        steps = _episode(length)
        _feed(buf, steps)
        _check(buf, _expected(steps, 5, 0.9))


def test_one_step_equals_plain_buffer(cls):
    buf = cls(100, n_step=1, gamma=0.9)
    steps = _episode(7)
    _feed(buf, steps)
    _check(buf, _expected(steps, 1, 0.9))


def test_episodes_do_not_mix(cls):
    buf = cls(100, n_step=3, gamma=0.9)
    first, second = _episode(5), _episode(6, first_id=1000)
    _feed(buf, first + second)
    _check(buf, _expected(first, 3, 0.9) + _expected(second, 3, 0.9))


def test_random_episodes(cls):
    rng = random.Random(0)
    for trial in range(200):
        n = rng.randint(1, 6)
        gamma = rng.choice([0.5, 0.9, 0.99, 1.0])
        buf = cls(10_000, n_step=n, gamma=gamma)
        expected, lengths = [], []
        for e in range(rng.randint(1, 5)):
            lengths.append(rng.randint(1, 15))
            steps = _episode(lengths[-1], first_id=1000 * e)
            _feed(buf, steps)
            expected += _expected(steps, n, gamma)
        try:
            _check(buf, expected)
        except AssertionError as error:
            raise AssertionError(
                f"trial {trial}, n_step={n}, episode lengths {lengths}: {error}"
            ) from None


def test_capacity_drops_oldest(cls):
    buf = cls(5, n_step=3, gamma=0.9)
    steps = _episode(12)
    _feed(buf, steps)
    _check(buf, _expected(steps, 3, 0.9)[-5:])


def test_sample_shapes(cls):
    buf = cls(100, n_step=3, gamma=0.9)
    _feed(buf, _episode(20))
    s, a, r, s2, d = buf.sample(8)
    assert s.shape == (8, STATE_DIM), f"states shape {s.shape}"
    assert s2.shape == (8, STATE_DIM), f"next_states shape {s2.shape}"
    assert len(a) == len(r) == len(d) == 8
    assert buf.n_step == 3


def test_truncation_does_not_mix_episodes(cls):
    """Only runs if push accepts a `truncated` argument.

    A truncated episode ends without being terminal. Unfinished windows can be
    discarded; whatever is stored with done=False must span exactly n steps,
    because the loss bootstraps with gamma**n_step.
    """
    if "truncated" not in inspect.signature(cls.push).parameters:
        return "push() has no `truncated` argument"
    n = 3
    buf = cls(100, n_step=n, gamma=0.9)
    first = _episode(5)
    first[-1] = (*first[-1][:4], False)  # cut by the time limit
    for i, step in enumerate(first):
        buf.push(*step, truncated=i == len(first) - 1)
    _feed(buf, _episode(6, first_id=1000))
    for s, _, _, s2, d in buf.buffer:
        start, end = s[0][0], s2[0][0]
        assert (start < 1000) == (end < 1000), f"window {start:g} -> {end:g} mixes episodes"
        if not d:
            assert end - start == n, (
                f"window {start:g} -> {end:g} has done=False but is not {n} steps"
            )


def run_tests(cls):
    tests = [f for name, f in globals().items() if name.startswith("test_")]
    passed = failed = skipped = 0
    for test in tests:
        try:
            skip_reason = test(cls)
        except Exception as error:
            failed += 1
            print(f"FAIL  {test.__name__}\n      {type(error).__name__}: {error}")
        else:
            if skip_reason:
                skipped += 1
                print(f"SKIP  {test.__name__} ({skip_reason})")
            else:
                passed += 1
                print(f"ok    {test.__name__}")
    print(f"\n{passed} passed, {failed} failed, {skipped} skipped")
    return failed == 0
