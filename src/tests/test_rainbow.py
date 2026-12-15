"""Tests for RainbowReplayBuffer (n-step + Prioritized Experience Replay).

Usage from the notebook, in a cell after the class definition:

    from tests.test_rainbow import run_tests
    run_tests(RainbowReplayBuffer)

Three groups of tests are run:
1. The n-step suite (tests/test_nstep_buffer.py) against the buffer as is.
2. The PER suite (tests/test_per.py) against the buffer with n_step=1, where the
   n-step part does nothing and it must behave exactly like PrioritizedReplayBuffer.
3. Tests of the interaction between both: with n-step, one push can store 0, 1 or
   several transitions, and the priorities must stay aligned with the buffer.

Expected interface:
    RainbowReplayBuffer(capacity, n_step=..., gamma=..., kappa=..., epsilon=..., beta=...)
    .push(state, action, reward, next_state, done, truncated=False)
    .sample_prioritized(batch_size) -> state, action, reward, next_state, done, indices, weights
    .update_priorities(indices, td_errors)
    .buffer, .priorities, len(buffer)
"""

import inspect

import numpy as np

from tests import test_nstep_buffer, test_per

STATE_DIM = 4


def _state(t):
    return np.full(STATE_DIM, t, dtype=np.float32)


def _episode(length, first_id=0, truncated=False):
    """Steps of one episode as (s, a, r, s', done, truncated). Reward is id + 1."""
    return [
        (
            _state(first_id + t),
            t % 2,
            float(first_id + t + 1),
            _state(first_id + t + 1),
            (t == length - 1) and not truncated,
            (t == length - 1) and truncated,
        )
        for t in range(length)
    ]


def _feed(buf, steps):
    for s, a, r, s2, done, truncated in steps:
        buf.push(s, a, r, s2, done, truncated)


def _aligned(buf):
    assert len(buf.priorities) == len(buf.buffer), (
        f"{len(buf.priorities)} priorities for {len(buf.buffer)} transitions"
    )


# --------------------------------------------------------------------------- #
# Interaction n-step <-> PER
# --------------------------------------------------------------------------- #
def test_priorities_aligned_while_window_fills(cls):
    buf = cls(100, n_step=3, gamma=0.9)
    for step in _episode(10):
        _feed(buf, [step])
        _aligned(buf)


def test_priorities_aligned_after_terminal_flush(cls):
    # A terminal push stores several transitions at once
    for n in (1, 2, 3, 5):
        for length in (1, 2, 3, 4, 8):
            buf = cls(100, n_step=n, gamma=0.9)
            _feed(buf, _episode(length))
            _aligned(buf)
            assert len(buf) == length, f"n={n}, length={length}: stored {len(buf)}"


def test_priorities_aligned_after_truncation(cls):
    buf = cls(100, n_step=3, gamma=0.9)
    _feed(buf, _episode(7, truncated=True))
    _aligned(buf)
    _feed(buf, _episode(5, first_id=1000))
    _aligned(buf)


def test_priorities_aligned_when_full(cls):
    # buffer and priorities must evict the oldest together, even with multi-push
    buf = cls(5, n_step=3, gamma=0.9)
    for e in range(10):
        _feed(buf, _episode(4 + e % 3, first_id=100 * e))
        _aligned(buf)
    assert len(buf) == 5, f"len is {len(buf)}, expected 5"


def test_new_transitions_get_max_priority(cls):
    buf = cls(100, n_step=3, gamma=0.9, epsilon=1e-6)
    _feed(buf, _episode(6))
    buf.update_priorities(np.array([2]), np.array([7.0]))
    top = max(buf.priorities)
    assert np.isclose(top, 7.0 + 1e-6), f"max priority is {top}"
    before = len(buf)
    _feed(buf, _episode(5, first_id=1000))  # stores several transitions
    new = list(buf.priorities)[before:]
    assert len(new) == 5, f"{len(new)} new priorities, expected 5"
    assert all(np.isclose(p, top) for p in new), f"new priorities {new}, expected {top}"


def test_update_priorities_changes_sampling(cls):
    np.random.seed(0)
    buf = cls(100, n_step=3, gamma=0.9, kappa=1.0)
    _feed(buf, _episode(10))
    buf.update_priorities(np.array([0]), np.array([1000.0]))
    *_, indices, _ = buf.sample_prioritized(2000)
    share = float(np.mean(np.asarray(indices) == 0))
    assert share > 0.9, f"index 0 was sampled {share:.0%} of the time"


def test_sample_prioritized_returns_stored_transitions(cls):
    buf = cls(100, n_step=3, gamma=0.5, kappa=0.6, beta=0.4)
    _feed(buf, _episode(6))
    state, action, reward, next_state, done, indices, weights = buf.sample_prioritized(
        16
    )
    assert np.shape(state) == (16, STATE_DIM), f"state shape {np.shape(state)}"
    assert np.shape(next_state) == (16, STATE_DIM)
    assert len(action) == len(reward) == len(done) == len(indices) == len(weights) == 16
    assert np.isclose(np.max(weights), 1.0), f"max weight {np.max(weights)}"
    assert np.all(weights > 0), "non positive weights"
    for k, i in enumerate(indices):
        s, a, r, s2, d = buf.buffer[i]
        assert np.array_equal(state[k], s[0]), f"row {k}: state is not buffer[{i}]"
        assert np.array_equal(next_state[k], s2[0]), f"row {k}: next_state mismatch"
        assert action[k] == a and bool(done[k]) == bool(d), f"row {k}: a/done mismatch"
        assert np.isclose(reward[k], r), f"row {k}: reward mismatch"


def test_sampled_rewards_are_nstep_returns(cls):
    # First transition of a 6 step episode with n=3, gamma=0.5: r0 + 0.5*r1 + 0.25*r2
    buf = cls(100, n_step=3, gamma=0.5)
    _feed(buf, _episode(6))
    _, _, reward, _, _, indices, _ = buf.sample_prioritized(500)
    first = [r for r, i in zip(reward, indices) if i == 0]
    assert first, "index 0 never sampled"
    assert np.isclose(first[0], 1 + 0.5 * 2 + 0.25 * 3), f"got {first[0]}"


def test_uniform_sample_still_works(cls):
    buf = cls(100, n_step=3, gamma=0.9)
    _feed(buf, _episode(10))
    s, a, r, s2, d = buf.sample(4)
    assert np.shape(s) == (4, STATE_DIM), f"states shape {np.shape(s)}"


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def run_tests(cls):
    class OneStep(cls):
        """Same buffer with n_step=1, so that the n-step logic does nothing."""

        def __init__(self, capacity, n_step=1, gamma=0.9, **kwargs):
            super().__init__(capacity, n_step=1, gamma=gamma, **kwargs)

    print("=== n-step suite")
    ok = test_nstep_buffer.run_tests(cls)
    print("\n=== PER suite (n_step=1)")
    ok = test_per.run_buffer_tests(OneStep) and ok
    print("\n=== Rainbow interaction")
    own = [
        f
        for name, f in globals().items()
        if name.startswith("test_") and inspect.isfunction(f)
    ]
    failed = 0
    for test in own:
        try:
            test(cls)
        except Exception as error:
            failed += 1
            print(f"FAIL  {test.__name__}\n      {type(error).__name__}: {error}")
        else:
            print(f"ok    {test.__name__}")
    print(f"\n{len(own) - failed} passed, {failed} failed")
    return ok and failed == 0
