"""Tests for PrioritizedReplayBuffer and the PER version of compute_td_loss_our.

Usage from the notebook, in a cell after the class definitions:

    from tests.test_per import run_buffer_tests, run_loss_tests
    run_buffer_tests(PrioritizedReplayBuffer)
    run_loss_tests(DQN, PrioritizedReplayBuffer)               # plain DQN target
    run_loss_tests(DQN, PrioritizedReplayBuffer, double=True)  # Double DQN target

Expected buffer interface:
    PrioritizedReplayBuffer(capacity, kappa=..., beta=..., epsilon=...)
    .push(state, action, reward, next_state, done)
        new transitions get the current max priority (any value if empty)
    .sample_prioritized(batch_size)
        -> state, action, reward, next_state, done, indices, weights
        samples WITH replacement, state and next_state of shape (batch_size, state_dim),
        weights = (N * P)^(-beta) divided by their maximum
    .update_priorities(indices, td_errors)
        priority = |td_error| + epsilon, and P = priority^kappa / sum
    len(buffer)

Expected learner:
    model.compute_td_loss_our(target_model) -> loss
    uses model.replay_buffer, model.batch_size, model.gamma and model.optimizer
"""

import random

import numpy as np
import torch
from torch import optim

STATE_DIM = 4
NUM_ACTIONS = 2
DRAWS = 40_000
TOLERANCE = 0.015  # on sampling frequencies


def _seed():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


def _transition(i):
    """A fake transition whose every field can be derived from its id."""
    return (
        np.full(STATE_DIM, i, dtype=np.float32),
        i % NUM_ACTIONS,
        float(10 * i),
        np.full(STATE_DIM, i + 0.5, dtype=np.float32),
        i % 3 == 0,
    )


def _filled(cls, ids, capacity=100, kappa=0.6, beta=0.4, epsilon=1e-6):
    buf = cls(capacity, kappa=kappa, beta=beta, epsilon=epsilon)
    for i in ids:
        buf.push(*_transition(i))
    return buf


def _ids(states):
    return np.asarray(states)[:, 0].astype(int)


def _set_errors(buf, errors_by_id):
    """Give each transition a chosen TD error, finding its index by sampling.

    Only valid while all priorities are similar, so that every id shows up.
    """
    state, *_, indices, _ = buf.sample_prioritized(2000)
    index_of = dict(zip(_ids(state).tolist(), np.asarray(indices).tolist()))
    missing = set(errors_by_id) - set(index_of)
    assert not missing, f"transitions {sorted(missing)} never sampled in 2000 draws"
    ids = list(errors_by_id)
    buf.update_priorities(
        np.array([index_of[i] for i in ids]),
        np.array([errors_by_id[i] for i in ids], dtype=np.float32),
    )


def _check_frequencies(buf, expected_by_id):
    state, *_ = buf.sample_prioritized(DRAWS)
    drawn = _ids(state)
    unexpected = set(drawn.tolist()) - set(expected_by_id)
    assert not unexpected, f"sampled transitions {sorted(unexpected)} that should be gone"
    got = {i: round(float(np.mean(drawn == i)), 3) for i in expected_by_id}
    want = {i: round(float(p), 3) for i, p in expected_by_id.items()}
    assert all(abs(got[i] - want[i]) < TOLERANCE for i in want), (
        f"sampling frequencies {got}, expected {want}"
    )


def _probs(errors_by_id, kappa, epsilon):
    p = {i: (abs(e) + epsilon) ** kappa for i, e in errors_by_id.items()}
    total = sum(p.values())
    return {i: v / total for i, v in p.items()}


# --------------------------------------------------------------------------- buffer


def test_len_and_capacity(cls):
    buf = cls(5, kappa=0.6, beta=0.4, epsilon=1e-6)
    for i in range(8):
        buf.push(*_transition(i))
        assert len(buf) == min(i + 1, 5), f"len is {len(buf)} after {i + 1} pushes"


def test_sample_returns_consistent_batch(cls):
    buf = _filled(cls, range(20))
    result = buf.sample_prioritized(8)
    assert len(result) == 7, f"sample returned {len(result)} values, expected 7"
    state, action, reward, next_state, done, indices, weights = result

    assert np.shape(state) == (8, STATE_DIM), f"state shape {np.shape(state)}"
    assert np.shape(next_state) == (8, STATE_DIM), f"next_state shape {np.shape(next_state)}"
    for name, value in [("action", action), ("reward", reward), ("done", done),
                        ("indices", indices), ("weights", weights)]:
        assert np.shape(value) == (8,), f"{name} shape {np.shape(value)}, expected (8,)"

    for k, i in enumerate(_ids(state)):
        _, a, r, s2, d = _transition(int(i))
        assert action[k] == a, f"row {k}: action does not match its state"
        assert reward[k] == r, f"row {k}: reward does not match its state"
        assert np.array_equal(next_state[k], s2), f"row {k}: next_state does not match"
        assert bool(done[k]) == d, f"row {k}: done does not match its state"


def test_new_transitions_are_uniform(cls):
    buf = _filled(cls, range(4))
    *_, weights = buf.sample_prioritized(64)
    assert np.allclose(weights, 1.0), f"weights {np.unique(weights)} with equal priorities"
    _check_frequencies(buf, {i: 0.25 for i in range(4)})


def test_frequencies_follow_priorities(cls):
    errors = {0: 0.5, 1: 1.0, 2: 2.0, 3: 4.0}
    buf = _filled(cls, errors, kappa=0.6)
    _set_errors(buf, errors)
    _check_frequencies(buf, _probs(errors, 0.6, 1e-6))


def test_kappa_zero_is_uniform(cls):
    errors = {0: 0.1, 1: 1.0, 2: 10.0}
    buf = _filled(cls, errors, kappa=0.0, beta=1.0)
    _set_errors(buf, errors)
    _check_frequencies(buf, {i: 1 / 3 for i in errors})
    *_, weights = buf.sample_prioritized(64)
    assert np.allclose(weights, 1.0), f"weights {np.unique(weights)} with kappa=0"


def test_negative_errors_use_absolute_value(cls):
    errors = {0: -3.0, 1: 1.0}
    buf = _filled(cls, errors, kappa=1.0)
    _set_errors(buf, errors)
    _check_frequencies(buf, {0: 0.75, 1: 0.25})


def test_epsilon_keeps_zero_error_alive(cls):
    errors = {0: 0.0, 1: 1.0}
    buf = _filled(cls, errors, kappa=1.0, epsilon=0.1)
    _set_errors(buf, errors)
    _check_frequencies(buf, _probs(errors, 1.0, 0.1))


def test_importance_sampling_weights(cls):
    errors = {0: 0.5, 1: 1.0, 2: 4.0}
    probs = _probs(errors, 0.6, 1e-6)
    for beta in (0.0, 0.4, 1.0):
        buf = _filled(cls, errors, kappa=0.6, beta=beta)
        _set_errors(buf, errors)
        state, *_, weights = buf.sample_prioritized(500)  # large enough to contain all
        raw = {i: (len(errors) * p) ** -beta for i, p in probs.items()}
        top = max(raw.values())
        want = np.array([raw[int(i)] / top for i in _ids(state)])
        bad = np.flatnonzero(~np.isclose(weights, want, rtol=1e-4))
        assert bad.size == 0, (
            f"beta={beta}, transition {_ids(state)[bad[0]]}: "
            f"weight {weights[bad[0]]:.4f}, expected {want[bad[0]]:.4f}"
        )


def test_new_transition_gets_max_priority(cls):
    buf = _filled(cls, range(3), kappa=1.0)
    _set_errors(buf, {0: 1.0, 1: 2.0, 2: 5.0})
    buf.push(*_transition(3))
    _check_frequencies(buf, _probs({0: 1.0, 1: 2.0, 2: 5.0, 3: 5.0}, 1.0, 1e-6))


def test_priorities_stay_aligned_when_full(cls):
    buf = _filled(cls, range(4), capacity=4, kappa=1.0)
    _set_errors(buf, {0: 1.0, 1: 2.0, 2: 3.0, 3: 4.0})
    buf.push(*_transition(4))  # evicts 0, gets max priority (4)
    after = {1: 2.0, 2: 3.0, 3: 4.0, 4: 4.0}
    _check_frequencies(buf, _probs(after, 1.0, 1e-6))
    # updating after wrapping around must still hit the right transitions
    after = {1: 4.0, 2: 1.0, 3: 2.0, 4: 3.0}
    _set_errors(buf, after)
    _check_frequencies(buf, _probs(after, 1.0, 1e-6))


# --------------------------------------------------------------------------- learner

BATCH = 8
# Shape of the states used by the loss tests. run_loss_tests can change it to test a model that takes
# another kind of state (e.g. the (10, 10, 4) images of MinAtar Breakout)
LOSS_STATE_SHAPE = (STATE_DIM,)


def _num_inputs():
    """What the model receives as num_inputs: the length of the state, or its whole shape for images."""
    return LOSS_STATE_SHAPE[0] if len(LOSS_STATE_SHAPE) == 1 else LOSS_STATE_SHAPE


class _FakeBuffer:
    """Always returns the same batch and records how it was used."""

    def __init__(self, weights=None):
        rng = np.random.default_rng(0)
        self.state = rng.normal(size=(BATCH, *LOSS_STATE_SHAPE)).astype(np.float32)
        self.next_state = rng.normal(size=(BATCH, *LOSS_STATE_SHAPE)).astype(np.float32)
        self.action = tuple(int(a) for a in rng.integers(0, NUM_ACTIONS, BATCH))
        self.reward = tuple(float(r) for r in rng.normal(scale=3.0, size=BATCH))
        self.done = (False, True, False, False, True, False, False, False)
        self.indices = np.array([5, 2, 9, 0, 7, 3, 8, 1])
        if weights is None:
            weights = np.linspace(0.1, 1.0, BATCH)
        self.weights = np.asarray(weights, dtype=np.float32)
        self.sample_calls = []
        self.updates = []

    def sample_prioritized(self, batch_size):
        self.sample_calls.append(batch_size)
        return (self.state, self.action, self.reward, self.next_state, self.done,
                self.indices, self.weights)

    def update_priorities(self, indices, td_errors):
        self.updates.append((indices, td_errors))

    def __len__(self):
        return 100


def _setup(model_cls, weights=None, lr=0.0):
    _seed()
    model = model_cls(_num_inputs(), NUM_ACTIONS)
    target = model_cls(_num_inputs(), NUM_ACTIONS)  # different random weights
    model.batch_size = BATCH
    model.replay_buffer = _FakeBuffer(weights)
    model.optimizer = optim.SGD(model.parameters(), lr=lr)
    return model, target, model.replay_buffer


def _reference(model, target, buf, double):
    """TD errors, loss and gradients computed independently of the tested method."""
    state = torch.from_numpy(buf.state)
    next_state = torch.from_numpy(buf.next_state)
    action = torch.tensor(buf.action)
    reward = torch.tensor(buf.reward, dtype=torch.float32)
    done = torch.tensor(buf.done, dtype=torch.float32)
    weights = torch.from_numpy(buf.weights)

    with torch.no_grad():
        next_q = target(next_state)
        if double:
            best = model(next_state).argmax(1, keepdim=True)
            next_value = next_q.gather(1, best).squeeze(1)
        else:
            next_value = next_q.max(1).values
        y = reward + model.gamma * next_value * (1 - done)

    td = y - model(state).gather(1, action.unsqueeze(1)).squeeze(1)
    loss = (weights * td**2).mean()
    grads = torch.autograd.grad(loss, list(model.parameters()))
    return td.detach().numpy(), loss.item(), grads


def _check_grads(model, grads, what):
    for (name, p), g in zip(model.named_parameters(), grads):
        assert p.grad is not None, f"{name} has no gradient"
        assert torch.allclose(p.grad, g, rtol=1e-4, atol=1e-6), f"{what} ({name})"


def test_loss_uses_buffer_interface(model_cls, buffer_cls, double):
    model, target, buf = _setup(model_cls)
    model.compute_td_loss_our(target)
    assert buf.sample_calls == [BATCH], (
        f"sampled batch sizes: {buf.sample_calls}"
    )
    assert len(buf.updates) == 1, f"update_priorities called {len(buf.updates)} times"
    indices, _ = buf.updates[0]
    assert np.array_equal(indices, buf.indices), f"updated indices {indices}"


def test_loss_sends_td_errors(model_cls, buffer_cls, double):
    model, target, buf = _setup(model_cls, lr=0.1)  # errors must be pre-update ones
    td, _, _ = _reference(model, target, buf, double)
    model.compute_td_loss_our(target)
    errors = buf.updates[0][1]
    if isinstance(errors, torch.Tensor):
        assert not errors.requires_grad, "td_errors are still attached to the graph"
    errors = np.asarray(errors)
    assert errors.shape == (BATCH,), f"td_errors shape {errors.shape}"
    # the sign is irrelevant: the buffer takes the absolute value
    assert np.allclose(np.abs(errors), np.abs(td), rtol=1e-4), (
        f"|td_errors| {np.abs(errors).round(3)}\n      expected   {np.abs(td).round(3)}"
        "\n      (they must not be multiplied by the weights)"
    )


def test_loss_value_is_weighted(model_cls, buffer_cls, double):
    model, target, buf = _setup(model_cls)
    _, want, _ = _reference(model, target, buf, double)
    got = model.compute_td_loss_our(target).item()
    assert np.isclose(got, want, rtol=1e-4), f"loss {got:.5f}, expected {want:.5f}"


def test_loss_gradients_are_weighted(model_cls, buffer_cls, double):
    for weights in (None, np.ones(BATCH), np.eye(BATCH)[3]):
        model, target, buf = _setup(model_cls, weights)
        _, _, grads = _reference(model, target, buf, double)
        model.compute_td_loss_our(target)
        _check_grads(model, grads, f"wrong gradient with weights {buf.weights.round(2)}")


def test_loss_does_not_accumulate_gradients(model_cls, buffer_cls, double):
    model, target, buf = _setup(model_cls)
    _, _, grads = _reference(model, target, buf, double)
    model.compute_td_loss_our(target)
    model.compute_td_loss_our(target)
    _check_grads(model, grads, "gradient differs on the second call; zero_grad missing?")


def test_loss_updates_only_online_network(model_cls, buffer_cls, double):
    model, target, buf = _setup(model_cls, lr=0.1)
    _, _, grads = _reference(model, target, buf, double)
    before = [p.detach().clone() for p in model.parameters()]
    target_before = [p.detach().clone() for p in target.parameters()]
    model.compute_td_loss_our(target)
    for p, old, g in zip(model.parameters(), before, grads):
        assert torch.allclose(p, old - 0.1 * g, atol=1e-6), "optimizer step missing or wrong"
    for p, old in zip(target.parameters(), target_before):
        assert torch.equal(p, old) and p.grad is None, "the target network was trained"


def test_loss_with_real_buffer(model_cls, buffer_cls, double):
    _seed()
    model = model_cls(_num_inputs(), NUM_ACTIONS)
    target = model_cls(_num_inputs(), NUM_ACTIONS)
    model.replay_buffer = buffer_cls(50, kappa=0.6, beta=0.4, epsilon=1e-6)
    rng = np.random.default_rng(0)
    for frame in range(200):  # wraps around the buffer several times
        model.replay_buffer.push(
            rng.normal(size=LOSS_STATE_SHAPE).astype(np.float32),
            int(rng.integers(NUM_ACTIONS)),
            1.0,
            rng.normal(size=LOSS_STATE_SHAPE).astype(np.float32),
            frame % 20 == 19,
        )
        if len(model.replay_buffer) > model.batch_size:
            loss = model.compute_td_loss_our(target).item()
            assert np.isfinite(loss), f"loss is {loss} at frame {frame}"


# --------------------------------------------------------------------------- runners


def _run(prefix, loss_tests, *args):
    tests = [
        f for name, f in globals().items()
        if name.startswith(prefix) and name.startswith("test_loss_") == loss_tests
    ]
    failed = 0
    for test in tests:
        _seed()
        try:
            test(*args)
        except Exception as error:
            failed += 1
            print(f"FAIL  {test.__name__}\n      {type(error).__name__}: {error}")
        else:
            print(f"ok    {test.__name__}")
    print(f"\n{len(tests) - failed} passed, {failed} failed")
    return failed == 0


def run_buffer_tests(buffer_cls):
    return _run("test_", False, buffer_cls)


def run_loss_tests(model_cls, buffer_cls, double=False, state_shape=(STATE_DIM,)):
    global LOSS_STATE_SHAPE
    LOSS_STATE_SHAPE = state_shape
    return _run("test_loss_", True, model_cls, buffer_cls, double)
