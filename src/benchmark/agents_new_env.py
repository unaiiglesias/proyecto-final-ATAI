"""Copies of the replay buffers and agents from the MinAtar Breakout notebooks (src/new-env/), used by benchmark.py.

These are copy-pastes: if you change a notebook, update its class here too. This file was made from
agents.py (the CartPole copies) with the same changes that turned each CartPole notebook into its
Breakout version (convolutional layer, hyperparameters, training loop), see changelog.md.
Changes made to the notebook code so every class can live in one file and be driven by benchmark.py:
- Each notebook's agent is renamed after its notebook (they were all called DQN / DuelingDQN).
- train_agent(env, num_frames=300000): the frame count is a parameter, there is no live plotting,
  and it returns the training episodes as [(frame at episode end, episode return), ...].
- Removed what training never calls: the teacher's compute_td_loss and the video test() method.
- Baseline is the Lab07 notebook (src/new-env/ has no separate baseline notebook).
"""

import math
import random
from collections import deque

import numpy as np
import torch
from torch import autograd, nn, optim

from noisy import NoisyNet

Variable = lambda *args, **kwargs: autograd.Variable(*args, **kwargs)


# =================================================================== replay buffers


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        state = np.expand_dims(state, 0)
        next_state = np.expand_dims(next_state, 0)

        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        state, action, reward, next_state, done = zip(
            *random.sample(self.buffer, batch_size)
        )
        return np.concatenate(state), action, reward, np.concatenate(next_state), done

    def __len__(self):
        return len(self.buffer)


# 1. DQN + n-step
class NStepReplayBuffer(ReplayBuffer):
    def __init__(self, capacity, n_step=3, gamma=0.90):
        super().__init__(capacity)
        self.n_step = n_step
        self.gamma = gamma
        self.window = deque(maxlen=n_step)  # The window that will hold the last n-steps

    def is_window_full(self):
        return len(self.window) == self.n_step

    def push_transition_from_window(self):
        next_reward = 0  # Accumulated reward after the n steps
        for ind, aux in enumerate(self.window):
            _, _, reward, _, _ = aux
            next_reward += (self.gamma**ind) * reward
        super().push(
            self.window[0][0],
            self.window[0][1],
            next_reward,
            self.window[-1][3],
            self.window[-1][4],
        )

    def empty_window(self):
        self.window.clear()

    def push(self, state, action, reward, next_state, done, truncated=False):
        self.window.append((state, action, reward, next_state, done))

        if done:
            # If the state is terminal, we have to push all shorter (than n) states in window
            for _ in range(len(self.window)):
                self.push_transition_from_window()
                self.window.popleft()

        elif self.is_window_full():
            # Regular case, non terminal state but window full. Add transition to buffer
            self.push_transition_from_window()

        if truncated:
            # Truncated episode: discard the incomplete windows instead of pushing them as if terminal
            self.empty_window()


# 4. DQN + Prioritized Experience Replay
class PrioritizedReplayBuffer(ReplayBuffer):
    def __init__(self, capacity, kappa=0.6, epsilon=1e-6, beta=0.4):
        super().__init__(capacity)
        self.kappa = kappa
        self.epsilon = epsilon
        self.beta = beta
        self.priorities = deque(maxlen=capacity)  # Mirror of self.buffer with the priorities
        self.rng = np.random.default_rng()

    def push(self, state, action, reward, next_state, done):
        super().push(state, action, reward, next_state, done)
        # Initial priority, max of the buffer or 1 if the buffer is empty
        self.priorities.append(1 if len(self.priorities) == 0 else max(self.priorities))

    def sample_prioritized(self, batch_size):
        N = len(self.buffer)
        prios_as_np = np.array(self.priorities)
        prio_sum = np.sum(prios_as_np**self.kappa)
        probabilities = prios_as_np**self.kappa / prio_sum

        indices = self.rng.choice(len(self.buffer), size=batch_size, p=probabilities)

        importance_sampling_weights = (N * probabilities[indices]) ** (-self.beta)
        importance_sampling_weights /= max(importance_sampling_weights)

        state, action, reward, next_state, done = zip(
            *[self.buffer[i] for i in indices]
        )

        return (
            np.concatenate(state),
            action,
            reward,
            np.concatenate(next_state),
            done,
            indices,
            importance_sampling_weights,
        )

    def update_priorities(self, indices, td_errors):
        for index, new_td_error in zip(indices, td_errors):
            self.priorities[index] = abs(new_td_error) + self.epsilon


# 5. Rainbow: n-step + PER
class RainbowReplayBuffer(ReplayBuffer):
    def __init__(
        self, capacity, n_step=3, gamma=0.90, kappa=0.6, epsilon=1e-6, beta=0.4
    ):
        super().__init__(capacity)
        # n_step params
        self.n_step = n_step
        self.gamma = gamma
        self.window = deque(maxlen=n_step)
        # PER params
        self.kappa = kappa
        self.epsilon = epsilon
        self.beta = beta
        self.priorities = deque(maxlen=capacity)
        self.rng = np.random.default_rng()

    def is_window_full(self):
        return len(self.window) == self.n_step

    def push_transition_from_window(self):
        next_reward = 0
        for ind, aux in enumerate(self.window):
            _, _, reward, _, _ = aux
            next_reward += (self.gamma**ind) * reward
        super().push(
            self.window[0][0],
            self.window[0][1],
            next_reward,
            self.window[-1][3],
            self.window[-1][4],
        )
        self.priorities.append(1 if len(self.priorities) == 0 else max(self.priorities))

    def empty_window(self):
        self.window.clear()

    def update_priorities(self, indices, td_errors):
        for index, new_td_error in zip(indices, td_errors):
            self.priorities[index] = abs(new_td_error) + self.epsilon

    def push(self, state, action, reward, next_state, done, truncated=False):
        self.window.append((state, action, reward, next_state, done))

        if done:
            for _ in range(len(self.window)):
                self.push_transition_from_window()
                self.window.popleft()

        elif self.is_window_full():
            self.push_transition_from_window()

        if truncated:
            self.empty_window()

    def sample_prioritized(self, batch_size):
        N = len(self.buffer)
        prios_as_np = np.array(self.priorities)
        prio_sum = np.sum(prios_as_np**self.kappa)
        probabilities = prios_as_np**self.kappa / prio_sum

        indices = self.rng.choice(len(self.buffer), size=batch_size, p=probabilities)

        importance_sampling_weights = (N * probabilities[indices]) ** (-self.beta)
        importance_sampling_weights /= max(importance_sampling_weights)

        state, action, reward, next_state, done = zip(
            *[self.buffer[i] for i in indices]
        )

        return (
            np.concatenate(state),
            action,
            reward,
            np.concatenate(next_state),
            done,
            indices,
            importance_sampling_weights,
        )


# =================================================================== agents


# 0. Baseline
class BaselineDQN(nn.Module):
    def __init__(self, num_inputs, num_actions):
        super().__init__()

        self.NUM_INPUTS = num_inputs
        self.NUM_ACTIONS = num_actions

        # The state is an image (height, width, channels), so we add a convolutional layer
        height, width, channels = self.NUM_INPUTS
        self.layers = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * height * width, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, self.NUM_ACTIONS),
        )

        self.optimizer = optim.Adam(self.parameters(), lr=1e-4)
        self.replay_buffer = ReplayBuffer(100000)
        self.batch_size = 32
        self.gamma = 0.99

    def get_epsilon_value(self, frame_idx):
        epsilon_start = 1.0
        epsilon_final = 0.01
        epsilon_decay = 25000

        epsilon = lambda frame_idx: epsilon_final + (epsilon_start - epsilon_final) * math.exp(-1. * frame_idx / epsilon_decay)
        return epsilon(frame_idx)

    def forward(self, x):
        # The input is (batch, height, width, channels) but Conv2d needs (batch, channels, height, width)
        x = x.permute(0, 3, 1, 2)
        return self.layers(x)

    def act(self, state, epsilon):
        if random.random() > epsilon:
            state = Variable(torch.FloatTensor(state).unsqueeze(0), requires_grad=False)
            q_value = self.forward(state)
            action = q_value.max(1)[1].item()
        else:
            action = random.randrange(self.NUM_ACTIONS)
        return action

    def update_target(self, target_model):
        target_model.load_state_dict(self.state_dict())

    def compute_td_loss_our(self, target_model):
        state, action, reward, next_state, done = self.replay_buffer.sample(self.batch_size)

        states_tensor = Variable(torch.FloatTensor(np.float32(state)))
        actions_tensor = Variable(torch.LongTensor(action))
        next_states_tensor = Variable(torch.FloatTensor(np.float32(next_state)))

        q_values_tensor = self.forward(states_tensor)

        next_q_values_current_model_tensor = self.forward(next_states_tensor)
        next_q_values_target_model_tensor = target_model.forward(next_states_tensor)

        next_q_values_current_model = next_q_values_current_model_tensor.detach().numpy()
        next_q_values_target_model = next_q_values_target_model_tensor.detach().numpy()
        expected_q_value = np.zeros(self.batch_size)

        for i in range(self.batch_size):
            next_q_value = 0
            if not (done[i]):
                next_q_value = max(next_q_values_target_model[i])

            expected_q_value[i] = reward[i] + self.gamma * next_q_value

        q_value = q_values_tensor.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
        expected_q_values = torch.tensor(expected_q_value)

        lossMSE = nn.MSELoss()
        loss = lossMSE(q_value.float(), expected_q_values.float())

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss

    def train_agent(self, env, num_frames=300000):
        learning_starts = 5000  # Fill the buffer before training
        losses = []
        all_rewards = []
        episode_reward = 0
        target_model = type(self)(self.NUM_INPUTS, self.NUM_ACTIONS)
        self.update_target(target_model)
        state, info = env.reset()

        for frame_idx in range(1, num_frames + 1):
            epsilon = self.get_epsilon_value(frame_idx)
            action = self.act(state, epsilon)

            next_state, reward, done, truncated, info = env.step(action)
            self.replay_buffer.push(state, action, reward, next_state, done)

            state = next_state
            episode_reward += reward

            if done or truncated:
                state, info = env.reset()
                all_rewards.append((frame_idx, episode_reward))
                episode_reward = 0

            # Update the weights every 4 frames
            if len(self.replay_buffer) > learning_starts and frame_idx % 4 == 0:
                loss = self.compute_td_loss_our(target_model)
                losses.append(loss.data)

            if frame_idx % 1000 == 0:
                self.update_target(target_model)

        return all_rewards


# 1. DQN + n-step
class NStepDQN(nn.Module):
    def __init__(self, num_inputs, num_actions):
        super().__init__()

        self.NUM_INPUTS = num_inputs
        self.NUM_ACTIONS = num_actions

        # The state is an image (height, width, channels), so we add a convolutional layer
        height, width, channels = self.NUM_INPUTS
        self.layers = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * height * width, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, self.NUM_ACTIONS),
        )

        self.batch_size = 32
        self.gamma = 0.99
        self.optimizer = optim.Adam(self.parameters(), lr=1e-4)
        self.replay_buffer = NStepReplayBuffer(100000, gamma=self.gamma)

    def get_epsilon_value(self, frame_idx):
        epsilon_start = 1.0
        epsilon_final = 0.01
        epsilon_decay = 25000

        epsilon = lambda frame_idx: (
            epsilon_final
            + (epsilon_start - epsilon_final)
            * math.exp(-1.0 * frame_idx / epsilon_decay)
        )
        return epsilon(frame_idx)

    def forward(self, x):
        # The input is (batch, height, width, channels) but Conv2d needs (batch, channels, height, width)
        x = x.permute(0, 3, 1, 2)
        return self.layers(x)

    def act(self, state, epsilon):
        if random.random() > epsilon:
            state = Variable(torch.FloatTensor(state).unsqueeze(0), requires_grad=False)
            q_value = self.forward(state)
            action = q_value.max(1)[1].item()
        else:
            action = random.randrange(self.NUM_ACTIONS)
        return action

    def update_target(self, target_model):
        target_model.load_state_dict(self.state_dict())

    def compute_td_loss_our(self, target_model):
        state, action, reward, next_state, done = self.replay_buffer.sample(
            self.batch_size
        )

        states_tensor = Variable(torch.FloatTensor(np.float32(state)))
        actions_tensor = Variable(torch.LongTensor(action))
        next_states_tensor = Variable(torch.FloatTensor(np.float32(next_state)))

        q_values_tensor = self.forward(states_tensor)

        next_q_values_current_model_tensor = self.forward(next_states_tensor)
        next_q_values_target_model_tensor = target_model.forward(next_states_tensor)

        next_q_values_current_model = (
            next_q_values_current_model_tensor.detach().numpy()
        )
        next_q_values_target_model = next_q_values_target_model_tensor.detach().numpy()
        expected_q_value = np.zeros(self.batch_size)

        for i in range(self.batch_size):
            next_q_value = 0
            if not (done[i]):
                next_q_value = max(next_q_values_target_model[i])

            expected_q_value[i] = (
                reward[i] + self.gamma**self.replay_buffer.n_step * next_q_value
            )

        q_value = q_values_tensor.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
        expected_q_values = torch.tensor(expected_q_value)

        lossMSE = nn.MSELoss()
        loss = lossMSE(q_value.float(), expected_q_values.float())

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss

    def train_agent(self, env, num_frames=300000):
        learning_starts = 5000  # Fill the buffer before training
        losses = []
        all_rewards = []
        episode_reward = 0
        target_model = type(self)(self.NUM_INPUTS, self.NUM_ACTIONS)
        self.update_target(target_model)
        state, info = env.reset()

        for frame_idx in range(1, num_frames + 1):
            epsilon = self.get_epsilon_value(frame_idx)
            action = self.act(state, epsilon)

            next_state, reward, done, truncated, info = env.step(action)
            self.replay_buffer.push(state, action, reward, next_state, done, truncated)

            state = next_state
            episode_reward += reward

            if done or truncated:
                state, _ = env.reset()
                all_rewards.append((frame_idx, episode_reward))
                episode_reward = 0

            # Update the weights every 4 frames
            if len(self.replay_buffer) > learning_starts and frame_idx % 4 == 0:
                loss = self.compute_td_loss_our(target_model)
                losses.append(loss.data)

            if frame_idx % 1000 == 0:
                self.update_target(target_model)

        return all_rewards


# 2. Double DQN
class DoubleDQN(nn.Module):
    def __init__(self, num_inputs, num_actions):
        super().__init__()

        self.NUM_INPUTS = num_inputs
        self.NUM_ACTIONS = num_actions

        # The state is an image (height, width, channels), so we add a convolutional layer
        height, width, channels = self.NUM_INPUTS
        self.layers = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * height * width, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, self.NUM_ACTIONS),
        )

        self.optimizer = optim.Adam(self.parameters(), lr=1e-4)
        self.replay_buffer = ReplayBuffer(100000)
        self.batch_size = 32
        self.gamma = 0.99

    def get_epsilon_value(self, frame_idx):
        epsilon_start = 1.0
        epsilon_final = 0.01
        epsilon_decay = 25000

        epsilon = lambda frame_idx: (
            epsilon_final
            + (epsilon_start - epsilon_final)
            * math.exp(-1.0 * frame_idx / epsilon_decay)
        )
        return epsilon(frame_idx)

    def forward(self, x):
        # The input is (batch, height, width, channels) but Conv2d needs (batch, channels, height, width)
        x = x.permute(0, 3, 1, 2)
        return self.layers(x)

    def act(self, state, epsilon):
        if random.random() > epsilon:
            state = Variable(torch.FloatTensor(state).unsqueeze(0), requires_grad=False)
            q_value = self.forward(state)
            action = q_value.max(1)[1].item()
        else:
            action = random.randrange(self.NUM_ACTIONS)
        return action

    def update_target(self, target_model):
        target_model.load_state_dict(self.state_dict())

    def compute_td_loss_our(self, target_model):
        state, action, reward, next_state, done = self.replay_buffer.sample(
            self.batch_size
        )

        states_tensor = Variable(torch.FloatTensor(np.float32(state)))
        actions_tensor = Variable(torch.LongTensor(action))
        next_states_tensor = Variable(torch.FloatTensor(np.float32(next_state)))

        q_values_tensor = self.forward(states_tensor)

        next_q_values_current_model_tensor = self.forward(next_states_tensor)
        next_q_values_target_model_tensor = target_model.forward(next_states_tensor)

        next_q_values_current_model = (
            next_q_values_current_model_tensor.detach().numpy()
        )
        next_q_values_target_model = next_q_values_target_model_tensor.detach().numpy()
        expected_q_value = np.zeros(self.batch_size)

        for i in range(self.batch_size):
            next_q_value = 0
            if not (done[i]):
                # with current model action and target model approximation
                next_action = np.argmax(next_q_values_current_model[i])
                next_q_value = next_q_values_target_model[i][next_action]

            expected_q_value[i] = reward[i] + self.gamma * next_q_value

        q_value = q_values_tensor.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
        expected_q_values = torch.tensor(expected_q_value)

        lossMSE = nn.MSELoss()
        loss = lossMSE(q_value.float(), expected_q_values.float())

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss

    def train_agent(self, env, num_frames=300000):
        learning_starts = 5000  # Fill the buffer before training
        losses = []
        all_rewards = []
        episode_reward = 0
        target_model = type(self)(self.NUM_INPUTS, self.NUM_ACTIONS)
        self.update_target(target_model)
        state, info = env.reset()

        for frame_idx in range(1, num_frames + 1):
            epsilon = self.get_epsilon_value(frame_idx)
            action = self.act(state, epsilon)

            next_state, reward, done, truncated, info = env.step(action)
            self.replay_buffer.push(state, action, reward, next_state, done)

            state = next_state
            episode_reward += reward

            if done or truncated:
                state, _ = env.reset()
                all_rewards.append((frame_idx, episode_reward))
                episode_reward = 0

            # Update the weights every 4 frames
            if len(self.replay_buffer) > learning_starts and frame_idx % 4 == 0:
                loss = self.compute_td_loss_our(target_model)
                losses.append(loss.data)

            if frame_idx % 1000 == 0:
                self.update_target(target_model)

        return all_rewards


# 3. Dueling Networks DDQN
class DuelingDoubleDQN(nn.Module):
    def __init__(self, num_inputs, num_actions):
        super().__init__()

        self.NUM_INPUTS = num_inputs
        self.NUM_ACTIONS = num_actions

        # The state is an image (height, width, channels), so each stream starts with a convolutional layer
        height, width, channels = self.NUM_INPUTS
        self.layers_A = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * height * width, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, self.NUM_ACTIONS),
        )

        self.layers_V = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * height * width, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

        self.optimizer = optim.Adam(self.parameters(), lr=1e-4)
        self.replay_buffer = ReplayBuffer(100000)
        self.batch_size = 32
        self.gamma = 0.99

    def get_epsilon_value(self, frame_idx):
        epsilon_start = 1.0
        epsilon_final = 0.01
        epsilon_decay = 25000

        epsilon = lambda frame_idx: (
            epsilon_final
            + (epsilon_start - epsilon_final)
            * math.exp(-1.0 * frame_idx / epsilon_decay)
        )
        return epsilon(frame_idx)

    def forward(self, x):
        # The input is (batch, height, width, channels) but Conv2d needs (batch, channels, height, width)
        x = x.permute(0, 3, 1, 2)

        advantage = self.layers_A(x)
        value = self.layers_V(x)

        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        return q_values  # Q(s,a) = V(s) + A(s,a) - mean(A(s,a))

    def act(self, state, epsilon):
        if random.random() > epsilon:
            state = Variable(torch.FloatTensor(state).unsqueeze(0), requires_grad=False)
            q_value = self.forward(state)
            action = q_value.max(1)[1].item()
        else:
            action = random.randrange(self.NUM_ACTIONS)
        return action

    def update_target(self, target_model):
        target_model.load_state_dict(self.state_dict())

    def compute_td_loss_our(self, target_model):
        state, action, reward, next_state, done = self.replay_buffer.sample(
            self.batch_size
        )

        states_tensor = Variable(torch.FloatTensor(np.float32(state)))
        actions_tensor = Variable(torch.LongTensor(action))
        next_states_tensor = Variable(torch.FloatTensor(np.float32(next_state)))

        q_values_tensor = self.forward(states_tensor)

        next_q_values_current_model_tensor = self.forward(next_states_tensor)
        next_q_values_target_model_tensor = target_model.forward(next_states_tensor)

        next_q_values_current_model = (
            next_q_values_current_model_tensor.detach().numpy()
        )
        next_q_values_target_model = next_q_values_target_model_tensor.detach().numpy()
        expected_q_value = np.zeros(self.batch_size)

        for i in range(self.batch_size):
            next_q_value = 0
            if not (done[i]):
                next_action = np.argmax(next_q_values_current_model[i])
                next_q_value = next_q_values_target_model[i][next_action]

            expected_q_value[i] = reward[i] + self.gamma * next_q_value

        q_value = q_values_tensor.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
        expected_q_values = torch.tensor(expected_q_value)

        lossMSE = nn.MSELoss()
        loss = lossMSE(q_value.float(), expected_q_values.float())

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss

    def train_agent(self, env, num_frames=300000):
        learning_starts = 5000  # Fill the buffer before training
        losses = []
        all_rewards = []
        episode_reward = 0
        target_model = type(self)(self.NUM_INPUTS, self.NUM_ACTIONS)
        self.update_target(target_model)
        state, info = env.reset()

        for frame_idx in range(1, num_frames + 1):
            epsilon = self.get_epsilon_value(frame_idx)
            action = self.act(state, epsilon)

            next_state, reward, done, truncated, info = env.step(action)
            self.replay_buffer.push(state, action, reward, next_state, done)

            state = next_state
            episode_reward += reward

            if done or truncated:
                state, _ = env.reset()
                all_rewards.append((frame_idx, episode_reward))
                episode_reward = 0

            # Update the weights every 4 frames
            if len(self.replay_buffer) > learning_starts and frame_idx % 4 == 0:
                loss = self.compute_td_loss_our(target_model)
                losses.append(loss.data)

            if frame_idx % 1000 == 0:
                self.update_target(target_model)

        return all_rewards


# 4. DQN + Prioritized Experience Replay
class PERDQN(nn.Module):
    def __init__(self, num_inputs, num_actions):
        super().__init__()

        self.NUM_INPUTS = num_inputs
        self.NUM_ACTIONS = num_actions

        # The state is an image (height, width, channels), so we add a convolutional layer
        height, width, channels = self.NUM_INPUTS
        self.layers = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * height * width, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, self.NUM_ACTIONS),
        )

        self.optimizer = optim.Adam(self.parameters(), lr=1e-4)
        self.replay_buffer = PrioritizedReplayBuffer(100000)
        self.batch_size = 32
        self.gamma = 0.99

    def get_epsilon_value(self, frame_idx):
        epsilon_start = 1.0
        epsilon_final = 0.01
        epsilon_decay = 25000

        epsilon = lambda frame_idx: (
            epsilon_final
            + (epsilon_start - epsilon_final)
            * math.exp(-1.0 * frame_idx / epsilon_decay)
        )
        return epsilon(frame_idx)

    def forward(self, x):
        # The input is (batch, height, width, channels) but Conv2d needs (batch, channels, height, width)
        x = x.permute(0, 3, 1, 2)
        return self.layers(x)

    def act(self, state, epsilon):
        if random.random() > epsilon:
            state = Variable(torch.FloatTensor(state).unsqueeze(0), requires_grad=False)
            q_value = self.forward(state)
            action = q_value.max(1)[1].item()
        else:
            action = random.randrange(self.NUM_ACTIONS)
        return action

    def update_target(self, target_model):
        target_model.load_state_dict(self.state_dict())

    def compute_td_loss_our(self, target_model):
        (
            state,
            action,
            reward,
            next_state,
            done,
            indices,
            importance_sampling_weights,
        ) = self.replay_buffer.sample_prioritized(self.batch_size)

        states_tensor = Variable(torch.FloatTensor(np.float32(state)))
        actions_tensor = Variable(torch.LongTensor(action))
        next_states_tensor = Variable(torch.FloatTensor(np.float32(next_state)))

        q_values_tensor = self.forward(states_tensor)

        next_q_values_current_model_tensor = self.forward(next_states_tensor)
        next_q_values_target_model_tensor = target_model.forward(next_states_tensor)

        next_q_values_current_model = (
            next_q_values_current_model_tensor.detach().numpy()
        )
        next_q_values_target_model = next_q_values_target_model_tensor.detach().numpy()
        expected_q_value = np.zeros(self.batch_size)

        for i in range(self.batch_size):
            next_q_value = 0
            if not (done[i]):
                next_q_value = max(next_q_values_target_model[i])

            expected_q_value[i] = reward[i] + self.gamma * next_q_value

        q_value = q_values_tensor.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
        expected_q_values = torch.tensor(expected_q_value)

        # Importance-sampling weighted loss
        td_error = expected_q_values.float() - q_value
        weights_tensor = torch.as_tensor(
            importance_sampling_weights, dtype=torch.float32
        )
        loss = (weights_tensor * td_error**2).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # PER modification: Once we have updated the model, we update the priorities
        self.replay_buffer.update_priorities(indices, td_error.detach().numpy())

        return loss

    def train_agent(self, env, num_frames=300000):
        learning_starts = 5000  # Fill the buffer before training
        losses = []
        all_rewards = []
        episode_reward = 0
        target_model = type(self)(self.NUM_INPUTS, self.NUM_ACTIONS)
        self.update_target(target_model)
        state, info = env.reset()

        for frame_idx in range(1, num_frames + 1):
            epsilon = self.get_epsilon_value(frame_idx)
            action = self.act(state, epsilon)

            next_state, reward, done, truncated, info = env.step(action)
            self.replay_buffer.push(state, action, reward, next_state, done)

            state = next_state
            episode_reward += reward

            if done or truncated:
                state, _ = env.reset()
                all_rewards.append((frame_idx, episode_reward))
                episode_reward = 0

            # Update the weights every 4 frames
            if len(self.replay_buffer) > learning_starts and frame_idx % 4 == 0:
                loss = self.compute_td_loss_our(target_model)
                losses.append(loss.data)

            if frame_idx % 1000 == 0:
                self.update_target(target_model)

        return all_rewards


# 5. Rainbow (Double + Dueling + PER + n-step)
class RainbowDQN(nn.Module):
    def __init__(self, num_inputs, num_actions):
        super().__init__()

        self.NUM_INPUTS = num_inputs
        self.NUM_ACTIONS = num_actions

        # The state is an image (height, width, channels), so each stream starts with a convolutional layer
        height, width, channels = self.NUM_INPUTS
        self.layers_A = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * height * width, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, self.NUM_ACTIONS),
        )

        self.layers_V = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * height * width, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

        self.optimizer = optim.Adam(self.parameters(), lr=1e-4)
        self.gamma = 0.99
        self.replay_buffer = RainbowReplayBuffer(100000, gamma=self.gamma)
        self.batch_size = 32

    def get_epsilon_value(self, frame_idx):
        epsilon_start = 1.0
        epsilon_final = 0.01
        epsilon_decay = 25000

        epsilon = lambda frame_idx: (
            epsilon_final
            + (epsilon_start - epsilon_final)
            * math.exp(-1.0 * frame_idx / epsilon_decay)
        )
        return epsilon(frame_idx)

    def forward(self, x):
        # The input is (batch, height, width, channels) but Conv2d needs (batch, channels, height, width)
        x = x.permute(0, 3, 1, 2)

        advantage = self.layers_A(x)
        value = self.layers_V(x)

        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        return q_values  # Q(s,a) = V(s) + A(s,a) - mean(A(s,a))

    def act(self, state, epsilon):
        if random.random() > epsilon:
            state = Variable(torch.FloatTensor(state).unsqueeze(0), requires_grad=False)
            q_value = self.forward(state)
            action = q_value.max(1)[1].item()
        else:
            action = random.randrange(self.NUM_ACTIONS)
        return action

    def update_target(self, target_model):
        target_model.load_state_dict(self.state_dict())

    def compute_td_loss_our(self, target_model):
        (
            state,
            action,
            reward,
            next_state,
            done,
            indices,
            importance_sampling_weights,
        ) = self.replay_buffer.sample_prioritized(self.batch_size)

        states_tensor = Variable(torch.FloatTensor(np.float32(state)))
        actions_tensor = Variable(torch.LongTensor(action))
        next_states_tensor = Variable(torch.FloatTensor(np.float32(next_state)))

        q_values_tensor = self.forward(states_tensor)

        next_q_values_current_model_tensor = self.forward(next_states_tensor)
        next_q_values_target_model_tensor = target_model.forward(next_states_tensor)

        next_q_values_current_model = (
            next_q_values_current_model_tensor.detach().numpy()
        )
        next_q_values_target_model = next_q_values_target_model_tensor.detach().numpy()
        expected_q_value = np.zeros(self.batch_size)

        for i in range(self.batch_size):
            next_q_value = 0
            if not (done[i]):
                # with current model action and target model approximation
                next_action = np.argmax(next_q_values_current_model[i])
                next_q_value = next_q_values_target_model[i][next_action]

            expected_q_value[i] = (
                reward[i] + self.gamma**self.replay_buffer.n_step * next_q_value
            )

        q_value = q_values_tensor.gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
        expected_q_values = torch.tensor(expected_q_value)

        td_error = expected_q_values.float() - q_value
        weights_tensor = torch.as_tensor(
            importance_sampling_weights, dtype=torch.float32
        )
        loss = (weights_tensor * td_error**2).mean()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.replay_buffer.update_priorities(indices, td_error.detach().numpy())

        return loss

    def train_agent(self, env, num_frames=300000):
        learning_starts = 5000  # Fill the buffer before training
        losses = []
        all_rewards = []
        episode_reward = 0
        target_model = type(self)(self.NUM_INPUTS, self.NUM_ACTIONS)
        self.update_target(target_model)
        state, info = env.reset()

        for frame_idx in range(1, num_frames + 1):
            epsilon = self.get_epsilon_value(frame_idx)
            action = self.act(state, epsilon)

            next_state, reward, done, truncated, info = env.step(action)
            self.replay_buffer.push(state, action, reward, next_state, done, truncated)

            state = next_state
            episode_reward += reward

            if done or truncated:
                state, _ = env.reset()
                all_rewards.append((frame_idx, episode_reward))
                episode_reward = 0

            # Update the weights every 4 frames
            if len(self.replay_buffer) > learning_starts and frame_idx % 4 == 0:
                loss = self.compute_td_loss_our(target_model)
                losses.append(loss.data)

            if frame_idx % 1000 == 0:
                self.update_target(target_model)

        return all_rewards


'''
The following agents are the same as the ones before, but using Noisy Nets (no epsilon greedy exploration)
'''

class NoisyBaselineDQN(NoisyNet, BaselineDQN):
    pass

class NoisyNStepDQN(NoisyNet, NStepDQN):
    pass

class NoisyDoubleDQN(NoisyNet, DoubleDQN):
    pass


class NoisyDuelingDoubleDQN(NoisyNet, DuelingDoubleDQN):
    pass


class NoisyPERDQN(NoisyNet, PERDQN):
    pass

class NoisyRainbowDQN(NoisyNet, RainbowDQN):
    pass
