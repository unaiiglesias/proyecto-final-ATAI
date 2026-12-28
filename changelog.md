## Purpose:
Track the changes made to the code in each of the implementations so that we don't forget about the changes when writing the memo

## 1. DQN + n_step
We had to implement a custom class that extended the Replay Buffer that automatically manages the storing of the last n steps and builds n-step transitions (instead of 1 step transitions)
We also had to slightly modify the formula that calculates the decay of the rewards on the loss function because the new Replay Buffer gives acc rewards n steps ahead (modify how we calculate expected_q_value)

## 2. Double DQN
To "implement" this change, simply uncomment the lines in the method to compute the tdloss. Instead of only using the trainee model, use the trainee to move and the target to evaluate

## 3. Dueling Networks
Built on top of the Double DQN notebook (the original `DQN` class is kept untouched in the notebook only to compare against later). The only real change is a new class, `DuelingDQN`, which is a copy of `DQN` where the network architecture changes:
- Instead of a single `layers` Sequential, there are two independent streams: `layers_A` (advantage, outputs `NUM_ACTIONS` values) and `layers_V` (state value, outputs 1 value). Both are 128-128 MLPs that take the state as input, so they do NOT share a common trunk (a typical dueling net shares the feature layers and only splits at the end)
- `forward` now combines both streams as `Q(s,a) = V(s) + A(s,a) - mean_a(A(s,a))` (the mean is subtracted over the action dimension, `dim=1, keepdim=True`, to make the decomposition identifiable)
- Everything else (`act`, `update_target`, `compute_td_loss_our` with the Double DQN target, `train_agent`, `test`) is identical to the Double DQN version. `train_agent` creates the target network as another `DuelingDQN`, so both networks share the architecture
- It uses the plain `ReplayBuffer` (no n-step, no PER), so it is only "Dueling + Double"
- Cosmetic: the Colab install cell was wrapped in a `'''` string and a couple of `#CHANGE` comments were left in `compute_td_loss`

## 4. Prioritized Experience Replay
To implement this change, we made a modified version of the replay buffer that samples from the buffer using a probability distribution obtained from the td-errors of each transition stored.
As a side effect of changing the way the ReplayBuffer samples transitions (from uniformly random to conditioned to TD-error, which is conditioned to the model and the target) we also need to modify the way we update weights in the main model.
Our goal was to implement all of these changes by making the least reasonable amount of changes to the main model (DQN class, compute_td_loss_our method). In order to do so, we implemented PrioritizedReplayBuffer and made it so it handled as much work as possible:
- Sample with probabilities based on td-error
- Update the priorities on model updates
Even so, we had to makes chanes in compute_td_loss_our:
- Modify the way of calculating the loss to account for importance sampling
- Calculate the td-erros and call update_priorities in the ReplayBuffer (as that calculation needs the target and trainee models)

## New environment: MinAtar Breakout (`src/new-env/`)
CartPole turned out to be too simple to see the benefits of the improvements, so we moved to `MinAtar/Breakout-v1`. Instead of overwriting the CartPole notebooks (Martin did that in the `dual_net` branch), `src/new-env/` keeps an alternate version of each notebook migrated to the new environment. Most of the migration is taken from Martin's work in `dual_net` (mainly his `2. Double DQN` notebook, the only one fully migrated); his original files are saved in `references/martin dual_net/`.

New dependency: `minatar` (added with `uv add minatar`). `gymnasium[classic-control]` is kept so the CartPole notebooks still work (Martin's version had removed it).

### Lab07 (base DQN)
The DQN algorithm itself (vanilla max target in `compute_td_loss_our`) is untouched, the changes are only to make it work with (and learn in) the new environment:
- Environment (from Martin): call `register_envs()` from `minatar.gym` and create `MinAtar/Breakout-v1`. The state is a 10x10x4 grid of booleans, one channel per game element (paddle, ball, ball trail and bricks)
- `UInt8Upscale` wrapper (from Martin): MinAtar renders 10x10 float frames, which `RecordVideo` can't record. The wrapper converts them to uint8 and upscales them to 320x320
- Network (from Martin): the state is now an image, so the first layer is a `Conv2d` (32 filters, 3x3, padding 1) followed by `Flatten` and the same 128-128 MLP. `forward` permutes the input from (batch, height, width, channels) to (batch, channels, height, width), which is what `Conv2d` expects. The constructor now receives the full shape of the state (`env.observation_space.shape`) instead of `shape[0]`
- Hyperparameters (from Martin), Breakout needs a much longer training than CartPole:
  - Learning rate 1e-4 (Adam default was 1e-3)
  - Replay buffer of 100000 (was 1000)
  - Epsilon decay 25000 (was 500), both in the method and in the cell that plots it. Martin used 100000; we chose 25000 with the test below
  - 300000 frames (was 25000; Martin used 296000)
  - Training starts once the buffer has 5000 transitions (`learning_starts`), and the weights are updated every 4 frames instead of every frame
  - Target network updated every 1000 frames (was 100)
- The target network is copied from the main one before training starts (from Martin). Before, it stayed random until the first update at frame 100
- Plotting (from Martin): Breakout episodes are very short (thousands of episodes per run) and their rewards are small integers, so plotting the reward of every episode gives an unreadable solid band. The plot now shows the moving average of the last 100 episodes (new function `moving_average`), the title shows the mean of the last 100 episodes (was 10) and the plot is redrawn every 2000 frames (was 200)
- Test video (from Martin): MinAtar doesn't declare a frame rate, so `RecordVideo` used its default of 30 fps, which is too fast to follow the game. `test` now records at 8 fps
- Colab install cell installs `gymnasium minatar` instead of `gymnasium[classic_control]`
- MinAtar uses sticky actions by default (with probability 0.1 the environment repeats the previous action instead of the chosen one, so that the agent can't just memorize a sequence of actions). We keep it, as it is the standard setting and keeps our results comparable to other MinAtar results. Because of it, even the greedy test episode is random

Epsilon decay test: 10 seeds of the baseline (300000 frames) for each decay value (results in `results/MinAtar-Breakout-v1_300000frames_eps<decay>/`):

| Decay | Test reward (mean ± std over seeds) | Worst seed | Mean training reward | Last 100 training episodes |
|---|---|---|---|---|
| 25000 | 7.7 ± 0.8 | 6.4 | 3.6 | 7.2 |
| 50000 | 7.9 ± 1.7 | 6.2 | 3.0 | 7.4 |
| 100000 | 7.2 ± 0.8 | 6.1 | 2.1 | 6.1 |

The test rewards are within the spread across seeds, so we chose 25000, which learns sooner (highest mean training reward) and is also the fastest to train (909 s per run on average, against 1074 s with 50000 and 1253 s with 100000).

The hyperparameters of this notebook (learning rate, buffer size, epsilon, number of frames, `learning_starts`, training and target update frequencies) are the shared defaults for all the notebooks in `src/new-env/`: the upgrades and Rainbow must use the same values so that the comparison between methods is fair
### How the upgrades were ported
Each notebook in `src/new-env/` was generated from its CartPole version by applying the same changes made to Lab07 (environment, network, hyperparameters, plot, video), so the code of each upgrade is copied as-is from the CartPole notebook. We checked that the differences between each upgrade and Lab07 are the same in both environments. The only extra changes are listed below for each notebook.

### 1. DQN + n_step
- The `NStepReplayBuffer` class and the changes to the DQN class are the same as in CartPole
- Adapted: the buffer is created with the new buffer size, `NStepReplayBuffer(100000, gamma=self.gamma)`
- Adapted: the notebooks of the new environment are in `src/new-env/` but the tests are still in `src/tests/`, so the cell that runs them adds the parent folder to the path (`sys.path.append("..")`) before importing them

### 2. Double DQN
- Copied as-is: the same lines of `compute_td_loss_our` are uncommented (choose the next action with the trainee model, evaluate it with the target model). No other change was needed

### 3. Dueling Networks
- Copied as-is: the `DuelingDQN` class (with the Double DQN target) and the unused `DQN` class kept to compare against later, as in CartPole
- Adapted: `DuelingDQN` is a whole new class, so the changes made to the DQN class of Lab07 (learning rate, buffer size, epsilon, training loop, video) were also applied to it
- Adapted: as in CartPole, `layers_A` and `layers_V` are two independent streams, each one a full copy of the base network. Since the base network now starts with a convolutional layer, each stream has its own `Conv2d` (they don't share a convolutional trunk, as a typical dueling network would). `forward` permutes the input once before passing it to both streams
- Each stream is a full network, so training takes about twice as long as the other variants

### 4. Prioritized Experience Replay
- Copied as-is: the `PrioritizedReplayBuffer` class and the changes to `compute_td_loss_our` (importance sampling weights in the loss and the call to `update_priorities`)
- Adapted: the buffer is created with the new buffer size, `PrioritizedReplayBuffer(100000)`, and the test cells add the parent folder to the path (as in n-step)
- Adapted: the loss tests in `src/tests/test_per.py` built the model with a CartPole state (4 values). `run_loss_tests` now takes an optional `state_shape` (by default the CartPole one, so the CartPole notebook doesn't change) and the new notebook calls it with `state_shape=(10, 10, 4)`. The buffer tests don't depend on the state, so they are used as they are

### 5. Rainbow
- Copied as-is: the `RainbowReplayBuffer` class (n-step + PER) and the combined changes to `compute_td_loss_our` (Double target, γⁿ, importance sampling weights and `update_priorities`)
- Adapted: the same network change as in Dueling (each stream with its own `Conv2d`, `forward` permutes the input once), the new buffer size, `RainbowReplayBuffer(100000, gamma=self.gamma)`, and the test cell adds the parent folder to the path. This notebook wraps the Colab install cell in a string, so the test cell also imports `sys` itself

### 7. Noisy Nets (from Dorronsoro)
New method for the new environment: exploration with Noisy Nets (Fortunato et al., 2018) instead of epsilon-greedy
- `src/benchmark/noisy.py` (from Dorronsoro):
  - `NoisyLinear`: linear layer whose weights and biases are `mu + sigma * noise`, where `mu` and `sigma` are learned and the noise is factorised Gaussian (one noise vector for the inputs and one for the outputs, instead of one value per weight). In evaluation mode (`model.eval()`) it uses only `mu`
  - `transform_to_noisy`: replaces every `nn.Linear` of a network by a `NoisyLinear` (the `Conv2d` stays as it is)
  - `NoisyNet`: class that, put before an agent class (e.g. `class NoisyDoubleDQN(NoisyNet, DoubleDQN)`), turns it into its noisy version: it swaps the layers, creates a new optimizer for the new parameters, always acts greedily (epsilon = 0, the noise does the exploration) with new noise at each action, and draws new noise for both networks before each training batch
- `agents.py` and `agents_new_env.py` (from Dorronsoro): 6 new agents, the noisy version of each method (`NoisyBaselineDQN` ... `NoisyRainbowDQN`). The target network of every agent is now created with `type(self)` so that the noisy agents get a noisy target network (no change for the other agents)
- `benchmark.py` (from Dorronsoro): new variants `noisy-baseline`, `noisy-n-step`, `noisy-double`, `noisy-dueling`, `noisy-per` and `noisy-rainbow`. The agent is put in evaluation mode before the test, so the noisy agents are tested without noise (no change for the other agents, which have no layers that behave differently)
- Fixes pushed by Dorronsoro: a typo in the optimizer name (`optimer`) that made every noisy agent fail when created, and a missing `()` in `self.sample_noise()` that kept the noise of the online network from being drawn again before each batch
- The initial noise scale of the biases is now `0.5 / sqrt(number of inputs)`, the same as the weights, as in the paper (was `0.5 / sqrt(number of outputs)`)
- Notebook `src/new-env/7. Noisy Nets.ipynb` (numbered 7 because 6 is Stable-Baselines3): the new-env Lab07 with the code of `noisy.py` copied as-is and a `NoisyDQN(NoisyNet, DQN)` agent, i.e. the noisy baseline (the other noisy variants are only in the benchmark). As in the benchmark, the target network is created with `type(self)` and the agent is put in evaluation mode before the test. The epsilon cells are kept (the `DQN` class uses them) but the noisy agent ignores epsilon. We checked that it trains exactly like `NoisyBaselineDQN` of the benchmark (same seed, same weights after 7000 frames)
- `benchmark.py` report: each noisy variant is drawn with the same colour as its epsilon-greedy version and a dashed line (with 12 variants the default colours would repeat), the variant column of the table is as wide as the longest name, and with more than 6 variants the legend has 2 columns and the names under the test plot are slanted. The reports of the previous results don't change
- New script `src/benchmark/plot_noisy.py`: one figure per noisy variant (`results/MinAtar-Breakout-v1_300000frames/per-variant/noisy-*.png`) with the training curve of every seed (100-episode moving average, as in the notebooks) of the epsilon-greedy and the noisy version on the same scale, and the test score of every seed labelled with its number. It only reads the results, so it can be run again at any time
- Results (`results/MinAtar-Breakout-v1_300000frames/noisy-*/`): the 6 noisy variants x 10 seeds, 300000 frames, same settings and seeds as the epsilon-greedy results, so the table and figure now compare 12 variants. Run on 4 Runpod CPU pods (8 vCPU each, different CPU models and 10 or 20 parallel runs per pod), so again the `time` column can't be used to compare speeds. Two seeds failed to learn: `noisy-rainbow` seed 3 (test 3.4) and `noisy-dueling` seed 6 (test 0.5, its training return stays at about 0.5 for the whole run)

### Benchmark (`src/benchmark/`)
- `agents_new_env.py`: copies of the classes of the `src/new-env/` notebooks, made from `agents.py` with the same changes as the notebooks. We checked that every class trains exactly like its notebook class (same seed, same weights after 7000 frames)
- `benchmark.py`: `--env MinAtar/Breakout-v1` uses the new agents (built with the whole shape of the state). The default number of frames depends on the environment (25000 for CartPole, 300000 for Breakout), and the results go to `results/MinAtar-Breakout-v1_300000frames/`
- MinAtar has no `reward_threshold`, so the "solved" columns of the table show `-`
- New option `--epsilon-decay`, only to test other exploration settings: it replaces the agents' epsilon schedule by the same formula with another decay (without changing the agents' code) and saves the results to a folder ending in `_eps<decay>`
- Final results (`results/MinAtar-Breakout-v1_300000frames/`): 6 variants x 10 seeds, 300000 frames, epsilon decay 25000, run on 4 Runpod CPU pods (8 vCPU each) with a different number of parallel runs per pod (10 or 20). Because of that, the `time` column can't be used to compare the speed of the variants. The baseline results are identical to the epsilon test with decay 25000, as expected (same seeds and same schedule)
