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