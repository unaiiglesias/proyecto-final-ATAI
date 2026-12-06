## Purpose:
Track the changes made to the code in each of the implementations so that we don't forget about the changes when writing the memo

## 1. DQN + n_step
We had to implement a custom class that extended the Replay Buffer that automatically manages the storing of the last n steps and builds n-step transitions (instead of 1 step transitions)
We also had to slightly modify the formula that calculates the decay of the rewards on the loss function because the new Replay Buffer gives acc rewards n steps ahead (modify how we calculate expected_q_value)

## 2. Double DQN
To "implement" this change, simply uncomment the lines in the method to compute the tdloss. Instead of only using the trainee model, use the trainee to move and the target to evaluate

## 4. Prioritized Experience Replay
To implement this change, we made a modified version of the replay buffer that samples from the buffer using a probability distribution obtained from the td-errors of each transition stored.
As a side effect of changing the way the ReplayBuffer samples transitions (from uniformly random to conditioned to TD-error, which is conditioned to the model and the target) we also need to modify the way we update weights in the main model.
Our goal was to implement all of these changes by making the least reasonable amount of changes to the main model (DQN class, compute_td_loss_our method). In order to do so, we implemented PrioritizedReplayBuffer and made it so it handled as much work as possible:
- Sample with probabilities based on td-error
- Update the priorities on model updates
Even so, we had to makes chanes in compute_td_loss_our:
- Modify the way of calculating the loss to account for importance sampling
- Calculate the td-erros and call update_priorities in the ReplayBuffer (as that calculation needs the target and trainee models)