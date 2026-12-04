## Purpose:
Track the changes made to the code in each of the implementations so that we don't forget about the changes when writing the memo

## 1. DQN + n_step
We had to implement a custom class that extended the Replay Buffer that automatically manages the storing of the last n steps and builds n-step transitions (instead of 1 step transitions)
We also had to slightly modify the formula that calculates the decay of the rewards on the loss function because the new Replay Buffer gives acc rewards n steps ahead (modify how we calculate expected_q_value)

## 2. Double DQN
To "implement" this change, simply uncomment the lines in the method to compute the tdloss. Instead of only using the trainee model, use the trainee to move and the target to evaluate