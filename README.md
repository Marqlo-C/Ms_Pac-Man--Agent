# Ms. Pac-Man Agent

A Deep Q-Network that learns to play Atari Ms. Pac-Man from raw pixels, plus a Double DQN version that scores almost 3× higher. PyTorch, Gymnasium and the Arcade Learning Environment, in one notebook.

<p align="center">
  <img src="docs/double-dqn-run.gif" width="320" alt="The Double DQN agent playing Ms. Pac-Man">
</p>

## Results

| Agent | Training steps | Best 20-episode average | Evaluation game |
| --- | --- | --- | --- |
| DQN | 500K | 809 | **1,320** |
| Double DQN | 2.5M | 2,299.5 (step 2.06M) | **3,800** |

The evaluation game is one full game played by the saved model. For Double DQN that is the best checkpoint, from step 2.06M. The Double DQN run also trained five times longer, so the gap is not from Double DQN alone.

![Double DQN training: episode score with a 20-episode moving average, and training loss over 2.5M steps](outputs/figures/PA3_Bonus_Output.png)

Full gameplay for both agents: [`PA3_Pacman_Run.mp4`](outputs/videos/PA3_Pacman_Run.mp4) (DQN) and [`PA3_Bonus_Pacman_Run.mp4`](outputs/videos/PA3_Bonus_Pacman_Run.mp4) (Double DQN).

## Run it

Open [`Programming_Assignment_Starter_Code_WQ26.ipynb`](Programming_Assignment_Starter_Code_WQ26.ipynb) in Google Colab and run the cells in order (a GPU runtime makes training much faster). The first cells install PyTorch, Gymnasium, ALE and a video renderer, and mount Google Drive to save checkpoints.

To skip training, load a saved model:

| File | What it is |
| --- | --- |
| `pacman_bonus_best.pth` | Double DQN, best checkpoint (the 3,800 game) |
| `pacman_bonus_final.pth` | Double DQN after all 2.5M steps |
| `pacman_dqn_checkpoint.pth` | DQN training checkpoint |

## How it works

The agent sees what a player sees: frames converted to 84×84 grayscale, 4 stacked so it can tell which way things are moving, with the chosen action repeated for 4 frames. Two convolution layers and a fully connected head output a Q-value for each joystick action.

| Piece | Why it's there |
| --- | --- |
| Replay buffer | Trains on random past moves instead of consecutive frames, which are too correlated to learn from |
| Target network | A frozen copy, synced every 2,000 steps, supplies the training targets so they don't shift on every update |
| ε-greedy exploration | Starts with random moves and shifts toward the learned policy |
| Double DQN (second run) | The online network picks the next action and the target network scores it, reducing Q-value overestimation |
| Huber loss (second run) | Large errors from lucky or unlucky episodes don't swamp training |
| Learning-rate decay (second run) | Big steps early, fine-tuning late |

Ms. Pac-Man is harder than it looks for a DQN. The `v5` environment uses sticky actions and stays random for the whole game, so a decaying learning rate alone can't remove the instability; the agent has to cope with noise from start to finish. Dueling DQN was left out on purpose: the game has no active opponent, so splitting state value from action advantage doesn't fit it the way it fits competitive settings.

## Repository layout

| Path | Contents |
| --- | --- |
| `Programming_Assignment_Starter_Code_WQ26.ipynb` | Training and evaluation, both agents |
| `outputs/figures/` | Reward and loss charts for both runs |
| `outputs/videos/` | Full gameplay runs and per-episode recordings |
| `models/legacy/` | Older DQN weights, not used by the notebook |
| `parameters/PA3_instructions.txt` | The original course assignment |

Built for Programming Assignment 3 (Deep Q-Learning) in a reinforcement-learning course, Winter 2026.
