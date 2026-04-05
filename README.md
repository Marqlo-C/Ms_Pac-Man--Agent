# Ms. Pac-Man Agent

This project explores how a Deep Q-Network can learn to play Ms. Pac-Man from visual input. The notebook trains a standard DQN agent first, then runs a bonus setup with a few more aggressive choices around the target update strategy, loss function, and hyperparameters.

Compared with a more conventional Pac-Man setup, this version is harder because Ms. Pac-Man remains stochastic throughout the game. The randomness does not disappear later in an episode, so a simple learning-rate decay strategy does not solve the core instability of the task; the agent still has to handle a noisy environment from start to finish. That also made some common extensions less useful here. In particular, Dueling DQN was not a natural fit because the problem does not really have an active opponent to separate into state-value and advantage terms in the same way that many competitive settings do.

The core idea behind the implementation is simple: let the agent learn from experience, but keep the training stable enough that it can actually converge. A replay buffer helps break the strong correlation between consecutive frames, the epsilon-greedy policy keeps the agent exploring early on, and a separate target network keeps the Q-value targets from changing too quickly while the online network is learning. For the bonus run, the project switches to Double DQN so the online network selects the action and the target network evaluates it, which helps reduce overestimation bias.

The training plots in the archive show that learning process over time. The reward charts track episode score and the moving average, while the loss charts show how the optimization behaved as training progressed. Together, they make it easier to see whether the agent was truly improving rather than just hitting a few lucky episodes.

The videos are the most direct record of what the agent learned. `PA3_Pacman_Run.mp4` shows the trained standard agent playing a run of Pac-Man, and `PA3_Bonus_Pacman_Run.mp4` shows the bonus agent. The shorter clips under `outputs/videos/saved-videos/`, `outputs/videos/pacman_trained/`, and `outputs/videos/pacman_bonus_video/` are the episode recordings generated during those runs.

The repository is kept tidy by moving older artifacts into folders instead of leaving everything at the top level:

- `parameters/PA3_instructions.txt` contains the assignment instructions.
- `outputs/figures/` contains the saved charts and result images.
- `outputs/videos/` contains the recorded gameplay videos and episode clips.
- `models/legacy/` contains older `.pth` model files that are no longer part of the main notebook flow.

The notebook at `Programming_Assignment_Starter_Code_WQ26.ipynb` is still the main entry point for training and evaluation.
