import numpy as np
import random

# stores actions that agent takes, like a big notebook.
# Q value is the value for each actions agent takes. A higher Q-value means the agent has learned that the action is more beneficial in that situation. Q-values aren't rewards. Rewards come from the environment. Q-values are the agent's learned estimates of how beneficial an action will be in the long run.
# dimensions to represent agents situation: 6
# Agent position(5,5), Item position(5,5), Carrying status(2), Action(8):
# 5 x 5 x 5 x 5 x 2 x 8 = 10,000 (Q-values)


def initialize_q_table(grid_size: int, num_actions: int) -> np.ndarray:
    q_table = np.zeros(
        (grid_size, grid_size, grid_size, grid_size, 2, num_actions)
    )  # dimensions
    return q_table


# we'll represent actions using indexes, thats why choose_action returns int
def choose_action(
    q_table: np.ndarray,
    state: tuple[int, int, int, int, int],
    epsilon: float,
    num_actions: int,
) -> int:
    q_values = q_table[state]
    if random.random() < epsilon:
        return np.random.randint(num_actions)

    return int(np.argmax(q_values))


# new score = old score + learning_rate × (target − old score)
# current_q - Old value of the action taken in the previous/current state
# next_q -Highest estimated action value in the new state
# new_q	- Updated value of the action taken in the previous/current state
# How do reward and Q-value work together?
# the reward and future Q-value to calculate a target: \[
# Target = Reward + gamma * NextQ
# Then it compares that target with the old Q-value and updates it:
#NewQ = CurrentQ + alpha(Target-CurrentQ)


def update_q_value( q_table: np.ndarray,
    state: tuple[int, int, int, int, int],
    action_index: int,
    reward: float,
    next_state: tuple[int, int, int, int, int],
    learning_rate: float,
    discount_factor: float,
    is_delivery_complete: bool,
) -> None:
    current_q_value = q_table[state][
        action_index
    ]  # This retrieves the Q-value for the action the agent just took.
    if is_delivery_complete:
        target = reward
    else:
        next_q = np.max(q_table[next_state])
        target = reward + discount_factor * next_q

    new_q = current_q_value + learning_rate * (target - current_q_value)

    q_table[state][action_index] = new_q
