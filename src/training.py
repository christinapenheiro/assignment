import random
from dataclasses import dataclass

import numpy as np

from src.actions import action_names, agent_actions
from src.config import (
    DELIVERY_LOCATION,
    DELIVERY_REWARD,
    DISCOUNT_FACTOR,
    EPSILON_MIN,
    EPSILON_START,
    GRID_SIZE,
    LEARNING_RATE,
    MAX_STEP_PER_EPISODE,
    NUM_EPISODES,
    PICKUP_REWARD,
    SEED,
    STEP_PENALTY,
)
from src.environment import generate_random_position, reset_environment, step
from src.q_learning import choose_action, initialize_q_table, update_q_value

State = tuple[int, int, int, int, int]


@dataclass
class TrainingResult:
    q_table: np.ndarray
    rewards: list[float]
    steps: list[int]
    successes: list[bool]


def build_state(
    agent_position: tuple[int, int],
    item_position: tuple[int, int],
    is_carrying: bool,
) -> State:
    agent_x, agent_y = agent_position
    item_x, item_y = item_position
    return (agent_x, agent_y, item_x, item_y, int(is_carrying))


def get_epsilon(episode: int, num_episodes: int) -> float:
    progress = episode / max(1, num_episodes - 1)
    decay_range = EPSILON_START - EPSILON_MIN
    epsilon = EPSILON_START - decay_range * progress
    return max(EPSILON_MIN, epsilon)


def run_training_step(
    q_table: np.ndarray,
    state: State,
    epsilon: float,
    agent_position: tuple[int, int],
    item_position: tuple[int, int],
    is_carrying: bool,
) -> tuple[tuple[int, int], bool, State, float, bool]:
    action_index = choose_action(
        q_table, state, epsilon, len(action_names)
    )
    action_name = action_names[action_index]
    new_position, new_carrying, reward, is_done = step(
        agent_position,
        action_name,
        agent_actions,
        item_position,
        is_carrying,
        DELIVERY_LOCATION,
        STEP_PENALTY,
        PICKUP_REWARD,
        DELIVERY_REWARD,
    )
    next_state = build_state(new_position, item_position, new_carrying)
    update_q_value(
        q_table,
        state,
        action_index,
        reward,
        next_state,
        LEARNING_RATE,
        DISCOUNT_FACTOR,
        is_done,
    )
    return new_position, new_carrying, next_state, reward, is_done


def run_training_episode(
    q_table: np.ndarray, epsilon: float
) -> tuple[float, bool, int]:
    agent_position, item_position, is_carrying = reset_environment(
        GRID_SIZE, generate_random_position
    )
    state = build_state(agent_position, item_position, is_carrying)
    total_reward = 0.0
    for step_number in range(1, MAX_STEP_PER_EPISODE + 1):
        result = run_training_step(
            q_table,
            state,
            epsilon,
            agent_position,
            item_position,
            is_carrying,
        )
        agent_position, is_carrying, state, reward, is_done = result
        total_reward = total_reward + reward
        if is_done:
            return total_reward, True, step_number
    return total_reward, False, MAX_STEP_PER_EPISODE


def train_agent(
    num_episodes: int = NUM_EPISODES, seed: int = SEED
) -> TrainingResult:
    random.seed(seed)
    np.random.seed(seed)
    q_table = initialize_q_table(GRID_SIZE, len(action_names))
    result = TrainingResult(q_table, [], [], [])
    for episode in range(num_episodes):
        epsilon = get_epsilon(episode, num_episodes)
        reward, is_success, steps_taken = run_training_episode(
            q_table, epsilon
        )
        result.rewards.append(reward)
        result.steps.append(steps_taken)
        result.successes.append(is_success)
    return result
