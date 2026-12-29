# Manage the grid-world environment. This is the central file for our environment. It coordinates movement, pickup, delivery, and resetting.

from collections.abc import Callable
import random
from src.config import GRID_SIZE
from src.movement import get_next_position, is_valid_position
from src.rewards import calculate_reward, is_delivery_complete


def generate_random_position(GRID_SIZE: int) -> tuple[int, int]:
    random_position = (random.randrange(GRID_SIZE), random.randrange(GRID_SIZE))
    return random_position


def reset_environment(
    GRID_SIZE: int, generate_random_position: Callable[[int], tuple[int, int]]
) -> tuple[tuple[int, int], tuple[int, int], bool]:
    is_carrying = False
    agent_position = generate_random_position(GRID_SIZE)
    item_position = generate_random_position(GRID_SIZE)
    while agent_position == item_position:
        agent_position = generate_random_position(GRID_SIZE)
    return agent_position, item_position, is_carrying

agent_position, item_position, is_carrying = reset_environment(
    GRID_SIZE, generate_random_position
)


def update_pickup_status(
    agent_position: tuple[int, int], item_position: tuple[int, int], is_carrying: bool
) -> bool:
    if is_carrying:
        return is_carrying
    if agent_position == item_position:
        return True
    return is_carrying


def is_already_carrying(
    agent_new_position: tuple[int, int],
    item_position: tuple[int, int],
    is_carrying: bool,
    is_carrying_after: bool,
) -> bool:
    already_carrying = False
    if is_carrying == is_carrying_after:
        already_carrying = True
    return already_carrying


def step(
    agent_position: tuple[int, int],
    action: str,
    agent_actions: dict[str, tuple[int, int]],
    item_position: tuple[int, int],
    is_carrying: bool,
    DELIVERY_LOCATION: tuple[int, int],
    STEP_PENALTY: int,
    PICKUP_REWARD: int,
    DELIVERY_REWARD: int,
) -> tuple[tuple[int, int], bool, int, bool]:
    new_agent_position = get_next_position(
        agent_position, action, agent_actions, is_valid_position
    )  # 1. Calculate new agent position
    is_carrying_after = update_pickup_status(
        new_agent_position, item_position, is_carrying
    )  # 2. Update carrying status
    is_delivery_done = is_delivery_complete(
        DELIVERY_LOCATION, new_agent_position, is_carrying_after
    )  # 3. Check delivery completion
    calculate_reward_total = calculate_reward(
        new_agent_position,
        DELIVERY_LOCATION,
        is_carrying_after,
        STEP_PENALTY,
        PICKUP_REWARD,
        DELIVERY_REWARD,
        is_carrying,
    )  # 4. Calculate reward
    return (
        new_agent_position,
        is_carrying_after,
        calculate_reward_total,
        is_delivery_done,
    )  # 5. Return updated information
