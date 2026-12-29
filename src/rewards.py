def is_delivery_complete(
    DELIVERY_LOCATION: tuple[int, int],
    agent_position: tuple[int, int],
    is_carrying: bool,
) -> bool:
    if is_carrying:
        return DELIVERY_LOCATION == agent_position
    return False


def is_pickup_complete(
    is_carrying_before: bool,
    is_carrying_after: bool,
) -> bool:
    if is_carrying_before:
        return False
    return is_carrying_after


def calculate_reward(
    agent_new_position: tuple[int, int],
    DELIVERY_LOCATION: tuple[int, int],
    is_carrying_after: bool,
    STEP_PENALTY: int,
    PICKUP_REWARD: int,
    DELIVERY_REWARD: int,
    is_carrying: bool,
) -> int:
    reward = STEP_PENALTY
    is_pickup_done = is_pickup_complete(is_carrying, is_carrying_after)
    if is_pickup_done:
        reward = reward + PICKUP_REWARD
    is_done = is_delivery_complete(
        DELIVERY_LOCATION, agent_new_position, is_carrying_after
    )
    if is_done:
        reward = reward + DELIVERY_REWARD
    return reward
