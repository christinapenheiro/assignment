# Position and movement logic
from src.config import GRID_SIZE
from collections.abc import Callable


# checks whether a position is inside grid
# applied separate functions for checking conditions
def is_valid_x(x: int) -> bool:
    return 0 <= x < GRID_SIZE


def is_valid_y(y: int) -> bool:
    return 0 <= y < GRID_SIZE


def is_valid_position(position: tuple[int, int]) -> bool:
    x, y = position
    if is_valid_x(x):
        return is_valid_y(y)
    return False


# move the agent by calculating movement, returns current position if wrong movement.
def calculate_movement(
    current_x: int,
    current_y: int,
    move_x: int,
    move_y: int,
    is_valid_position: Callable[[tuple[int, int]], bool],
) -> tuple[int, int]:
    new_move_x = current_x + move_x
    new_move_y = current_y + move_y
    if is_valid_position((new_move_x, new_move_y)):
        return new_move_x, new_move_y
    return current_x, current_y


# move the agent now
def defend_wrong_move(
    current_position_x: int,
    current_position_y: int,
    move_x: int,
    move_y: int,
    is_valid_position: Callable[[tuple[int, int]], bool],
) -> tuple[int, int]:
    new_move = calculate_movement(
        current_position_x, current_position_y, move_x, move_y, is_valid_position
    )
    return new_move


def get_next_position(
    agent_position: tuple[int, int],
    action: str,
    agent_actions: dict[str, tuple[int, int]],
    is_valid_position: Callable[[tuple[int, int]], bool],
) -> tuple[int, int]:
    current_position_x, current_position_y = agent_position
    movement_x, movement_y = agent_actions[action]
    return calculate_movement(
        current_position_x,
        current_position_y,
        movement_x,
        movement_y,
        is_valid_position,
    )


