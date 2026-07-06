from __future__ import annotations

from dataclasses import dataclass

import numpy as np


ACTIONS = ["Up", "Down", "Left", "Right"]
ACTION_SYMBOLS = ["^", "v", "<", ">"]
ACTION_DELTAS = {
    0: (-1, 0),
    1: (1, 0),
    2: (0, -1),
    3: (0, 1),
}


@dataclass(frozen=True)
class GridworldConfig:
    rows: int = 10
    cols: int = 10
    start: tuple[int, int] = (9, 0)
    goal: tuple[int, int] = (0, 9)
    fences: tuple[tuple[int, int], ...] = ((3, 3), (4, 3), (6, 7))
    step_reward: float = -1.0
    goal_reward: float = 0.0
    intended_probability: float = 0.7


def all_states(config: GridworldConfig) -> list[tuple[int, int]]:
    return [
        (row, col)
        for row in range(config.rows)
        for col in range(config.cols)
        if (row, col) not in config.fences
    ]


def move(state: tuple[int, int], action: int, config: GridworldConfig) -> tuple[int, int]:
    if state == config.goal:
        return state

    dr, dc = ACTION_DELTAS[action]
    nr = state[0] + dr
    nc = state[1] + dc
    candidate = (nr, nc)

    if (
        nr < 0
        or nr >= config.rows
        or nc < 0
        or nc >= config.cols
        or candidate in config.fences
    ):
        return state
    return candidate


def transition_outcomes(
    state: tuple[int, int],
    action: int,
    config: GridworldConfig,
) -> list[tuple[float, tuple[int, int], float]]:
    if state == config.goal:
        return [(1.0, state, config.goal_reward)]

    probabilities = np.full(4, (1.0 - config.intended_probability) / 3.0)
    probabilities[action] = config.intended_probability
    outcomes: dict[tuple[int, int], tuple[float, float]] = {}

    for actual_action, probability in enumerate(probabilities):
        next_state = move(state, actual_action, config)
        reward = config.goal_reward if next_state == config.goal else config.step_reward
        old_probability, _ = outcomes.get(next_state, (0.0, reward))
        outcomes[next_state] = (old_probability + float(probability), reward)

    return [(prob, next_state, reward) for next_state, (prob, reward) in outcomes.items()]


def evaluate_policy(
    policy: dict[tuple[int, int], int],
    config: GridworldConfig,
    gamma: float,
    tolerance: float = 1e-5,
    max_iterations: int = 1000,
) -> tuple[np.ndarray, list[float]]:
    values = np.zeros((config.rows, config.cols))
    deltas = []

    for _ in range(max_iterations):
        new_values = values.copy()
        delta = 0.0
        for state in all_states(config):
            if state == config.goal:
                continue
            action = policy[state]
            value = sum(
                probability * (reward + gamma * values[next_state])
                for probability, next_state, reward in transition_outcomes(state, action, config)
            )
            delta = max(delta, abs(value - values[state]))
            new_values[state] = value
        values = new_values
        deltas.append(delta)
        if delta < tolerance:
            break

    return values, deltas


def improve_policy(
    values: np.ndarray,
    config: GridworldConfig,
    gamma: float,
) -> dict[tuple[int, int], int]:
    policy = {}
    for state in all_states(config):
        if state == config.goal:
            continue
        action_values = []
        for action in range(4):
            action_values.append(
                sum(
                    probability * (reward + gamma * values[next_state])
                    for probability, next_state, reward in transition_outcomes(state, action, config)
                )
            )
        policy[state] = int(np.argmax(action_values))
    return policy


def random_policy(config: GridworldConfig, seed: int) -> dict[tuple[int, int], int]:
    rng = np.random.default_rng(seed)
    return {
        state: int(rng.integers(4))
        for state in all_states(config)
        if state != config.goal
    }


def run_policy_iteration(
    config: GridworldConfig,
    gamma: float,
    seed: int,
    max_policy_iterations: int = 50,
) -> dict[str, object]:
    policy = random_policy(config, seed)
    policy_changes = []
    final_deltas = []

    for _ in range(max_policy_iterations):
        values, deltas = evaluate_policy(policy, config, gamma)
        improved = improve_policy(values, config, gamma)
        changes = sum(1 for state in improved if improved[state] != policy[state])
        policy_changes.append(changes)
        final_deltas.append(deltas[-1] if deltas else 0.0)
        policy = improved
        if changes == 0:
            break

    values, deltas = evaluate_policy(policy, config, gamma)
    return {
        "values": values,
        "policy": policy,
        "policy_changes": policy_changes,
        "evaluation_deltas": final_deltas,
        "final_eval_deltas": deltas,
        "iterations": len(policy_changes),
        "start_value": float(values[config.start]),
    }


def value_grid(values: np.ndarray, config: GridworldConfig) -> list[list[str]]:
    grid = []
    for row in range(config.rows):
        cells = []
        for col in range(config.cols):
            state = (row, col)
            if state in config.fences:
                cells.append("X")
            elif state == config.goal:
                cells.append("G")
            elif state == config.start:
                cells.append(f"S {values[state]:.1f}")
            else:
                cells.append(f"{values[state]:.1f}")
        grid.append(cells)
    return grid


def policy_grid(policy: dict[tuple[int, int], int], config: GridworldConfig) -> list[list[str]]:
    grid = []
    for row in range(config.rows):
        cells = []
        for col in range(config.cols):
            state = (row, col)
            if state in config.fences:
                cells.append("X")
            elif state == config.goal:
                cells.append("G")
            elif state == config.start:
                cells.append("S")
            else:
                cells.append(ACTION_SYMBOLS[policy.get(state, 0)])
        grid.append(cells)
    return grid
