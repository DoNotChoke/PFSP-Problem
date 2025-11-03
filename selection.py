import random
from typing import Sequence

def select_parent_roulette(fitnesses: Sequence[float], rng: random.Random) -> int:
    total_fit = sum(fitnesses)
    if total_fit <= 0.0:
        return rng.randrange(0, len(fitnesses))
    r = rng.random() * total_fit
    acc = 0.0
    for i, f in enumerate(fitnesses):
        acc += f
        if acc >= r:
            return i

    return len(fitnesses) - 1


def select_parent_tournament(fitnesses: Sequence[float], k: int, rng: random.Random) -> int:
    best_idx = None
    for _ in range(k):
        i = rng.randrange(0, len(fitnesses))
        if best_idx is None or fitnesses[i] > fitnesses[best_idx]:
            best_idx = i
    return best_idx