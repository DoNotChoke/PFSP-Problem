from __future__ import annotations
import random
from dataclasses import dataclass
from typing import List, Sequence, Tuple, Optional

from data import PFSPSample
from makespan import makespan_of_permutation, makespan_multiline_of_permutation, validate_permutation

def _cmax(inst: PFSPSample, perm: Sequence[int]) -> int:
    """Return makespan for `perm` using the right evaluator (single vs multi-line)."""
    validate_permutation(perm, inst.n_jobs)
    if inst.lines and inst.lines > 1:
        return makespan_multiline_of_permutation(inst, perm)
    return makespan_of_permutation(inst.p, perm)

def neh_seed(sample: PFSPSample) -> List[int]:
    n = sample.n_jobs
    m = sample.n_machines

    sums =[0] * n
    for j in range(n):
        s = 0
        for i in range(m):
            s += sample.p[i][j]
        sums[j] = s

    order = sorted(range(n), key=lambda j: (-sums[j], j))

    seq: List[int] = [order[0]]
    if n >= 2:
        a, b = order[0], order[1]
        c1 = _cmax(sample, [a, b])
        c2 = _cmax(sample, [b, a])
        seq = [a, b] if c1 <= c2 else [b, a]

    for idx in range(2, n):
        job = order[idx]
        best_pos = 0
        best_cost = None
        for pos in range(len(seq) + 1):
            trial = seq[:pos] + [job] + seq[pos:]
            cost = _cmax(sample, trial)
            if (best_cost is None) or (cost < best_cost):
                best_cost = cost
                best_pos = pos
        seq = seq[:best_pos] + [job] + seq[best_pos:]

    return seq

@dataclass
class InitConfig:
    pop_size: int = 100
    neh_fraction: float = 0.3
    unique: bool = True
    max_extra_finals: int = 10 * 100
    seed: Optional[int] = None


def init_population(sample: PFSPSample, config: InitConfig) -> List[List[int]]:
    rng = random.Random(config.seed)
    n = sample.n_jobs
    n_neh = int(config.pop_size * config.neh_fraction)
    n_rand = config.pop_size - n_neh

    pop: List[List[int]] = []
    seen: set[Tuple[int, ...]] = set()

    def _add(chrom: List[int]) -> None:
        if not config.unique:
            pop.append(chrom)
            return
        key = tuple(chrom)
        if key not in seen:
            seen.add(key)
            pop.append(chrom)

    if n_neh > 0:
        base = neh_seed(sample)
        _add(base)

    trials = 0
    while len(pop) < config.pop_size and trials < config.max_extra_finals:
        chrom = list(range(n))
        rng.shuffle(chrom)
        _add(chrom)
        trials += 1

    while len(pop) < config.pop_size:
        # rotate base NEH or generate lexicographic variants
        base = list(range(n))
        shift = len(pop) % n
        chrom = base[shift:] + base[:shift]
        _add(chrom)
        if not config.unique:
            pop.append(chrom)

    return pop