from typing import Sequence, List

from data import PFSPSample


def validate_permutation(perm: Sequence[int], n_jobs: int) -> None:
    seen = [False] * n_jobs
    for x in perm:
        if x < 0 or x >= n_jobs:
            raise ValueError(f"Permutation contains out-of-range job id: {x}")
        if seen[x]:
            raise ValueError(f"Permutation contains duplicate job id: {x}")
        seen[x] = True

def makespan_of_permutation(p: List[List[int]], perm: Sequence[int]) -> int:
    if not p:
        return 0
    m = len(p)
    n = len(perm)
    c = [0] * n
    for i in range(m):
        acc = 0
        row = p[i]
        for k, j in enumerate(perm):
            # acc: previous completion of previous job on the sam machine
            # c[k]: previous completion of the same job on the previous machine
            acc = max(acc, c[k]) + row[j]
            c[k] = acc
    return c[-1] if n > 0 else 0

def makespan_multiline_of_permutation(sample: PFSPSample, perm: Sequence[int]) -> int:
    validate_permutation(perm, sample.n_jobs)
    L = sample.lines
    machines = sample.n_machines

    if L == 1:
        return makespan_of_permutation(sample.p, perm)
    if (machines - 1) % L != 0:
        return makespan_of_permutation(sample.p, perm)

    machines_per_line = (machines - 1) // L
    sync_row = sample.p[-1]
    n = len(perm)
    c_lines: List[List[int]] = [[0] * n for _ in range(L)]

    for line in range(L):
        start = line * machines_per_line
        end = start + machines_per_line
        c = [0] * n
        for i in range(start, end):
            acc = 0
            row = sample.p[i]
            for k, j in enumerate(perm):
                acc = max(acc, c[k]) + row[j]
                c[k] = acc
        c_lines[line] = c

    c_sync_prev = 0
    for k, j in enumerate(perm):
        ready_all_lines = 0
        for line in range(L):
            t = c_lines[line][k]
            if t > ready_all_lines:
                ready_all_lines = t
        start_sync = ready_all_lines if ready_all_lines > c_sync_prev else c_sync_prev
        c_sync_prev = start_sync + sync_row[j]

    return c_sync_prev

def fitness_makespan(sample: PFSPSample, perm: Sequence[int]) -> float:
    validate_permutation(perm, sample.n_jobs)
    if sample.lines and sample.lines > 1:
        cmax = makespan_multiline_of_permutation(sample, perm)
    else:
        cmax = makespan_of_permutation(sample.p, perm)
    return 1.0 / (1.0 + float(cmax))

