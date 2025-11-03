from typing import Optional, Tuple, Sequence, List
import random

def ox_crossover(parent1: Sequence[int], parent2: Sequence[int], rng: random.Random) -> Tuple[List[int], List[int]]:
    n = len(parent1)
    i = rng.randrange(0, n)
    j = rng.randrange(0, n)
    if i > j:
        i, j = j, i
    child1 = [None] * n
    child1[i: j] = parent1[i: j]
    p2_seq = [g for g in parent2 if g not in child1[i: j]]
    idx = 0
    for pos in list(range(0, i)) + list(range(j, n)):
        child1[pos] = p2_seq[idx]
        idx += 1

    child2 = [None] * n
    child2[i: j] = parent2[i: j]
    p1_seq = [g for g in parent1 if g not in child2[i: j]]
    idx = 0
    for pos in list(range(0, i)) + list(range(j, n)):
        child2[pos] = p1_seq[idx]
        idx += 1
    return child1, child2

def pmx_crossover(parent1: Sequence[int], parent2: Sequence[int], rng: random.Random) -> Tuple[List[int], List[int]]:
    n = len(parent1)
    c1 = [None] * n
    c2 = [None] * n
    a = rng.randrange(0, n)
    b = rng.randrange(0, n)
    if a > b:
        a, b = b, a
    c1[a: b] = parent1[a: b]
    c2[a: b] = parent2[a: b]
    map1 = {parent2[k]: parent1[k] for k in range(a, b)}
    map2 = {parent1[k]: parent2[k] for k in range(a, b)}

    def pmx_place(child: List[Optional[int]], donor: Sequence[int], mapping: dict, start: int, end: int) -> None:
        for idx in list(range(0, start)) + list(range(end, n)):
            gene = donor[idx]
            while gene in child[start: end]:
                gene = mapping[gene]
            child[idx] = gene

    pmx_place(c1, parent2, map1, a, b)
    pmx_place(c2, parent1, map2, a, b)
    return c1, c2

def cx_crossover(parent1: Sequence[int], parent2: Sequence[int], rng: random.Random) -> Tuple[List[int], List[int]]:
    n = len(parent1)
    child1 = [None] * n
    child2 = [None] * n
    visited = [False] * n
    use_parent1 = True
    for start in range(n):
        if visited[start]:
            continue
        idx = start
        cycle_indices = []
        while not visited[idx]:
            visited[idx] = True
            cycle_indices.append(idx)

            val = parent2[idx]
            idx = parent1.index(val)
        if use_parent1:
            for pos in cycle_indices:
                child1[pos] = parent1[pos]
                child2[pos] = parent2[pos]
        else:
            for pos in cycle_indices:
                child1[pos] = parent2[pos]
                child2[pos] = parent1[pos]
        use_parent1 = not use_parent1
    return child1, child2