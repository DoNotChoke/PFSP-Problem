from __future__ import annotations
import argparse
import os
import random

from data import PFSPSample
from makespan import fitness_makespan
from population import InitConfig, init_population
from crossover import ox_crossover, pmx_crossover, cx_crossover

from selection import select_parent_roulette, select_parent_tournament

def swap_mutation(chrom, rng: random.Random, p: float = 0.2) -> None:
    if rng.random() < p:
        n = len(chrom)
        i = rng.randrange(0, n)
        j = rng.randrange(0, n)
        chrom[i], chrom[j] = chrom[j], chrom[i]

def choose_parents(fitnesses, rng, method: str = "tournament", k: int = 3):
    """Return two parent indices according to the given method."""
    if method == "roulette":
        p1 = select_parent_roulette(fitnesses, rng)
        p2 = select_parent_roulette(fitnesses, rng)
        # ensure different
        tries = 0
        while p2 == p1 and tries < 5:
            p2 = select_parent_roulette(fitnesses, rng)
            tries += 1
        return p1, p2
    elif method == "tournament":  # default tournament
        p1 = select_parent_tournament(fitnesses, k, rng)
        p2 = select_parent_tournament(fitnesses, k, rng)
        tries = 0
        while p2 == p1 and tries < 5:
            p2 = select_parent_tournament(fitnesses, k, rng)
            tries += 1
        return p1, p2

def run_ga(
    sample: PFSPSample,
    pop_size: int = 100,
    generations: int = 100,
    crossover_rate: float = 0.8,
    mutation_rate = 0.2,
    selection: str = "tournament",
    tournament_k: int = 3,
    crossover_op: str = "ox",
    seed: int = 42
):
    rng = random.Random(seed)
    pop = init_population(
        sample,
        InitConfig(pop_size=pop_size, seed=seed),
    )
    fitnesses = [fitness_makespan(sample, chrom) for chrom in pop]
    best_idx = max(range(len(pop)), key=lambda i: fitnesses[i])
    best_fit = fitnesses[best_idx]
    best_seq = pop[best_idx][:]

    for gen in range(generations):
        new_pop = []
        new_pop.append(best_seq[:])
        while len(new_pop) < pop_size:
            i1, i2 = choose_parents(
                fitnesses,
                rng,
                method=selection,
                k=tournament_k,
            )
            p1 = pop[i1]
            p2 = pop[i2]

            if rng.random() < crossover_rate:
                if crossover_op == "ox":
                    c1, c2 = ox_crossover(p1, p2, rng)
                elif crossover_op == "pmx":
                    c1, c2 = pmx_crossover(p1, p2, rng)
                else:
                    c1, c2 = cx_crossover(p1, p2, rng)
            else:
                c1, c2 = p1[:], p2[:]

            swap_mutation(c1, rng, mutation_rate)
            if len(new_pop) + 1 < pop_size:
                swap_mutation(c2, rng, mutation_rate)
            new_pop.append(c1)
            if len(new_pop) < pop_size:
                new_pop.append(c2)

        pop = new_pop
        fitnesses = [fitness_makespan(sample, chrom) for chrom in pop]

        cur_idx = max(range(len(pop)), key=lambda i: fitnesses[i])
        cur_fit = fitnesses[cur_idx]
        if cur_fit > best_fit:
            best_fit = cur_fit
            best_seq = pop[cur_idx][:]

        best_cmax = int((1.0 / best_fit) - 1.0)
        print(f"[gen {gen + 1:03d}] best makespan = {best_cmax}")

    return best_seq, best_fit

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run GA for PFSP (.mix file)")
    parser.add_argument("mix_path", type=str, help="Path to .mix file")
    parser.add_argument("--pop", type=int, default=50)
    parser.add_argument("--gens", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--selection", type=str, default="tournament", choices=["tournament", "roulette", "rank"])
    parser.add_argument("--crossover", type=str, default="ox", choices=["ox", "pmx", "cx"])
    parser.add_argument("--mutation", type=float, default=0.2)
    parser.add_argument("--crossover-rate", type=float, default=0.9)
    args = parser.parse_args()

    sample = PFSPSample.from_mix(args.mix_path)

    best_seq, best_fit = run_ga(
        sample,
        pop_size=args.pop,
        generations=args.gens,
        crossover_rate=args.crossover_rate,
        mutation_rate=args.mutation,
        selection=args.selection,
        crossover_op=args.crossover,
        seed=args.seed,
    )

    best_cmax = int((1.0 / best_fit) - 1.0)
    print("==== TRAIN DONE ====")
    print("Best makespan:", best_cmax)
    print("Best sequence (first 30 jobs):", best_seq[:30], "..." if len(best_seq) > 30 else "")