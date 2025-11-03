from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

INT_PATTERN = re.compile(r"-?\d+")

def ints_from_line(s: str) -> List[int]:
    return [int(x) for x in INT_PATTERN.findall(s)]

def extract_lines_count(layout_line: str) -> int:
    m = re.search(r"(\d+)L", layout_line.upper())
    return int(m.group(1)) if m else 1

@dataclass
class PFSPSample:
    name: str
    n_jobs: int
    n_machines: int
    n_sorts: int
    lines: int
    demand_plan: List[int]
    p_by_sort: List[List[int]]
    job_to_sort: List[int]
    p: List[List[int]]

    @classmethod
    def from_mix(cls, path: str, *, expand_jobs: bool = True) -> PFSPSample:
        name = os.path.basename(path)
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            raw_lines = [line.strip() for line in f if line.strip()]

        if len(raw_lines) < 7:
            raise ValueError(".mix file too short or malformed: expected >= 7 non-empty lines")

        demand_plan = ints_from_line(raw_lines[0])
        layout_lines = extract_lines_count(raw_lines[1])

        header_nums = []
        for i in range (2, 6):
            ints = ints_from_line(raw_lines[i])
            if not ints:
                raise ValueError(f"Header line {i+1} must contain an integer: got '{raw_lines[i]}'")
            header_nums.append(ints[0])

        total_jobs, total_machines, total_machines_with_sync, sorts = header_nums

        matrix_lines = raw_lines[6:]
        matrix: List[List[int]] = []
        for line in matrix_lines:
            row = ints_from_line(line)
            if row:
                matrix.append(row)
        if not matrix:
            raise ValueError("No processing-time matrix found in .mix file")

        p_by_sort: List[List[int]] = []
        for r in matrix:
            if len(r) < sorts:
                raise ValueError("Row has fewer columns than #sorts; malformed matrix")
            p_by_sort.append(r[:sorts])

        job_to_sort: List[int] = []
        expanded: List[List[int]] = [[] for _ in range(total_machines)]

        if expand_jobs:
            if len(demand_plan) != sorts:
                raise ValueError(
                    f"Demand plan length ({len(demand_plan)}) != #sorts ({sorts})"
                )
            for g, qty in enumerate(demand_plan):
                for _ in range(qty):
                    job_to_sort.append(g)
                    for i in range(total_machines):
                        expanded[i].append(p_by_sort[i][g])
            n_jobs = len(job_to_sort)

        else:
            n_jobs = sorts
            job_to_sort = list(range(sorts))
            for i in range(total_machines):
                expanded[i] = p_by_sort[i][:]

        return cls(
            name=name,
            n_jobs=n_jobs,
            n_machines=total_machines,
            n_sorts=sorts,
            lines=layout_lines,
            demand_plan=demand_plan,
            p_by_sort=p_by_sort,
            job_to_sort=job_to_sort,
            p=expanded,
        )

if __name__ == '__main__':
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Parse a PFSP .mix file and print a summary.")
    parser.add_argument("path", type=str, help="Path to .mix file")

    args = parser.parse_args()

    inst = PFSPSample.from_mix(args.path)
    print(inst)

