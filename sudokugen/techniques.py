# -*- coding: utf-8 -*-
"""
Technique-based difficulty rating for 9x9 sudokus.

The solver keeps a persistent candidate grid and always applies the simplest
technique that makes progress, so the hardest technique it ever needs is a
good proxy for how hard the puzzle is for a human.

Techniques, from easiest to hardest (the index is the technique's rank):
    naked_single, hidden_single, locked_candidates, naked_pair, hidden_pair,
    naked_triple, hidden_triple, x_wing, xy_wing, swordfish
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Set, Tuple

TECHNIQUES: Tuple[str, ...] = (
    "naked_single",
    "hidden_single",
    "locked_candidates",
    "naked_pair",
    "hidden_pair",
    "naked_triple",
    "hidden_triple",
    "x_wing",
    "xy_wing",
    "swordfish",
)
RANK: Dict[str, int] = {name: i for i, name in enumerate(TECHNIQUES)}

Cell = Tuple[int, int]

ROWS: List[List[Cell]] = [[(r, c) for c in range(9)] for r in range(9)]
COLS: List[List[Cell]] = [[(r, c) for r in range(9)] for c in range(9)]
BOXES: List[List[Cell]] = [
    [(r, c) for r in range(br, br + 3) for c in range(bc, bc + 3)]
    for br in range(0, 9, 3)
    for bc in range(0, 9, 3)
]
UNITS: List[List[Cell]] = ROWS + COLS + BOXES


def _peers_of(r: int, c: int) -> Set[Cell]:
    peers = set(ROWS[r]) | set(COLS[c]) | set(BOXES[(r // 3) * 3 + c // 3])
    peers.discard((r, c))
    return peers


PEERS: Dict[Cell, Set[Cell]] = {(r, c): _peers_of(r, c) for r in range(9) for c in range(9)}


class TechniqueSolver:
    """Solve a 9x9 grid (list of lists, 0 = empty) using human techniques only."""

    def __init__(self, grid: List[List[int]]):
        self.board = [row[:] for row in grid]
        self.cand: Dict[Cell, Set[int]] = {}
        for r in range(9):
            for c in range(9):
                if self.board[r][c] == 0:
                    used = {self.board[pr][pc] for pr, pc in PEERS[(r, c)]}
                    self.cand[(r, c)] = set(range(1, 10)) - used
        self.usage: Dict[str, int] = {name: 0 for name in TECHNIQUES}
        self.hardest = -1

    # ----------------------------------------------------------------- helpers
    def _place(self, cell: Cell, value: int) -> None:
        r, c = cell
        self.board[r][c] = value
        self.cand.pop(cell, None)
        for peer in PEERS[cell]:
            if peer in self.cand:
                self.cand[peer].discard(value)

    def _eliminate(self, cells, value: int) -> int:
        removed = 0
        for cell in cells:
            if cell in self.cand and value in self.cand[cell]:
                self.cand[cell].discard(value)
                removed += 1
        return removed

    def _contradiction(self) -> bool:
        if any(not options for options in self.cand.values()):
            return True
        # A digit still missing from a unit must have a cell left for it.
        for unit in UNITS:
            placed = {self.board[r][c] for r, c in unit}
            for n in range(1, 10):
                if n not in placed and not any(
                    cell in self.cand and n in self.cand[cell] for cell in unit
                ):
                    return True
        return False

    def clone(self) -> "TechniqueSolver":
        other = object.__new__(TechniqueSolver)
        other.board = [row[:] for row in self.board]
        other.cand = {cell: set(options) for cell, options in self.cand.items()}
        other.usage = dict(self.usage)
        other.hardest = self.hardest
        return other

    def unsolved_cells(self) -> int:
        return sum(1 for r in range(9) for c in range(9) if self.board[r][c] == 0)

    def is_solved(self) -> bool:
        return all(self.board[r][c] != 0 for r in range(9) for c in range(9))

    # -------------------------------------------------------------- techniques
    def _naked_single(self) -> bool:
        for cell, options in self.cand.items():
            if len(options) == 1:
                self._place(cell, next(iter(options)))
                return True
        return False

    def _hidden_single(self) -> bool:
        for unit in UNITS:
            for n in range(1, 10):
                spots = [cell for cell in unit if cell in self.cand and n in self.cand[cell]]
                if len(spots) == 1:
                    self._place(spots[0], n)
                    return True
        return False

    def _locked_candidates(self) -> bool:
        # Pointing: candidates of n inside a box all share a row/column.
        for box in BOXES:
            for n in range(1, 10):
                spots = [cell for cell in box if cell in self.cand and n in self.cand[cell]]
                if len(spots) < 2:
                    continue
                for line_index in (0, 1):
                    if len({cell[line_index] for cell in spots}) == 1:
                        line = (ROWS if line_index == 0 else COLS)[spots[0][line_index]]
                        targets = [cell for cell in line if cell not in box]
                        if self._eliminate(targets, n):
                            return True
        # Claiming: candidates of n inside a row/column all share a box.
        for line in ROWS + COLS:
            for n in range(1, 10):
                spots = [cell for cell in line if cell in self.cand and n in self.cand[cell]]
                if len(spots) < 2:
                    continue
                boxes = {(r // 3) * 3 + c // 3 for r, c in spots}
                if len(boxes) == 1:
                    box = BOXES[next(iter(boxes))]
                    targets = [cell for cell in box if cell not in line]
                    if self._eliminate(targets, n):
                        return True
        return False

    def _naked_subset(self, size: int) -> bool:
        for unit in UNITS:
            free = [cell for cell in unit if cell in self.cand and 2 <= len(self.cand[cell]) <= size]
            for group in combinations(free, size):
                union = set().union(*(self.cand[cell] for cell in group))
                if len(union) != size:
                    continue
                others = [cell for cell in unit if cell in self.cand and cell not in group]
                changed = False
                for n in union:
                    changed = bool(self._eliminate(others, n)) or changed
                if changed:
                    return True
        return False

    def _hidden_subset(self, size: int) -> bool:
        for unit in UNITS:
            positions = {
                n: [cell for cell in unit if cell in self.cand and n in self.cand[cell]]
                for n in range(1, 10)
            }
            digits = [n for n, cells in positions.items() if 2 <= len(cells) <= size]
            for group in combinations(digits, size):
                cells = set().union(*(positions[n] for n in group))
                if len(cells) != size:
                    continue
                changed = False
                for cell in cells:
                    extra = self.cand[cell] - set(group)
                    if extra:
                        self.cand[cell] -= extra
                        changed = True
                if changed:
                    return True
        return False

    def _fish(self, size: int) -> bool:
        """X-Wing (size 2) and Swordfish (size 3), by rows and by columns."""
        for n in range(1, 10):
            for lines, cross in ((ROWS, COLS), (COLS, ROWS)):
                base = []
                for index, line in enumerate(lines):
                    spots = [cell for cell in line if cell in self.cand and n in self.cand[cell]]
                    if 2 <= len(spots) <= size:
                        base.append((index, spots))
                for group in combinations(base, size):
                    if lines is ROWS:
                        cover = {cell[1] for _, spots in group for cell in spots}
                    else:
                        cover = {cell[0] for _, spots in group for cell in spots}
                    if len(cover) != size:
                        continue
                    base_indexes = {index for index, _ in group}
                    changed = False
                    for cover_index in cover:
                        for cell in cross[cover_index]:
                            line_index = cell[0] if lines is ROWS else cell[1]
                            if line_index not in base_indexes:
                                changed = bool(self._eliminate([cell], n)) or changed
                    if changed:
                        return True
        return False

    def _xy_wing(self) -> bool:
        bivalue = [cell for cell, options in self.cand.items() if len(options) == 2]
        for pivot in bivalue:
            a, b = sorted(self.cand[pivot])
            wings = [cell for cell in PEERS[pivot] if cell in self.cand and len(self.cand[cell]) == 2]
            for w1 in wings:
                if a not in self.cand[w1] or b in self.cand[w1]:
                    continue
                (c,) = self.cand[w1] - {a}
                for w2 in wings:
                    if w2 == w1 or self.cand[w2] != {b, c}:
                        continue
                    targets = [
                        cell for cell in PEERS[w1] & PEERS[w2] if cell != pivot
                    ]
                    if self._eliminate(targets, c):
                        return True
        return False

    # ------------------------------------------------------------------- solve
    def _steps(self):
        return (
            ("naked_single", self._naked_single),
            ("hidden_single", self._hidden_single),
            ("locked_candidates", self._locked_candidates),
            ("naked_pair", lambda: self._naked_subset(2)),
            ("hidden_pair", lambda: self._hidden_subset(2)),
            ("naked_triple", lambda: self._naked_subset(3)),
            ("hidden_triple", lambda: self._hidden_subset(3)),
            ("x_wing", lambda: self._fish(2)),
            ("xy_wing", self._xy_wing),
            ("swordfish", lambda: self._fish(3)),
        )

    def solve(self, max_rank: Optional[int] = None) -> dict:
        """
        Apply the simplest available technique until solved or stuck.

        `max_rank` stops the solver from using techniques harder than that rank.
        Returns {"solved", "hardest", "hardest_name", "usage"}.
        """
        steps = self._steps()
        while not self.is_solved():
            if self._contradiction():
                break
            for name, step in steps:
                rank = RANK[name]
                if max_rank is not None and rank > max_rank:
                    return self._result()
                if step():
                    self.usage[name] += 1
                    self.hardest = max(self.hardest, rank)
                    break
            else:
                break
        return self._result()

    def _result(self) -> dict:
        return {
            "solved": self.is_solved(),
            "hardest": self.hardest,
            "hardest_name": TECHNIQUES[self.hardest] if self.hardest >= 0 else None,
            "usage": dict(self.usage),
        }


def _propagate_singles(solver: TechniqueSolver) -> bool:
    """Apply naked/hidden singles until stuck. False when a contradiction appears."""
    while True:
        if solver._contradiction():
            return False
        if solver.is_solved():
            return True
        if solver._naked_single() or solver._hidden_single():
            continue
        return True


def _refutes(solver: TechniqueSolver, cell: Cell, value: int, depth: int) -> bool:
    """True if assuming `value` in `cell` provably leads to a contradiction."""
    trial = solver.clone()
    trial._place(cell, value)
    if not _propagate_singles(trial):
        return True
    if depth > 1 and not trial.is_solved():
        trial.solve()
        if trial._contradiction():
            return True
        for other in sorted(trial.cand, key=lambda c: len(trial.cand[c])):
            for v in sorted(trial.cand[other]):
                if _refutes(trial, other, v, depth - 1):
                    return True
    return False


def solve_with_trials(grid: List[List[int]], max_depth: int = 1) -> dict:
    """
    Like TechniqueSolver.solve(), but when the named techniques get stuck it
    also allows "trial and error" steps: assume a candidate, propagate with
    singles, and eliminate it if that leads to a contradiction.

    Returns the usual solve() result plus:
      stuck_cells  cells still empty when the named techniques first got stuck
      guess_depth  0 if no trial was needed, otherwise the depth that solved it
                   (None when `max_depth` is not enough)
    """
    solver = TechniqueSolver(grid)
    result = solver.solve()
    stuck_cells = solver.unsolved_cells()
    if result["solved"]:
        result.update(stuck_cells=0, guess_depth=0)
        return result

    for depth in range(1, max_depth + 1):
        progress = True
        while progress and not solver.is_solved():
            progress = False
            if solver._contradiction():
                break
            for cell in sorted(solver.cand, key=lambda c: len(solver.cand[c])):
                for value in sorted(solver.cand[cell]):
                    if _refutes(solver, cell, value, depth):
                        solver.cand[cell].discard(value)
                        solver.solve()
                        progress = True
                        break
                if progress:
                    break
        if solver.is_solved():
            result = solver._result()
            result.update(stuck_cells=stuck_cells, guess_depth=depth)
            return result
    result = solver._result()
    result.update(stuck_cells=stuck_cells, guess_depth=None)
    return result


def rate_by_technique(grid: List[List[int]]) -> dict:
    """Rate a 9x9 puzzle by the hardest human technique it requires."""
    return TechniqueSolver(grid).solve()


def count_solutions(grid: List[List[int]], limit: int = 2) -> int:
    """
    Count solutions of a 9x9 grid, stopping at `limit`.

    Bitmask backtracking that always branches on the cell with the fewest
    candidates; orders of magnitude faster than naive cell-by-cell search.
    """
    rows = [0] * 9
    cols = [0] * 9
    boxes = [0] * 9
    cells: List[Cell] = []
    board = [row[:] for row in grid]
    for r in range(9):
        for c in range(9):
            v = board[r][c]
            if v:
                bit = 1 << v
                b = (r // 3) * 3 + c // 3
                if rows[r] & bit or cols[c] & bit or boxes[b] & bit:
                    return 0
                rows[r] |= bit
                cols[c] |= bit
                boxes[b] |= bit
            else:
                cells.append((r, c))

    found = 0

    def search(remaining: List[Cell]) -> None:
        nonlocal found
        if found >= limit:
            return
        if not remaining:
            found += 1
            return
        best_i = -1
        best_mask = 0
        best_count = 10
        for i, (r, c) in enumerate(remaining):
            used = rows[r] | cols[c] | boxes[(r // 3) * 3 + c // 3]
            mask = ~used & 0x3FE
            count = bin(mask).count("1")
            if count < best_count:
                best_i, best_mask, best_count = i, mask, count
                if count <= 1:
                    break
        if best_count == 0:
            return
        r, c = remaining[best_i]
        b = (r // 3) * 3 + c // 3
        rest = remaining[:best_i] + remaining[best_i + 1:]
        mask = best_mask
        while mask:
            bit = mask & -mask
            mask ^= bit
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            search(rest)
            rows[r] &= ~bit
            cols[c] &= ~bit
            boxes[b] &= ~bit
            if found >= limit:
                return

    search(cells)
    return found
