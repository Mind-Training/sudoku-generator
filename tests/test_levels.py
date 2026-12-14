import time
import unittest

from sudokugen import generateSudokus
from sudokugen.sudoku_board import LEVEL_SPECS, SudokuBoard
from sudokugen.techniques import RANK, TechniqueSolver, count_solutions

LEVELS = ["easy", "medium", "hard", "expert", "extreme"]
SAMPLES = 6


def _grid(text, empty="#"):
    return [[0 if ch == empty else int(ch) for ch in row] for row in text.splitlines()]


class TechniqueLevelTests(unittest.TestCase):
    def test_every_level_matches_its_technique_range(self):
        for index, level in enumerate(LEVELS):
            low, high, clues_range = LEVEL_SPECS[level]
            for sudoku in generateSudokus(SAMPLES, index):
                board, solution = _grid(sudoku["board"]), _grid(sudoku["solution"])
                self.assertEqual(count_solutions(board), 1, level)
                solver = TechniqueSolver(board)
                result = solver.solve()
                self.assertTrue(result["solved"], level)
                self.assertEqual(solver.board, solution, level)
                self.assertGreaterEqual(result["hardest"], RANK[low], level)
                self.assertLessEqual(result["hardest"], RANK[high], level)
                clues = sum(1 for row in board for v in row if v)
                self.assertTrue(clues_range[0] <= clues <= clues_range[1], (level, clues))

    def test_rate_difficulty_agrees_with_requested_level(self):
        for level in LEVELS:
            _, puzzle = SudokuBoard().generateGameBoardByDifficulty(level=level)
            label, meta = puzzle.rateDifficulty()
            self.assertEqual(label, level)
            self.assertFalse(meta["stuck"])

    def test_levels_get_harder(self):
        highs = [RANK[LEVEL_SPECS[level][1]] for level in LEVELS]
        lows = [RANK[LEVEL_SPECS[level][0]] for level in LEVELS]
        self.assertEqual(highs, sorted(highs))
        self.assertEqual(lows, sorted(lows))
        # extreme starts above where expert ends
        self.assertGreater(lows[-1], highs[-2])

    def test_unknown_level_is_rejected(self):
        with self.assertRaises(ValueError):
            generateSudokus(1, 5)

    def test_generation_is_fast_enough_for_the_api_timeout(self):
        for index in range(5):
            started = time.monotonic()
            generateSudokus(1, index)
            self.assertLess(time.monotonic() - started, 10)

    def test_mini_sizes_ignore_the_level(self):
        for size in (4, 6):
            self.assertEqual(len(generateSudokus(1, 4, size=size)), 1)


if __name__ == "__main__":
    unittest.main()
