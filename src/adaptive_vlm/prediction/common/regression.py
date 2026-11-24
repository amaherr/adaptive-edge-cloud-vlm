"""Dense linear solve for the small normal equations of the r2 fits."""

from __future__ import annotations


def solve(matrix: list[list[float]], values: list[float]) -> list[float] | None:
    """Gaussian elimination with partial pivoting; None if singular."""

    size = len(values)
    a = [[*row, value] for row, value in zip(matrix, values, strict=True)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda i: abs(a[i][column]))
        if abs(a[pivot][column]) < 1e-12:
            return None
        a[column], a[pivot] = a[pivot], a[column]
        divisor = a[column][column]
        a[column] = [v / divisor for v in a[column]]
        for row in range(size):
            if row == column:
                continue
            multiplier = a[row][column]
            a[row] = [
                x - multiplier * y for x, y in zip(a[row], a[column], strict=True)
            ]
    return [row[-1] for row in a]
