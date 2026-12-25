"""Find axis-aligned rectangles whose every grid cell is a target cell."""

from decimal import Decimal


def full_precision(value):
    """Keep all digits available in the axis value, without scientific notation."""
    return format(Decimal(str(value)), "f")


def _largest_rectangle(cells, row_min, row_max, col_min, col_max):
    """Return the largest all-true rectangle inside one connected component."""
    width = col_max - col_min + 1
    heights = [0] * width
    best = None
    for row in range(row_min, row_max + 1):
        for offset, col in enumerate(range(col_min, col_max + 1)):
            heights[offset] = heights[offset] + 1 if (row, col) in cells else 0
        stack = []
        for offset in range(width + 1):
            height = heights[offset] if offset < width else 0
            start = offset
            while stack and stack[-1][1] > height:
                left, old_height = stack.pop()
                area = old_height * (offset - left)
                candidate = (area, row - old_height + 1, row,
                             col_min + left, col_min + offset - 1)
                if old_height >= 2 and offset - left >= 2 and (best is None or candidate[0] > best[0]):
                    best = candidate
                start = left
            if not stack or stack[-1][1] < height:
                stack.append((start, height))
    return best


def strict_rectangles(target_cells, limit=2):
    """Return largest rectangles made entirely of target cells.

    Cells are ``(row, column)`` indexes. Rectangles are searched separately
    inside four-neighbour connected components and never include a non-target
    cell. Both axes must span at least two nodes; single rows/columns are not
    deployment rectangles. "area" counts discrete nodes, not physical area.
    """
    remaining = set(target_cells)
    components = []
    while remaining:
        seed = min(remaining)
        remaining.remove(seed)
        component = {seed}
        stack = [seed]
        while stack:
            row, col = stack.pop()
            for neighbor in ((row - 1, col), (row + 1, col),
                             (row, col - 1), (row, col + 1)):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    component.add(neighbor)
                    stack.append(neighbor)
        components.append(component)

    results = []
    for component in components:
        rows = [row for row, _ in component]
        cols = [col for _, col in component]
        rectangle = _largest_rectangle(component, min(rows), max(rows),
                                       min(cols), max(cols))
        if rectangle:
            area, row_min, row_max, col_min, col_max = rectangle
            results.append({"area": area, "row_min": row_min,
                            "row_max": row_max, "col_min": col_min,
                            "col_max": col_max})
    return sorted(results, key=lambda item: (-item["area"], item["row_min"],
                                            item["col_min"]))[:limit]
