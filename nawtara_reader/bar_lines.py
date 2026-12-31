"""The bar lines that run on between two staves, looked for in the picture (0.7.11).

A piano's bar lines stand on both its staves and in the gap between them; a voice's stop at its own
staff. In the gap there is little else: stems and slurs come in from one side and end. So a stroke that
fills the gap from the upper staff's lowest line to the lower staff's top line is a bar line, and says
two things: the two staves are one instrument (systems.py), and where the bars begin (blank_bars.py).
"""
from . import pairs

INK = 0.9      # share of the gap's rows a bar line fills
BREAK = 0.75   # staff spaces: its longest break
WIDE = 1.0     # staff spaces: a stroke wider than this is no bar line (a thick final one is under it)
CLOSE = 1.6    # staff spaces: strokes this near are one bar line (a double one, a repeat's thick and thin)
WIDE_END = 2.0 # ...where it also runs through both staves (whole): a thin and a thick final line that touch
AFTER = 3.0    # staff spaces from the staves' left end that are not looked at: the system's own line
LIGHT = 4.0    # staff spaces to each side that the paper's brightness is measured over: a photo is darker at one end
CLEF = 4.6     # ...with whole: the stems of two clefs can meet in a narrow gap


def edge(staff, x, line):
    """The height of a staff's line (0 the top one, -1 the lowest) at every x."""
    import numpy as np
    xs = np.array([p.x for p in staff.grid], float)
    ys = np.array([p.y[line] for p in staff.grid], float)
    return np.interp(x, xs, ys)


def paper(patch, unit):
    """The paper's brightness at every column of a strip of a page, from the columns LIGHT to each side of it."""
    import numpy as np
    column, reach = np.percentile(patch, 85, axis=0), max(1, int(LIGHT * unit))
    around = np.lib.stride_tricks.sliding_window_view(np.pad(column, reach, mode="edge"), 2 * reach + 1)
    return np.percentile(around, 85, axis=1)


def crosses(grey, staff, x, level, side):
    """Whether the stroke at x runs through a staff from its first line to its last."""
    import numpy as np
    top, bottom = (int(round(float(edge(staff, np.array([x]), line)[0]))) for line in (0, 4))
    patch = grey[max(top, 0):bottom + 1, max(0, x - 2 * side):x + 2 * side + 1]
    return patch.size > 0 and float((patch < level).any(axis=1).mean()) >= INK


def through(grey, above, below, whole=False):
    """Where bar lines run on between two staves, left to right: the x of each, the system's own line at
    the left end left out. Empty where the gap is under two staff spaces: there is no room to tell.
    whole: only strokes that run through both staves too, to count bars by: in a narrow gap a stem from above,
    a chord letter and a stem from below can stand in one line."""
    import numpy as np
    unit = float(min(above.average_unit_size, below.average_unit_size))
    left = max(0, int(max(above.min_x, below.min_x) + (CLEF if whole else AFTER) * unit))
    right = int(min(grey.shape[1] - 1, max(above.max_x, below.max_x) + unit))
    if right - left < 4 * unit:
        return []
    x = np.arange(left, right + 1)
    top, bottom = edge(above, x, -1), edge(below, x, 0)
    rows = int(round(float(np.median(bottom - top))))
    if rows < 2 * unit:
        return []
    share = np.linspace(0.0, 1.0, rows)[:, None]
    y = np.clip(np.rint(top + share * (bottom - top)).astype(int), 0, grey.shape[0] - 1)
    gap = grey[y, x]
    level = pairs.EDGE_DARK * paper(gap, unit)
    dark = gap < level
    side = max(1, int(round(unit / 6)))
    near = dark.copy()   # a bar line leans a little on a photo: a column and its neighbours are one stroke
    for k in range(1, side + 1):
        near[:, k:] |= dark[:, :-k]
        near[:, :-k] |= dark[:, k:]
    full = np.append(near.mean(axis=0) >= INK, False)
    out, start = [], None
    for k, on in enumerate(full):
        if on and start is None:
            start = k
        elif not on and start is not None:
            middle = (start + k - 1) // 2
            ink = np.flatnonzero(near[:, middle])
            longest = max(int(ink[0]), rows - 1 - int(ink[-1]), int(np.diff(ink).max()) - 1 if len(ink) > 1 else 0)
            if k - start <= (WIDE_END if whole else WIDE) * unit + 2 * side and longest <= BREAK * unit and (not whole or all(
                    crosses(grey, staff, left + middle, level[middle], side) for staff in (above, below))):
                if out and left + middle - out[-1] <= CLOSE * unit:
                    out[-1] = left + middle   # the right one: the next bar begins after it
                else:
                    out.append(left + middle)
            start = None
    return out
