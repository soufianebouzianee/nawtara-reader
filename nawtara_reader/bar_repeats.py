"""The signs that repeat the bar before (or the two or four before), found on the page image.

The staff model has no word for them: a bar that holds one comes back as notes or rests that are not on
the page, or as nothing. This module looks for the sign itself, with rules on the picture and no model:

  - one thick stroke rising to the right (two or four side by side for two or four bars), crossing the
    middle line of the staff, about two staff spaces tall;
  - a dot on each side of it: the left one in the space above the middle line, the right one in the
    space below;
  - nothing else on the staff between it and the bar lines around it (at the head of a line, the clef,
    key and time may stand well to its left).

    find(gray, staves)  -> [sign]   gray: the page as a 2-D uint8 array; staves: one per staff, either
                                    its grid [(x, (y of line 1, ..., line 5)), ...] left to right (homr's
                                    staff.grid) or the box (x0, y0, x1, y1) of its five lines

A sign says where it is (`staff`, `x`, `y` in image pixels), how many strokes it has (`slashes`),
whether a bar line runs through its middle (`onBarLine`: the sign of two or four bars centred over the
bar line between the bars it stands for), whether a figure is printed above it (`figure`), and the bar
lines found to its left and right on its staff (`left`, `right`; null at the staff's ends; `head`: it is
in the first bar of its line).

find() changes nothing. paint() (below, called by page.py before the model reads) paints each sign
over with the bars it stands for, and mark_bars() (called by cli.py) marks those bars in conf.json.
"""
import math

import numpy as np

VERSION = 1

# How a stroke of the sign is shaped, in staff spaces (measured on MuseScore 4 Leland, Bravura,
# Petaluma, MuseScore 2 Emmentaler, a Dorico-like screenshot and phone pictures of them).
STROKE_HEIGHT = (1.2, 2.8)     # one stroke spans about two spaces, from line 2 to line 4
STROKE_WIDTH = (0.45, 2.4)
STROKE_ANGLE = (20.0, 78.0)    # degrees above the horizontal, rising to the right (Petaluma: 27)
STROKE_THICK = (0.18, 0.85)    # ink across the stroke
STROKE_CENTRE = 0.85           # from the middle line, at most
DOT_SIZE = (0.2, 0.85)         # a dot's width and height
DOT_FILL = 0.45                # share of its box a dot inks, at least
DOT_SPACE = 0.38               # how far a dot may stand from the middle of its space
DOT_REACH = 1.4                # how far beyond the strokes' ends a dot may stand, in spaces
CLEAR = 0.35                   # ink allowed elsewhere in the bar: a speck, not a mark (spaces^2)
LINE_LEFTOVER = 0.5            # a mark no taller than this, on a staff line, is what is left of the line
REPEAT_DOTS = 1.2              # a dot this close to a bar line, in the two middle spaces, is a repeat's dot
HEAD_STROKES = 4.0             # how far into a staff a stroke is still its start or its clef's
HEAD_GAP = 2.5                 # at a line's head: the clear stretch left of the sign, at least
CORE = 0.45                    # the dark core: darker than this share of the way from the ink to the paper
OPEN = 0.26                    # what is thinner than this (in spaces) is no part of a stroke or dot
SPAN_MIN = 2.0                 # a bar, in spaces, at least, between two bar lines
LINE_END_SPAN = 12.0           # a line ends at a bar line closer than this (spaces) to the end of homr's staff:
                               # the stretch past it is margin, no bar. On the 1,184 cached frames homr's grid
                               # runs on past a line's end bar line into blank margin by up to 10.6 (a phone
                               # picture; 11.5 over a screen's dark edge), while the narrowest bar beside a
                               # sign is 5.23: they overlap, so the level sits above every margin seen. A real
                               # last bar narrower than this after a sign is taken for margin: not painted,
                               # its count not sure, and doubted with the next line's first bars (mark_bars)
LINE_INK_SPAN = 8.0            # a stretch at least this wide (spaces), under LINE_END_SPAN, between a bar line and
                               # the end of homr's staff is a real last bar when LINE_INK_LINES of its five staff
                               # lines are inked over LINE_INKED of it, each line darker than the paper of the
                               # spaces beside it by LINE_CONTRAST of the page's ink-to-paper range (a margin is
                               # blank; a screen's dark edge is dark everywhere, no line stands out of it)
LINE_CLOSE = 1.5               # and when a bar line stands this close (spaces) to the end of homr's staff: no bar
                               # line at its end, no bar
LINE_INK_LINES = 4
LINE_INKED = 0.8
LINE_CONTRAST = 0.35
LINE_FULL = 0.6                # a column dark over this share of the staff's height, and over half of one
LINE_END = 0.5                 # of its outer spaces' outer halves, is a bar line (the finder may have missed
                               # it): on the cached frames the signs off a bar line reach 0.45 at most, the
                               # bar lines through a sign 0.94 at least
EXTRA_STROKE = 1.0             # ink this tall (spaces) between a two-stroke sign's dots, none of its strokes,
                               # may be thin strokes of a sign of four: count not sure (two-stroke finds on
                               # the cached frames: 0.84 at most; a four-bar sign's thin outer strokes 1.2)
FIGURE_GAP = 0.6               # marks above the staff closer than this (spaces) side by side are one piece of print
FIGURE_ASPECT = 2.0            # a figure over a sign (one or two digits, perhaps in brackets) is no wider than this
                               # many times its height: 1.45 at most seen (a blurred "(2)"),
                               # a word is wider (Fine over a sign of ours: 2.65)
FIGURE_WIDE = 4.0              # nor wider than this (spaces): 3.2 at most seen
FIGURE_OFF = 1.2               # and its middle no farther than this from the sign's
FIGURE_BRACKET = 0.45          # a bracket around a figure is no wider than this share of its height
FIGURE_HIGH = 4.5              # and wholly below a line this high (spaces) above the staff, and below the middle of
                               # the gap to the staff above (a stem down or a dynamic of that staff is its print):
                               # ink that reaches that line is no figure. The finder's band stops at this height.
                               # Figures' tops: 2.8 spaces at most on our pages, 4.26 on a phone photo of a printed
                               # part; gaps between staves on real pages 5.2-5.8 spaces (piano 3.2)
HEAD_SPAN = 12.0               # a start repeat this close (spaces) to the start of homr's staff, with no bar line before
                               # it, opens the line's first bar: clef, key and time stand before it, no bar
ACROSS_CLEAR = 1.5             # a bar line inside a bar box of the reading, this far (spaces) or more from both its
                               # edges, says the box is not one printed bar (layout's edges are homr's strokes
                               # averaged, up to about a space off; the narrowest bar beside a sign is 5.2)
TRACE = None                   # a list: every candidate stroke and why it was kept or not (study only)


def _otsu(values):
    hist = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 128
    cum = np.cumsum(hist)
    mean = np.cumsum(hist * np.arange(256))
    best, level = -1.0, 128
    for t in range(1, 255):
        w0, w1 = cum[t], total - cum[t]
        if w0 == 0 or w1 == 0:
            continue
        m0, m1 = mean[t] / w0, (mean[-1] - mean[t]) / w1
        between = w0 * w1 * (m0 - m1) ** 2
        if between > best:
            best, level = between, t
    return level


def _ink(gray, space):
    """Dark ink of a band, robust to uneven light: darker than the local paper by a margin."""
    import cv2

    block = max(15, int(space * 4) | 1)
    local = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 12)
    level = _otsu(gray)
    return (local > 0) & (gray < max(level, 60) + 25)


def _grid(staff):
    """A staff as [(x, [five line ys])] left to right."""
    if len(staff) == 4 and not isinstance(staff[0], (list, tuple)):
        x0, y0, x1, y1 = staff
        rows = [y0 + k * (y1 - y0) / 4.0 for k in range(5)]
        return [(float(x0), rows), (float(x1), rows)]
    return sorted(((float(x), [float(v) for v in ys]) for x, ys in staff), key=lambda p: p[0])


def _lines_at(grid, x):
    """The five line ys of a staff at x, between its grid points; flat beyond them."""
    if x <= grid[0][0]:
        return grid[0][1]
    for (xa, ya), (xb, yb) in zip(grid, grid[1:]):
        if x <= xb:
            t = (x - xa) / (xb - xa) if xb > xa else 0.0
            return [a + t * (b - a) for a, b in zip(ya, yb)]
    return grid[-1][1]


def _lines(ink, guesses, space):
    """The five line rows of a staff in a band, each looked for near its guess; None when not five."""
    rows = ink[:, :].mean(axis=1)
    lines = []
    for guess in guesses:
        lo, hi = int(max(0, guess - space * 0.35)), int(min(len(rows), guess + space * 0.35 + 1))
        if hi <= lo:
            return None
        window = rows[lo:hi]
        at = lo + int(np.argmax(window))
        if window.max() < 0.25:
            return None
        lines.append(at)
    return lines


def _components(mask):
    import cv2

    count, labels, stats, centres = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return count, labels, stats, centres


def _stroke(labels, index, stat, space, middle):
    """Shape of a component as a stroke of the sign, or None."""
    x, y, w, h, area = (int(v) for v in stat)
    if not (STROKE_HEIGHT[0] * space <= h <= STROKE_HEIGHT[1] * space):
        return None
    if not (STROKE_WIDTH[0] * space <= w <= STROKE_WIDTH[1] * 2.2 * space):
        return None
    ys, xs = np.nonzero(labels[y:y + h, x:x + w] == index)
    if len(xs) < 6:
        return None
    centre_y = y + ys.mean()
    if abs(centre_y - middle) > STROKE_CENTRE * space:
        return None
    # strokes side by side: count the ink runs across the band's middle rows
    runs = []
    for row in range(max(0, int(centre_y - y - space * 0.25)), min(h, int(centre_y - y + space * 0.25) + 1)):
        line = labels[y + row, x:x + w] == index
        edges = np.diff(np.concatenate(([0], line.astype(np.int8), [0])))
        runs.append(int((edges == 1).sum()))
    slashes = int(np.median(runs)) if runs else 0
    if slashes < 1 or slashes > 4:
        return None
    # one stroke's shape: from the leftmost run, follow the component's left edge
    cov = np.cov(np.vstack((xs, -ys)))
    if slashes == 1:
        vals, vecs = np.linalg.eigh(cov)
        major = vecs[:, int(np.argmax(vals))]
        angle = math.degrees(math.atan2(major[1], major[0]))
        if angle < 0:
            angle += 180.0
        length = 4.0 * math.sqrt(max(vals.max(), 1e-6))
        thick = area / max(length, 1.0)
    else:
        # parallel strokes: each row's runs drift right as the rows go up
        lefts = []
        for row in range(h):
            line = np.nonzero(labels[y + row, x:x + w] == index)[0]
            if len(line):
                lefts.append((row, line[0], line[-1]))
        if len(lefts) < 4:
            return None
        r = np.array([item[0] for item in lefts], dtype=np.float64)
        left = np.array([item[1] for item in lefts], dtype=np.float64)
        slope = np.polyfit(-r, left, 1)[0]      # x per row going up
        angle = math.degrees(math.atan2(1.0, slope)) if slope > 0 else 90.0 + math.degrees(math.atan2(-slope, 1.0))
        thick = area / max(slashes * h / max(math.sin(math.radians(angle)), 0.2), 1.0)
    if not (STROKE_ANGLE[0] <= angle <= STROKE_ANGLE[1]):
        return None
    if not (STROKE_THICK[0] * space <= thick <= STROKE_THICK[1] * space):
        return None
    if area > 0.72 * w * h or area < 0.12 * w * h:
        return None
    return {"slashes": slashes, "box": (x, y, w, h), "angle": angle}


def _why_not(labels, index, stat, space, middle):
    """The first test of _stroke a component fails (study only)."""
    x, y, w, h, area = (int(v) for v in stat)
    ys, xs = np.nonzero(labels[y:y + h, x:x + w] == index)
    return dict(h=round(h / space, 2), w=round(w / space, 2), fill=round(area / max(w * h, 1), 2),
                centre=round((y + ys.mean() - middle) / space, 2) if len(ys) else None)


def _dot(stat, space):
    x, y, w, h, area = (int(v) for v in stat)
    if not (DOT_SIZE[0] * space <= w <= DOT_SIZE[1] * space and DOT_SIZE[0] * space <= h <= DOT_SIZE[1] * space):
        return False
    if max(w, h) > 1.8 * min(w, h):
        return False
    return area >= DOT_FILL * w * h


def _bar_lines(ink, lines, space, thickness):
    """x ranges (lo, hi) of vertical strokes that run from the top line to the bottom line."""
    top, bottom = lines[0] - thickness, lines[4] + thickness
    column = ink[max(0, top):bottom + 1, :]
    # a picture may lean: a row counts as dark when the column or one of its two neighbours is
    wide = column.copy()
    wide[:, 1:] |= column[:, :-1]
    wide[:, :-1] |= column[:, 1:]
    full = wide.mean(axis=0) >= 0.9
    found = []
    x = 0
    n = len(full)
    while x < n:
        if full[x]:
            start = x
            while x < n and full[x]:
                x += 1
            if x - start <= max(3, space * 0.9):
                found.append((start, x - 1))
        else:
            x += 1
    return found


def find(gray, staves):
    """Every bar repeat sign on the image, staff by staff (see the module's docstring)."""
    import cv2

    signs = []
    height, width = gray.shape[:2]
    for staff_index, staff in enumerate(staves):
        grid = _grid(staff)
        x0, x1 = int(round(grid[0][0])), int(round(grid[-1][0]))
        y0 = min(ys[0] for _x, ys in grid)
        y1 = max(ys[4] for _x, ys in grid)
        space = float(np.median([(ys[4] - ys[0]) / 4.0 for _x, ys in grid]))
        if space < 4 or x1 - x0 < space * 6:
            continue
        top = max(0, int(y0 - space * FIGURE_HIGH))
        bottom = min(height, int(y1 + space * 1.5))
        left = max(0, int(x0 - space))
        right = min(width, int(x1 + space))
        band = np.ascontiguousarray(gray[top:bottom, left:right])
        ink = _ink(band, space)
        # the dark core of the ink: a blurred picture's lines are grey, its signs stay dark
        paper = float(np.median(band))
        core_level = float(np.percentile(band, 1.0))
        core = band < core_level + CORE * (paper - core_level)
        marks = np.zeros_like(ink)
        line_rows = np.full((ink.shape[1], 5), -1, dtype=np.int32)
        bars = []
        # each stretch of the staff on its own: the lines of a photo are not straight across the page
        step = max(int(space * 10), 8)
        for start in range(0, ink.shape[1], step):
            lo, hi = max(0, start - int(space * 2)), min(ink.shape[1], start + step + int(space * 2))
            piece = ink[:, lo:hi]
            guesses = [y - top for y in _lines_at(grid, left + (lo + hi) / 2.0)]
            lines = _lines(piece, guesses, space)
            if lines is None:
                continue
            local = (lines[4] - lines[0]) / 4.0
            thickness = max(1, int(round(local * 0.14)))
            # staff lines out (long level runs), strokes that cross them kept (tall runs)
            level = cv2.morphologyEx(piece.astype(np.uint8), cv2.MORPH_OPEN,
                                     np.ones((1, max(3, int(local * 2.5))), np.uint8)) > 0
            level = cv2.dilate(level.astype(np.uint8), np.ones((3, 1), np.uint8)) > 0
            tall = cv2.morphologyEx(piece.astype(np.uint8), cv2.MORPH_OPEN,
                                    np.ones((2 * thickness + 3, 1), np.uint8)) > 0
            own = slice(start - lo, min(hi, start + step) - lo)
            kept = (piece & ~level) | (piece & level & tall)
            marks[:, start:start + kept[:, own].shape[1]] = kept[:, own]
            line_rows[start:start + kept[:, own].shape[1]] = lines
            for a, b in _bar_lines(piece, lines, local, thickness):
                if own.start <= (a + b) // 2 < own.stop:
                    bars.append((lo + a, lo + b))
        bars.sort()
        for a, b in bars:
            # a bar line out; what crosses it (the strokes of a sign centred on it) bridged
            # (a slanted stroke meets the line a little higher on its right: allow for that)
            before = marks[:, max(0, a - 1)].astype(np.uint8)
            after = marks[:, min(marks.shape[1] - 1, b + 1)].astype(np.uint8)
            reach = np.ones((2 * (b - a + 2) + 1, 1), np.uint8)
            near_before = cv2.dilate(before[:, None], reach)[:, 0] > 0
            near_after = cv2.dilate(after[:, None], reach)[:, 0] > 0
            bridge = ((before > 0) & near_after) | ((after > 0) & near_before)
            marks[:, a:b + 1] = bridge[:, None]
        head = x0 - left     # the staff's left end in the band
        # the middle of the gap to the staff above, column by column (band rows; none: -inf)
        columns = np.arange(left, right, dtype=np.float64)
        own_top = np.interp(columns, [x for x, _ys in grid], [ys[0] for _x, ys in grid])
        ceiling = np.full(len(columns), -np.inf)
        for other_index, other in enumerate(staves):
            if other_index == staff_index:
                continue
            other_grid = _grid(other)
            xs = [x for x, _ys in other_grid]
            bottom_other = np.interp(columns, xs, [ys[4] for _x, ys in other_grid])
            over = (columns >= xs[0]) & (columns <= xs[-1]) & (bottom_other < own_top)
            ceiling = np.where(over, np.maximum(ceiling, (bottom_other + own_top) / 2.0 - top), ceiling)
        if TRACE is not None:
            TRACE.append(dict(staff=staff_index, x=-1, why="marks", marks=marks, left=left, top=top, bars=bars))
        for sign in _signs_in(marks, line_rows, space, bars, head, (staff_index, left), marks & core, ceiling):
            sign.update(staff=staff_index, x=round(left + sign["x"], 1), y=round(top + sign["y"], 1),
                        left=None if sign["left"] is None else round(left + sign["left"], 1),
                        right=None if sign["right"] is None else round(left + sign["right"], 1),
                        lo=round(left + sign["lo"], 1), hi=round(left + sign["hi"], 1), space=round(space, 2),
                        barLines=[round(left + (a + b) / 2.0, 1) for a, b in bars], ends=[x0, x1])
            signs.append(sign)
    return signs


def _note(where, x, why, **more):
    if TRACE is not None:
        TRACE.append(dict(staff=where[0], x=round(where[1] + x, 1), why=why, **more))


def _signs_in(marks, line_rows, space, bars, head, where=(0, 0), shapes=None, ceiling=None):
    import cv2

    # every mark, for what else stands in the bar
    _count, _labels, all_stats, _centres = _components(marks)
    other = [index for index in range(1, _count) if all_stats[index][4] >= max(3, space * space * 0.04)]
    # the shapes, with what is thinner than a dot or a stroke taken off (a blurred line's leftovers
    # that tie a dot to the stroke)
    size = max(3, int(round(space * OPEN)))
    opened = cv2.morphologyEx((marks if shapes is None else shapes).astype(np.uint8), cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0
    count, labels, stats, centres = _components(opened)
    strokes, dots = [], []
    for index in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[index][:5])
        if area < max(3, space * space * 0.04):
            continue
        lines = line_rows[min(len(line_rows) - 1, x + w // 2)]
        if lines[0] < 0:
            continue
        shape = _stroke(labels, index, stats[index][:5], space, lines[2])
        if shape is None and TRACE is not None and 1.0 * space <= h <= 3.2 * space and w >= 0.4 * space:
            _note(where, x + w / 2, "not a stroke", box=[x, y, w, h], space=round(space, 1),
                  why2=_why_not(labels, index, stats[index][:5], space, lines[2]))
        if shape is not None:
            _note(where, x + w / 2, "stroke", box=[x, y, w, h], slashes=shape["slashes"], angle=round(shape["angle"]))
            strokes.append((index, shape, lines))
        elif _dot(stats[index][:5], space):
            dots.append((index, x + w / 2.0, y + h / 2.0))
    # strokes side by side are one sign: two or four of them say two or four bars
    groups = []
    for index, shape, lines in sorted(strokes, key=lambda item: item[1]["box"][0]):
        x, y, w, h = shape["box"]
        if groups:
            last = groups[-1]
            lx, ly, lw, lh = last["box"]
            px, pw = last["last"]
            # the next stroke starts a little right of the last one, and touches it or nearly
            if 0.25 * space <= x - px and x - (px + pw) <= 0.9 * space \
                    and abs((y + h / 2) - (ly + lh / 2)) <= 0.4 * space and abs(h - lh) <= 0.4 * space:
                last["last"] = (x, w)
                last["parts"].append(index)
                last["slashes"] += shape["slashes"]
                last["box"] = (lx, min(y, ly), x + w - lx, max(y + h, ly + lh) - min(y, ly))
                continue
        groups.append(dict(parts=[index], slashes=shape["slashes"], box=(x, y, w, h), lines=lines, last=(x, w)))
    found = []
    for group in groups:
        index, lines = group["parts"][0], group["lines"]
        shape = dict(slashes=group["slashes"], box=group["box"])
        if shape["slashes"] not in (1, 2, 4):
            _note(where, shape["box"][0], "strokes", slashes=shape["slashes"])
            continue
        x, y, w, h = shape["box"]
        upper = (lines[1] + lines[2]) / 2.0
        lower = (lines[2] + lines[3]) / 2.0
        left_dot = [d for d in dots if x - DOT_REACH * space <= d[1] <= x + w * 0.45
                    and abs(d[2] - upper) <= DOT_SPACE * space]
        right_dot = [d for d in dots if x + w * 0.55 <= d[1] <= x + w + DOT_REACH * space
                     and abs(d[2] - lower) <= DOT_SPACE * space]
        if not left_dot or not right_dot:
            _note(where, x + w / 2, "dots", left=bool(left_dot), right=bool(right_dot),
                  near=[(round(d[1] - x, 1), round(d[2] - upper, 1)) for d in dots if abs(d[1] - x - w / 2) < 3 * space])
            continue
        ld = min(left_dot, key=lambda d: abs(d[2] - upper))
        rd = min(right_dot, key=lambda d: abs(d[2] - lower))
        sign_lo = min(x, ld[1] - space * 0.4)
        sign_hi = max(x + w, rd[1] + space * 0.4)
        centre = (sign_lo + sign_hi) / 2.0
        through = [b for b in bars if sign_lo < (b[0] + b[1]) / 2.0 < sign_hi]
        on_bar = bool(through) and abs((through[0][0] + through[0][1]) / 2.0 - centre) <= space
        left_bar = max((b for b in bars if b[1] < sign_lo), default=None, key=lambda b: b[1])
        right_bar = min((b for b in bars if b[0] > sign_hi), default=None, key=lambda b: b[0])
        # the first bar of a line: no bar line before it but the staff's own start (a clef's stem may
        # pass for one: it stands within the first spaces of the staff)
        at_head = left_bar is None or left_bar[1] <= head + space * HEAD_STROKES
        # nothing else on the staff between the bar lines (at a line's head: a clear stretch left of it)
        # the marks the sign is made of: those inside its own box
        box_lo, box_hi = sign_lo - 0.25 * space, sign_hi + 0.25 * space
        box_top, box_bottom = min(y, ld[2] - 0.5 * space) - 0.25 * space, max(y + h, rd[2] + 0.5 * space) + 0.25 * space
        sign_parts = {i for i in other
                      if all_stats[i][0] >= box_lo and all_stats[i][0] + all_stats[i][2] <= box_hi
                      and all_stats[i][1] >= box_top and all_stats[i][1] + all_stats[i][3] <= box_bottom}
        lo = (left_bar[1] + 1) if left_bar else 0
        hi = right_bar[0] if right_bar else marks.shape[1]
        clutter_left = clutter_right = 0.0
        nearest_left = None
        opens = set()       # the middle spaces holding a repeat's dot right of the bar line before the sign (|:)
        for other_index in other:
            if other_index in sign_parts:
                continue
            ox, oy, ow, oh, oa = (int(v) for v in all_stats[other_index][:5])
            if oy + oh < lines[0] - space * 0.2 or oy > lines[4] + space * 0.2:
                continue    # above or below the staff: a figure, a word, a dynamic
            if ox + ow <= lo or ox >= hi:
                continue
            if oh <= LINE_LEFTOVER * space and min(abs(oy + oh / 2.0 - row) for row in lines) <= 0.25 * space:
                continue    # a piece of a staff line the line removal left (a photo's thick, uneven lines)
            if _dot(all_stats[other_index][:5], space) and min(abs(oy + oh / 2.0 - (lines[1] + lines[2]) / 2.0),
                                                               abs(oy + oh / 2.0 - (lines[2] + lines[3]) / 2.0)) \
                    <= DOT_SPACE * space and (ox <= lo + REPEAT_DOTS * space or ox + ow >= hi - REPEAT_DOTS * space):
                if left_bar and ox <= lo + REPEAT_DOTS * space:
                    opens.add(oy + oh / 2.0 < lines[2])
                continue    # a repeat sign's dot, beside the bar line (|: or :|)
            if ox + ow / 2.0 < centre:
                clutter_left += oa
                nearest_left = max(nearest_left or 0, ox + ow)
            else:
                clutter_right += oa
        if clutter_right > CLEAR * space * space:
            _note(where, centre, "clutter right", ink=round(clutter_right / space / space, 2))
            continue
        if clutter_left > CLEAR * space * space:
            if not at_head or nearest_left is None or sign_lo - nearest_left < HEAD_GAP * space:
                _note(where, centre, "clutter left", ink=round(clutter_left / space / space, 2), head=at_head)
                continue
        # ink between the dots that is none of the strokes counted (thin strokes of a sign of four, the
        # opening took off): as tall as a stroke, the count is not sure
        extra = _extra_ink(marks, labels, group["parts"], (ld[0], rd[0]), (ld[1], rd[1]), lines, space)
        roof = lines[0] - space * FIGURE_HIGH
        if ceiling is not None and len(ceiling):
            roof = max(roof, float(ceiling[min(len(ceiling) - 1, max(0, int(centre)))]))
        figure = _figure(all_stats, other, lines, centre, space, where, max(0.0, roof))
        found.append({
            "x": centre,
            "y": float(lines[2]),
            "slashes": shape["slashes"],
            "onBarLine": on_bar,
            "figure": figure,
            "left": (left_bar[0] + left_bar[1]) / 2.0 if left_bar and not at_head else None,
            "head": at_head,
            "right": (right_bar[0] + right_bar[1]) / 2.0 if right_bar else None,
            "opens": len(opens) == 2,      # the bar line before it starts a repeat: a dot in each middle space
            "lo": sign_lo,
            "hi": sign_hi,
            "extra": round(extra, 2),
        })
    return found


def _figure(stats, other, lines, centre, space, where=(0, 0), roof=None):
    """Whether a figure is printed over the sign: a number (a count of times, a series' number) centred above
    it, not a word. The marks above the staff side by side are joined into one piece of print (letters,
    digits, a word's dots); the piece over the sign is a figure when, its brackets left out, it is no wider
    than FIGURE_ASPECT times its height and FIGURE_WIDE, and centred over the sign within FIGURE_OFF (a
    word, Fine, D.S., a lyric or a volta's bracket, is wider). Only marks wholly below the row FIGURE_HIGH
    spaces above the staff, and whose middle is below `roof` (that row, or the middle of the gap to the staff
    above when lower), are looked at: one whose middle is above it is print of what lies above."""
    if roof is None:
        roof = lines[0] - space * FIGURE_HIGH
    above = []
    for index in other:
        ox, oy, ow, oh, _oa = (int(v) for v in stats[index][:5])
        # (its middle under the roof: a figure on a tight page may reach past the middle of the gap to the
        # staff above, the end of that staff's stem or dynamic does not reach down that far; its top under
        # the band's own limit, FIGURE_HIGH)
        if oy + oh < lines[0] + space * 0.1 and oy > lines[0] - space * FIGURE_HIGH + 0.5 and oy + oh / 2.0 > roof:
            above.append([ox, oy, ox + ow, oy + oh])
    seeds = [b for b in above if abs((b[0] + b[2]) / 2.0 - centre) < space * 1.2
             and b[3] - b[1] >= space * 0.8 and b[2] - b[0] < space * 2]
    if not seeds:
        return False
    seed = min(seeds, key=lambda b: abs((b[0] + b[2]) / 2.0 - centre))
    piece, members = list(seed), [seed]
    joined = True
    while joined:
        joined = False
        for b in above:
            if any(b is m for m in members):
                continue
            if max(b[0] - piece[2], piece[0] - b[2]) <= FIGURE_GAP * space \
                    and max(b[1] - piece[3], piece[1] - b[3]) <= FIGURE_GAP * space:
                piece = [min(piece[0], b[0]), min(piece[1], b[1]), max(piece[2], b[2]), max(piece[3], b[3])]
                members.append(b)
                joined = True
    # a figure printed in brackets ("(2)", a series' number): the brackets are no part of its width. A
    # bracket: a mark at either end of the piece, as tall as it, thin (FIGURE_BRACKET of its height)
    inner = sorted(members, key=lambda b: b[0])
    tall = piece[3] - piece[1]

    def bracket(b):
        return b[2] - b[0] <= FIGURE_BRACKET * (b[3] - b[1]) and b[3] - b[1] >= 0.8 * tall

    if len(inner) >= 3 and bracket(inner[0]) and bracket(inner[-1]):
        inner = inner[1:-1]
    wide = (max(b[2] for b in inner) - min(b[0] for b in inner)) / space
    off = abs((piece[0] + piece[2]) / 2.0 - centre) / space
    _note(where, centre, "figure", wide=round(wide, 2), off=round(off, 2), tall=round(tall / space, 2),
          seeds=len(seeds), brackets=len(inner) < len(members))
    return wide <= FIGURE_ASPECT * tall / space and wide <= FIGURE_WIDE and off <= FIGURE_OFF


def _extra_ink(marks, labels, parts, dots, dot_xs, lines, space):
    """The tallest piece of ink (in spaces) between the sign's two dots, on the staff, that is neither its
    counted strokes nor its dots (nor their edges)."""
    import cv2

    x0, x1 = int(dot_xs[0] + 0.3 * space), int(dot_xs[1] - 0.3 * space) + 1
    y0, y1 = max(0, int(lines[0] - 0.2 * space)), int(lines[4] + 0.2 * space) + 1
    if x1 <= x0 or y1 <= y0:
        return 0.0
    own = np.isin(labels[y0:y1, x0:x1], list(parts) + list(dots)).astype(np.uint8)
    size = max(3, int(round(space * OPEN)) + 2)
    own = cv2.dilate(own, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0
    rest = (marks[y0:y1, x0:x1] & ~own).astype(np.uint8)
    count, _labels, stats, _c = cv2.connectedComponentsWithStats(rest, connectivity=8)
    return max((float(stats[i][3]) / space for i in range(1, count)), default=0.0)


# ---- what the reader does with a sign --------------------------------------------------------------
#
# The staff model reads a bar that holds a sign as notes that are not on the page, or merges it with its
# neighbours (a phone screenshot of one staff: 19 bars printed, 12 delivered). Before the model reads, each sign is
# painted over with what it stands for, as far as the model can read it: a whole-bar rest in each bar
# it repeats, the staff lines and the bar line through a sign of two bars kept. The model then reads one
# bar for each (that page: 10 bars read, 15 after, as printed). Which bars those are, and whether the
# count is certain, goes to conf.json (`barRepeat` on the bars, mark_bars); the server copies the bars they
# repeat into them, or doubts them (oudsheet/engines/picture_bar_repeats.py).
#
# How many bars a sign stands for (the PDF route's rule, vector/rhythm.py, and every answer of the gate
# sets that prints one: three printed pages, four signs):
#   one stroke, inside a bar                  one bar
#   two strokes, inside a bar                 one bar (a style of one-bar sign; TWO_SLASHES_ARE_TWO_BARS)
#   two or four strokes over a bar line       two or four bars, half on each side of it
#   one stroke over a bar line                unclear: on the made pages these were all signs of two or
#                                             four strokes run together (blur); painted as two bars, not
#                                             sure
#   four strokes inside a bar                 unclear: painted as one bar, not sure

PAINTED = []   # [page key, [painted sign], error or None]: the signs of the page being read (mark_bars)


def _bars_of(sign):
    """(the x of each bar the sign stands for on its staff, sure, bar line through it or None, each bar's
    (left, right) edges, how many of its bars stand on the next line). A sign inside one bar puts its rest
    where the sign is. A sign of two or four bars centred on a line's last bar line stands for bars on
    the next line too: the stretch past that bar line is no bar, only the bars before it are its bars
    here, its count is not sure, and the bars it leaves for the next line are counted (`next`). A line
    ends at a bar line closer to the end of homr's staff than LINE_END_SPAN."""
    x, space = sign["x"], sign["space"]
    lines = sorted(sign.get("barLines") or [])
    start, end = sign["ends"]
    sign["outer"] = []
    inked = sign.get("inkedEnds") or ()

    def line_end(edge):
        """Whether the line ends at the bar line at `edge`: closer than LINE_END_SPAN to homr's staff end, and
        not a real last bar inked past it (LINE_INK_SPAN, found by paint)"""
        if end - edge >= LINE_END_SPAN * space:
            return False
        return not (end - edge >= LINE_INK_SPAN * space and any(abs(edge - b) < 0.5 for b in inked))

    if not sign["onBarLine"]:
        lo = sign["left"] if sign["left"] is not None else max(start, x - 4 * space)
        hi = sign["right"] if sign["right"] is not None else min(end, x + 4 * space)
        return [x], sign["slashes"] in (1, 2), None, [(lo, hi)], 0
    through = min(lines, key=lambda b: abs(b - x)) if lines else x
    before = [b for b in lines if b < through - space]
    after = [b for b in lines if b > through + space]
    edges_left = ([start] + before)[::-1]      # nearest first
    edges_right = after + [end]
    half = 2 if sign["slashes"] == 4 else 1
    sure = sign["slashes"] in (2, 4)
    left_spans, right_spans = [], []
    edge = through
    for k in range(min(half, len(edges_left))):
        if edge - edges_left[k] < SPAN_MIN * space:
            break
        left_spans.insert(0, (edges_left[k], edge))
        edge = edges_left[k]
    edge = through
    for k in range(min(half, len(edges_right))):
        if line_end(edge):
            break         # the line ends at this bar line: past it is margin (LINE_END_SPAN)
        if edges_right[k] - edge < SPAN_MIN * space:
            break
        right_spans.append((edge, edges_right[k]))
        edge = edges_right[k]
    beyond = 0
    counted = sure        # before the ink beside the strokes: OUTER below looks at both
    if sure and sign["slashes"] == 2 and (sign.get("extra") or 0) >= EXTRA_STROKE:
        sure = False      # ink beside the strokes counted: perhaps a sign of four
    if len(left_spans) < half or len(right_spans) < half:
        sure = counted = False
        if len(right_spans) < half and line_end(edge):
            beyond = half - len(right_spans)    # the line ends: the rest of its bars begin the next
    spans = left_spans + right_spans
    if right_spans and abs(right_spans[-1][1] - end) < 1:
        sure = counted = False      # its last bar ends where homr's staff does, no bar line seen there: perhaps margin
    # the bar beyond each end of a sign of two, both printed empty: perhaps the outer bars of a sign of
    # four whose outer strokes were not counted (paint checks them, and paints and marks all four: OUTER)
    outer = []
    if counted and half == 1 and len(edges_left) > 1 and len(edges_right) > 1:
        outer = [(edges_left[1], edges_left[0]), (edges_right[0], edges_right[1])]
        if min(b - a for a, b in outer) < SPAN_MIN * space or line_end(edges_right[0]):
            outer = []
    sign["outer"] = outer
    return [(a + b) / 2.0 for a, b in spans], sure, through, spans, beyond


def _full_columns(gray, grid, sign):
    """The x of each column of the sign's paint box that is a bar line (LINE_FULL, LINE_END): one the
    finder did not see (a phone's broken bar line) is kept by the paint, and turns the sign into one over
    a bar line, whose count is not sure."""
    space = sign["space"]
    x0, x1 = max(0, int(sign["lo"] - 0.35 * space)), min(gray.shape[1], int(sign["hi"] + 0.35 * space) + 1)
    lines = _lines_at(grid, sign["x"])
    region = gray[max(0, int(lines[0] - 0.6 * space)):int(lines[4] + 0.6 * space) + 1, x0:x1]
    if region.size == 0:
        return []
    level = (float(np.percentile(region, 1)) + float(np.percentile(region, 90))) / 2.0
    full = []
    for x in range(x0, x1):
        ys = _lines_at(grid, x)
        column = gray[:, max(0, x - 1):x + 2].min(axis=1) < level
        top = column[int(ys[0] + 0.15 * space):int(ys[1] - 0.5 * space) + 1]
        bottom = column[int(ys[3] + 0.5 * space):int(ys[4] - 0.15 * space) + 1]
        whole = column[int(ys[0]):int(ys[4]) + 1]
        if whole.size and whole.mean() >= LINE_FULL and max(top.mean() if top.size else 0.0,
                                                            bottom.mean() if bottom.size else 0.0) >= LINE_END:
            full.append(x)
    found, run = [], []
    for x in full:
        if run and x != run[-1] + 1:
            found.append((run[0] + run[-1]) / 2.0)
            run = []
        run.append(x)
    if run:
        found.append((run[0] + run[-1]) / 2.0)
    return found


def _inked_ends(gray, grid, sign):
    """The bar lines of a sign over a bar line, LINE_INK_SPAN to LINE_END_SPAN spaces before the end of homr's
    staff, past which the staff lines are inked (a real last bar, not margin): see LINE_INK_SPAN."""
    if not sign.get("onBarLine"):
        return []
    space = sign["space"]
    start, end = sign["ends"]
    lines = sorted(set(sign.get("barLines") or []))
    near = [b for b in lines if LINE_INK_SPAN * space <= end - b < LINE_END_SPAN * space]
    # a real last bar closes at a bar line where homr's staff ends: staff lines that run on past the line's
    # last bar line with no bar line at their end (ruled paper, a run-on engraving; a frame or a paper
    # edge in that stretch is no closing line) are margin, however inked
    if not near or not any(abs(end - b) <= LINE_CLOSE * space for b in lines):
        return []
    x0, x1 = int(grid[0][0]), int(grid[-1][0])
    ys = _lines_at(grid, (x0 + x1) / 2.0)
    band = gray[max(0, int(ys[0] - space)):int(ys[4] + space), max(0, x0):x1]
    if band.size == 0:
        return []
    paper, ink = float(np.percentile(band, 90)), float(np.percentile(band, 2))
    level, contrast = (paper + ink) / 2.0, LINE_CONTRAST * (paper - ink)
    out = []
    for b in near:
        columns = range(int(b + 0.5 * space), min(gray.shape[1], int(end - 0.5 * space)))
        if not len(columns):
            continue
        dark = [0] * 5
        for x in columns:
            for k, y in enumerate(_lines_at(grid, x)):
                row = int(round(y))
                line = gray[max(0, row - 1):row + 2, x]
                beside = [gray[r, x] for r in (int(round(y - 0.5 * space)), int(round(y + 0.5 * space)))
                          if 0 <= r < gray.shape[0]]
                if line.size and beside and float(line.min()) < level \
                        and min(float(v) for v in beside) - float(line.min()) >= contrast:
                    dark[k] += 1
        if sum(d >= LINE_INKED * len(columns) for d in dark) >= LINE_INK_LINES:
            out.append(b)
    return out


def _clear(gray, grid, span, sign, space):
    """Whether a bar (`span`: its edges) holds nothing on its staff but the sign: no mark taller than
    half a space (staff lines are thinner) outside the sign's box, a repeat's dot beside a bar line
    aside. A rest is painted only into a bar that is clear (the finder checks the bars beside the
    sign; the outer bars of a sign of four bars are checked here)."""
    import cv2

    a, b = int(span[0] + 0.4 * space), int(span[1] - 0.4 * space)
    lines = _lines_at(grid, (span[0] + span[1]) / 2.0)
    top, bottom = max(0, int(lines[0] - 0.2 * space)), int(lines[4] + 0.2 * space) + 1
    if b <= a:
        return False    # no bar: nothing is painted into it
    band = gray[top:bottom, max(0, a):b]
    if band.size == 0:
        return True
    dark, paper = float(np.percentile(band, 1)), float(np.percentile(band, 90))
    ink = (band < (dark + paper) / 2.0).astype(np.uint8)
    lo, hi = int(sign["lo"] - 0.3 * space) - max(0, a), int(sign["hi"] + 0.3 * space) - max(0, a)
    ink[:, max(0, lo):max(0, hi)] = 0
    tall = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((max(2, int(space * 0.45)), 1), np.uint8))
    count, _labels, stats, _c = cv2.connectedComponentsWithStats(tall, connectivity=8)
    other = 0
    for index in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[index])
        near_edge = x <= REPEAT_DOTS * space or x + w >= band.shape[1] - REPEAT_DOTS * space
        if near_edge and _dot(stats[index], space):
            continue
        other += area
    return other <= CLEAR * space * space


def paint(image, staffs, key=None):
    """Find the signs on homr's frame (`image`, its staves `staffs`: homr's systems) and paint each one
    over, in place. Kept in PAINTED for mark_bars. Never raises: a page this fails on before painting is
    read as before (conf.json says why: `barRepeatsError`); one it fails on while painting is read as it
    stands, and mark_bars marks every bar of it for the server to doubt."""
    PAINTED[:] = [key, [], None]
    try:
        import cv2
        grids = [[(float(p.x), [float(v) for v in p.y]) for p in staff.grid]
                 for system in staffs for staff in system.staffs]
        grids = [g for g in grids if len(g) >= 2]
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        signs = find(gray, grids)
        for k, sign in enumerate(signs):
            columns = _full_columns(gray, _grid(grids[sign["staff"]]), sign)
            signs[k] = sign = dict(sign, keep=columns)
            # a bar line under a sign stands in its middle (a sign of two or four is centred on it); one
            # at the box's edge is the sign's own bar's (a dot close to it), kept but not under the sign
            middle = [c for c in columns if abs(c - sign["x"]) <= (sign["hi"] - sign["lo"]) / 4.0]
            if middle and not sign["onBarLine"]:
                # a bar line under a sign the finder took for one inside a bar: over that bar line, unsure
                line = round(min(middle, key=lambda c: abs(c - sign["x"])), 1)
                signs[k] = dict(sign, onBarLine=True, hiddenLine=line,
                                barLines=sorted(set(sign.get("barLines") or []) | {line}))
        for sign in signs:
            sign["inkedEnds"] = _inked_ends(gray, _grid(grids[sign["staff"]]), sign)
        plans = []
        for sign in signs:
            centres, sure, through, spans, beyond = _bars_of(sign)
            if sign["outer"] and all(_clear(gray, _grid(grids[sign["staff"]]), span, sign, sign["space"])
                                     for span in sign["outer"]):
                # the bars beyond a sign of two both printed empty: a sign of four whose outer strokes
                # were not counted, its four bars marked, the count not sure (OUTER); a rest is painted
                # into the two it was found over only (an outer bar may hold notes off the staff)
                spans = [sign["outer"][0]] + spans + [sign["outer"][1]]
                centres, sure = [(a + b) / 2.0 for a, b in spans], False
                sign["unpainted"] = [centres[0], centres[-1]]
            # another column as tall as a bar line in the box of a sign over a bar line, a space or more
            # from it (a double bar line's second line stands 0.6-0.75 from its first): a bar line
            # _bars_of did not count by, perhaps; the count is not sure
            other = through is not None and any(abs(c - through) > 1.0 * sign["space"] for c in sign.get("keep") or [])
            # a figure printed over a sign found inside a bar (a count of times, or a series' number over a sign
            # of one; over a sign of two or four, its "2" or "4": a bar line under it was not seen): what it
            # stands for is not read, the count not sure. Over a sign centred on a bar line it is its own count
            # (the "2" a sign of two is printed with), and says nothing against it
            counted = sign.get("figure") and not sign["onBarLine"]
            plans.append((sign, centres, sure and "hiddenLine" not in sign and not other and not counted,
                          through, spans, beyond))
        plans = [(sign, centres, sure, through, spans, beyond,
                  bool(spans) and all(_clear(gray, _grid(grids[sign["staff"]]), span, sign, sign["space"])
                                      for span in spans))
                 for sign, centres, sure, through, spans, beyond in plans]
        from . import layout
        homr_lines = [(float(b[0]), float(b[1])) for b in layout.RAW.get("barLines") or []]
    except Exception as e:
        PAINTED[2] = f"not looked for: {type(e).__name__}"
        return []
    try:
        for sign, centres, sure, through, spans, beyond, clear in plans:
            # a line-end sign stops at the bar line where its count stops (for a sign of four cut one bar
            # early, the bar line after the one under it)
            stop = spans[-1][1] if beyond and spans and through is not None else through
            _paint_one(image, gray, grids, plans, homr_lines, sign, centres, sure, through, beyond, clear, stop)
    except Exception as e:
        # stopped part way: what was painted stays recorded, and mark_bars marks every bar of the page;
        # stopped before any sign was painted, the page is read as it stands, as when not looked for
        if any(record.get("painted") for record in PAINTED[1]):
            PAINTED[2] = f"painting stopped: {type(e).__name__}"
        else:
            PAINTED[2] = f"not looked for: painting stopped before any paint, {type(e).__name__}"
    return PAINTED[1]


def _paint_one(image, gray, grids, plans, homr_lines, sign, centres, sure, through, beyond, clear, stop=None):
    """One sign of paint(): recorded in PAINTED first, then painted over when its bars are clear (an
    error while painting leaves the record, which says it was to be painted)."""
    import cv2

    grid = _grid(grids[sign["staff"]])
    space = sign["space"]
    lines = _lines_at(grid, sign["x"])
    top, bottom = int(lines[0] - 0.6 * space), int(lines[4] + 0.6 * space) + 1
    x0, x1 = int(sign["lo"] - 0.35 * space), int(sign["hi"] + 0.35 * space) + 1
    region = gray[max(0, top):bottom, max(0, x0):x1]
    if region.size == 0:
        return
    if not clear:
        sure = False   # something else in a bar it stands for: nothing painted, its bars doubted
    # the bar lines inside the staff, to count the sign's bars by: homr's, which mark_bars counts by
    # (homr keeps any stroke at least three units tall: a stem may be among them, paint checks only that
    # it crosses the middle line), and those painted through the signs of two or four bars on the staff;
    # the strokes of a double bar line are one
    start, end = sign["ends"]
    seen = [x for x, y in homr_lines if abs(y - _lines_at(grid, x)[2]) < 1.5 * space]
    seen += [plan[3] for plan in plans if plan[0]["staff"] == sign["staff"] and plan[3] is not None]
    inner = []
    for b in sorted(seen):
        if start + HEAD_STROKES * space < b < end - 1.5 * space and (not inner or b - inner[-1] > space):
            inner.append(b)
    # the line's closing bar line, when homr's staff runs on past it (more than 1.5 spaces, so that it is
    # counted above): the last bar line seen on the staff, by homr or the finder, LINE_END_SPAN or closer
    # to the staff's end. The model's last bar of the line runs on with homr's staff past it
    # a start repeat that opens the line's first bar, the sign's bar: the first bar line of the staff, before
    # the sign with no other between, within HEAD_SPAN of homr's staff start (clef, key and time before it)
    opening = None
    if sign.get("opens") and sign.get("left") is not None and inner and inner[0] < sign["lo"] \
            and inner[0] - start <= HEAD_SPAN * space and abs(inner[0] - sign["left"]) <= 1.5 * space \
            and not any(inner[0] < b < sign["lo"] for b in inner[1:]):
        opening = inner[0]
    every = sorted(set(seen) | set(sign.get("barLines") or []))
    closing = None
    if inner and every[-1] - inner[-1] <= space and end - inner[-1] < LINE_END_SPAN * space:
        closing = inner[-1]
    PAINTED[1].append(dict(staff=sign["staff"], slashes=sign["slashes"], onBarLine=sign["onBarLine"],
                           figure=sign["figure"], sure=sure, count=len(centres), painted=clear, next=beyond,
                           bars=[[round(c, 1), round(_lines_at(grid, c)[2], 1)] for c in centres],
                           barLines=[round(b, 1) for b in inner], space=space,
                           own=None if through is None else round(through, 1),
                           closing=None if closing is None else round(closing, 1),
                           opening=None if opening is None else round(opening, 1)))
    if not clear:
        return
    paper = float(np.percentile(region, 90))
    dark = float(np.percentile(gray[max(0, top):bottom, max(0, x0 - int(4 * space)):x1 + int(4 * space)], 2))
    value = (lambda v: v) if image.ndim == 2 else (lambda v: (v, v, v))
    # a line-end sign: nothing past the bar line where its count stops is touched, not even whited
    # (wherever homr's staff ends)
    stop = through if stop is None else stop
    white_hi = min(x1, int(round(stop)) + 1) if beyond and stop is not None else x1
    image[max(0, top):bottom, max(0, x0):white_hi] = value(int(paper))
    thick = max(1, int(round(space * 0.12)))
    # the staff lines redrawn, never past a line's end bar line when the sign crosses it
    line_hi = min(image.shape[1], x1, int(round(stop)) + 1 if beyond and stop is not None else x1)
    for x in range(max(0, x0), line_hi):
        for y in _lines_at(grid, x):
            image[max(0, int(round(y - thick / 2.0))):int(round(y + thick / 2.0)) + 1, x] = value(int(dark))
    # the bar line through it, and any other column of the box as tall as a bar line, kept (at a line's end,
    # none past its bar line)
    for line in ([through] if through is not None else []) + [c for c in sign.get("keep") or []
                                                               if (through is None or abs(c - through) > 0.5 * space)
                                                               and not (beyond and stop is not None and c > stop)]:
        ys = _lines_at(grid, line)
        cv2.line(image, (int(round(line)), int(round(ys[0]))), (int(round(line)), int(round(ys[4]))),
                 value(int(dark)), max(1, int(round(space * 0.14))))
    for c in centres:
        if c in (sign.get("unpainted") or ()):
            continue
        ys = _lines_at(grid, c)
        cv2.rectangle(image, (int(c - 0.6 * space), int(round(ys[1]))),
                      (int(c + 0.6 * space), int(round(ys[1] + 0.5 * space))), value(int(dark)), -1)


def mark_bars(doc, key, layout_path):
    """Put the signs painted over on the page just read (PAINTED, when it is this page's: `key`) into
    its conf.json `doc`: each bar of the reading a sign stands for gets `barRepeat` on its row of
    `bars` (the rows travel with their bars when the server joins pages), and the page says what was
    painted (`barRepeats`: every sign, with `bars`, the places in the reading of the bars it stands
    for, null where none could be told). A bar's place: the staff the sign is on (layout.json's staff
    boxes), and among that staff's bars in reading order, as many before it as bar lines before the
    sign's bar, when as many bars were read on that staff as its bar lines make; or first, the one bar of
    the staff whose box (layout.json, trust "bar") holds the sign, unless a bar line homr saw stands inside
    that box (two printed bars read as one: see _across). A sign placed by the count after such a box was
    refused is not sure (`boxRefused`), and the bars beside its bars are marked unplaced: the count may be
    off by one there, and is never copied unsaid. A sign painted over whose bars cannot
    be placed marks every bar of its staff (or of the page) `{"sign", "placed": false}`: the server
    doubts them, never leaves a painted rest unsaid. Bars a sign stands for past the page's last line
    are counted in `barRepeatsNextPage`, for the server's page join to mark the next page's first bars.
    `count`: how many bars
    the sign stands for; `sure`: whether that count is certain (see above). Never raises: when painting
    stopped part way, or this fails after a sign was painted, every bar of the page is marked
    `{"placed": false, "error": true}`."""
    try:
        if len(PAINTED) != 3 or PAINTED[0] is not key:
            return
        if PAINTED[2]:
            doc["barRepeatsError"] = PAINTED[2]
        if not PAINTED[1]:
            return
        import json
        layout = None
        try:
            layout = json.loads(layout_path.read_text()) if layout_path is not None and layout_path.is_file() else None
        except Exception:
            layout = None
        rows = {row.get("index"): row for row in doc.get("bars") or [] if isinstance(row, dict)}
        signs = []
        staff_rows = {}
        later = []     # the marks after a sign whose count may be wrong, set over any other (below)
        for number, sign in enumerate(PAINTED[1]):
            places = [None] * len(sign["bars"])
            refused = False
            if layout and layout.get("frame") and layout.get("staves"):
                crop, fw, fh = layout["frame"]["crop"], layout["frame"]["width"], layout["frame"]["height"]
                for k, (x, y) in enumerate(sign["bars"]):
                    ux, uy = crop[0] + x * crop[2] / fw, crop[1] + y * crop[3] / fh
                    staves = [s for s in layout["staves"] if s.get("box") and s["box"][0] <= ux <= s["box"][2]
                              and s["box"][1] <= uy <= s["box"][3]]
                    if len(staves) != 1:
                        continue
                    staff_rows[number] = staves[0].get("bars") or []
                    # the bar whose box (layout.json: drawn from the bar lines the model read) holds it
                    boxes = {row.get("index"): row for row in layout.get("bars") or [] if isinstance(row, dict)}
                    held = [i for i in staff_rows[number] if i in boxes and boxes[i].get("trust") == "bar"
                            and boxes[i].get("box") and boxes[i]["box"][0] <= ux <= boxes[i]["box"][2]]
                    # and that is the sign's own bar: no bar line homr saw on the staff stands inside it (a box
                    # drawn over two printed bars, the one before the sign and the sign's, holds the sign
                    # too; marked there, a rest read in it would be overwritten by a copy). Not inside: a
                    # line within ACROSS_CLEAR of the box's edges, the bar line under the sign itself, the
                    # line's closing bar line that homr's staff runs on past, and the start repeat that opens
                    # the line's first bar, the sign's (see _paint_one)
                    lines_x = [crop[0] + b * crop[2] / fw for b in sign["barLines"]
                               if not any(m is not None and abs(b - m) < 1.0
                                          for m in (sign.get("own"), sign.get("closing"), sign.get("opening")))]
                    clear = ACROSS_CLEAR * sign["space"] * crop[2] / fw if sign.get("space") else None
                    holding = [i for i in held if not _across(boxes[i]["box"], lines_x, clear)]
                    if len(holding) == 1:
                        places[k] = holding[0]
                    elif len(staff_rows[number]) == len(sign["barLines"]) + 1:
                        places[k] = staff_rows[number][sum(1 for b in sign["barLines"] if b < x)]
                        # a box held it but was refused (a bar line inside): the count may be off by one
                        # bar where a bar line was missed before the sign and two bars were read as one
                        refused = refused or len(holding) < len(held)
            if not places or None in places or len(set(places)) != len(places) or places != sorted(places) \
                    or places[-1] - places[0] != len(places) - 1:
                places = [None] * max(1, len(places))   # all of its bars, side by side, or none
            sign = dict({k: v for k, v in sign.items() if k not in ("barLines", "own", "closing", "opening", "space")},
                        bars=places, at=sign["bars"])
            if refused and None not in places:
                # placed by the count after the box that held it was refused: the count is not proved,
                # so its bars are not copied (sure: false) and the bars beside them are doubted
                sign.update(sure=False, boxRefused=True)
                rows_here = staff_rows.get(number) or []
                beside = [max((i for i in rows_here if i < places[0]), default=None),
                          min((i for i in rows_here if i > places[-1]), default=None)]
                for place in beside:
                    if place in rows and "barRepeat" not in rows[place]:
                        rows[place]["barRepeat"] = dict(sign=number, placed=False, beside=True)
            signs.append(sign)
            for k, place in enumerate(places):
                if place in rows:
                    mark = dict(sign=number, of=k, count=sign["count"], sure=sign["sure"],
                                slashes=sign["slashes"], onBarLine=sign["onBarLine"])
                    if sign.get("figure"):
                        # a figure over the sign: what it stands for is not read (the server copies a one-bar
                        # sign once for it, doubted; one not sure for another cause is left as read)
                        mark["figure"] = True
                    if "read" in (rows[place].get("multiRest") or {}):
                        # a rest of several bars placed in the same bar of the reading (multi_rests.mark: the
                        # bar line between them missed): which bars the sign stands for is not known. A bar
                        # only stated near a rest that could not be placed (`stated`) is not that
                        mark.update(sure=False, multiRest=True)
                    held = rows[place].get("barRepeat")
                    if held and held.get("placed", True) is not False:
                        # two signs in one bar of the reading (the two staves of a piano): both kept
                        held.setdefault("others", []).append(mark)
                    else:
                        rows[place]["barRepeat"] = mark
            if None in places and sign.get("painted", True):
                # painted over, but which bar it stood for is not known: every bar of its staff (all
                # the page's, when not even the staff is) is marked unplaced, for the server to doubt
                for place in staff_rows.get(number) or list(rows):
                    if place in rows and "barRepeat" not in rows[place]:
                        rows[place]["barRepeat"] = dict(sign=number, placed=False)
            # a sign whose count may be wrong where its line goes on: one with bars on the next line
            # (`next`: a line-end sign), one over a bar line whose count is not sure, or one over a bar
            # line that could not be placed. Every bar after it on its own staff and the first bars of
            # the next line are marked unplaced, whatever else marks them (after every sign), for the
            # server to doubt: a wrong guess at the line's end is doubted, never delivered silent
            # (a line-end sign whose last bar paint counted from the staff lines inked past its bar line,
            # LINE_INK_SPAN, has `next` 0: when that count is not sure, `wide` alone doubts the next line's
            # first bar)
            spill = sign.get("next") or 0
            wide = sign.get("onBarLine") and (not sign.get("sure") or (None in places and sign.get("painted", True)))
            if wide:
                spill = max(spill, max(1, sign["slashes"] // 2))
            if (spill or wide) and staff_rows.get(number):
                placed = [place for place in places if place is not None]
                for place in staff_rows[number]:
                    if place in rows and (not placed or place > max(placed)):
                        later.append((place, dict(sign=number, placed=False, after=True)))
            if spill and staff_rows.get(number):
                last = max(staff_rows[number])
                after = sorted(i for i in rows if isinstance(i, int) and i > last)[:spill]
                for place in after:
                    later.append((place, dict(sign=number, placed=False, next=True)))
                left = spill - len(after)   # on the page's last line: the next page's first bars
            else:
                left = 0    # its staff not known: the page is doubted bar by bar, the next one is not
            if left:
                doc["barRepeatsNextPage"] = max(doc.get("barRepeatsNextPage") or 0, left)
        for place, mark in later:
            rows[place]["barRepeat"] = mark
        doc["barRepeats"] = signs
        doc["barRepeatsVersion"] = VERSION
        if PAINTED[2] and any(sign.get("painted") for sign in PAINTED[1]):
            _mark_every_bar(doc)   # painting stopped part way: no bar of the page is taken as read
    except Exception as e:
        doc["barRepeatsError"] = f"not written: {type(e).__name__}"
        try:
            if len(PAINTED) == 3 and PAINTED[0] is key and any(sign.get("painted") for sign in PAINTED[1]):
                _mark_every_bar(doc)   # a sign was painted and its marks are not known: every bar doubted
        except Exception:
            pass   # conf.json then says barRepeatsError, which the server reads as the page doubted


def _across(box, lines_x, margin=None):
    """Whether a bar box (x0, y0, x1, y1) has a bar line inside it, more than `margin` (ACROSS_CLEAR spaces;
    without the staff's space, a quarter of the box's height) from both its edges."""
    if margin is None:
        margin = (box[3] - box[1]) / 4.0
    return any(box[0] + margin < x < box[2] - margin for x in lines_x)


def _mark_every_bar(doc):
    """Every bar of the page marked `{"placed": false}` (over any mark it had), for the server to doubt."""
    for row in doc.get("bars") or []:
        if isinstance(row, dict):
            row["barRepeat"] = dict(sign=None, placed=False, error=True)
