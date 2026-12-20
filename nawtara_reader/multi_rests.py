"""Rests of several bars, found on the picture, their number read, written into the reading.

A part that rests for several bars prints one bar for them: a thick bar on the staff's middle line,
closed at each end by a short stroke (from the second line to the fourth, about), with the number of
bars printed over it. The reader's model reads that bar as one whole-bar rest, or a rest of the wrong
length, and the number not at all: the other bars were lost, and nothing said so.

`look` (page.parse_staffs, before the model reads; not on a page read in pairs) finds the shape on
homr's frame, staff by staff, along homr's own staff lines (a tilted picture is followed), and reads
the number over each shape found with homr main's number model (`numbers_v1.onnx`, the file homr main
reads time signatures and these numbers with, held in homr main's tree beside the reader). The model
is loaded only when a shape is found, once a process. `mark` (cli.write_conf) writes what was found
into the page's MusicXML and conf.json. In this version no number is taken as sure (COUNTS_MAY_BE_SURE
off): the number read is recorded, not used, and every shape placed in a bar makes it a rest with no
number, one bar, doubted (the second case below); the model's own rests of N bars lose their N the same
way (_hold_model_counts). With it on:

- the number read surely (COUNT_READS reads, half a space apart: at least two read the same number
  at COUNT_SURE or more, none reads another there; the figure's ink as wide as that many digits; never
  a 1): the bar of the reading that holds the shape becomes a rest of that many bars (no note,
  `<multiple-rest>N</multiple-rest>`), which the server makes N whole-bar rests
  (engines/second.py expand_multi_rests);
- not read surely: the bar becomes a rest with no number (`<multiple-rest/>`): the server
  makes it one whole-bar rest and doubts it ("not sure how many bars this rest lasts");
- a bar of the reading that holds the shape and notes too (a bar line beside the rest was not read):
  the bar keeps what was read and states the rest; the server leaves it as it is and doubts it;
- a shape no bar box holds (layout.json could not place the bars of that part of its staff, or it lies
  between two boxes; or no layout.json, or no staff of it holds the shape): which bar holds it is not
  known, so no bar is made longer; the bars it may be in (see _place and mark) keep what was read and
  state a rest: each doubted.

So a shape found is never delivered as one bar unsaid; a number is never taken unless read surely.
conf.json `multiRests` says what was found and done, each changed row keeps the model's own fields
(`multiRest.read`); a number the model could not read (not loaded, or failed) is not read (`unread` says
why). Never raises: when finding fails the page is read as before (`multiRestsError` "not looked for");
when finding or writing stops after a shape was found ("not finished", "not written") the server doubts
every bar (of the whole piece, when it has several pages).
"""

import os
import time
from pathlib import Path

import numpy as np

VERSION = 1

# the shape, in spaces of its staff
BAR_THICK = (0.3, 1.0)        # the bar's height, through the middle line (its dark core)
CORE = 0.45                   # the dark core: darker than this share of the way from the ink to the paper
BAR_CENTRE = 0.3              # its middle, from the middle line at most (as printed: see BAR_DRIFT)
BAR_DRIFT = 0.5               # from homr's middle line, column by column, at most
BAR_LONG = 2.5                # its length, at least
BAR_GAP = 0.2                 # a break this long (or 2 pixels) in it is no break
STROKE_REACH = (0.6, 1.7)     # an end stroke: the ink through the middle line reaches this far up and down
STROKE_NEAR = 0.8             # from the bar's end, at most
INSIDE_CLEAR = 0.5            # ink inside the staff over the bar, less its lines and the bar (spaces^2), at most
LEVEL = 2.5                   # level ink this long or longer is a staff line or the bar (spaces)
BEAM_REACH = 1.2              # a beam's other bar: a dark run this close above or below the bar (spaces),
BEAM_LINES = 1.6              # thicker than the staff lines by this much (and BAR_THICK's least),
BEAM_SHARE = 0.4              # over more than this share of the bar's length
LINE_KEEP = 0.2               # the staff, inside: its top line to its bottom one, and this much more
# the number
ESTIMATE_REACH = 3            # and the bars read as rests this many bars each side of its estimated place
ESTIMATE_ALL = 4              # a rest no box holds, on a stretch of this many bars or fewer: all of them stated
COUNTS_MAY_BE_SURE = False    # no count is sure: each rest one bar, its count doubted (True: the rules below)
COUNT_SURE = 0.6              # a read counts at this probability (homr main's own level)
COUNT_READS = (-0.5, 0.0, 0.5)  # where the number is read: the shape's middle and half a space each side
CROP_PX, CROP_HALF_WIDTH, CROP_ABOVE, CROP_BELOW = 8, 3, 5, 1   # homr main's crop (number_recognition.py)
# the figure's own shape, so a number read with a digit lost is not taken (its ink over the rest, in spaces)
FIGURE_BOX = (0.0, 4.0, 2.5)  # from the top line, to this far over it; this far each side of the rest's middle
FIGURE_LEVEL = 0.8            # a mark this share of the box's width or wider is the top line (or a beam), not figure
FIGURE_PX = 24                # measured at this many pixels a space
FIGURE_INK = 0.9              # ink: darker than this share of the way from the darkest ink to the paper (a faint
                              # digit, which the model can lose, is ink)
FIGURE_JOIN = 0.6             # a mark this close to the figure: a digit of it when beside it in its row, else foreign
DIGIT_INK = 0.4               # its digits are told apart in ink darker than this share of the way to the paper
DIGIT_ROW = 0.25              # a digit's mark reaches no further over or under the figure's first mark (of its height)
ONE_DIGIT_WIDE = 0.91         # a figure this wide for its height, or wider, is not one digit (made pages, eight
                              # fonts, render and blur: one digit 0.35-0.88, two digits 0.95-1.69, and one "11" 0.78)
TWO_DIGITS_NARROW = 0.75      # a figure narrower than this for its height is not two digits
TWO_DIGITS_WIDE = 1.85        # nor one this wide or wider (made pages: two digits 0.75-1.69, three 1.49-2.34)
MODEL = "numbers_v1.onnx"
VENDORED = Path(__file__).resolve().parent.parent / "vendor" / "homr-main"

FOUND = []      # [page key, [rest], error or None]: the shapes of the page being read (mark)
SESSION = []    # [the number model's session, or None when it could not be loaded]; loaded once
LOADED = {}     # how long the load took, the model's file, why not loaded


def model_path():
    """The number model: NAWTARA_READER_NUMBERS names the file; else homr main's tree
    (NAWTARA_READER_PAIR_HOMR, as for pairs; else vendor/homr-main), homr/number_recognition/."""
    named = os.environ.get("NAWTARA_READER_NUMBERS")
    if named:
        return Path(named)
    tree = Path(os.environ.get("NAWTARA_READER_PAIR_HOMR") or VENDORED)
    return tree / "homr" / "number_recognition" / MODEL


def _session():
    if not SESSION:
        started = time.perf_counter()
        path = model_path()
        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            SESSION.append(ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"]))
            LOADED.update(seconds=round(time.perf_counter() - started, 3), file=path.name)
        except Exception as e:
            SESSION.append(None)
            LOADED.update(error=f"number model not loaded: {type(e).__name__}")
    return SESSION[0]


def _lines(grid, xs):
    """The five line ys of a staff at each x of `xs` (homr's grid: [(x, [five ys])], flat beyond it)."""
    gx = [x for x, _ys in grid]
    return np.stack([np.interp(xs, gx, [ys[k] for _x, ys in grid]) for k in range(5)], axis=1)


def _runs(flags, gap):
    """(start, end) of the runs of True in `flags`, a break of `gap` or fewer False bridged."""
    out = []
    at = np.flatnonzero(flags)
    if not len(at):
        return out
    start = prev = int(at[0])
    for x in at[1:]:
        x = int(x)
        if x - prev - 1 > gap:
            out.append((start, prev))
            start = x
        prev = x
    out.append((start, prev))
    return out


def _through(mask, middle, cols, reach=1):
    """Column by column, the run of `mask` through the middle line (its row, or the nearest within `reach` rows):
    (inked, its top row, its bottom row)."""
    rows = mask.shape[0]
    up = np.zeros(mask.shape, np.int32)
    down = np.zeros(mask.shape, np.int32)
    up[0] = mask[0]
    for r in range(1, rows):
        up[r] = (up[r - 1] + 1) * mask[r]
    down[-1] = mask[-1]
    for r in range(rows - 2, -1, -1):
        down[r] = (down[r + 1] + 1) * mask[r]
    at = middle.copy()
    for distance in range(1, reach + 1):
        for shift in (-distance, distance):
            row = np.clip(middle + shift, 0, rows - 1)
            at = np.where(~mask[at, cols] & mask[row, cols], row, at)
    inked = mask[at, cols]
    return inked, np.where(inked, at - up[at, cols] + 1, 0), np.where(inked, at + down[at, cols] - 1, 0)


def find(gray, grids):
    """Every rest of several bars on the frame: [{staff, x0, x1 (its strokes), x, y (its middle), space}]."""
    import cv2

    from .bar_repeats import _ink

    found = []
    height, width = gray.shape[:2]
    for staff_index, grid in enumerate(grids):
        grid = sorted(((float(x), [float(v) for v in ys]) for x, ys in grid), key=lambda p: p[0])
        if len(grid) < 2:
            continue
        space = float(np.median([(ys[4] - ys[0]) / 4.0 for _x, ys in grid]))
        x0, x1 = int(max(0, grid[0][0])), int(min(width - 1, grid[-1][0]))
        if space < 4 or x1 - x0 < space * 6:
            continue
        top = max(0, int(min(ys[0] for _x, ys in grid) - space * 2.5))
        bottom = min(height, int(max(ys[4] for _x, ys in grid) + space * 2.5) + 1)
        band = np.ascontiguousarray(gray[top:bottom, x0:x1 + 1])
        ink = _ink(band, space)
        # the dark core of the ink: a blurred picture's staff lines are grey and thicken, the bar stays dark
        paper = float(np.median(band))
        core_level = float(np.percentile(band, 1.0))
        core = ink & (band < core_level + CORE * (paper - core_level))
        rows = ink.shape[0]
        # long level ink (the staff lines, the bar itself) out of what is looked at inside the staff
        level = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, max(3, int(space * LEVEL))), np.uint8)) > 0
        xs = np.arange(x0, x1 + 1, dtype=np.float64)
        lines = _lines(grid, xs) - top
        local = (lines[:, 4] - lines[:, 0]) / 4.0
        middle = np.clip(np.round(lines[:, 2]).astype(int), 1, rows - 2)
        cols = np.arange(len(xs))
        up_core = np.zeros(core.shape, np.int32)
        up_core[0] = core[0]
        for r in range(1, rows):
            up_core[r] = (up_core[r - 1] + 1) * core[r]
        # the bar: the dark core's run through the middle line (homr's, or within BAR_DRIFT of it), thick enough
        inked, bar_top, bar_bottom = _through(core, middle, cols, max(1, int(space * BAR_DRIFT)))
        thick = (bar_bottom - bar_top + 1) / local
        centre = ((bar_top + bar_bottom) / 2.0 - lines[:, 2]) / local
        # (centred within BAR_DRIFT of homr's middle line here; on the lines printed, BAR_CENTRE, below)
        bar = inked & (thick >= BAR_THICK[0]) & (thick <= BAR_THICK[1]) & (np.abs(centre) <= BAR_DRIFT)
        # the staff lines' dark core, half its height (the four lines other than the middle one; none where a
        # line is not in the core, as on a blurred picture)
        heights = []
        for k in (0, 1, 3, 4):
            row = np.clip(np.round(lines[:, k]).astype(int), 1, rows - 2)
            on, line_top, line_bottom = _through(core, row, cols)
            heights.append(np.where(on, line_bottom - line_top + 1, 0))
        line_half = float(np.median(np.concatenate(heights))) / 2.0
        # an end stroke: the ink's run through the middle line, up to the second line and down to the fourth
        inked, run_top, run_bottom = _through(ink, middle, cols)
        reach_up = (lines[:, 2] - run_top) / local
        reach_down = (run_bottom - lines[:, 2]) / local
        stroke = inked & (reach_up >= STROKE_REACH[0]) & (reach_up <= STROKE_REACH[1]) \
            & (reach_down >= STROKE_REACH[0]) & (reach_down <= STROKE_REACH[1])
        for a, b in _runs(bar, max(2, int(space * BAR_GAP))):
            if b - a + 1 < space * BAR_LONG:
                continue
            # homr's lines may stray a pixel or two from the lines printed: the middle line is taken from the
            # top and bottom lines as printed over the bar (their level ink nearest homr's; away from the bar)
            seg = np.arange(a, b + 1)
            reach = max(1, int(space * 0.4))
            shifts = []
            for k in (0, 4):
                base = np.round(lines[seg, k]).astype(int)
                counts = [int(level[np.clip(base + o, 0, rows - 1), seg].sum()) for o in range(-reach, reach + 1)]
                if max(counts) >= 0.5 * len(seg):   # the middle of the line's rows
                    shifts.append(float(np.mean([o - reach for o, n in enumerate(counts) if n >= 0.9 * max(counts)])))
            shift = float(np.mean(shifts)) if shifts else 0.0
            # the bar's middle against the printed middle line: halfway between the top and bottom ones
            own = bar[a:b + 1]
            printed = (lines[a:b + 1, 0] + lines[a:b + 1, 4]) / 2.0 + shift
            mid = ((bar_top[a:b + 1] + bar_bottom[a:b + 1]) / 2.0 - printed) / local[a:b + 1]
            if abs(float(np.median(mid[own]))) > BAR_CENTRE:
                continue
            near = int(round(space * STROKE_NEAR))
            left = [c for c in range(max(0, a - near), min(len(xs), a + 2)) if stroke[c]]
            right = [c for c in range(max(0, b - 1), min(len(xs), b + near + 1)) if stroke[c]]
            if not left or not right:
                continue
            sa, sb = left[0], right[-1]
            # nothing else inside the staff over the bar: its lines and the bar left out
            span = cols[max(left) + int(space * 0.3):min(right) - int(space * 0.3)]
            if len(span) < 2:
                continue
            y = np.arange(rows)[:, None]
            unit = local[span][None, :]
            in_staff = (y >= lines[span, 0][None, :] - LINE_KEEP * unit) & (y <= lines[span, 4][None, :] + LINE_KEEP * unit)
            # what is not level (note heads, stems, a rest)
            other = ink[:, span] & ~level[:, span] & in_staff
            # a beam's other bar: a dark run as thick as a bar (thicker than a staff line) just above or below it,
            # over most of its length
            own = bar[a:b + 1]
            half = float(np.median(bar_bottom[a:b + 1][own] - bar_top[a:b + 1][own] + 1)) / 2.0
            # (the bar's middle row along it: from the printed middle line, as homr's may bend)
            off = float(np.median((bar_top[a:b + 1][own] + bar_bottom[a:b + 1][own]) / 2.0 - printed[own]))
            centre_rows = (lines[span, 0] + lines[span, 4]) / 2.0 + shift + off
            beam = max(BAR_THICK[0] * space, BEAM_LINES * line_half * 2.0)
            beside = 0
            for k, c in enumerate(span):
                for lo_row, hi_row in ((centre_rows[k] - half - BEAM_REACH * space, centre_rows[k] - half - 1),
                                       (centre_rows[k] + half + 1, centre_rows[k] + half + BEAM_REACH * space)):
                    lo_row, hi_row = max(0, int(lo_row)), min(rows - 1, int(hi_row))
                    if hi_row >= lo_row and up_core[lo_row:hi_row + 1, c].max() >= beam:
                        beside += 1
                        break
            if beside > BEAM_SHARE * len(span):
                continue
            if other.sum() > INSIDE_CLEAR * space * space:
                continue
            mid = (sa + sb) // 2
            found.append(dict(staff=staff_index, x0=round(x0 + sa, 1), x1=round(x0 + sb, 1), x=round(x0 + (sa + sb) / 2.0, 1),
                              y=round(top + lines[mid, 2], 1), space=round(float(local[mid]), 2)))
    return found


def _crop(gray, x, top, unit, angle):
    """homr main's crop for its number model (number_recognition.py), turned by `angle` (radians: the
    staff's slope) so the number stands upright: CROP_HALF_WIDTH spaces each side of x, CROP_ABOVE
    above the top line at `top`, the staff and CROP_BELOW below it, CROP_PX pixels a space."""
    import cv2

    w, h = 2 * CROP_HALF_WIDTH * CROP_PX, (CROP_ABOVE + 4 + CROP_BELOW) * CROP_PX
    s = CROP_PX / unit
    c, si = np.cos(-angle), np.sin(-angle)
    m = np.array([[s * c, -s * si, 0.0], [s * si, s * c, 0.0]], np.float32)
    m[:, 2] = np.array([w / 2.0, CROP_ABOVE * CROP_PX], np.float32) - m[:, :2] @ np.array([x, top], np.float32)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=255)


def _figure(gray, x, top, unit, angle):
    """The figure over a rest, upright along the staff: {"wide": its width / height, "digits": how many marks
    stand side by side in it, "foreign": whether other ink touches it}; None when no ink is there. Its ink:
    what is darker than FIGURE_INK of the way from the darkest ink in FIGURE_BOX to the paper; its first
    mark the largest at the rest's middle; its digits that mark and every mark within FIGURE_JOIN beside
    them in its row (no higher or lower than DIGIT_ROW of its height), marks one over another one digit.
    Any other mark within FIGURE_JOIN of them (a stem's end, a box, a slur, a letter) is foreign."""
    import cv2

    low, high, half = FIGURE_BOX
    w, h = int(2 * half * FIGURE_PX), int((high - low) * FIGURE_PX)
    s = FIGURE_PX / unit
    c, si = np.cos(-angle), np.sin(-angle)
    m = np.array([[s * c, -s * si, 0.0], [s * si, s * c, 0.0]], np.float32)
    m[:, 2] = np.array([w / 2.0, high * FIGURE_PX], np.float32) - m[:, :2] @ np.array([x, top], np.float32)
    crop = cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
    paper, dark = float(np.percentile(crop, 90)), float(crop.min())
    if paper - dark < 40:
        return None
    ink = (crop < dark + FIGURE_INK * (paper - dark)).astype(np.uint8)
    n, _labels, stats, _centres = cv2.connectedComponentsWithStats(ink, connectivity=8)
    marks = [tuple(int(v) for v in stats[k][:4]) for k in range(1, n)
             if stats[k][4] >= (0.15 * FIGURE_PX) ** 2 and stats[k][2] < FIGURE_LEVEL * w]   # (x, y, w, h)
    middle = [b for b in marks if b[0] <= w / 2.0 + FIGURE_PX and b[0] + b[2] >= w / 2.0 - FIGURE_PX]
    if not middle:
        return None
    seed = max(middle, key=lambda b: b[2] * b[3])
    row = (seed[1] - DIGIT_ROW * seed[3], seed[1] + seed[3] + DIGIT_ROW * seed[3])
    near = FIGURE_JOIN * FIGURE_PX

    def gap(b, box):
        return max(b[0] - box[2], box[0] - (b[0] + b[2])), max(b[1] - box[3], box[1] - (b[1] + b[3]))

    digits = [seed]
    box = [seed[0], seed[1], seed[0] + seed[2], seed[1] + seed[3]]
    grew = True
    while grew:
        grew = False
        for b in marks:
            if b in digits or not (row[0] <= b[1] and b[1] + b[3] <= row[1]):
                continue
            across, down = gap(b, box)
            if across <= near and down <= 0:
                digits.append(b)
                box = [min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[0] + b[2]), max(box[3], b[1] + b[3])]
                grew = True
    foreign = any(b not in digits and max(gap(b, box)) <= near for b in marks)
    # its digits: the marks of its darkest ink (digits printed close touch in the lighter), one over another one
    core = (crop[box[1]:box[3], box[0]:box[2]] < dark + DIGIT_INK * (paper - dark)).astype(np.uint8)
    n, _labels, stats, _centres = cv2.connectedComponentsWithStats(core, connectivity=8)
    columns = []
    for bx, _by, bw, _bh, area in sorted(tuple(int(v) for v in stats[k]) for k in range(1, n)):
        if area < (0.1 * FIGURE_PX) ** 2:
            continue
        if columns and bx < columns[-1]:
            columns[-1] = max(columns[-1], bx + bw)
        else:
            columns.append(bx + bw)
    return dict(wide=round((box[2] - box[0]) / float(box[3] - box[1]), 3), digits=len(columns), foreign=foreign)


def _decode(logits):
    """homr main's reading of a number (number_recognition.decode_digits): a digit or none per place,
    the digits side by side to the right, no leading 0; its probability the product of each place's."""
    e = np.exp(logits - logits.max(-1, keepdims=True))
    p = e / e.sum(-1, keepdims=True)
    best = p.argmax(1)
    probability = float(np.prod(p.max(1)))
    digits = [int(k) - 1 for k in best if k > 0]
    lead = int(np.argmax(best > 0)) if digits else len(best)
    if not digits or len(digits) != len(best) - lead or digits[0] == 0:
        return None, probability
    return int("".join(map(str, digits))), probability


def read_counts(gray, grid, rests):
    """Each rest's number, read COUNT_READS times: rest["reads"] [(number or None, p)], "count", "sure"."""
    session = _session() if rests else None
    crops = []
    for rest in rests:
        xs = np.array([rest["x0"], rest["x"], rest["x1"]], np.float64)
        lines = _lines(grid[rest["staff"]], xs)
        unit = float((lines[1, 4] - lines[1, 0]) / 4.0)
        angle = float(np.arctan2(lines[2, 0] - lines[0, 0], max(1.0, xs[2] - xs[0])))
        for shift in COUNT_READS:
            x = rest["x"] + shift * unit
            top = float(np.interp(x, xs, lines[:, 0]))
            crops.append(_crop(gray, x, top, unit, angle))
        shape = _figure(gray, rest["x"], float(lines[1, 0]), unit, angle) or {}
        rest.update(figure=shape.get("wide"), digits=shape.get("digits"), foreign=shape.get("foreign"))
    reads = []
    if session is not None and crops:
        try:
            out = session.run(None, {"crops": np.stack(crops).astype(np.float32)[:, None] / 255.0})
            reads = [_decode(c) for c in out[2]]
        except Exception as e:      # the shapes stay, their numbers not read
            reads = []
            for rest in rests:
                rest["unread"] = f"number model failed: {type(e).__name__}"
    elif rests:
        for rest in rests:
            rest["unread"] = LOADED.get("error") or "number model not loaded"
    for k, rest in enumerate(rests):
        mine = reads[k * len(COUNT_READS):(k + 1) * len(COUNT_READS)] if reads else []
        rest["reads"] = [[n, round(p, 3)] for n, p in mine]
        rest.update(_judge(mine, rest.get("figure"), rest.get("digits"), rest.get("foreign")))
    return rests


def _judge(reads, figure, digits=None, foreign=None):
    """The number of a rest from its reads and its figure (see _figure: `figure` its width / height, `digits`
    the marks side by side in it, `foreign` other ink touching it): {"count", "p", "sure"}. Sure: two reads
    or more give the same number at COUNT_SURE or more, none gives another there, and the figure agrees with
    it, as the model can lose a digit (12 or 120 read 2 or 20, surely): its marks side by side are as many
    as the number's digits, nothing foreign touches it, and a number of one digit has a figure narrower than
    ONE_DIGIT_WIDE, one of two a figure from TWO_DIGITS_NARROW to TWO_DIGITS_WIDE. With no figure measured, not
    sure. A 1 is never sure (11 or 21 read with a digit lost); nothing is when COUNTS_MAY_BE_SURE is False."""
    good = [(n, p) for n, p in reads if n is not None and p >= COUNT_SURE]
    numbers = {n for n, _p in good}
    if len(good) >= 2 and len(numbers) == 1:
        count = good[0][0]
        agrees = COUNTS_MAY_BE_SURE and figure is not None and count != 1 and foreign is False and \
            digits == len(str(count)) and (figure < ONE_DIGIT_WIDE if count < 10 else
                                           TWO_DIGITS_NARROW <= figure < TWO_DIGITS_WIDE if count < 100 else True)
        return dict(count=count, p=round(min(p for _n, p in good), 3), sure=agrees)
    best = max(good, key=lambda r: r[1]) if good else None
    return dict(count=best[0] if best else None, p=round(best[1], 3) if best else None, sure=False)


def look(image, staffs, key=None):
    """Find the rests of several bars on homr's frame (`image`, its staves `staffs`) and read their
    numbers; kept in FOUND for mark. Never raises."""
    FOUND[:] = [key, [], None]
    try:
        import cv2

        started = time.perf_counter()
        grids = [[(float(p.x), [float(v) for v in p.y]) for p in staff.grid]
                 for system in staffs for staff in system.staffs]
        grids = [g for g in grids if len(g) >= 2]
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        rests = find(gray, grids)
        seconds = dict(find=round(time.perf_counter() - started, 3))
        # from here on a shape found is kept, whatever fails: its number is then not read (mark doubts it)
        FOUND[1] = rests
        if rests:
            loaded = bool(SESSION)
            started = time.perf_counter()
            try:
                read_counts(gray, [sorted(g, key=lambda p: p[0]) for g in grids], rests)
            except Exception as e:
                for rest in rests:
                    rest.update(reads=[], count=None, p=None, sure=False, unread=f"not read: {type(e).__name__}")
            seconds["count"] = round(time.perf_counter() - started, 3)
            if not loaded:
                seconds["load"] = LOADED.get("seconds")
        FOUND.append(seconds)
    except Exception as e:      # before any shape was found, the page is read as it would be without this
        FOUND[2] = f"{'not finished' if FOUND[1] else 'not looked for'}: {type(e).__name__}"
    return FOUND[1]


def _measures(root):
    part = root.find("part")
    return part.findall("measure") if part is not None else []


def _place(rest, layout, rows):
    """The reading's bar for a rest: (index, "box", []) when one bar box of its staff (layout.json, trust "bar",
    else "near" and read with no pitched note) holds its middle. Else which bar holds it is not known: (None,
    how, the bars it may be in): "between" two boxes of its staff (those two; for two boxes holding it,
    those; for a "near" box holding pitched notes, it and its neighbour on the rest's side: all of them,
    notes read in them or not, as the rest's own bar can be read as one long note); (None, "estimate", two bars) on a part of its staff whose
    bars layout.json could not place (trust "staff", their box the whole staff), or on a staff whose bars have
    no box: see _estimate; when no estimate can be made there, (None, "staff", the bars with no box there read
    with no pitched note, and the nearest boxes each side read with none; else those with no box) or (None,
    "bars", its staff's bars); (None, "staff", []) when not even its staff is known (mark: the page's bars)."""
    crop, fw, fh = layout["frame"]["crop"], layout["frame"]["width"], layout["frame"]["height"]
    ux, uy = crop[0] + rest["x"] * crop[2] / fw, crop[1] + rest["y"] * crop[3] / fh
    staves = [s for s in layout.get("staves") or [] if s.get("box") and s["box"][0] <= ux <= s["box"][2]]
    holding = [s for s in staves if s["box"][1] <= uy <= s["box"][3]]
    if not holding and staves:
        # just off its staff's box (a box drawn a little short on a tilted picture): the nearest staff, if close
        gap = lambda s: max(s["box"][1] - uy, uy - s["box"][3])
        nearest = min(staves, key=gap)
        holding = [nearest] if gap(nearest) <= (nearest["box"][3] - nearest["box"][1]) / 2.0 else []
    if len(holding) != 1:
        return None, "staff", []
    boxes = {b.get("index"): b for b in layout.get("bars") or [] if isinstance(b, dict) and b.get("box")}
    mine = [i for i in holding[0].get("bars") or [] if i in boxes and i in rows]
    placed = [i for i in mine if boxes[i].get("trust") in ("bar", "near")]
    for trust in ("bar", "near"):
        held = [i for i in placed if boxes[i].get("trust") == trust and boxes[i]["box"][0] <= ux <= boxes[i]["box"][2]]
        if len(held) == 1 and trust == "near" and _pitched(rows[held[0]]):
            # a "near" box's edge is only known to lie between two note heads, and a rest has none: it can
            # take in the rest beside it. Between that bar and its neighbour on the rest's side.
            box = boxes[held[0]]["box"]
            side = [i for i in mine if (i > held[0] if ux > (box[0] + box[2]) / 2.0 else i < held[0])]
            return None, "between", sorted(held + ([min(side) if ux > (box[0] + box[2]) / 2.0 else max(side)] if side else []))
        if len(held) == 1:
            return held[0], "box", []
        if held:
            return None, "between", sorted(held)       # two boxes hold it: one of them
    if not mine:
        bars = [i for i in holding[0].get("bars") or [] if i in rows]
        guess = _estimate(ux, holding[0]["box"][0], holding[0]["box"][2], bars, None, None, rows)
        return (None, "estimate", guess) if guess else (None, "bars", bars)
    unplaced = [i for i in mine if i not in placed]
    if unplaced:
        # its bar is one of the bars with no box (in reading order between the nearest boxes each side of
        # it), or a box that does not reach it: of these, those read with no pitched note nearest it
        left = [i for i in placed if boxes[i]["box"][2] <= ux]
        right = [i for i in placed if boxes[i]["box"][0] >= ux]
        lo = max(left, key=lambda i: boxes[i]["box"][2]) if left else None
        hi = min(right, key=lambda i: boxes[i]["box"][0]) if right else None
        unboxed = [i for i in unplaced if (lo is None or i > lo) and (hi is None or i < hi)]
        guess = _estimate(ux, boxes[lo]["box"][2] if lo is not None else holding[0]["box"][0],
                          boxes[hi]["box"][0] if hi is not None else holding[0]["box"][2], unboxed, lo, hi, rows)
        if guess:
            return None, "estimate", guess
        unboxed = unboxed or unplaced
        restful = lambda bars: [i for i in bars if i is not None and not _pitched(rows[i])]
        return None, "staff", sorted(set(restful(unboxed) + restful([lo, hi]))) or unboxed
    left = [i for i in placed if boxes[i]["box"][2] <= ux]
    right = [i for i in placed if boxes[i]["box"][0] >= ux]
    beside = ([max(left, key=lambda i: boxes[i]["box"][2])] if left else []) + \
        ([min(right, key=lambda i: boxes[i]["box"][0])] if right else [])
    return None, "between", sorted(set(beside))


def _estimate(ux, x0, x1, bars, lo, hi, rows):
    """The bars a rest no box holds may be in, from where it stands along its staff: `bars` (in order) taken
    as equally wide between x0 and x1 (the nearest boxes each side, `lo` and `hi`, else the staff's ends),
    the bar it stands in so and both its neighbours (`lo` or `hi` past the ends), whether or not the model
    read notes in them (a rest's own bar can be read as one long note), and the bars read with no pitched
    note up to ESTIMATE_REACH bars from it (bars are not equally wide: a first bar with clef and key is
    wider). All of them when they are ESTIMATE_ALL or fewer. [] when it cannot be made: no bar there, or the stretch empty or not holding
    the rest."""
    if not bars or not x0 <= ux <= x1 or x1 - x0 < 1.0:
        return []
    if len(bars) <= ESTIMATE_ALL:
        return sorted(bars)
    line = ([lo] if lo is not None else []) + list(bars) + ([hi] if hi is not None else [])
    at = min(int((ux - x0) / (x1 - x0) * len(bars)), len(bars) - 1) + (1 if lo is not None else 0)
    near = line[max(at - 1, 0):at + 2]
    reach = line[max(at - ESTIMATE_REACH, 0):at + ESTIMATE_REACH + 1]
    return sorted(set(near + [i for i in reach if i in bars and not _pitched(rows[i])]))


def _pitched(row):
    """Whether the model read a pitched note in the bar (a whole rest it reads as `note_1` with no pitch is none)."""
    return any(isinstance(n, dict) and n.get("pitch") not in (None, "_")
               for n in (row.get("notes") or []) + (row.get("rhythms") or []))


def _events(measure, row):
    """How many things the model read in the bar: its row's `events`, or the measure's notes and rests (a
    chord's notes and grace notes one with the note they go with), the larger."""
    notes = [n for n in measure.findall("note") if n.find("chord") is None and n.find("grace") is None]
    events = row.get("events")
    return max(len(notes), events if isinstance(events, int) and not isinstance(events, bool) else 0)


def _hold_model_counts(doc, xml_path):
    """No count is sure (COUNTS_MAY_BE_SURE off): the model's own rests of N bars (`<multiple-rest>N</multiple-rest>`
    from a `rest_Nm` it read, on any page, a shape found there or not) lose their N: each is a rest whose number is
    not taken, one bar, doubted by the server. Their row says so (`multiRest.model`: the N read); the page's
    MusicXML is rewritten only when one is there."""
    import xml.etree.ElementTree as ET

    text = Path(xml_path).read_text(encoding="utf-8")
    if "multiple-rest" not in text:
        return
    tree = ET.ElementTree(ET.fromstring(text))
    rows = {row.get("index"): row for row in doc.get("bars") or [] if isinstance(row, dict)}
    held = []
    for index, measure in enumerate(_measures(tree.getroot())):
        styles = list(measure.iterfind("attributes/measure-style/multiple-rest"))
        if not any((element.text or "").strip() for element in styles):
            continue
        count = _unstate(measure)
        _state(measure, None)
        held.append(dict(bar=index, count=count))
        if index in rows:
            rows[index]["multiRest"] = dict(rows[index].get("multiRest") or {}, model=count)
    if held:
        out = ET.tostring(tree.getroot(), encoding="unicode")
        tmp = Path(str(xml_path) + ".rests")
        tmp.write_text('<?xml version="1.0" encoding="UTF-8"?>\n' + out, encoding="utf-8")
        tmp.replace(xml_path)
        doc["multiRestsModel"] = held


def _kept(row):
    """What a row's `multiRest` already says that stays: the model's own count set aside (`model`)."""
    held = row.get("multiRest") if isinstance(row.get("multiRest"), dict) else {}
    return {"model": held["model"]} if "model" in held else {}


def _unstate(measure):
    """The rest the model itself wrote in the measure (`<multiple-rest>N</multiple-rest>`, from a `rest_Nm` it
    read), taken out, with the `<measure-style>` it leaves empty: its N (None when none or no number)."""
    count = None
    for attributes in measure.findall("attributes"):
        for style in attributes.findall("measure-style"):
            for element in style.findall("multiple-rest"):
                text = (element.text or "").strip()
                count = int(text) if text.isdigit() else count
                style.remove(element)
            if not len(style):
                attributes.remove(style)
    return count


def _state(measure, count):
    """`<multiple-rest>` in the measure's first <attributes> (one made after its <print> when none), in place
    of any the model wrote there: the server takes the first it finds."""
    import xml.etree.ElementTree as ET

    _unstate(measure)
    attributes = measure.find("attributes")
    if attributes is None:
        attributes = ET.Element("attributes")
        at = next((n for n, child in enumerate(measure) if child.tag != "print"), len(measure))
        measure.insert(at, attributes)
    style = ET.SubElement(attributes, "measure-style")
    ET.SubElement(style, "multiple-rest").text = "" if count is None else str(count)


def _empty(measure):
    """The measure's notes, rests, backups and forwards out (what the model read in the rest's bar)."""
    for child in [c for c in measure if c.tag in ("note", "backup", "forward")]:
        measure.remove(child)


def mark(doc, key, xml_path, layout_path):
    """Write the rests FOUND on the page just read (when FOUND is this page's: `key`) into its MusicXML
    (`xml_path`, rewritten) and its conf.json `doc` (see the module's docstring). Never raises: when this
    fails, both stay as the model read them and `multiRestsError` says why."""
    try:
        if not COUNTS_MAY_BE_SURE:
            _hold_model_counts(doc, xml_path)
        if len(FOUND) < 3 or FOUND[0] is not key:
            return
        if FOUND[2]:
            doc["multiRestsError"] = FOUND[2]
        if not FOUND[1]:
            return
        import copy
        import json
        import xml.etree.ElementTree as ET

        layout = json.loads(Path(layout_path).read_text()) if layout_path and Path(layout_path).is_file() else None
        tree = ET.parse(xml_path)
        measures = _measures(tree.getroot())
        rows = {row.get("index"): row for row in doc.get("bars") or [] if isinstance(row, dict)}
        changed = {}      # index -> new row
        records = []
        by_row = {}
        stated = set()    # bars that may hold a rest found where no bar box is: stated as rests, no number
        counted = {}      # index -> a number read for a rest found there (or that may be there), not used
        for rest in FOUND[1]:
            index, how, maybe = _place(rest, layout, rows) if layout and layout.get("frame") else (None, "layout", [])
            record = dict({k: rest.get(k) for k in ("staff", "x0", "x1", "y", "space", "reads", "figure", "digits",
                                                    "foreign", "count", "p",
                                                    "sure", "unread") if k != "unread" or rest.get(k)},
                          bar=index, placed=how)
            records.append(record)
            if index is not None and index < len(measures):
                by_row.setdefault(index, []).append(record)
            else:
                # which of them holds it is not known: none is made longer; the bars beside it or of its
                # estimated place (see _place), else those read with no pitched note or as one long note (the
                # rest is read as either), else all, stated as rests whose number was not read: the server
                # doubts each. Not even its staff or its bars known (no layout.json): the page's bars
                maybe = [i for i in maybe if i < len(measures) and i in rows] or \
                    [i for i in sorted(rows) if isinstance(i, int) and 0 <= i < len(measures)]
                record["stated"] = maybe if how in ("estimate", "between") else \
                    [i for i in maybe if not _pitched(rows[i]) or _events(measures[i], rows[i]) == 1] or maybe
                record["done"] = "not placed, bars stated"
                stated.update(record["stated"])
                if isinstance(rest.get("count"), int):
                    counted.update({i: rest["count"] for i in record["stated"]})
        for index, here in sorted(by_row.items()):
            measure, row = measures[index], rows[index]
            # its bar alone: the model read nothing else there, one event (two rests, or the model's own rest of
            # bars beside a whole rest, are two bars read as one when a bar line between them was missed)
            alone = len(here) == 1 and here[0]["placed"] == "box" and not _pitched(row) and _events(measure, row) <= 1
            rest = here[0]
            # the row says what was read there: the model's bar (`read`), the model's own count set aside
            # (`model`, _hold_model_counts) and a number the finder read (`count`), not used when not written
            new = dict(row, multiRest=dict(_kept(row), read={k: row.get(k) for k in
                                                           ("worst", "minProb", "minSignProb", "addsUp", "events",
                                                            "length", "notes", "rhythms") if k in row}))
            number = next((r["count"] for r in here if isinstance(r.get("count"), int)), None)
            if number is not None:
                new["multiRest"]["count"] = number
            if alone:
                # the model's own rest of N bars in it, when it read one: a count the finder reads otherwise is not sure
                model = _unstate(measure)
                _empty(measure)
                count = rest["count"] if COUNTS_MAY_BE_SURE and rest["sure"] and (rest["count"] or 0) >= 2 else None
                if model is not None and count is not None and model != count:
                    count = None
                    rest["model"] = model
                _state(measure, count)
                if count is not None:
                    # the bar is now the rest of `count` bars, read at p: the row says so (the server's
                    # _unsure_count reads worst and minProb)
                    new.update(worst=f"rest_{count}m _ _", minProb=rest["p"],
                               rhythms=[dict(r=f"rest_{count}m", p=rest["p"])])
                    rest["done"] = f"{count} bars"
                else:
                    new.update(rhythms=[dict(r="rest_1", p=None)])
                    rest["done"] = "one bar, count not used" if number is not None or model is not None \
                        or "model" in new["multiRest"] else "one bar, count not read"
                new.update(notes=[], minSignProb=None, events=1, addsUp=True,
                           length=row.get("expected") or row.get("length"))
            else:
                _state(measure, None)            # the bar as read, the rest stated: the server doubts it
                for other in here:
                    other["done"] = "bar as read, doubted"
            changed[index] = new
        for index in sorted(stated - set(by_row)):
            _state(measures[index], None)
            changed[index] = dict(rows[index], multiRest=dict(_kept(rows[index]), stated=True,
                                                              **({"count": counted[index]} if index in counted else {})))
        if changed:
            text = ET.tostring(tree.getroot(), encoding="unicode")
            tmp = Path(str(xml_path) + ".rests")
            tmp.write_text('<?xml version="1.0" encoding="UTF-8"?>\n' + text, encoding="utf-8")
            tmp.replace(xml_path)
            for index, new in changed.items():
                rows[index].clear()
                rows[index].update(copy.deepcopy(new))
        doc["multiRests"] = records
        doc["multiRestsVersion"] = VERSION
        if len(FOUND) > 3:
            doc["multiRestsSeconds"] = FOUND[3]
    except Exception as e:
        doc["multiRestsError"] = f"not written: {type(e).__name__}"
    finally:
        if len(FOUND) >= 3 and FOUND[0] is key:
            FOUND[:] = []          # the page's image (its key) is not held past its page
