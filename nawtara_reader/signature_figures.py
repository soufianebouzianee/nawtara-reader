"""Both figures of a time signature, read on the picture.

The staff model writes a time signature's lower figure only ("timeSignature/4" is a 2/4, a 3/4, a 4/4 and a
C), and homr's writer fills in the upper one from the bars' lengths. homr main's number model
(`numbers_v1.onnx`, the file multi_rests.py uses) reads both figures from a small cut of the staff, C as 4/4
and the cut C as 2/2. Here it is run at every time signature the staff model wrote, and what it read goes
into conf.json `signatures` ("figures"); page.musicxml is left as homr wrote it, for the caller to judge.

Where the signature stands is not known: the staff model gives no place. Its token says between which two
things it was printed (the staff's start or a bar line, and the first note after it), so the model is run
along that stretch, a cut every STEP spaces. A signature is in several cuts side by side and reads the same
in each; a clef, a key or a note that looks like figures for once does not. `sure`: at least SURE_READS cuts
in a row read the same two figures at SURE or more, no other pair is read by as many as half of them, and
the lower figure is the one the staff model read, by itself, from the whole line. It says how the picture
reads, not that the print was understood: a flat-topped 3 reads 5 in every cut, so the caller lets bars that
agree against it win.
Two upper figures side by side over one (3+2 over 8) read as one number, 32: more than MOST_BEATS is no
metre, and a signature where cuts read such a number has no figures.

Never raises: a signature whose figures were not read has `figures` null, as it would without this.
"""
import numpy as np

STEP = 0.5            # spaces between two cuts
CLEF = 2.0            # from the staff's left end: no signature stands before the clef
LONGEST = 24.0        # spaces: a clef, seven signs and a signature fit well inside
BEHIND_BAR = -0.5     # a signature after a bar line: the cuts start this far from it
BEFORE_NOTE = 0.5     # and end this far before the first note head after it
SURE = 0.9
SURE_READS = 3
MOST_BEATS = 17
DENOMINATORS = (0, 1, 2, 4, 8, 16, 32)   # the model's classes; 0: no time signature
LOWER = (2, 4, 8, 16)


def stretch(staff, step, bar_lines):
    """(first x, last x) in the frame where the signature written at `step` of this staff can stand: from the
    staff's start, or the bar line before it, to the first note head after it. Where that bar line has no sure
    place, all between the nearest two that have one; None when another signature of the staff may stand there."""
    from . import layout

    unit, grid = staff["unit"], staff["grid"]
    heads = sorted(x for x, _y in staff.get("heads") or [])
    symbols = [r for r, _x, _y in staff["symbols"]]
    start, end = grid[0][0] + CLEF * unit, grid[-1][0]
    if not any(layout._is_event(r) for r in symbols[:step]):
        first = start
    else:
        groups = layout.place_staff(staff, bar_lines)["groups"]
        before = [g for g in groups if g["steps"][0] < step]
        if before and before[-1]["kind"] == "inner" and before[-1]["how"] in ("line", "ink") and not any(
                layout._is_event(r) for r in symbols[before[-1]["steps"][-1] + 1:step]):
            first = before[-1]["x"] + BEHIND_BAR * unit
        else:
            sure = [g for g in groups if g["kind"] == "inner" and g["how"] in ("line", "ink")]
            left = max((g for g in sure if g["steps"][0] < step), key=lambda g: g["steps"][0], default=None)
            right = min((g for g in sure if g["steps"][0] > step), key=lambda g: g["steps"][0], default=None)
            low, high = left["steps"][0] if left else -1, right["steps"][0] if right else len(symbols)
            if any(r.startswith("timeSignature") for k, r in enumerate(symbols) if low < k < high and k != step):
                return None
            first = left["x"] + BEHIND_BAR * unit if left else start
            last = right["x"] if right else end
            return (first, last) if last >= first else None
    after = [x for x in heads if x > first + unit]
    last = min(first + LONGEST * unit, end)
    if after:
        last = min(last, after[0] - BEFORE_NOTE * unit)
    return (first, last) if last >= first else None


def reads(gray, staff, first, last, session):
    """[(beats or None, beat type or None, probability)] of each cut from `first` to `last`."""
    from . import multi_rests

    unit, grid = staff["unit"], staff["grid"]
    gx, tops, bottoms = ([g[k] for g in grid] for k in range(3))
    crops = []
    for x in np.arange(first, last + 0.01, STEP * unit):
        top, bottom = float(np.interp(x, gx, tops)), float(np.interp(x, gx, bottoms))
        a, b = np.interp([x - 3 * unit, x + 3 * unit], gx, tops)
        crops.append(multi_rests._crop(gray, x, top, (bottom - top) / 4.0, float(np.arctan2(b - a, 6 * unit))))
    beats, lower, _counts = session.run(None, {"crops": np.stack(crops).astype(np.float32)[:, None] / 255.0})
    out = []
    for n, d in zip(beats, lower):
        number, p = multi_rests._decode(n)
        e = np.exp(d - d.max())
        e /= e.sum()
        k = int(e.argmax())
        out.append((number, DENOMINATORS[k] or None, p * float(e[k])))
    return out


def judge(found, lower_figure):
    """The two figures from a row of reads: {"beats", "beatType", "p", "reads", "sure"}, or None."""
    runs = []   # [figures, reads in a row, lowest probability]
    last = None
    for number, lower, p in found:
        pair = (number, lower) if number and lower in LOWER and p >= SURE else None
        if pair is not None and pair == last:
            runs[-1][1] += 1
            runs[-1][2] = min(runs[-1][2], p)
        elif pair is not None:
            runs.append([pair, 1, p])
        last = pair
    if not runs or any(beats > MOST_BEATS for (beats, _lower), _count, _p in runs):
        return None
    (beats, lower), count, p = max(runs, key=lambda r: (r[1], r[2]))
    others = max((r[1] for r in runs if r[0] != (beats, lower)), default=0)
    return dict(beats=beats, beatType=lower, p=round(p, 3), reads=count,
                sure=count >= SURE_READS and 2 * others < count and str(lower) == str(lower_figure))


def read(image, raw, rows):
    """`figures` for each of conf.json's `signatures` rows, from its token's `place` (staff, step)."""
    from . import multi_rests

    placed = [r for r in rows or [] if r.get("place")]
    for row in rows or []:
        row["figures"] = None
    if not placed or image is None or not raw.get("staves"):
        return rows
    session = multi_rests._session()
    if session is None:
        return rows
    if image.ndim != 2:
        import cv2
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    for row in placed:
        try:
            staff = raw["staves"][row["place"][0]]
            where = stretch(staff, row["place"][1], raw.get("barLines") or [])
            if where is not None:
                row["figures"] = judge(reads(image, staff, *where, session), row["lowerFigure"])
        except Exception:
            row["figures"] = None
    return rows
