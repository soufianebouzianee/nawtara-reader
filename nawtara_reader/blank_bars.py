"""Bars printed with nothing on one staff (0.7.11).

Many prints leave a hand's bar empty where another print has a whole rest. homr main then writes a note
nobody printed (a whole note C, two bars of four on our page), with nothing to say so. Between two bar
lines that run through both staves (bar_lines.through) a staff with no ink at all but its own five lines,
however faint, is printed empty.

Nothing is decided by that alone. A bar gets a rest only where homr main read a note, our model read none on
that staff either, and the picture shows no ink on the staff, over it or under it; and it is doubted
(main_pairs.build, conf.json `blankUnsure`). A note that stands in the reading of a bar that looks empty stays
and is doubted; so does one of homr main's that our model did not read, on a staff with ink only over or under
it (a chord letter, most often), and so is a note both read there that can only stand on the staff (beside).
Where that ink holds a ledger line (ledger_sides) a whole note homr main alone read there, at or past that
line, is most likely the one printed: no doubt. A ledger line never takes a note out of a bar.
On a page read by our model alone nothing is taken out (doubt).

Asked only where the picture is plain about it:
  - the system shows as many bars, counted by its bar lines, as the reading holds on it;
  - the staff's own lines are seen in the bar (where they are too pale, a note may be too);
  - the first bar of a line holds its clef and key, so there ink may stand as far in as those reach (the
    signs our model read are counted); the first line's first bar, with a time besides, is not judged.
"""
from . import bar_lines, pairs

SIDE = 0.8       # staff spaces beside each bar line that are not looked at
BEYOND = 5.0     # staff spaces above and below the staff that must be empty too (never past half the gap)
FAINT = 0.04     # how much darker than the paper around it, as a share, is ink (empty bars with grain, a shadow, JPEG: up to 0.027)
SPOT = 0.3       # staff spaces: the spot that is measured over (the grain of a photo is finer)
AROUND = 2.5     # staff spaces: the paper around a spot; a shadow is wider, a head is not
LINE = 0.3       # staff spaces each side of a staff line that are the line's own
CORE = 0.24      # ...looked at again from here on, for a small head that stands on the line
LEDGER = 1.9     # staff spaces: a flat stroke this long (a whole note is 1.7 wide, its line reaches past it on both sides), one space above or below the staff, is a ledger line
HEAD = 3.3       # staff spaces: ink wider than this around such a stroke is letters (the foot of the m of "Gm"), not one head on its line (up to 3.0, by the music font)
TALL = 1.5       # ...and so is ink taller than this that hangs together with it: the foot of a large E (3.2; a line with its head: up to 1.1)
ON_LINE = 0.025  # how much darker one place there is than the rest of the line (empty bars: up to 0.017; a small head in pale grey: 0.029)
BEND = 6.0       # staff spaces along a line that its place is looked up over
CLEF, SIGN = 4.6, 1.15   # staff spaces from the staff's left end to the end of a clef, and for each sign of a key
KEY = 0.8                # ...and before the first sign (measured: 5.7 for one flat; a whole note there ends past 8)
LINES_SEEN = 0.8 # share of the columns in which at least four of the five lines are dark
MIN_WIDE = 3.0   # staff spaces: a bar narrower than this is not judged
ON_ITS_LINE = dict(G=7 * 4 + 4, F=7 * 3 + 3, C=7 * 4)   # the note a clef puts on its line, counted in steps from C0


def bars_between(xs, right, unit):
    """(left, right) of every bar of a system after its first, from its bar lines' x, and how many bars
    the system has. `right`: where the staves end; music that goes on past the last line is a bar too."""
    count = len(xs) + (1 if not xs or right - xs[-1] > 2.5 * unit else 0)
    return list(zip(xs, xs[1:] + ([right] if count > len(xs) else []))), count


def drawn(grey, staff, x, line):
    """The height of a staff's line at every x of a run, looked up again in the picture around the place the staff
    gives: a line bends a little on a photo or a copy. Looked up over BEND at a time, which one head cannot sway."""
    import numpy as np
    unit = float(staff.average_unit_size)
    at, wide = bar_lines.edge(staff, x, line), int(BEND * unit) // 2 * 2 + 1
    if len(x) <= wide:
        return at
    reach = max(1, int(round(0.3 * unit)))
    moves = np.arange(-reach, reach + 1)
    near = np.stack([grey[np.clip(np.rint(at + d).astype(int), 0, grey.shape[0] - 1), x].astype(float) for d in moves])
    total = np.cumsum(np.pad(near, ((0, 0), (wide // 2 + 1, wide // 2)), mode="edge"), axis=1)
    return at + moves[np.argmin(total[:, wide:] - total[:, :-wide], axis=0)]


def is_empty(grey, staff, left, right, over, under):
    """Whether a staff holds no ink at all but its lines from x `left` to `right`, however faint; over, under:
    how far above and below it is looked at, in pixels."""
    import cv2
    import numpy as np
    unit = float(staff.average_unit_size)
    x = np.arange(int(left + SIDE * unit), int(right - SIDE * unit) + 1)
    x = x[(x >= 0) & (x < grey.shape[1])]
    if len(x) < MIN_WIDE * unit:
        return False
    lines = np.stack([drawn(grey, staff, x, k) for k in range(5)])
    top = np.maximum(lines[0] - over, 0)
    bottom = np.minimum(lines[4] + under, grey.shape[0] - 1)
    rows = np.arange(int(top.min()), int(bottom.max()) + 1)
    patch = grey[rows[0]:rows[-1] + 1][:, x].astype(np.float32)
    dark = patch < pairs.EDGE_DARK * np.percentile(patch, 85)
    y = rows[:, None]
    seen = np.stack([(dark & (np.abs(y - lines[k]) <= 0.3 * unit)).any(axis=0) for k in range(5)])
    if (seen.sum(axis=0) >= 4).mean() < LINES_SEEN:
        return False
    free = np.min(np.abs(y[None] - lines[:, None, :]), axis=0) > LINE * unit
    spot = (max(1, int(round(SPOT * unit))),) * 2
    share = cv2.blur(free.astype(np.float32), spot)
    level = np.where(share > 0.3, cv2.blur(patch * free, spot) / np.maximum(share, 0.01), 0)   # the lines left out
    paper = cv2.morphologyEx(level.astype(np.float32), cv2.MORPH_CLOSE, np.ones((int(AROUND * unit),) * 2, np.uint8))
    if (free & (share > 0.3) & (y >= top) & (y <= bottom) & (level < (1 - FAINT) * paper)).any():
        return False
    # a small head on a line hides in the line's own rows: there one place is darker than the rest of the line
    shade, wide = 1 - patch / np.maximum(paper, 1), max(1, int(round(0.5 * unit)))
    for k in range(5):
        far = np.abs(y - lines[k])
        beside = (far > CORE * unit) & (far <= 0.5 * unit) & (y >= top) & (y <= bottom)
        along = np.convolve((shade * beside).sum(axis=0) / np.maximum(beside.sum(axis=0), 1), np.ones(wide) / wide, "valid")
        if (along - np.median(along) > ON_LINE).any():
            return False
    return True


def ledger_sides(grey, staff, left, right):
    """On which sides of a staff (-1 over it, 1 under it) a flat stroke of LEDGER or more stands one staff space
    from its outer line, from x `left` to `right`, in ink no wider and no taller than a head on its ledger line,
    which reaches past that head on both sides."""
    import cv2
    import numpy as np
    unit = float(staff.average_unit_size)
    x = np.arange(max(0, int(left)), min(grey.shape[1] - 1, int(right)) + 1)
    if not len(x):
        return []
    paper, sides = np.percentile(grey[int(staff.min_y):int(staff.max_y) + 1][:, x], 85), []
    away = np.arange(int(0.6 * unit), int(3 * unit) + 1)[:, None]   # rows, counted outwards from the outer line
    for line, side in ((0, -1), (4, 1)):
        y = np.rint(bar_lines.edge(staff, x, line) + side * away).astype(int)
        dark = (y >= 0) & (y < grey.shape[0]) & (grey[np.clip(y, 0, grey.shape[0] - 1), x] < pairs.EDGE_DARK * paper)
        _count, piece, box, _middle = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
        inked = np.flatnonzero((dark & (away <= 2.5 * unit)).any(axis=0))
        for group in np.split(inked, np.flatnonzero(np.diff(inked) > 0.5 * unit) + 1):
            if not LEDGER * unit <= len(group) or group[-1] - group[0] + 1 > HEAD * unit:
                continue
            for row in np.flatnonzero(np.abs(away[:, 0] - unit) <= 0.3 * unit):
                on = np.flatnonzero(dark[row, group[0]:group[-1] + 1]) + group[0]
                run = max(np.split(on, np.flatnonzero(np.diff(on) > 1) + 1), key=len)
                if side in sides or len(run) < LEDGER * unit or box[piece[row, run[0]], cv2.CC_STAT_HEIGHT] > TALL * unit:
                    continue
                head = np.flatnonzero(((piece == piece[row, run[0]]) & (np.abs(away - unit) > 0.3 * unit)).any(axis=0))
                if not len(head) or run[0] < head[0] and head[-1] < run[-1]:
                    sides.append(side)
    return sides


def header(staff, key):
    """Where a line's clef and key end, from how many signs the key our model read holds (its token)."""
    signs = sum(1 for one in (key or "").partition("_")[2].split(",") if one)
    return staff.min_x + (CLEF + (KEY + SIGN * signs if signs else 0)) * float(staff.average_unit_size)


def blank_bars(grey, plan):
    """{system: dict(bars=how many its bar lines make, upper=[...], lower=[...], unsure=dict(upper=[...],
    lower=[...]), ledger=dict(upper={bar: sides}, lower={...}))}: the bars (from 0 in the system) one staff of a
    pair is empty in, over and under it too; unsure, where there are any: those with ink only over or under the
    staff, and which of them show a ledger line there (ledger_sides). Only systems with such a bar."""
    out, keys = {}, plan.get("keys") or []
    for k, system in enumerate(plan["systems"]):
        if "upper" not in system["staves"] or "lower" not in system["staves"]:
            continue
        upper, lower = (plan["fed"][system["staves"][role]] for role in ("upper", "lower"))
        unit = float(min(upper.average_unit_size, lower.average_unit_size))
        xs = bar_lines.through(grey, upper, lower, whole=True)
        bars, count = bars_between(xs, max(upper.max_x, lower.max_x), unit)
        reach = min(BEYOND * unit, max(0.0, (lower.min_y - upper.max_y) / 2))
        found, unsure, ledger = {}, {}, {}
        for role, staff, over, under in (("upper", upper, BEYOND * unit, reach), ("lower", lower, reach, BEYOND * unit)):
            at, places = system["staves"][role], list(enumerate(bars, 1))
            if k and xs and at < len(keys):
                places.insert(0, (0, (header(staff, keys[at]), xs[0])))
            inside = [(i, a, b) for i, (a, b) in places if is_empty(grey, staff, a, b, 0, 0)]
            found[role] = [i for i, a, b in inside if is_empty(grey, staff, a, b, over, under)]
            unsure[role] = [i for i, _a, _b in inside if i not in found[role]]
            sides = {i: ledger_sides(grey, staff, a, b) for i, a, b in inside if i in unsure[role]}
            ledger[role] = {i: one for i, one in sides.items() if one}
        if any(found.values()) or any(unsure.values()):
            out[k] = dict(bars=count, **found, **({"unsure": unsure} if any(unsure.values()) else {}),
                          **({"ledger": ledger} if any(ledger.values()) else {}))
    return out


def beside(measures, at, staff, ledgers=None):
    """Whether every note read on a staff in bar `at` can stand over or under it with no ink on the staff itself:
    a whole note past its outer lines. A shorter note's stem reaches into the staff, or was not seen; where no
    clef is stated nothing is known. measures: the part's; ledgers: where only one model read the notes, the sides
    a ledger line is seen on: then each has to stand at or past the first ledger line of such a side."""
    from .main_pairs import _in_force, _notes
    clef = _in_force(measures, at, staff, "clef")
    sign, line = (clef.findtext("sign"), int(clef.findtext("line") or 0)) if clef is not None else (None, 0)
    if sign not in ON_ITS_LINE or not line:
        return False
    bottom = ON_ITS_LINE[sign] - 2 * (line - 1) + 7 * int(clef.findtext("clef-octave-change") or 0)
    heads = [n for n in _notes(measures[at], staff) if n.find("pitch") is not None and n.find("grace") is None]
    steps = [7 * int(n.findtext("pitch/octave")) + "CDEFGAB".index(n.findtext("pitch/step")) - bottom for n in heads]
    over, under = (9, -1) if ledgers is None else (10 if -1 in ledgers else 99, -2 if 1 in ledgers else -99)
    return all(n.findtext("type") in ("whole", "breve") for n in heads) and all(step >= over or step <= under for step in steps)


def doubt(root, joined, blanks, bars):
    """The notes our model wrote where the picture shows an empty staff, on a page no second reading was made of:
    they stay, and the bar says so; with ink over or under the staff, where the note cannot be that ink (beside).
    root: the page's score; joined: pairs.join's record; blanks: blank_bars(); bars: conf.json `bars`, whose rows
    get `blankUnsure`, the staves to doubt. Only in a system whose staves hold as many bars as its bar lines make.
    Returns how many bars."""
    from .main_pairs import _notes
    measures, many = [p.findall("measure") for p in root.findall("part")], 0
    place = {r: (gi, w) for gi, g in enumerate(joined["groups"]) for w, r in enumerate(g, 1)}
    for k, seen in blanks.items():
        system = joined["systems"][k]
        roles = [r for r in ("upper", "lower") if r in system["staves"]]
        at = [j for j, e in enumerate(joined["entries"]) if e["system"] == k and all(e["src"].get(r) is not None for r in roles)]
        if len(roles) < 2 or not system["paired"] or len(at) != seen["bars"]:
            continue
        for r in roles:
            gi, w = place[r]
            for n in sorted({*seen[r], *(seen.get("unsure") or {}).get(r, [])}):
                j = at[n]
                if any(x.find("pitch") is not None for x in _notes(measures[gi][j], w)) \
                        and (n in seen[r] or not beside(measures[gi], j, w)):
                    bars[j].setdefault("blankUnsure", []).append(joined["staffOf"][r])
                    many += 1
    return many
