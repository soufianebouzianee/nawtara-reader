"""Which staves stand in one system: homr 0.7.0's answer checked against two others (0.7.11).

homr 0.7.0 joins staves by any tall stroke that touches both, and takes the two it finds first under a
brace for a piano. On a song it took the voice and the piano's right hand for the piano, and of such a
group only the "pair" is read (page.split_systems): the left hand was lost. Elsewhere it missed the brace
of one system in three. homr main then read the page as printed, and its reading was refused, for having
other parts or one system less than ours (main_pairs.build): every bar of the page doubted.

Two others are asked about every two neighbouring staves, before any staff is read:
  - homr main's own small model of the left margin (staff_relations: apart, one system, or a piano's
    two staves), taken from the tree homr main is run from (load);
  - the picture (pairs.joined_at_left: the line at the left end that makes staves one system;
    bar_lines.through: bar lines that run on between two staves, as a piano's do and a voice's do not).
And systems that are neither a piano nor a voice over one (four voices, two pianos) are read as what they
are, the same staves on every line: each a part of its own (parts).
Before that, a system one staff short of the others is looked at where they have it: homr's staff finder
loses a staff of a system now and then, and homr main, which found it, was refused for it (fill).
And where the picture ends inside a page's last line, or begins inside its first, the line says so (cut).
And a row of ledger lines, or print that shows through, taken for a staff is dropped before anything is joined (ledgers).
Where homr 0.7.0 and the small model agree, nothing changes, but for one case: both call two staves apart
between which three bar lines or more run on (their margin is worn or covered). Where they differ, the picture decides; a
page on which it does not back either answer everywhere stays as homr 0.7.0 has it (settle). A line at the
left that runs on past the system is a screenshot's frame and backs nothing (pairs.framed, 0.7.12).
"""
import importlib.util
import sys
from pathlib import Path

from . import bar_lines, pairs

APART, SYSTEM, PAIR = "apart", "system", "pair"
SURE = 0.9            # the small model's own limit for "sure" (staff_relations.certain_probability)
ENDS = 2.0            # staff spaces: two staves the line at the left joins begin this near to each other
RUN_ON = 3            # so many bar lines through a gap both answers call apart make one system of it, where one of
                      # the two has a system of as many staves elsewhere on the page: lines ruled down a page of
                      # one melody, or stems that meet between its lines, join nothing


def load(tree):
    """homr main's staff_relations module out of TREE, over the homr already imported; None when it is not there."""
    path = Path(tree) / "homr" / "staff_relations.py" if tree else None
    if path is None or not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("homr_main_staff_relations", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module if Path(module.model_path).is_file() else None


def staves_of(multi):
    """The page's staves one by one, top to bottom, a joined pair as its two."""
    out = [x for m in multi for s in m.staffs for x in (getattr(s, "_pair", None) or (s,))]
    return sorted(out, key=lambda s: s.min_y)


def one_column(staves):
    """Whether every staff stands under the one before it: no two side by side (a page of two columns, a
    staff found in pieces), where "the next staff" would not be the one below."""
    for a, b in zip(staves, staves[1:]):
        wide = min(a.max_x - a.min_x, b.max_x - b.min_x)
        if min(a.max_x, b.max_x) - max(a.min_x, b.min_x) < 0.5 * wide or b.min_y < a.min_y + 2 * a.average_unit_size:
            return False
    return True


LEDGER_GAP = 3.0      # staff spaces: nearer than this to its neighbour no staff is printed (a piano's two stand 4 apart or more)
LEDGER_IN = 4.0       # staff spaces from each end of the neighbour: a staff begins and ends with its system


def ledgers(staffs):
    """The staves of `staffs` that are none: a row of ledger lines, which homr's staff finder takes for a
    staff where low or high notes follow each other, or a staff that shows through from the back of a thin
    page. It stands closer to a wider staff than a staff is
    printed, and begins and ends well inside it. Measured where the two stand over each other: a tilted
    photo's boxes overlap. (Read as a system of its own, it made one more than homr main read.)"""
    import numpy as np
    out = []
    for s in staffs:
        for o in staffs:
            unit = float(o.average_unit_size)
            if o is s or s.min_x - o.min_x <= LEDGER_IN * unit or o.max_x - s.max_x <= LEDGER_IN * unit:
                continue
            x = np.linspace(s.min_x, s.max_x, 20)
            upper, lower = (s, o) if np.median(bar_lines.edge(s, x, 2) - bar_lines.edge(o, x, 2)) < 0 else (o, s)
            if np.median(bar_lines.edge(lower, x, 0) - bar_lines.edge(upper, x, -1)) < LEDGER_GAP * unit:
                out.append(s)
                break
    return out


def as_homr(multi, staves):
    """What homr 0.7.0 says of every two neighbours."""
    system = {id(x): k for k, m in enumerate(multi) for s in m.staffs for x in (getattr(s, "_pair", None) or (s,))}
    pair = {frozenset(map(id, s._pair)) for m in multi for s in m.staffs if getattr(s, "_pair", None)}
    return [APART if system[id(a)] != system[id(b)] else PAIR if frozenset((id(a), id(b))) in pair else SYSTEM
            for a, b in zip(staves, staves[1:])]


def as_model(relations, predictions, staves):
    """[(answer, probability it gives "apart")] of the small model for every two neighbours, or None."""
    around, crops = relations.page_inputs(predictions, staves)
    if around != list(zip(range(len(staves) - 1), range(1, len(staves)))):
        return None
    p = relations.get_model().predict(crops)
    taken = set(relations._select_grand_staffs(around, p))
    return [(PAIR if k in taken else APART if q[relations.SEPARATE] >= 0.5 else SYSTEM, float(q[relations.SEPARATE]))
            for k, q in enumerate(p)]


def _runs(says):
    """The systems an answer makes: [first, last] staff numbers of each run of neighbours it joins."""
    out = [[0, 0]]
    for k, word in enumerate(says):
        if word == APART:
            out.append([k + 1, k + 1])
        else:
            out[-1][1] = k + 1
    return out


def _plain(says):
    """An answer with every system of two staves called a pair: there the two words mean the same
    (page.split_systems reads both as one system of two staves)."""
    out = list(says)
    for first, last in _runs(says):
        if last - first == 1:
            out[first] = PAIR
    return out


def _joined(grey, above, below, ends=False, frame=False):
    """Whether the picture shows two staves as one system: the line at their left end, or two bar lines or
    more that run on between them (a left line cut off or worn away). ends: that line counts only where both
    staves begin near it: a staff followed too far left ends at the paper's edge, which is a line too.
    frame: the line runs on past the system (pairs.framed) and tells nothing."""
    left = not frame and (not ends or abs(above.min_x - below.min_x) <= ENDS * min(above.average_unit_size, below.average_unit_size))
    return left and pairs.joined_at_left(grey, above, below) or len(bar_lines.through(grey, above, below)) >= 2


def _seen(grey, staves, first, last):
    """What the picture says inside a system of three staves or more: a pair where bar lines run on
    between two staves and not between them and the next."""
    through = [bool(bar_lines.through(grey, staves[k], staves[k + 1])) for k in range(first, last)]
    return [PAIR if on and not (k and through[k - 1]) and not (k + 1 < len(through) and through[k + 1]) else SYSTEM
            for k, on in enumerate(through)]


def settle(multi, grey, relations, predictions, group):
    """homr 0.7.0's groups of a page, or those of the small model where the two differ and the picture
    backs the small model at every place they do. group: makes a group of a list of staves.
    Returns (groups, record): record None when the two agree (or were not compared: a page of one
    staff, two columns, no small model), else dict(asked=, settled=, homr=, model=)."""
    staves = staves_of(multi)
    if relations is None or len(staves) < 2 or not one_column(staves):
        return multi, None
    answers = as_model(relations, predictions, staves)
    if answers is None:
        return multi, None
    ours, model = _plain(as_homr(multi, staves)), _plain([word for word, _p in answers])
    sizes = {b - a + 1 for says in (ours, model) for a, b in _runs(says)} - {1}
    run_on = [k for k, word in enumerate(model) if sizes and word == APART and ours[k] == APART
              and len(bar_lines.through(grey, staves[k], staves[k + 1], whole=True)) >= RUN_ON]
    whole = _runs([SYSTEM if k in run_on else word for k, word in enumerate(model)])
    run_on = [k for k in run_on if any(a <= k < b and b - a + 1 in sizes for a, b in whole)]
    if run_on:
        joined = [SYSTEM if k in run_on else word for k, (word, _p) in enumerate(answers)]
        for first, last in _runs(joined):
            seen = _seen(grey, staves, first, last)
            for k in run_on:
                if first <= k < last:
                    joined[k] = seen[k - first]
        model = _plain(joined)
    if ours == model:
        return multi, None
    record = dict(homr=[b - a + 1 for a, b in _runs(ours)], model=[b - a + 1 for a, b in _runs(model)], settled=False)
    apart = [k for k, (a, b) in enumerate(zip(ours, model)) if (a == APART) != (b == APART)]
    record["asked"] = sum(1 for a, b in zip(ours, model) if a != b)
    for k in apart:
        p, join = answers[k][1], model[k] != APART
        if model[k] != APART and len(bar_lines.through(grey, staves[k], staves[k + 1], whole=True)) >= 2:
            continue   # bar lines that run on tell it alone: the margin the small model looks at may be worn or covered
        frame = join and pairs.framed(grey, staves, *next(run for run in _runs(model) if run[0] <= k < run[1]))
        if (1 - p if join else p) < SURE or _joined(grey, staves[k], staves[k + 1], ends=join, frame=frame) != join:
            return multi, record
    for first, last in _runs(model):
        if last - first >= 2 and model[first:last] != ours[first:last]:
            seen = _seen(grey, staves, first, last)
            if any(model[k] != ours[k] and model[k] != seen[k - first] for k in range(first, last)):
                return multi, record
    record["settled"] = True
    kept = {}   # a group both answers make the same is handed on as it is
    for m in multi:
        inside = staves_of([m])
        kept[(id(inside[0]), id(inside[-1]))] = m
    out = []
    for first, last in _runs(model):
        old = kept.get((id(staves[first]), id(staves[last])))
        if old is not None and model[first:last] == ours[first:last]:
            out.append(old)
            continue
        row, k = [], first
        while k <= last:
            if k < last and model[k] == PAIR:
                row.append(staves[k].merge(staves[k + 1]))
                k += 2
            else:
                row.append(staves[k])
                k += 1
        out.append(group(row))
    return out, record


UNEVEN = 0.25         # how far, as a share, a gap may be from the other system's and still hold the lost staff


def fill(multi, staff_map, HM, group):
    """The groups of a page with the staff put back that homr's staff finder lost in a system: on a page
    where half the systems or more hold as many staves (three or more), one that holds one less is looked
    at where the nearest full system has a staff more. It is put back only where homr's staff map shows
    its lines (pairs.complete), in one place and no other. Pages of pairs have their own (page.split_systems).
    Returns (groups, how many put back)."""
    rows = [staves_of([m]) for m in multi]
    most = max(map(len, rows), default=0)
    if staff_map is None or most < 3 or 2 * sum(len(row) == most for row in rows) < len(rows):
        return multi, 0
    found, out, added = [s for row in rows for s in row], list(multi), 0
    for n, row in enumerate(rows):
        if len(row) != most - 1:
            continue
        k = min((k for k, other in enumerate(rows) if len(other) == most), key=lambda k: abs(k - n))
        full, places = rows[k], []
        for at in range(most):
            if at == 0:
                near, far, sign = row[0], full[1].min_y - full[0].min_y, -1
            else:
                near, far, sign = row[at - 1], full[at].min_y - full[at - 1].min_y, 1
            if 0 < at < most - 1:   # between two staves: their gap must be the full system's over the lost one
                gap, usual = row[at].min_y - row[at - 1].min_y, full[at + 1].min_y - full[at - 1].min_y
                if abs(gap - usual) > UNEVEN * usual:
                    continue
                far *= gap / usual
            got = pairs.complete(near, [far], staff_map, found, HM, (sign,))
            if got is not None:
                places.append((at, got[1]))
        if len(places) != 1:
            continue
        at, staff = places[0]
        staves = row[:at] + [staff] + row[at:]
        rows[n], new, i = staves, [], 0
        for like in multi[k].staffs:   # paired as the full system is
            wide = 2 if getattr(like, "_pair", None) else 1
            new.append(staves[i] if wide == 1 else staves[i].merge(staves[i + 1]))
            i += wide
        out[n] = group(new)
        found.append(staff)
        added += 1
    return (out, added) if added else (multi, 0)


def cut(multi, height):
    """The first and the last system of a page whose missing staves the picture does not hold: a screenshot
    that ends under a song's voice. On a page where half the systems or more hold as many staves (three or
    more), a last one that holds fewer is cut when its next staff, as far down as in the nearest full
    system, would have its middle line below the picture; the first one likewise at the top. A line whose
    empty staves are not printed keeps the page's margin under it, which has room for the staff. The top
    staff of the system gets `_left_out`, how many are missing: every bar of it says so
    (pairs.mark_left_out). Returns how many systems."""
    rows = [staves_of([m]) for m in multi]
    shapes = [[2 if getattr(s, "_pair", None) else 1 for s in m.staffs] for m in multi]
    most, many = max(map(len, rows), default=0), 0
    if most < 3 or 2 * sum(len(row) == most for row in rows) < len(rows):
        return 0
    for n, last in ((0, False), (len(rows) - 1, True)):
        row, lost = rows[n], most - len(rows[n])
        if not lost:
            continue
        k = min((k for k, other in enumerate(rows) if len(other) == most), key=lambda k: abs(k - n))
        full, size, middle = rows[k], len(shapes[n]), (row[0].max_y - row[0].min_y) / 2
        if last and (shapes[n] == shapes[k][:size] or set(shapes[n]) == {1}):
            off = row[-1].min_y + full[len(row)].min_y - full[len(row) - 1].min_y + middle > height
        elif not last and shapes[n] == shapes[k][-size:]:
            off = row[0].min_y - (full[lost].min_y - full[lost - 1].min_y) + middle < 0
        else:
            continue
        if off:
            row[0]._left_out = lost
            many += 1
    return many


def parts(multi, group):
    """The groups of a page whose systems all hold as many staves (three or more) but are not all a voice over
    a piano: every staff alone, so each is read as a part of its own (homr writes one part per staff of a
    group). Where most of them are a voice over a piano, the others are made so too: their brace was
    missed. Any other page: as it is. Up to 0.7.10 the top staff or pair of such a system was read and
    the rest left out."""
    layout = [tuple(2 if getattr(s, "_pair", None) else 1 for s in m.staffs) for m in multi]
    if not layout or len({sum(row) for row in layout}) != 1 or sum(layout[0]) < 3 or all(row == (1, 2) for row in layout) \
            or not any(2 in row for row in layout):
        return multi, None
    if 2 * layout.count((1, 2)) > len(layout):
        out = []
        for m, row in zip(multi, layout):
            voice, up, low = staves_of([m]) if row != (1, 2) else (None, None, None)
            out.append(m if row == (1, 2) else group([voice, up.merge(low)]))
        return out, None
    return [group(staves_of([m])) if 2 in row else m for m, row in zip(multi, layout)], sum(layout[0])

def shape(multi):
    """Which staves stand together, to compare two groupings of one page."""
    return [[tuple(map(id, getattr(s, "_pair", None) or (s,))) for s in m.staffs] for m in multi]


def uneven(multi):
    """Whether homr would be handed systems of unequal size with no pair among them (page.split_systems takes
    the pages with a pair). It then leaves the first or the last one out, or reads every staff as a line of one
    melody: four voices of which one line does not print an empty staff became 33 bars for 9."""
    return len({len(m.staffs) for m in multi}) > 1 and not any(getattr(s, "_pair", None) for m in multi for s in m.staffs)


def handed_alike(live, multi, separate):
    """Whether homr reads the same staves in the same order from two groupings of one page. It takes systems of
    unequal size apart itself before it reads them (`separate`, homr's own function for that): the lines of a
    melody, two of them tied by a stroke here and there, come out as the same single lines either way. No where
    a pair is among the staves (page.split_systems hands those on), or where homr leaves a line out or reads a
    page mostly of several staves a line as one melody (lost)."""
    if any(getattr(s, "_pair", None) for m in (*live, *multi) for s in m.staffs):
        return False
    try:
        a, b = separate(live), separate(multi)
    except Exception:
        return False
    return shape(a) == shape(b) and lost(live, a) is None and lost(multi, b) is None


def regroup(live, grey, relations, predictions, staff_map, HM, separate=None):
    """The groups of a page from homr's own (`live`): settle, fill and parts one after the other, each an extra
    that leaves the groups as they are when it fails. What comes out of them is taken only where homr can read it
    (uneven), and says so, unless homr reads the same from both (handed_alike; separate: homr's function that
    takes unequal systems apart). Returns (groups, marks for conf.json `staves`)."""
    def group(staves):
        return HM.MultiStaff(staves, [])
    multi, marks = live, {}
    if grey is not None and relations is not None and predictions is not None:
        try:
            multi, settled = settle(multi, grey, relations, predictions, group)
        except Exception as e:
            settled = dict(error=type(e).__name__)
        if settled:
            marks["regrouped"] = settled
    try:
        multi, filled = fill(multi, staff_map, HM, group)
    except Exception:
        filled = 0
    multi, each = parts(multi, group)
    if shape(multi) != shape(live) and uneven(multi):
        multi, each, filled = live, None, 0
        marks["regrouped"] = dict(marks.get("regrouped") or {}, settled=False, uneven=True)
    if each:
        marks["staffParts"] = each
    if filled:
        marks["stavesFilled"] = filled
    if shape(multi) != shape(live) and not (separate and handed_alike(live, multi, separate)):
        marks["groupedTwoWays"] = ["systems"]
        marks["systemsChanged"] = dict(of=len(multi), lines=changed(live, multi))
    short = cut(multi, grey.shape[0]) if grey is not None else 0
    if short:
        marks["systemsCut"] = short
    return multi, marks


def changed(live, multi):
    """Which systems of `multi` (their numbers) homr did not have itself: other staves, or other pairs of them."""
    def made(m):
        return tuple(tuple(map(id, getattr(s, "_pair", None) or (s,))) for s in m.staffs)
    own = {made(m) for m in live}
    return [k for k, m in enumerate(multi) if made(m) not in own]


def mark(doc):
    """The page's `staves.groupedTwoWays` on the bars of conf.json too: bars keep it when pages are put together.
    Only on the systems that were put together otherwise (`systemsChanged`), where the page's bars begin as many
    lines as it has systems; on every bar where they do not, or where a line of the page is not in the reading."""
    why, bars = doc["staves"].get("groupedTwoWays"), doc["bars"]
    if not why:
        return
    new, number, starts = doc["staves"].get("systemsChanged") or {}, -1, [k == 0 or bool(b.get("startsStaff")) for k, b in enumerate(bars)]
    some = list(why) == ["systems"] and new.get("lines") and sum(starts) == new.get("of")
    for bar, first in zip(bars, starts):
        number += first
        if not some or number in new["lines"]:
            bar["groupedTwoWays"] = True


def lost(given, kept):
    """What homr did to systems of unequal size (`given`, `kept`: its groups before and after): "line left out",
    "staves in a row" where a page mostly of several staves a line was read as one melody, or None."""
    if sum(len(m.staffs) for m in kept) < sum(len(m.staffs) for m in given):
        return "line left out"
    several = sum(len(m.staffs) > 1 for m in given)
    return "staves in a row" if len(kept) > len(given) and 2 * several > len(given) else None
