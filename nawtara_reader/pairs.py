"""A page of two-staff systems (piano, or a voice over a piano): every staff read alone, the staves of a
system written as one part with two staves (0.6.0).

homr's cutter joins the two staves of a braced pair into one staff; homr's own reading of that joined
staff mixes the hands, and before 0.6.0 the model was given the upper staff alone (the left hand was
lost, with no word of it). Here (page.split_systems, mode "pairs"):

  plan(systems)        which staves are fed, in reading order (each system top to bottom), and the role
                       of each: "upper" and "lower" of a pair, "voice" for a single staff over a pair
  voices(plan, tokens) the model's tokens of each staff, gathered per role: one voice per role, a line
                       per system (homr writes one part per voice, as for any group of staves)
  join(xml, plan, rows) page.musicxml rewritten: the parts of the roles become one part with two staves
                       (the piano: upper on staff 1, lower on staff 2, lower voices numbered from 5) and,
                       for a song, the voice as its own part before it

Bars are matched by the shared bar lines, system by system: the n-th bar holding music (a note, a rest,
a rest of several bars) of the lower staff is the n-th of the upper. A system whose staves do not hold the
same number of such bars is not paired: its bars are those of its first staff (the voice, else the upper
staff), the other staff's notes are left out of those bars (its clef and key are kept), and every bar of
the system says so in conf.json (`unpaired`), for the server to doubt. Two staves of one part that read
different keys keep each its own key, and those bars say so too (`keysDiffer`). Nothing is paired quietly.

What the join keeps for conf.json and layout.json (`JOINED` in page.py): for every bar of the written part,
the bar of each role it was made from.
"""
import copy
from fractions import Fraction
import math
import sys
import xml.etree.ElementTree as ET

ROLES_PIANO = ("upper", "lower")
ROLES_SONG = ("voice", "upper", "lower")


# ---- what joins two staves, and what only passes by them (0.7.6) ------------------------------------
#
# homr takes two staves for one system when a tall thin stroke touches both. On a screenshot, or a page
# in a black frame, the edge of the page is such a stroke: it runs past every staff at the left or right
# end, homr sees pieces of it, and a melody's lines came back as a piano's two hands, or four of them as
# one bracketed group of which only the top staff was read (lines lost with no word of it). A brace, a
# bracket, a system's line or a bar line ends at the staves it joins; an edge goes on. One end may go on
# all the same: a song whose voice staff was cut off, or not found, keeps its system's line, which runs up
# from the piano's two staves to nothing we know. Its other end stands on a staff's outer line, where the
# staves begin or inside them; an edge's other end does not, or it is the end of the picture itself.
EDGE_PAST = 5.0     # staff spaces of ink beyond the outer staves a stroke touches: more than a bracket's hook or a
                    # stem standing on a bar line
EDGE_ENDS = 1.0     # staff spaces: how near a staff's outer line, and the staves' ends, such a line's other end stands
EDGE_DARK = 0.8     # ink: under this share of the paper's grey beside it
EDGE_PALE = 0.9     # a thin frame drawn in grey (a screenshot's border, 12-17: grey 207 on paper 250): followed at this
                    # share when no ink is found at EDGE_DARK where homr saw a stroke


def _ink_run(grey, x, y, unit, known=(), share=EDGE_DARK):
    """(top, bottom, {row: column}) of the unbroken dark stroke through (x, y), or None: followed up and down a pixel
    at a time, one pixel sideways at most in each row (a page may lean), over breaks of a third of a
    staff space. known: strokes followed before; one that passes here is returned as it is. share: ink is
    under this share of the paper's grey beside it."""
    import numpy as np
    height, width = grey.shape
    side = max(3, int(round(4 * unit)))

    def dark(row, col):
        a, b = max(0, col - side), min(width, col + side + 1)
        paper = np.percentile(grey[row, a:b], 85)   # the paper is on one side of an edge at least
        return paper > 40 and grey[row, col] < share * paper

    def near(row, col, reach):
        cols = [c for c in sorted(range(col - reach, col + reach + 1), key=lambda c: abs(c - col)) if 0 <= c < width]
        return next((c for c in cols if dark(row, c)), None)

    row, col = int(round(y)), int(round(x))
    if not 0 <= row < height:
        return None
    start = near(row, col, max(2, int(round(unit))))
    if start is None:
        return None
    for run in known:
        if abs(run[2].get(row, -9) - start) <= 1:
            return run
    ends, track = [], {row: start}
    for step in (-1, 1):
        r, c, last, gap = row, start, row, 0
        while 0 <= r + step < height and gap <= max(2, unit / 3):
            r += step
            found = near(r, c, 1)
            if found is None:
                gap += 1
            else:
                c, last, gap = found, r, 0
                track[r] = c
        ends.append(last)
    return ends[0], ends[1], track


def _outer_lines(staff, x):
    """(top line, bottom line, left end, right end) of a homr staff at column x: a page may lean."""
    grid = getattr(staff, "grid", None)
    if not grid:
        return staff.min_y, staff.max_y, staff.min_x, staff.max_x
    at = min(grid, key=lambda p: abs(p.x - x))
    return min(at.y), max(at.y), staff.min_x, staff.max_x


def _ends_on_a_staff(run, box, staffs, unit, height):
    """Whether one end of the stroke stands on the outer line of the staves it touches: its foot on the
    lowest one's bottom line, or its head on the highest one's top line, no further left or right than
    the staff goes, and not where the picture ends (an edge cut off there ends anywhere). The stroke is
    the ink followed (run); then that ink with homr's box, where the box goes on: a system's line runs
    into its brace's tip, and the ink may have been followed down the brace."""
    top, bottom, track = run
    (x, y), tall = box.center, max(box.size)
    ink = ((top, track[top]), (bottom, track[bottom]))
    whole = (min(ink[0], (y - tall / 2, x)), max(ink[1], (y + tall / 2, x)))
    near = EDGE_ENDS * unit
    margin = max(2, unit / 4)
    for head, foot in (ink, whole):
        touched = [s for s in staffs if s.min_y <= foot[0] and s.max_y >= head[0]]
        if not touched:
            continue    # ink between staves, on none of them
        for (end, at), staff, line in ((foot, max(touched, key=lambda s: s.max_y), 1),
                                       (head, min(touched, key=lambda s: s.min_y), 0)):
            if end <= margin or end >= height - 1 - margin:
                continue
            lines = _outer_lines(staff, at)
            if abs(end - lines[line]) <= near and lines[2] - near <= at <= lines[3] + near:
                return True
    return False


def page_edges(grey, staffs, boxes):
    """The indices of `boxes` (homr's brace and bar-line candidates: center, size) that lie on an edge of
    the page, not on a stroke that joins staves. grey: the page homr reads, one channel; staffs: homr's
    staves (min_x, max_x, min_y, max_y, average_unit_size, grid). An edge, when neither end of the ink
    stands on a staff (_ends_on_a_staff):
      - the ink goes on more than EDGE_PAST staff spaces above the highest staff it touches, or below the
        lowest (0.7.6);
      - followed as pale ink (EDGE_PALE), it goes on past the staves to the top or the foot of the
        picture: a frame drawn in grey, or a frame line on a tilted photo that is dark only where it
        crosses the staves' left ends (12-17). A dark stroke, a brace or a system line, ends at its staves.
    Pale ink is also what is followed where no dark ink, or a crumb of it, lies under homr's stroke. Pale ink never
    makes an edge of a dark stroke that stands on a staff: a shaded margin or a crease beside a system line."""
    out, runs, pales = set(), [], []
    height = grey.shape[0]
    margin = 2
    for i, box in enumerate(boxes):
        (x, y), tall = box.center, max(box.size)
        unit = float(min(staffs, key=lambda s: abs((s.min_y + s.max_y) / 2 - y)).average_unit_size)
        if tall < 2 * unit:
            continue   # too short to join anything
        run = _ink_run(grey, x, y, unit, runs)
        if run is not None:
            runs.append(run)
        pale = _ink_run(grey, x, y, unit, pales, EDGE_PALE)
        if pale is not None:
            pales.append(pale)
        dark = run
        # a dark stroke under homr's box that stands on a staff joins staves: pale ink beside it (shading, a crease)
        # cannot make it an edge
        joins = dark is not None and dark[1] - dark[0] >= tall / 2 and _ends_on_a_staff(dark, box, staffs, unit, height)
        if pale is not None and (run is None or (run[1] - run[0] < tall / 2 and pale[1] - pale[0] > run[1] - run[0])):
            # no dark ink, or a crumb of it, where homr saw a stroke: a pale one, as a frame drawn in grey
            run = pale
        for ink, whole in ((run, False), (pale, True)):
            if ink is None or (whole and joins):
                continue
            touched = [s for s in staffs if s.min_y <= ink[1] and s.max_y >= ink[0]]
            if not touched:
                continue
            past = (min(s.min_y for s in touched) - ink[0] > EDGE_PAST * unit
                    or ink[1] - max(s.max_y for s in touched) > EDGE_PAST * unit)
            if whole:   # the pale ink counts only where it reaches the picture's end
                edge = past and len(touched) >= 2 and (ink[0] <= margin or ink[1] >= height - 1 - margin)
            else:
                edge = past
            if edge and not _ends_on_a_staff(ink, box, staffs, unit, height):
                out.add(i)
                break
    return out


# ---- two systems a stroke ties together (0.7.7) ----------------------------------------------------
#
# A pencil stroke, or a crack of a photocopy, from one piano system down to the next: homr makes the two
# one bracketed group, and of a group only the first system is read (page.split_systems). A whole system
# was lost, and homr main's reading, which held it, was refused for having one system more. What makes
# staves one system is the line at their left end; it is looked for between every two neighbours of a
# group that holds two pairs or more, and where there is none the group is cut in two.
#
# The line is looked for as ONE straight stroke, followed into both staves: a printed system line runs on
# along them, a measure number or a pencil stroke that stands between them does not. A pale or worn line
# has breaks, so its longest break counts beside its ink. Measured on 41 pairs of neighbouring systems of
# our made pages (pencil, specks, blur), which must be cut, and 69 of two pianos under one line (broken,
# dropped out, small, leaning, a left end found 3.5 or 6 spaces off), which must not: 1 and 0 wrong. (The
# first rule, ink anywhere near the left end in 0.8 of the rows between: 10 and 42.)
# Not told apart: a page cropped so that its left line is gone is cut; a straight stroke drawn along the
# left end from system to system still ties them.
LEFT_REACH = 1.0    # staff spaces beyond the staves' left ends where the line may stand
LEFT_PAST = 3.0     # staff spaces the line is followed into each of the two
LEFT_LEAN = 0.05    # how far it may lean, share of its height (half a staff space at least)
LEFT_BREAK = 2.0    # staff spaces: its longest break
LEFT_INK = 0.8      # share of its rows with ink


def joined_at_left(grey, above, below):
    """Whether a line at the left end joins two staves one over the other (homr's staves, or a pair's two
    merged): a straight stroke near their left ends, from LEFT_PAST spaces inside the one to as far inside
    the other, with no break over LEFT_BREAK spaces and ink in LEFT_INK of its rows."""
    unit = float(min(above.average_unit_size, below.average_unit_size))
    if below.min_y - above.max_y < 2 * unit:
        return True   # no room between them to tell: left as homr has them
    return _stroke(grey, above.max_y - LEFT_PAST * unit, below.min_y + LEFT_PAST * unit,
                   min(above.min_x, below.min_x), max(above.min_x, below.min_x), unit)


def _stroke(grey, top, bottom, near, far, unit):
    """Whether one straight stroke runs from row `top` to row `bottom` within LEFT_REACH spaces of near..far."""
    import numpy as np
    top, bottom = max(0, int(round(top))), min(grey.shape[0], int(round(bottom)))
    left, right = max(0, int(near - LEFT_REACH * unit)), min(grey.shape[1], int(far + LEFT_REACH * unit) + 1)
    height, width, side = bottom - top, right - left, int(round(4 * unit))
    if height < 2 or width < 1:
        return False
    paper = np.percentile(grey[top:bottom, max(0, left - side):right + side], 85, axis=1)[:, None]
    dark = (grey[top:bottom, left:right] < EDGE_DARK * paper) & (paper > 40)
    ink = dark.copy()
    for k in range(1, max(1, int(round(unit / 8))) + 1):   # a line is not quite straight on a photo
        ink[:, k:] |= dark[:, :-k]
        ink[:, :-k] |= dark[:, k:]
    rows, step = np.arange(height), max(1, int(unit / 8))
    lean = int(max(unit / 2, LEFT_LEAN * height))
    for start in range(0, width, step):
        for end in range(max(0, start - lean), min(width, start + lean + 1), step):
            on = np.flatnonzero(ink[rows, np.rint(start + (end - start) * rows / (height - 1)).astype(int)])
            if len(on) < LEFT_INK * height:
                continue
            if max(on[0], height - 1 - on[-1], np.diff(on).max() - 1) <= LEFT_BREAK * unit:
                return True
    return False


FRAME_NEAR, FRAME_FAR = 1.5, 4.5   # staff spaces past the outer staff where a frame still runs and a brace's hook has ended
FRAME_ROOM = 1.5                   # staff spaces of that which must be there to tell


def framed(grey, staves, first, last):
    """Whether the line at the left of the staves first..last is not shown to be their own: it runs on above
    the first or below the last (a screenshot's frame, the edge of a window or a sheet), or the picture ends so
    near to both that there is no telling. A system's line ends with its outer staves."""
    unit, seen = float(min(s.average_unit_size for s in staves[first:last + 1])), []
    a, b = staves[first], staves[last]
    over = staves[first - 1].max_y + FRAME_NEAR * unit if first else 0
    under = staves[last + 1].min_y - FRAME_NEAR * unit if last + 1 < len(staves) else grey.shape[0]
    for staff, top, bottom in ((a, max(over, a.min_y - FRAME_FAR * unit), a.min_y - FRAME_NEAR * unit),
                               (b, b.max_y + FRAME_NEAR * unit, min(under, b.max_y + FRAME_FAR * unit))):
        if bottom - top >= FRAME_ROOM * unit:
            seen.append(_stroke(grey, top, bottom, staff.min_x, staff.min_x, unit))
    return any(seen) or not seen


def untie(multi, grey, group):
    """homr's groups with every group of two pairs or more cut where no line at the left joins its
    neighbours. group: makes a group of a list of staves. Returns (groups, how many cuts); a group with
    fewer pairs is returned as it is. The staves of a group that was cut say so (`_untied`, read by plan)."""
    out, cuts = [], 0
    for m in multi:
        if sum(1 for s in m.staffs if getattr(s, "_pair", None)) < 2:
            out.append(m)
            continue
        runs = [[m.staffs[0]]]
        for above, below in zip(m.staffs, m.staffs[1:]):
            if joined_at_left(grey, above, below):
                runs[-1].append(below)
            else:
                runs.append([below])
        out += [m] if len(runs) == 1 else [group(r) for r in runs]
        cuts += len(runs) - 1
        if len(runs) > 1:
            for s in m.staffs:
                for staff in (s, *(getattr(s, "_pair", None) or ())):
                    staff._untied = True
    return out, cuts


def plan(systems, pair_page=True):
    """systems: (kind, a, b) in reading order, kind "pair" (a upper, b lower), "song" (a voice, b the
    pair (upper, lower)) or "single" (a, b None). `pair_page`: most of the page's staves sit in pairs
    (a single staff there is a pair whose other staff was not found); else a page of single staves
    with some pairs among them. Returns the plan: the roles of the page, the fed staves in reading
    order, and each system's role -> index into `fed`."""
    roles = ROLES_SONG if any(k == "song" for k, *_ in systems) else ROLES_PIANO
    fed, out = [], []
    for kind, a, b in systems:
        if kind == "pair":
            staves = [("upper", a), ("lower", b)]
        elif kind == "song":
            staves = [("voice", a), ("upper", b[0]), ("lower", b[1])]
        else:   # a staff left single on a page of pairs: the system's first staff, the others not found
            staves = [(roles[0], a)]
        row = dict(kind=kind, staves={})
        for role, staff in staves:
            row["staves"][role] = len(fed)
            fed.append(staff)
        if any(getattr(staff, "_untied", False) for _, staff in staves):
            row["untied"] = True   # cut from a neighbour homr had tied it to (untie)
        left = sum(getattr(staff, "_left_out", 0) for _, staff in staves)
        if left:
            row["leftOut"] = left   # staves of its group that no model reads (page.split_systems)
        out.append(row)
    return dict(roles=list(roles), systems=out, fed=fed, keys=[], pairPage=pair_page)


def mark_left_out(bars, plan):
    """`partsLeftOut` on every bar (conf.json bars) of a system with staves that were found and not read (the
    top staff or pair of a group is read, page.split_systems): how many. The systems are counted by the bars'
    `startsStaff`; when that count is not the page's, every bar is marked. Returns how many bars."""
    left = {k: s["leftOut"] for k, s in enumerate(plan["systems"]) if s.get("leftOut")}
    if not left:
        return 0
    starts, number, marked = sum(1 for k, bar in enumerate(bars) if k == 0 or bar.get("startsStaff")), -1, 0
    for k, bar in enumerate(bars):
        number += k == 0 or bool(bar.get("startsStaff"))
        many = left.get(number) if starts == len(plan["systems"]) else max(left.values())
        if many:
            bar["partsLeftOut"] = many
            marked += 1
    return marked


def voices(plan, tokens, symbol):
    """One token list per role (in plan["roles"] order): the role's staves, system after system, each
    followed by a line break, as homr builds a voice. A staff read as nothing still ends its line, so
    line k of a role is always the k-th system holding that role (plan["lines"])."""
    out = []
    plan["lines"] = {}
    for role in plan["roles"]:
        voice, held = [], []
        for number, system in enumerate(plan["systems"]):
            if role not in system["staves"]:
                continue
            voice.extend(tokens[system["staves"][role]])
            voice.append(symbol("newline"))
            held.append(number)
        plan["lines"][role] = held
        out.append(voice)
    return out


def lower_staves(plan):
    """The fed indices of the page's lower staves (of a pair, or of a song's piano), in reading order."""
    return [system["staves"]["lower"] for system in plan["systems"] if "lower" in system["staves"]]


def pair_staves(plan):
    """The fed indices of the staves of the page's pairs (a pair system's two staves, a song's piano)."""
    return {system["staves"][r] for system in plan["systems"] if "lower" in system["staves"]
            for r in ("upper", "lower") if r in system["staves"]}


def quarter_tone_probe(plan, lowers=False):
    """The staves the first model reads before a pair model is trusted with the page: a song's voices
    and the single staves of a page of single staves with pairs among them (both read by the first
    model anyway), the upper staff of every pair and, with `lowers`, every lower staff."""
    voices = [system["staves"]["voice"] for system in plan["systems"] if "voice" in system["staves"]]
    voices += [system["staves"]["upper"] for system in plan["systems"]
               if "lower" not in system["staves"] and "upper" in system["staves"]]
    uppers = [system["staves"]["upper"] for system in plan["systems"]
              if "lower" in system["staves"] and "upper" in system["staves"]]
    below = [system["staves"]["lower"] for system in plan["systems"] if "lower" in system["staves"]] if lowers else []
    return voices + uppers + below


def quarter_tonal(tokens, key):
    """Whether a staff's reading holds a quarter tone: a key with a half-flat or half-sharp (the first
    or any later one, a key change inside the line), or a note whose sign is one (lift qb or q#)."""
    if key and ".5" in key:
        return True
    for t in tokens or []:
        rhythm = getattr(t, "rhythm", "") or ""
        if rhythm.startswith("keySignature_") and ".5" in rhythm:
            return True
        if getattr(t, "lift", None) in ("qb", "q#"):
            return True
    return False


# How much quarter tone moves a page of pairs off the pair model (0.7.2). Our model writes a false
# half-sharp or half-flat now and then: one sign, in one bar, a different one on another page. Up to
# 0.7.1 one such sign anywhere on the page kept the whole page on our model, and a piano page lost the
# pair model's chords, voices and clef changes for it. A printed quarter-tone key stands on every staff
# it governs, and a maqam's quarter-tone degree comes back bar after bar; a stray sign does neither.
# Below both, the pair model reads the page, and each bar where our model alone saw a quarter tone says
# so (`signsDiffer`, as for any sign the pair model did not read): a doubt, never a quiet loss.
QT_KEY_STAVES = 2   # staves whose key (the first or a later one) holds a half-flat or a half-sharp
QT_SIGN_BARS = 3    # bars holding one quarter-tone sign on one letter (any staff, any octave)


def quarter_tone_evidence(staves):
    """staves: [(tokens, key)] of the staves our model read (key: the staff's first key token).
    Returns dict(keyStaves, signBars, sign): how many staves hold a quarter-tone key (the first or a
    later one), and the most bars any one quarter-tone sign on one letter is read in (`sign`, as
    "<letter><lift>", the one that has them; None when no sign is read). A bar is a bar of one staff:
    the same bar on two staves counts twice."""
    key_staves, bars = 0, {}
    for s, (tokens, key) in enumerate(staves):
        if (key and ".5" in key) or any((getattr(t, "rhythm", "") or "").startswith("keySignature_")
                                        and ".5" in t.rhythm for t in tokens or []):
            key_staves += 1
        for b, bar in enumerate(_bars(tokens)):
            for t in bar:
                lift = getattr(t, "lift", None)
                if lift in ("qb", "q#"):
                    pitch = getattr(t, "pitch", None) or "?"
                    bars.setdefault(f"{pitch[0]}{lift}", set()).add((s, b))
    sign = max(sorted(bars), key=lambda k: len(bars[k])) if bars else None
    return dict(keyStaves=key_staves, signBars=len(bars[sign]) if sign else 0, sign=sign)


def quarter_tones_hold(evidence):
    """Whether quarter_tone_evidence is enough to keep a page of pairs off the pair model."""
    return evidence["keyStaves"] >= QT_KEY_STAVES or evidence["signBars"] >= QT_SIGN_BARS


def _key_signs(token):
    """The quarter-tone signs of a key token, as sign_check writes signs: "keySignature_B:-0.5,E:-1"
    -> {"Bqb"}."""
    out = set()
    for part in (token or "").replace("keySignature_", "").split(","):
        step, _, alter = part.partition(":")
        if step and alter.strip() in ("-0.5", "0.5", "+0.5"):
            out.add(f"{step.strip()[0]}{'qb' if alter.strip().startswith('-') else 'q#'}")
    return out


def quarter_tone_keys(plan, staves):
    """When a page stays on the pair model although our model read a quarter-tone key (on fewer
    staves than QT_KEY_STAVES): {system number: sorted signs of that key}, for every system holding a
    staff whose key (the first or a later one) our model read with a half-flat or half-sharp. The pair
    model reads no quarter tone, so every bar of those systems is doubted on every staff
    (`signsDiffer`): a quarter-tone key the pair model read as a flat must not pass quietly.
    staves: [(tokens, key)] by fed index."""
    marks = {}
    for i, (tokens, key) in enumerate(staves):
        signs = _key_signs(key)
        for t in tokens or []:
            if (getattr(t, "rhythm", "") or "").startswith("keySignature_"):
                signs |= _key_signs(t.rhythm)
        if not signs:
            continue
        for number, system in enumerate(plan["systems"]):
            if i in system["staves"].values():
                marks.setdefault(number, set()).update(signs)
    return {k: sorted(v) for k, v in marks.items()}


def system_of(plan, i):
    """The number of the system that holds fed staff i (None when none does)."""
    return next((n for n, s in enumerate(plan["systems"]) if i in s["staves"].values()), None)


SIGNS = ("#", "##", "b", "bb", "N", "qb", "q#")


def _bars(tokens):
    """A staff's reading cut into bars as homr cuts them (page.build_measures): each bar's tokens."""
    bars, cur = [], []
    for t in tokens or []:
        r = getattr(t, "rhythm", "") or ""
        if r == "repeatStart":
            bars.append(cur)
            cur = [t]
            continue
        cur.append(t)
        if "barline" in r or r in ("repeatEnd", "repeatEndStart"):
            bars.append(cur)
            cur = []
    if cur:
        bars.append(cur)
    return bars


def _signed(bar):
    return {(t.pitch[0], t.lift) for t in bar if (getattr(t, "rhythm", "") or "").startswith("note")
            and getattr(t, "lift", None) in SIGNS and getattr(t, "pitch", None)}


def sign_check(first, second):
    """Where the pair model's reading of a staff (`second`) lacks an accidental sign the first model
    read on the same staff (`first`: a sign on a note of the same letter, in the same bar): the second
    has no quarter tones, so a half-flat it saw as nothing (or as a flat) is a sign the first may have
    seen as a flat, a half-flat or a natural. Returns {bar index of `second`: sorted "<letter><sign>"
    the first read and the second did not}. When the two readings do not hold as many bars, the whole
    staff is compared and every bar of `second` gets the difference."""
    a, b = _bars(first), _bars(second)
    if len(a) == len(b):
        out = {}
        for k, (x, y) in enumerate(zip(a, b)):
            missing = _signed(x) - _signed(y)
            if missing:
                out[k] = sorted(f"{step}{lift}" for step, lift in missing)
        return out
    missing = set().union(*map(_signed, a)) - set().union(*map(_signed, b)) if a else set()
    if not missing:
        return {}
    return {k: sorted(f"{step}{lift}" for step, lift in missing) for k in range(len(b))}


def mark_sign_doubts(second, found):
    """Put sign_check's finding on the tokens of each bar of `second` (page.build_measures reads it
    into the bar's row as `signsDiffer`)."""
    for k, bar in enumerate(_bars(second)):
        if k in found:
            for t in bar:
                t.signs_differ = found[k]


def two_parts(plan, lower_tokens):
    """Whether the page's pairs are two instruments over each other rather than a piano's two hands: no
    lower staff of the page is in an F clef (a piano's left hand is, at least once on a page; a solo over
    a chorus, a melody over an accordion are two treble staves). Never on a song page (its piano is
    known by the voice above it)."""
    if "voice" in plan["roles"] or not lower_tokens:
        return False
    return not any(t.rhythm.startswith("clef_F") for staff in lower_tokens for t in (staff or []))


def lines_of(segments):
    """The line (from 0) each bar segment of a voice starts on: the line breaks before its first
    symbol that is not one."""
    out, line = [], 0
    for seg in segments:
        start = None
        for s in seg:
            if s.rhythm == "newline":
                line += 1
            elif start is None:
                start = line
        out.append(line if start is None else start)
    return out


# ---- the written parts ----------------------------------------------------------------------------

def _lines_from_prints(measures):
    """Fallback when a voice's bars and rows do not match: the line of each bar from the line breaks
    homr wrote (<print new-system>), a bar holding one after notes counted on the line it starts."""
    out, line = [], 0
    for m in measures:
        seen_note = False
        start = None
        for child in m:
            if child.tag == "print" and child.get("new-system") == "yes":
                line += 1
            elif child.tag == "note":
                if start is None:
                    start = line
                seen_note = True
        out.append(line if start is None else start)
    return out


def holds_music(measure):
    """A bar holding a note or rest, or a rest of several bars."""
    return measure.find("note") is not None or measure.find("attributes/measure-style/multiple-rest") is not None


def counted(measures, bars):
    """The bars of one staff's line that are bars of the page, by position between bar lines: every
    bar, a bar of rests or an empty one included, but the empty bars homr's writer makes itself
    (the shapes the server's drop_empty_bars undoes): an empty bar at the head of the line, one just
    before a bar that opens a start-repeat (the writer closes the bar it is in there), and one holding
    nothing but a volta's end after an end-repeat."""
    out = []
    for n, i in enumerate(bars):
        m = measures[i]
        if not holds_music(m):
            kinds = [c.tag for c in m]
            opens_repeat = i + 1 < len(measures) and any(
                r.get("direction") == "forward" for r in measures[i + 1].iter("repeat"))
            volta_end = kinds == ["barline"] and m.find("barline/repeat") is None and m.find("barline/ending") is not None
            if n == 0 or opens_repeat or volta_end:
                continue
        out.append(i)
    return out


# A guitar's or an oud's tablature under the music (12-17): six lines, fret numbers, braced to the staff above.
# homr finds it as a staff whose spaces are about twice the music staff's; the model reads no clef on it,
# and now and then a note from a fret number. A tablature staff is music already on the staff above: it
# is left out as a lower staff holding no note is, and costs nothing.
TAB_SPACE = 1.5     # a lower staff's space over its upper staff's, above which it may be a tablature
TAB_LINES = 6       # the lines of a tablature (a staff has five)
LINE_COVER = 0.5    # a staff line crosses this share of the columns at least (notes and fret numbers sit on it)


def staff_lines(grey, staff, others=(), samples=31):
    """How many staff lines the staff has: lines that go straight across it (the same height, along the staff's
    lean, in LINE_COVER of the columns sampled and at both of its ends) and are evenly spaced about one staff
    space apart; the longest such run. A tablature has six. Not counted: a slur or a hairpin (its height
    changes), an 8va, volta or pedal line and a lyric extender (they stop short of the staff's ends, or are
    spaced otherwise), a line of another staff (others: the page's other staves), a note or a fret number (a
    few columns only). Thin dark runs are looked for from 1.5 spaces above the staff to 1.5 below. None
    without the page or the staff's ends, or with nothing in the picture to count."""
    import numpy as np
    unit = float(getattr(staff, "average_unit_size", 0) or 0)
    if grey is None or unit <= 0 or not all(hasattr(staff, k) for k in ("min_x", "max_x", "min_y", "max_y")):
        return None
    height, width = grey.shape[:2]
    left, right = max(0.0, float(staff.min_x)), min(float(width - 1), float(staff.max_x))   # homr's ends may pass the picture's
    if right - left < 10:
        return None
    middle = _outer_lines(staff, (left + right) / 2)[0]
    xs = np.linspace(left + 0.05 * (right - left), right - 0.05 * (right - left), samples).astype(int)
    found, used = [], []
    for n, x in enumerate(xs):
        shift = _outer_lines(staff, x)[0] - middle   # a leaning staff: its lines are this much lower here
        top = int(max(0, staff.min_y + shift - 1.5 * unit))
        bottom = int(min(height, staff.max_y + shift + 1.5 * unit))
        cells = grey[top:bottom, max(0, x - 2):min(width, x + 3)].astype(float)
        if cells.shape[0] < 4 or cells.shape[1] == 0:
            continue
        used.append(n)
        dark = cells.mean(axis=1) < 0.7 * np.percentile(cells, 90)
        start = None
        for row, d in enumerate(list(dark) + [False]):
            if d and start is None:
                start = row
            elif not d and start is not None:
                if row - start <= max(2, unit / 3):
                    found.append((top + (start + row - 1) / 2 - shift, n))
                start = None
    if len(used) < samples / 2:
        return None
    # rows found in the columns, gathered into lines at one height: a line spans `tol` at most, so a stroke whose
    # height drifts along the staff (a slur, a hairpin, a straight line over a leaning staff) breaks into pieces
    tol = max(2.0, unit / 5)
    lines = []
    for y, n in sorted(found):
        if lines and y - lines[-1]["first"] <= tol:
            lines[-1]["ys"].append(y)
            lines[-1]["cols"].add(n)
        else:
            lines.append(dict(ys=[y], cols={n}, first=y))
    ends = (set(used[:3]), set(used[-3:]))
    straight = sorted(float(np.median(line["ys"])) for line in lines
                      if len(line["cols"]) >= LINE_COVER * len(used)
                      and all(len(line["cols"] & end) >= 2 for end in ends))
    straight = [y for y in straight if not any(o is not staff and hasattr(o, "min_y") and o.min_y - tol <= y <= o.max_y + tol
                                               for o in others)]
    best = min(len(straight), 1)
    for i in range(len(straight) - 1):
        gap = straight[i + 1] - straight[i]
        if not 0.55 * unit <= gap <= 1.35 * unit:
            continue
        j = i + 1
        while j + 1 < len(straight) and abs(straight[j + 1] - straight[j] - gap) <= 0.15 * gap:
            j += 1
        best = max(best, j - i + 1)
    return best


def _page_grey():
    """The page homr read (page.PAGE_IMAGE), one channel, when a page is being read; else None."""
    page = sys.modules.get("nawtara_reader.page")
    image = getattr(page, "PAGE_IMAGE", None)
    if not image:
        return None
    grey = image[0]
    if grey.ndim == 3:
        import cv2
        grey = cv2.cvtColor(grey, cv2.COLOR_BGR2GRAY)
    return grey


def tablature(plan, system, measures, grey=None):
    """Whether the system's lower staff is a tablature: six lines counted on it (staff_lines; a staff fed
    without the page may say so as `lines`), its staff space over TAB_SPACE times its upper staff's, and no
    clef read on any lower staff of the page (measures: all their bars). A staff drawn larger with a clef
    (the main staff under a small cue staff) is music, and so is a wide staff with no clef read but no
    sixth line: its notes, if lost, stay doubted."""
    staves, fed = system["staves"], plan.get("fed") or []
    if "upper" not in staves or "lower" not in staves or max(staves["upper"], staves["lower"]) >= len(fed):
        return False
    upper, lower = fed[staves["upper"]], fed[staves["lower"]]
    up = getattr(upper, "average_unit_size", None)
    lo = getattr(lower, "average_unit_size", None)
    if not up or not lo or float(lo) <= TAB_SPACE * float(up):
        return False
    if any(measure.find("attributes/clef") is not None for measure in measures):
        return False
    lines = getattr(lower, "lines", None)
    if lines is None:
        lines = staff_lines(grey, lower, others=fed)
    return lines is not None and lines >= TAB_LINES


def pitched(measures, bars):
    """Whether any of these bars holds a note (a rest is not one)."""
    return any(n.find("pitch") is not None for i in bars for n in measures[i].findall("note"))


def _divisions(part):
    for e in part.iter("divisions"):
        try:
            return int(e.text)
        except (TypeError, ValueError):
            pass
    return 1


def _key_text(key):
    k = copy.deepcopy(key)
    k.attrib.pop("number", None)
    return ET.tostring(k)


NOTE_BEFORE_STAFF = ("grace", "cue", "chord", "pitch", "unpitched", "rest", "tie", "duration", "instrument",
                     "footnote", "level", "voice", "type", "dot", "accidental", "time-modification", "stem",
                     "notehead", "notehead-text")


def _set_staff(note, number):
    for s in note.findall("staff"):
        note.remove(s)
    s = ET.Element("staff")
    s.text = str(number)
    at = 0
    for i, child in enumerate(note):
        if child.tag in NOTE_BEFORE_STAFF:
            at = i + 1
    note.insert(at, s)


def join(xml_path, plan, part_rows):
    """Rewrite page.musicxml (homr's parts, one per role) as the page's parts with their staves.
    Returns what conf.json and layout.json need (see the module's docstring), or raises ValueError when
    homr's parts are not the plan's roles (the page is then not read)."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    parts = root.findall("part")
    roles = plan["roles"]
    if len(parts) != len(roles):
        raise ValueError(f"{len(parts)} parts written for {len(roles)} roles")
    measures = {r: p.findall("measure") for r, p in zip(roles, parts)}
    rows = {r: (part_rows[i] if i < len(part_rows) else None) for i, r in enumerate(roles)}
    lines, aligned = {}, True
    grey = _page_grey()
    for r in roles:
        pr = rows[r]
        if pr is not None and pr["segments"] == len(measures[r]) and len(pr["lines"]) == len(measures[r]):
            lines[r] = pr["lines"]
        else:
            lines[r] = _lines_from_prints(measures[r])
            aligned = False

    entries, systems = [], []
    for number, system in enumerate(plan["systems"]):
        present = [r for r in roles if r in system["staves"]]
        bars = {}
        for r in present:
            k = plan["lines"][r].index(number)
            bars[r] = [i for i, line in enumerate(lines[r]) if line == k]
        # a lower staff read as holding no note (a lead sheet's empty staff, staff paper under a
        # melody), or a tablature, is not delivered and not doubted: nothing of it would sound, or
        # what it holds sounds on the staff above
        quiet = "lower" in present and "voice" not in roles and (
            not pitched(measures["lower"], bars["lower"]) or tablature(plan, system, measures["lower"], grey))
        if quiet:
            present.remove("lower")
        music = {r: counted(measures[r], bars[r]) for r in present}
        skeleton = next((r for r in present if music[r]), present[0])
        sk_music = music[skeleton]
        matched = {r: len(music[r]) == len(sk_music) for r in present}
        # a staff not found is said only on a page of pairs (on a page of single staves a single
        # staff is a melody), never for a quiet lower staff, never for a song's voice, and never on a
        # page of two instruments (a score leaves out the staff of an instrument that rests)
        missing = ([r for r in roles if r not in present and not (r == "lower" and quiet)]
                   if plan.get("pairPage", True) and not plan.get("twoParts") else [])
        systems.append(dict(kind=system["kind"], staves=present, bars={r: len(music[r]) for r in present},
                            paired=all(matched.values()), missing=missing, skeleton=skeleton, quiet=quiet))
        first = len(entries)
        # bar k of a matched role holding music -> the skeleton's k-th; its bars holding none give
        # their clef, key and time to its next bar holding music (else its last)
        by_skeleton = {}
        extra = {}
        for r in present:
            if r == skeleton or not matched[r]:
                continue
            for k, i in enumerate(music[r]):
                by_skeleton.setdefault(sk_music[k], {})[r] = i
            pending = []
            for i in bars[r]:
                if i in music[r]:
                    if pending:
                        extra.setdefault((r, i), []).extend(pending)
                        pending = []
                else:
                    pending.append(i)
            if pending and music[r]:
                extra.setdefault((r, music[r][-1]), []).extend(pending)
        for i in bars[skeleton]:
            src = {r: None for r in roles}
            src[skeleton] = i
            for r, j in by_skeleton.get(i, {}).items():
                src[r] = j
            entries.append(dict(system=number, skeleton=skeleton, src=src,
                                extra={r: list(extra.get((r, j), [])) for r, j in src.items() if r != skeleton and j is not None},
                                unpaired=None if systems[-1]["paired"] else dict(
                                    why="bar counts differ", bars=dict(systems[-1]["bars"])),
                                missing=missing))
        # a role left out of the system's bars keeps its clef and key from its own bars
        if first < len(entries):
            for r in present:
                if r != skeleton and not matched[r] and bars[r]:
                    entries[first]["extra"].setdefault(r, []).extend(bars[r])
                    entries[first].setdefault("attrsOnly", []).append(r)
                elif r != skeleton and matched[r] and not music[r] and bars[r]:
                    entries[first]["extra"].setdefault(r, []).extend(bars[r])
                    entries[first].setdefault("attrsOnly", []).append(r)

    if "voice" in roles:
        groups = [["voice"], ["upper", "lower"]]
    elif plan.get("twoParts"):
        groups = [["upper"], ["lower"]]   # two instruments (two_parts): a part each, the upper first
    else:
        groups = [["upper", "lower"]]
    if "voice" not in roles and not any("lower" in s["staves"] for s in systems):
        groups = [["upper"]]   # no lower staff holds a note: the page is a melody, one staff as before
    # each joined bar's length in quarters, from its skeleton's bar (a part with no bar of its own
    # there is filled to it)
    quarters = []
    for e in entries:
        r = e["skeleton"]
        quarters.append(Fraction(_put(ET.Element("m"), measures[r][e["src"][r]], 1, 1, 0),
                                 _divisions(parts[roles.index(r)])))
    staff_of, number = {}, 0
    for g in groups:
        for r in g:
            number += 1
            staff_of[r] = number

    part_list = root.find("part-list")
    for sp in list(part_list):
        part_list.remove(sp)
    for p in parts:
        root.remove(p)
    keys_differ = set()
    for gi, g in enumerate(groups):
        pid = f"P{gi + 1}"
        part_list.append(_score_part(pid, gi, len(g) > 1))
        out = ET.SubElement(root, "part", id=pid)
        divs = {r: _divisions(parts[roles.index(r)]) for r in g}
        D = 1
        for d in divs.values():
            D = D * d // math.gcd(D, d)
        written_keys = None
        in_force = {r: None for r in g}
        for j, e in enumerate(entries):
            m = ET.SubElement(out, "measure", number=str(j + 1))
            sk = measures[e["skeleton"]][e["src"][e["skeleton"]]]
            for child in sk:
                if child.tag == "print":
                    m.append(copy.deepcopy(child))
            attrs = ET.Element("attributes")
            if j == 0:
                ET.SubElement(attrs, "divisions").text = str(D)
            stated = {}
            clefs = []
            for s, r in enumerate(g, 1):
                srcs = list(e["extra"].get(r, []))
                if _plays(e, r):
                    srcs.append(e["src"][r])
                for i in srcs:
                    for a in measures[r][i].findall("attributes"):
                        for c in a:
                            if c.tag == "clef":
                                cc = copy.deepcopy(c)
                                cc.set("number", str(s))
                                clefs.append((s, cc))
                            elif c.tag == "key":
                                stated[r] = c
            for r, k in stated.items():
                in_force[r] = k
            # a staff with no bar of its own here follows the key the others state
            playing = [r for r in g if _plays(e, r)]
            if stated and playing:
                led = next((stated[r] for r in playing if r in stated), None)
                if led is not None:
                    for r in g:
                        if r not in playing:
                            in_force[r] = led
            state = tuple(None if in_force[r] is None else _key_text(in_force[r]) for r in g)
            if stated and state != written_keys:
                known = [x for x in state if x is not None]
                if len(set(known)) <= 1:
                    attrs.append(copy.deepcopy(next(in_force[r] for r in g if in_force[r] is not None)))
                else:
                    for s, r in enumerate(g, 1):
                        if in_force[r] is not None:
                            k = copy.deepcopy(in_force[r])
                            k.set("number", str(s))
                            attrs.append(k)
                written_keys = state
            if len({_key_text(in_force[r]) for r in playing if in_force[r] is not None}) > 1:
                keys_differ.add(j)
            for a in sk.findall("attributes"):
                for c in a:
                    if c.tag in ("time", "measure-style"):
                        attrs.append(copy.deepcopy(c))
            if j == 0 and len(g) > 1:
                ET.SubElement(attrs, "staves").text = str(len(g))
            # MusicXML's order inside <attributes>: divisions, key, time, staves, ..., clef, ..., measure-style
            order = {"divisions": 0, "key": 1, "time": 2, "staves": 3, "part-symbol": 4, "instruments": 5,
                     "clef": 6, "staff-details": 7, "transpose": 8, "directive": 9, "measure-style": 10}
            kids = list(attrs) + [c for _s, c in sorted(clefs, key=lambda t: t[0])]
            for c in list(attrs):
                attrs.remove(c)
            for c in sorted(kids, key=lambda c: order.get(c.tag, 11)):
                attrs.append(c)
            if len(attrs):
                m.append(attrs)
            for child in sk:
                if child.tag == "barline" and child.get("location") == "left":
                    m.append(copy.deepcopy(child))
            if gi == 0:
                for child in sk:
                    if child.tag == "direction":
                        m.append(copy.deepcopy(child))
            played = [r for r in g if _plays(e, r)]
            lengths = {}
            for s, r in enumerate(g, 1):
                if r not in played:
                    continue
                f = D // divs[r]
                lengths[r] = _put(m, measures[r][e["src"][r]], f, s if len(g) > 1 else 1, 4 * (s - 1))
                if lengths[r] and r != played[-1]:
                    b = ET.SubElement(m, "backup")
                    ET.SubElement(b, "duration").text = str(lengths[r])
            # a staff of a two-staff part with nothing in this bar (no lower staff on this line, or
            # one left out) is filled with a whole-bar rest that is not printed (print-object="no"),
            # so the bar is not short on that staff: silence, nothing drawn
            bar = max(lengths.values(), default=0)
            if not played and (quarters[j] * D).denominator == 1:
                bar = int(quarters[j] * D)   # a part with no bar here (two_parts): silent to the bar's end
            if bar and (len(g) > 1 or not played):
                for s, r in enumerate(g, 1):
                    if r in played:
                        continue
                    if played:
                        b = ET.SubElement(m, "backup")
                        ET.SubElement(b, "duration").text = str(lengths[played[-1]])
                    for value, kind, dots in rest_values(bar, D):
                        if not kind:   # a remainder no note value fits: skipped over, as a writer would
                            fw = ET.SubElement(m, "forward")
                            ET.SubElement(fw, "duration").text = str(value)
                            ET.SubElement(fw, "voice").text = str(4 * (s - 1) + 1)
                            ET.SubElement(fw, "staff").text = str(s)
                            continue
                        rest = ET.SubElement(m, "note", {"print-object": "no"})
                        ET.SubElement(rest, "rest")   # not measure="yes": a reader would give it its own staff's metre
                        ET.SubElement(rest, "duration").text = str(value)
                        ET.SubElement(rest, "voice").text = str(4 * (s - 1) + 1)
                        ET.SubElement(rest, "type").text = kind
                        for _ in range(dots):
                            ET.SubElement(rest, "dot")
                        ET.SubElement(rest, "staff").text = str(s)
            for child in sk:
                if child.tag == "barline" and child.get("location") != "left":
                    m.append(copy.deepcopy(child))
    ET.indent(tree)
    tree.write(xml_path, encoding="UTF-8", xml_declaration=True)
    for j in keys_differ:
        entries[j]["keysDiffer"] = True
    written = [r for g in groups for r in g]
    return dict(roles=written, planRoles=roles, groups=groups, staffOf=staff_of, entries=entries, systems=systems,
                aligned=aligned)


# Note values a silent bar is made of, longest first: (quarters, type, dots).
VALUES = [(4, "whole", 0), (3, "half", 1), (2, "half", 0), (1.5, "quarter", 1), (1, "quarter", 0),
          (0.75, "eighth", 1), (0.5, "eighth", 0), (0.375, "16th", 1), (0.25, "16th", 0), (0.125, "32nd", 0),
          (0.0625, "64th", 0)]


def rest_values(length, divisions):
    """A bar's length (in divisions, `divisions` to the quarter) as rests a MusicXML writer can write
    one by one (a length of 5 eighths is not one note value): [(divisions, type, dots)], longest
    first; what no value fits (inside a tuplet) is a last entry with no type, which the writer
    skips over with a <forward>."""
    from fractions import Fraction
    left, out = Fraction(length, divisions), []
    for quarters, kind, dots in VALUES:
        q = Fraction(quarters).limit_denominator(64)
        while left >= q:
            out.append((int(q * divisions), kind, dots) if (q * divisions).denominator == 1 else None)
            left -= q
    out = [v for v in out if v]
    done = sum(v[0] for v in out)
    if done < length:
        out.append((length - done, None, 0))
    return out


def _plays(e, r):
    """Whether role r's own bar is in joined bar e (not left out, not only lending its clef and key)."""
    return e["src"].get(r) is not None and not (r in e.get("attrsOnly", []) and r != e["skeleton"])


def _put(m, src, f, staff, add_voice):
    """Copy one staff's notes (and its backups and forwards) of a bar into m, durations times f.
    Returns the length the staff reaches."""
    pos = length = 0
    for el in src:
        if el.tag in ("backup", "forward"):
            e = copy.deepcopy(el)
            d = e.find("duration")
            if d is not None:
                d.text = str(int(d.text) * f)
                pos += (-1 if el.tag == "backup" else 1) * int(d.text)
            if el.tag == "forward":
                for s in e.findall("staff"):
                    s.text = str(staff)
            m.append(e)
            length = max(length, pos)
            continue
        if el.tag != "note":
            continue
        e = copy.deepcopy(el)
        d = e.find("duration")
        if d is not None:
            d.text = str(int(d.text) * f)
        v = e.find("voice")
        if v is not None and add_voice:
            try:
                v.text = str(int(v.text) + add_voice)
            except ValueError:
                pass
        _set_staff(e, staff)
        m.append(e)
        if e.find("chord") is None and e.find("grace") is None and d is not None:
            pos += int(d.text)
        length = max(length, pos)
    return length


def _score_part(pid, index, piano):
    """A score-part as homr writes one (music_xml_generator.build_part_list): a part of two staves is
    a piano, a part of one a voice."""
    name, sound, program = ("Piano", "keyboard.piano", "1") if piano else ("Voice", "voice", "54")
    sp = ET.Element("score-part", id=pid)
    ET.SubElement(sp, "part-name").text = name
    si = ET.SubElement(sp, "score-instrument", id=f"{pid}-I1")
    ET.SubElement(si, "instrument-name").text = name
    ET.SubElement(si, "instrument-sound").text = sound
    mi = ET.SubElement(sp, "midi-instrument", id=f"{pid}-I1")
    ET.SubElement(mi, "midi-channel").text = str(index + 1)
    ET.SubElement(mi, "midi-program").text = program
    ET.SubElement(mi, "volume").text = "100"
    ET.SubElement(mi, "pan").text = "0"
    return sp


# ---- conf.json and layout.json of a joined page -------------------------------------------------

def staff_rows(joined, part_rows, fits):
    """conf.json rows of every staff of the joined page, bar by bar: {staff number: [row or None]}.
    `fits`: {staff number: page.metre_fit rows of that staff in the joined file}."""
    roles = joined["roles"]
    order = joined.get("planRoles", roles)
    out = {}
    for r in roles:
        s = joined["staffOf"][r]
        pr = part_rows[order.index(r)] if order.index(r) < len(part_rows) else None
        aligned_rows = pr["rows"] if pr and pr["segments"] == pr["measures"] else None
        # rows that do not match the bars: a sign difference anywhere in the part is every bar's
        unaligned_differ = sorted({x for row in (pr["rows"] if pr else []) for x in row.get("signsDiffer") or []})
        col = []
        for j, e in enumerate(joined["entries"]):
            i = e["src"].get(r)
            if i is None or (r in e.get("attrsOnly", []) and r != e["skeleton"]):
                col.append(None)
                continue
            row = aligned_rows[i] if aligned_rows and i < len(aligned_rows) else {}
            exp, got = fits[s][j][:2] if j < len(fits[s]) else (None, 0)
            differ = row.get("signsDiffer") or (unaligned_differ if not aligned_rows else None)
            col.append(dict(staff=s, role=r, minProb=row.get("min"), minSignProb=row.get("sign"),
                            events=row.get("events"), worst=row.get("worst"), length=str(got),
                            expected=None if exp is None else str(exp), notes=row.get("notes"),
                            **({"signsDiffer": differ} if differ else {})))
        out[s] = col
    return out


TRUST = {"bar": 0, "near": 1, "staff": 2}


def union_bars(joined, part_bars):
    """layout.json bars of the joined page: each bar's box over every staff it was made from.
    `part_bars`: {role: layout rows of that role's own bars} (layout.bars_of)."""
    out = []
    for j, e in enumerate(joined["entries"]):
        sk = e["skeleton"]
        rows = []
        for r, i in e["src"].items():
            if i is None or (r in e.get("attrsOnly", []) and r != sk):
                continue
            src = part_bars.get(r) or []
            if i < len(src) and src[i] and src[i].get("box"):
                rows.append((r, src[i]))
        base = dict(index=j, staff=None, box=None, trust=None, left=None, right=None)
        if rows:
            first = next((row for r, row in rows if r == sk), rows[0][1])
            boxes = [row["box"] for _r, row in rows]
            box = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
            trust = max((row.get("trust") for _r, row in rows), key=lambda t: TRUST.get(t, 3))
            base.update(staff=first.get("staff"), box=box, trust=trust, left=first.get("left"), right=first.get("right"),
                        staves=sorted(row.get("staff") for _r, row in rows if row.get("staff") is not None))
            reaches = [row.get("reach") or row["box"] for _r, row in rows]
            if trust == "near":
                base["reach"] = [min(b[0] for b in reaches), min(b[1] for b in reaches),
                                 max(b[2] for b in reaches), max(b[3] for b in reaches)]
            if any(row.get("overLineBreak") for _r, row in rows):
                base["overLineBreak"] = True
        out.append(base)
    return out


# ---- a system whose second staff homr's staff finder missed ---------------------------------------

# homr builds a staff only where it finds an anchor on it (a clef, or a bar line that starts or ends on
# one of its lines) and five lines through it. The bass staff of an indented first system can have
# neither (seen on generated piano pages: its bottom line is broken in homr's staff map): the
# system comes out as one staff. On a page of pairs such a staff is looked for where the other pairs put
# it: the found staff's lines moved by the page's usual distance from one staff of a pair to the other,
# each grid point fitted up or down to the lines of homr's staff map. It is taken only when at least four
# of its five lines are there at most of its points, the fit stays near the usual distance (a staff one
# line off would also show four lines: the fit nearest the usual distance wins a tie), and it overlaps no
# staff found.
FIT = 2.5          # staff spaces a grid point may move to meet the lines
NEAR = 0.6         # staff spaces the median move may be from the usual distance
LINES_FOUND = 0.7  # share of grid points where four or five lines are found
LINE_SHARE = 0.5   # a line is found at a point when this share of its few columns is staff map


def complete(single, offsets, staff_map, found, HM, signs=(1, -1)):
    """(+1 or -1, a homr Staff) for the missing lower (+1) or upper (-1) staff of `single`'s pair, or
    None. `offsets`: the distances (lower.min_y - upper.min_y) of the page's pairs; `found`: every staff
    homr found; `signs`: where to look, below (+1) and above (-1)."""
    import numpy as np
    if staff_map is None or not offsets:
        return None
    u = float(single.average_unit_size)
    offset = float(np.median(offsets))
    h, w = staff_map.shape[:2]
    mask = staff_map > 0
    reach = int(FIT * u)
    for sign in signs:   # the lower staff missed, else the upper
        points, good = [], 0
        for p in single.grid:
            x = int(round(p.x))
            if not 2 <= x < w - 2:
                continue
            cols = mask[:, x - 2:x + 3]
            base = [y + sign * offset for y in p.y]
            best = None
            for d in range(-reach, reach + 1):
                ys = [int(round(y + d)) for y in base]
                if min(ys) < 1 or max(ys) >= h - 1:
                    continue
                shares = [cols[y - 1:y + 2].any(axis=0).mean() for y in ys]
                key = (round(sum(shares), 3), -abs(d))
                if best is None or key > best[0]:
                    best = (key, d, sum(v >= LINE_SHARE for v in shares))
            if best is None:
                continue
            good += best[2] >= 4
            points.append((p, best[1]))
        if not points or good < LINES_FOUND * len(single.grid):
            continue
        moves = np.array([d for _p, d in points], dtype=float)
        if abs(float(np.median(moves))) > NEAR * u:
            continue
        # one jump of a point is a stray stroke: the moves smoothed over five points
        smooth = [float(np.median(moves[max(0, i - 2):i + 3])) for i in range(len(moves))]
        grid = [HM.StaffPoint(p.x, [y + sign * offset + m for y in p.y], p.angle) for (p, _d), m in zip(points, smooth)]
        staff = HM.Staff(grid)
        if any(staff.min_y - u < o.max_y and staff.max_y + u > o.min_y for o in found if o is not single):
            continue
        return sign, staff
    return None


def half_gap_cuts(plan):
    """Each staff of a pair is cut no further than half the gap to the other staff of its pair
    (staff_region.py reads `_pair_cut`)."""
    for system in plan["systems"]:
        roles = [r for r in ("upper", "lower") if r in system["staves"]]
        if len(roles) != 2:
            continue
        up, lo = (plan["fed"][system["staves"][r]] for r in roles)
        middle = (up.max_y + lo.min_y) / 2
        up._pair_cut = (-1e12, middle)
        lo._pair_cut = (middle, 1e12)
