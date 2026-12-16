"""A line that prints no clef keeps the clef and key of the line before (0.7.7).

Lead sheets and jazz charts often print the clef and key on the first line only. The staff model sees one
line at a time: with no clef on it, it names a guessed one, and its notes are in the treble clef, the bass
clef or a mix of both, whatever clef it named (so the notes cannot be moved to the right clef afterwards,
and forcing the clef in the decoder changes nothing: both were tried). The missing key is lost with it.

What it does, on a page of one-staff lines, once every line was read: a line whose G or F clef the model is not
sure of (under SURE), or that has none, is WEAK. Where the weak lines after the first printed clef outnumber
the others, the page prints its clef on the first line only: each weak line is read once more with a picture of
the last printed clef and key put in front of it. The second reading is kept only when it names that clef
surely and holds no fewer notes and bars than the first: "carried" where the first reading named the same clef and
holds the same rhythms, note places, ties, bar lines and key changes, its signs differing only where the key gives one
the first had not (articulations and slurs are not compared); "changed" where it named that clef with anything else different, on the bars that differ ("carried" on the bars both readings hold alike, if they
hold as many bars); "moved" where it named another clef (a half-hidden print of a real change would
look the same); else the first stays, "unsure". Only "carried" is no doubt. The key put in front is the one the last
printed line begins with: once a line changes key, the lines after it are "unsure" until a clef is printed again.
Where most lines do print their clef, a weak one is a damaged or ill-read print, which may be a real change:
nothing is read again (a clef put before a half-hidden one is read surely, and would undo the change), and the line is
"unsure" when it names another clef than the line before, or is a guess (under GUESSED). The marks are conf.json bars "clef".
A boxed number standing whole before an indented staff also makes the model unsure of a clef that is plainly
printed. So a weak line about to be marked or read again is first read with all that stands left of its staff
blanked, and nothing put in. Where that names surely the clef of the nearest line above that is not weak, with
its key and the line's same notes, the clef is printed: it takes that reading and no doubt. Sureness alone is no proof: a staff
with no clef that opens with a key or a metre is named a clef at up to 0.91, a bass line's the treble clef.
C clefs are unsure even when printed: never read again, never carried.
"""
import time

import cv2
import numpy as np

SURE = 0.88        # a printed G or F clef is named at least this surely
GUESSED = 0.50     # under it the clef is a guess, also when it is the one of the line before
MIN_NOTES = 3      # a line of fewer notes says nothing
MIN_READ = 0.60    # mean probability of the line's notes and rests: under it the whole line is badly read
MAX_LINES = 14     # lines read again on one page, at most
MAX_SECONDS = 15.0 # and all the time this may add to a page, the second handing out of its staves included


class Page:
    """The lines of one page, in reading order: heard first, then decided on together."""

    def __init__(self):
        self.lines = []        # dict(image, reading, state): reading as OnnxStaffReader.predict gives it
        self.replay = None     # the next line to hand out, once decided
        self.seconds = 0.0     # what this added to the page
        self.reserve = 0.0     # seconds the second handing out of the staves will take (page.py)
        self.longest = 0.0     # the longest decoding so far
        self.started = None
        self.record = []       # one row per line looked at again or marked: conf.json staves.clefs

    def hear(self, image, reading, state=None):
        self.lines.append(dict(image=image, reading=reading, state=state, mark=None, alike=None))

    def next(self):
        """The decided line to hand out in place of a new reading."""
        line = self.lines[self.replay]
        self.replay += 1
        return line

    def decide(self, read):
        """read(picture) -> (reading, state). True when a line was changed or marked."""
        self.started = time.perf_counter()
        for line in self.lines:
            self._outline(line)
        while True:
            doubtful = self._judge()
            unread = [n for n in doubtful if "cleared" not in self.lines[n]]
            if not unread:
                break
            for number in unread:
                self._clear(number, read)
        source, tried, force, why = None, 0, self.last, "no clef to carry"
        for number, line in enumerate(self.lines):
            names, clef = line["names"], line["clef"]
            if line["printed"]:
                source = line if clef[5] != "C" else None
                if later_clef(names, clef):
                    source, why = None, "no clef to carry"   # the clef at its start is not the one in force
                elif later_key(line["reading"]):
                    source, why = None, "key changed"        # nor the key
                force = later_clef(names, clef) or clef
                continue
            if number not in doubtful:   # a line of a note or two: only what it changes counts
                if source is not None and self._changes_key(line, source):
                    source, why = None, "key changed"
                continue
            row = dict(line=number, clef=clef, p=round(line["sure"], 3), carried=force,
                       **({"cleared": line["cleared"]} if line.get("cleared") else {}))
            if not doubtful[number]:
                self._mark(line, row, "unsure", "page prints its clefs")
                continue
            if source is None:
                self._mark(line, row, "unsure", why)
                continue
            changed = self._changes_key(line, source)   # by its first reading: the second begins with the key put there
            self._carry(line, row, source, tried, read)
            tried += "again" in row
            if later_clef(line["names"], line["clef"]):
                force = later_clef(line["names"], line["clef"])
                source, why = None, "no clef to carry"
            elif changed or later_key(line["reading"]):
                source, why = None, "key changed"
        self.replay = 0
        self.seconds = time.perf_counter() - self.started
        return bool(self.record)

    @staticmethod
    def _changes_key(line, source):
        """Whether a line prints another key than the source's, at its start or later on."""
        own = signs(line["reading"])
        return line["notes"] > 0 and (later_key(line["reading"]) or bool(own) and own != signs(source["reading"]))

    def _carry(self, line, row, source, tried, read):
        """A line read again with the source's clef and key in front, and marked."""
        names, clef = line["names"], line["clef"]
        events = [p[0] for n, p in zip(names, line["reading"][1]) if n.startswith(("note", "rest"))]
        if sum(events) / len(events) < MIN_READ or tried >= MAX_LINES or self._late():
            return self._mark(line, row, "unsure", "not tried")
        picture = with_header((source["image"], source["clef"], source["keys"]), line["image"],
                              len(signs(line["reading"])))
        if picture is None:
            return self._mark(line, row, "unsure", "no picture")
        second, state = self._timed(read, picture)
        names2, clef2, sure2, _ = outline(second)
        row.update(again=clef2, pAgain=round(sure2, 3),
                   notes=[line["notes"], sum(n.startswith("note") for n in names2)], bars=[bars(names), bars(names2)])
        if clef2 != source["clef"] or sure2 < SURE:
            return self._mark(line, row, "unsure", "clef")
        if row["notes"][1] < row["notes"][0] or row["bars"][1] < row["bars"][0]:
            return self._mark(line, row, "unsure", "shorter")
        mark = "moved" if clef != clef2 else "carried" if same_notes(line["reading"], second) else "changed"
        if mark == "changed":
            line["alike"] = same_bars(line["reading"], second)
        line.update(reading=second, state=state, names=names2, clef=clef2)
        self._mark(line, row, mark)

    def _late(self):
        """Whether one more decoding could take this over its time."""
        return time.perf_counter() - self.started + self.reserve + self.longest >= MAX_SECONDS

    def _timed(self, read, picture):
        t0 = time.perf_counter()
        out = read(picture)
        self.longest = max(self.longest, time.perf_counter() - t0)
        return out

    def _outline(self, line):
        names, clef, sure, keys = outline(line["reading"])
        line.update(names=names, clef=clef, sure=sure, keys=keys,
                    notes=sum(n.startswith("note") for n in names), printed=is_printed(clef, sure))

    def _judge(self):
        """{the number of each weak line to look at: whether it is to be read again with the clef before it}.
        All are, where the page prints its clef on the first line only."""
        before, weak, strong, seen = [], [], 0, None     # `before`: weak lines over the first printed clef
        for number, line in enumerate(self.lines):
            if line["notes"] < MIN_NOTES:
                continue
            if line["printed"]:
                strong += seen is not None
                seen = line["clef"]
            else:
                (before if seen is None else weak).append(number)
        self.last = seen
        first_only = len(weak) > max(1, strong) or (seen is None and len(before) > 1)   # or no clef at all
        force, other = seen, []      # over the first printed clef a line is held against the page's last one
        for number, line in enumerate(self.lines):
            if line["printed"]:
                force = later_clef(line["names"], line["clef"]) or line["clef"]
            elif line["notes"] >= MIN_NOTES:
                # one weak line and no other to judge the page by: read again only when that changes no clef
                lonely = len(weak) == 1 and not strong and line["clef"] == force
                if first_only or lonely or (force is not None and (line["clef"] != force or line["sure"] < GUESSED)):
                    other.append((number, first_only or lonely))
        return dict(other)

    def _clear(self, number, read):
        """A weak line read with what stands left of its staff blanked: is its clef printed after all?"""
        line = self.lines[number]
        line["cleared"] = None
        first = not any(x["printed"] for x in self.lines[:number])   # no line above to agree with
        if first or self._late():
            return
        try:
            picture = cleared(line["image"])
        except (cv2.error, ValueError, IndexError):   # an odd picture: the line stays as weak as it was
            picture = None
        if picture is None:
            return
        second, state = self._timed(read, picture)
        _, clef, sure, _ = outline(second)
        line["cleared"] = [clef, round(sure, 3)]
        above = next(x for x in reversed(self.lines[:number]) if x["printed"])
        if sure < SURE or clef != (later_clef(above["names"], above["clef"]) or above["clef"]):
            return
        # a line with no clef often lost its key too: without this it would pass with the key's signs missing
        if signs(second) == signs(above["reading"]) and rest(second) == rest(line["reading"]):
            row = dict(line=number, clef=line["clef"], p=round(line["sure"], 3), cleared=line["cleared"])
            line.update(image=picture, reading=second, state=state)
            self._outline(line)
            self._mark(line, row, None)

    def _mark(self, line, row, mark, why=None):
        line["mark"] = mark
        self.record.append(dict(row, mark=mark, **({"why": why} if why else {})))


def is_printed(clef, sure):
    return clef is not None and (clef[5] == "C" or sure >= SURE)


def later_clef(names, clef):
    """The clef a line changes to after its start (often at its end, for the next line), or None."""
    later = [n for n in names[1:] if n.startswith("clef")]
    return later[-1] if later and later[-1] != clef else None


def later_key(symbols):
    """Whether key signs stand anywhere but at the line's start."""
    after = rest(symbols)
    return any(_is_sign(s) for s in after[_run([s[0] for s in after], 0):])


def _is_sign(s):
    """A key sign with a place and a sign: on a line with no key the model now and then writes one with neither."""
    return s[0] == "keySign" and s[1][:1] in tuple("ABCDEFG") and s[2] not in ("_", ".")


def same_notes(first, second):
    """Whether two readings of a line hold the same rhythms, note places, ties, bar lines and key changes, and no sign
    differs but where the first has none and the second the one its key gives. Articulations and slurs are not compared."""
    key = _key(second)
    a, b = ([s for bar in _by_bar(r) for s in bar] for r in (first, second))
    return len(a) == len(b) and all(_alike(x, y, key) for x, y in zip(a, b))


def same_bars(first, second):
    """Per symbol of the second reading, whether the first holds its bar alike (as same_notes); None where they hold
    another number of bars: then no bar is known to be the same one. A bar after a bar line read otherwise is not alike."""
    key = _key(second)
    a, b = (_by_bar(r) for r in (first, second))
    if len(a) != len(b):
        return None
    alike, moved = [], False
    for x, y in zip(a, b):
        alike.append(len(x) == len(y) and all(_alike(p, q, key) for p, q in zip(x, y)) and not moved)
        moved = [p[0] for p in x[-1:]] != [q[0] for q in y[-1:]]
    return [alike[n] for n in _bar_numbers(second[0])]


def _key(symbols):
    """{step: sign} of the key a reading begins with."""
    return {s[1][:1]: s[2] for s in signs(symbols) if len(s) > 2 and s[1]}


def _alike(x, y, key):
    """One symbol of the first reading against one of the second. A sign the first reading saw is never the missing key's."""
    from_key = x[0] != "keySign" and x[2:3] == ("_",) and y[2:3] == (key.get(y[1][:1]),)
    return tuple(x[:2]) == tuple(y[:2]) and (x[2:3] == y[2:3] or from_key) and _ties(x) == _ties(y)


def _ties(s):
    """The ties among a symbol's articulations, which change what is played. The v7 models' vocabulary has none: none can
    differ today."""
    return {part for part in (s[3].split("_") if len(s) > 3 else ()) if part.startswith("tie")}


def _bar_numbers(symbols):
    """The bar each symbol stands in, cut where page.py cuts its rows: after a bar line or a repeat's end, before its start."""
    numbers, bar, ended = [], 0, False
    for s in symbols:
        if ended or (s[0] == "repeatStart" and numbers):
            bar += 1
        numbers.append(bar)
        ended = "barline" in s[0] or s[0] in ("repeatEnd", "repeatEndStart")
    return numbers


def _by_bar(symbols):
    """A reading's bars, without the clef and key it begins with."""
    numbers, after = _bar_numbers(symbols[0]), rest(symbols)
    start = len(symbols[0]) - len(after)
    start += _run([s[0] for s in after], 0)
    out = [[] for _ in range(numbers[-1] + 1)] if numbers else []
    for number, s in list(zip(numbers, symbols[0]))[start:]:
        if s[0] != "keySign" or _is_sign(s):
            out[number].append(s)
    return out


def outline(symbols):
    """(rhythm names, clef at the start or None, its probability, key signs printed at the start)."""
    names = [s[0] for s in symbols[0]]
    if not names or not names[0].startswith("clef"):
        return names, None, 0.0, _run(names, 0)
    return names, names[0], symbols[1][0][0], _run(names, 1)


def rest(symbols):
    """All of a reading but the clef it begins with."""
    return symbols[0][1:] if symbols[0] and symbols[0][0][0].startswith("clef") else symbols[0]


def signs(symbols):
    """The key signs a reading begins with."""
    after = rest(symbols)
    return [s for s in after[:_run([s[0] for s in after], 0)] if len(s) < 3 or _is_sign(s)]


def _run(names, i):
    k = i
    while k < len(names) and names[k] == "keySign":
        k += 1
    return k - i


def bars(names):
    return sum("barline" in n or n in ("repeatEnd", "repeatEndStart") for n in names)


def with_header(source, image, own_keys=0):
    """The line's picture with the source's clef and key in front (its clef alone when the line prints a key)."""
    picture, _clef, keys = source
    try:
        cols = header(picture, 0 if own_keys else keys)
        return paste(picture, cols, image) if cols else None
    except (cv2.error, ValueError, IndexError):   # an odd picture: the line keeps its first reading, doubted
        return None


WIDTH, HEIGHT = 1280, 256   # the staff picture the model is given
LINE_INK = 12               # a staff line is at least this much darker than its paper


def dark(image):
    """How much darker than the paper around it each pixel is."""
    grey = image.astype(np.float32)
    paper = cv2.blur(cv2.morphologyEx(grey, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)), (31, 31))
    return np.clip(paper - grey, 0, None)


def staff(image):
    """(top line's row, space, left end, right end) of the five lines of a straightened staff picture, or None."""
    ink = dark(image)
    raw = np.median(ink[:, 80:1200], axis=1)
    rows = np.maximum(raw, np.maximum(np.roll(raw, 1), np.roll(raw, -1)))
    best, top, space = 0, 0, 0
    for sp in np.arange(7, 26, .25):
        lines = np.round(np.arange(5) * sp).astype(int)
        gaps = np.round((np.arange(4) + .5) * sp).astype(int)
        for y in range(8, HEIGHT - 8 - lines[-1]):
            found = rows[y + lines]
            # the raw rows settle which of two near spacings it is
            score = found.min() * 2 + found.mean() + raw[y + lines].mean() - rows[y + gaps].max()
            if score > best:
                best, top, space = score, y, sp
    if not best:
        return None
    lines = top + np.round(np.arange(5) * space).astype(int)
    if rows[lines].min() < LINE_INK:
        return None
    on = np.array([np.maximum.reduce([ink[r + k] for k in (-1, 0, 1)]) for r in lines])
    level = np.median(on[:, 200:1100], axis=1)
    here = (on > level[:, None] * .4).sum(0) >= 4
    columns = np.flatnonzero(np.convolve(here, np.ones(9), "same") >= 7)
    return (int(top), float(space), int(columns[0]), int(columns[-1])) if len(columns) else None


def cleared(image):
    """The picture with all that stands left of its staff blanked, or None where nothing stands there."""
    found = staff(image)
    if found is None:
        return None
    top, space, left, _ = found
    end = left - 3
    a, b = max(0, int(top - space)), min(HEIGHT, int(top + 5 * space))
    if end < space or (dark(image)[a:b, :end] > 40).sum() < space:   # a dot or the paper's grain is no sign
        return None
    out = image.copy()
    out[:, :end] = np.median(image[a:b, left:left + 400][image[a:b, left:left + 400] >= np.median(image[a:b, left:left + 400])])
    return out


def glyphs(image, found):
    """Per column, the dark pixels on and around the staff that are not its lines."""
    top, space, _, _ = found
    ink = dark(image)
    a, b = max(0, int(top - space)), min(HEIGHT, int(top + 4.6 * space))   # words under the staff stay out
    marks = ink > max(20., np.percentile(ink[a:b], 99) * .35)
    for k in range(5):
        row = int(round(top + k * space))
        marks[max(0, row - 2):row + 3] = False
    return marks[a:b].sum(0)


def header(image, keys):
    """(left, right) columns of the clef and the `keys` key signs a staff begins with, or None."""
    found = staff(image)
    if found is None:
        return None
    _, space, left, _ = found
    count = glyphs(image, found)
    empty = count <= np.percentile(count[left:], 15) + 1
    start = left + int(.15 * space)
    while start < left + 3 * space and empty[start]:
        start += 1
    if start >= left + 3 * space:
        return None
    clear = max(2, int(round(.25 * space)))

    def gap(column, far):   # the first clear gap from a column on
        while column < far and not empty[column:column + clear].all():
            column += 1
        return column if column < far else None
    end = gap(int(start + 2.0 * space), int(start + 4.2 * space))   # no clef is narrower, an F clef's dots included
    if end is not None and keys:
        end = gap(int(end + (.15 + .95 * keys) * space), int(end + (1.2 + 1.5 * keys) * space))
    if end is None:
        # signs drawn against each other (a handwritten print): the emptiest place where the key can end
        a, b = int(start + (1.9 + .9 * keys) * space), int(start + (3.4 + 1.3 * keys) * space)
        ink = np.convolve(count, np.ones(3) / 3, "same")[a:b]
        if not len(ink) or ink.min() > 1.0 * space / 4:
            return None
        return max(0, left - 1), a + int(ink.argmin()) + 1
    return max(0, left - 1), end + max(1, clear // 2)


def paste(source, columns, image):
    """`image` with the source's columns in front of its staff, on the same five lines, at the model's size."""
    a, b = staff(source), staff(image)
    if a is None or b is None:
        return None
    (top_a, space_a, _, _), (top_b, space_b, left, _) = a, b
    scale, left = space_b / space_a, max(0, left - 1)
    first, last = int(top_b), int(round(top_b + 4 * space_b))
    # a thin line that closes the staff at its left end would be a bar line once a clef stands before it
    edge = (dark(image)[first:last + 1, left:left + int(.8 * space_b)] > 25).mean(0)
    full = np.flatnonzero(edge > .9)
    if len(full) and full[-1] - full[0] < .3 * space_b and full[0] < .4 * space_b:
        left += int(full[-1]) + 2

    def paper(part):
        return float(np.median(part[part >= np.percentile(part, 50)]))
    piece = cv2.resize(source[:, columns[0]:columns[1]], None, fx=scale, fy=scale,
                       interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR).astype(np.float32)
    shade = paper(image[max(0, first - 5):last + 5, left:left + 400])
    piece += shade - paper(piece[int(top_a * scale):int((top_a + 4 * space_a) * scale)])
    front = np.full((HEIGHT, piece.shape[1]), shade, np.float32)
    shift = int(round(top_b - top_a * scale))
    skip, at = max(0, -shift), max(0, shift)
    rows = min(piece.shape[0] - skip, HEIGHT - at)
    front[at:at + rows] = piece[skip:skip + rows]
    front[:max(0, int(top_b - 3 * space_b))] = shade      # the words over and under the source's line stay out
    front[min(HEIGHT, int(top_b + 7 * space_b)):] = shade
    joined = np.hstack([np.full((HEIGHT, 30), 255, np.float32), np.clip(front, 0, 255), image[:, left:].astype(np.float32)])
    height = max(1, int(round(HEIGHT * WIDTH / joined.shape[1])))
    joined = cv2.resize(joined, (WIDTH, height), interpolation=cv2.INTER_AREA)
    out = np.full((HEIGHT, WIDTH), 255, np.float32)
    at = (HEIGHT - height) // 2
    out[at:at + height] = joined
    return out.round().astype(np.uint8)
