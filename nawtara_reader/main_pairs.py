"""A page of braced pairs read by homr `main` in a second process (--pair-homr, 0.7.0).

The first model (ours, with homr 0.7.0 in this process) reads every page as before. A page it reads as
two-staff systems (pairs.py), with no more than a stray quarter tone (pairs.quarter_tones_hold, 0.7.2)
and not two instruments, is then also
given, whole, to an unedited homr `main` tree with homr's own weights (homr_main_driver.py), which
reads a braced pair as one image and writes one part with two staves itself. Its reading is what
page.musicxml then holds; the first model's reading stays the yardstick and the fallback:

  route()   decides, asks homr main, and rewrites page.musicxml, layout.json and the conf.json rows
  build()   compares the two readings system by system, and refuses (Mismatch) what cannot be checked

Nothing short is delivered quietly:
  - homr main fails, takes too long or reads no note: the page stays the first model's, every bar of its pairs
    doubted (conf.json staves.pairModel "first: pair model failed", staves.pairFailure says why);
  - it holds a song's piano and not its voice, on one line or on the page: our voice stands beside it where
    the two count the same bars on every such line, every bar doubted the same way (_with_voices, 0.7.11);
  - it read a page of pairs staff by staff, as one melody whose lines are the page's staves: the pairs are
    put back from our systems (_from_lines, 0.7.11), every bar doubted the same way; so where two parts of
    one staff each count a line in other numbers of bars: the shorter gets empty bars at its end (_level);
  - it writes other parts or staves than the first model found (two parts of one staff are taken as the
    pair, _as_pair, 0.7.6), or another number of systems: every bar doubted the same way, and the page is
    homr main's by itself when it holds a piano and no less than the first model's (stand_alone, 0.7.11:
    staves.pairAlone), else the first model's;
  - homr main read no lower staff in a system where the first model read one (homr's staff finder
    lost it), or no upper one (0.7.11): the first model's reading of that staff is put into those bars when both read as many
    bars there, and the bars say so (`missing` names the staff, its row has readBy "first"); when the
    bar counts differ the bars say `missing` and the staff is a rest nobody prints (0.7.1);
  - the two readings hold different numbers of bars in a system: its bars say `barCounts`. This is
    for the record, not a doubt (the first model miscounts dense piano bars); those bars have no box
    in layout.json, the other lines keep the first model's (0.7.1; 0.7.0 dropped the whole layout);
  - a staff's line that the two readings begin in another clef or key (where its notes begin; an octave
    clef is the plain one): every bar of it on that staff says `headerDiffers` ["clef"], ["key"] or both
    (a staff read in another clef and with no key passed with no doubt). The key is compared on every
    staff, the clef on every staff but a pair's lower staff (there a clef misread passes as before);
  - a sign the first model read on a staff in a bar and homr main did not: `signsDiffer`, as in 0.6.0;
    a note homr main was not sure has no sign is listed there too, as "<letter>?". In such a bar a quarter
    tone of the first model is written into homr main's note when one note can take it
    (quarter_tones_into, 0.7.3; the bar stays doubted). Where the staff's joined rows hold no note (the
    join kept only the other staff of a system our model counted differently, or the staff's bars were
    not homr's measures), our model's own reading of that staff gives the quarter tones it read there:
    they are said in `signsDiffer` on homr main's bars, never written (_unseen_quarter_tones, 0.7.4);
  - the page stays the first model's (homr main failed or was refused): its quarter tones are too few to
    trust (else the page would not have gone to homr main), so each is written as the nearest half step
    and its bar says `signsDiffer` (hold_back_quarter_tones, 0.7.3);
  - a page whose pairs' lower staves the first model read empty is not a melody: it goes to homr main
    too (_quiet_piano, 0.7.3; up to 0.7.2 it was delivered with no doubt).

homr main's reading is also held to checks of its own before it is the page's (0.7.1); one that fails is
a Mismatch, so the page stays the first model's with every bar doubted (the last one, from 0.7.11: homr
main's reading stays, every bar doubted):
  - a staff holds notes before any clef is stated for it, unless the clef it states later for that staff
    is the one the first model read at the start (then the first bar states it);
  - a pair starts F over G: the staves were taken in pairs one staff off;
  - OFF_SHARE of its bars or more do not fill their time, on a page of OFF_MIN_BARS bars or more: the
    time it states or, where COMMON_SHARE of the upper staff's bars share one other length, that length
    (homr main reads a time signature's lower figure only and takes the upper one from the bars; the
    server restates a time the bars contradict that way). Such a page would be graded low with no doubt
    from the reader.
And a staff neither reading holds in a system (the photo cuts it, both staff finders lost it) is said as
0.6.0 said it: the system's bars say `missing`, the staff is a rest nobody prints there, and the staff's
clef, first stated where its notes begin, is stated in the first bar too.
"""
import copy
import json
import math
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from collections import Counter
from fractions import Fraction
from pathlib import Path

from . import blank_bars, pairs

DRIVER = Path(__file__).resolve().parent / "homr_main_driver.py"
TIMEOUT = float(os.environ.get("NAWTARA_READER_PAIR_TIMEOUT") or 45)
FAILED = "first: pair model failed"
MODEL_FILES = ("encoder_pytorch_model_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497.onnx",
               "decoder_pytorch_model_617-b37c78a93962ecd3b4d64c17c1e4e9452e695497.onnx")
# everything homr main opens to read a page (NOTICE, "homr main's model files"), under TREE/homr/
NEEDED = ("main.py",
          "transformer/" + MODEL_FILES[0], "transformer/" + MODEL_FILES[1],
          "number_recognition/numbers_v1.onnx",
          "staff_relations/staff_pieces_h1-165e413e0edb2d8d2486e2bface8f345e6641ec9.onnx",
          "staff_relations/staff_relations_pdmx2-cc40992a36690003f7ed2bebe197016f19242fa6.onnx",
          "segmentation/segnet_308-3296ccd40960f90ca6ab9c035cca945675d30a0f.onnx")
VENDORED = Path(__file__).resolve().parent.parent / "vendor" / "homr-main"


class MainFailed(Exception):
    """homr main did not read the page."""


class Mismatch(Exception):
    """homr main's reading cannot be laid over the first model's."""


class CountsDiffer(Mismatch):
    """The two read other parts, staves or systems on the page: homr main's reading may stand alone (stand_alone)."""


def model_files(tree):
    """homr main's staff model files in TREE (the encoder and the decoder its configs.py names)."""
    return tuple(Path(tree) / "homr" / "transformer" / name for name in MODEL_FILES)


def missing_files(tree):
    """What homr main needs and TREE does not hold (it would try to download it, and fail)."""
    return [Path(tree) / "homr" / name for name in NEEDED if not (Path(tree) / "homr" / name).is_file()]


def default_tree():
    """vendor/homr-main when it holds every model file, else None: --pair-homr then has to be given."""
    return str(VENDORED) if not missing_files(VENDORED) else None


class MainReader:
    """The second process. Started on the first page that needs it, kept for the run."""

    def __init__(self, tree, threads, verbose=False, timeout=TIMEOUT, python=None, driver=DRIVER):
        self.tree, self.threads, self.verbose, self.timeout = Path(tree), threads, verbose, timeout
        self.python, self.driver = python or sys.executable, driver
        self.process = None
        self.seconds = []

    def _line(self, limit):
        """One answer line, or MainFailed after `limit` seconds or when the process ended."""
        fd, got, end = self.process.stdout.fileno(), b"", time.monotonic() + limit
        while not got.endswith(b"\n"):
            left = end - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                self.close()
                raise MainFailed(f"homr main gave no answer in {limit:.0f} s")
            chunk = os.read(fd, 4096)
            if not chunk:
                self.close()
                raise MainFailed("homr main stopped")
            got += chunk
        try:
            return json.loads(got.decode("utf-8", "replace").strip().splitlines()[-1])
        except ValueError:
            self.close()
            raise MainFailed("homr main answered something else")

    def start(self, limit=None):
        if self.process is not None and self.process.poll() is None:
            return
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        self.process = subprocess.Popen(
            [self.python, "-I", str(self.driver), str(self.tree), str(self.threads)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None if self.verbose else subprocess.DEVNULL,
            env=env, bufsize=0)
        ready = self._line(self.timeout if limit is None else limit)
        if not ready.get("ok"):
            self.close()
            raise MainFailed(ready.get("error") or "homr main did not start")

    def read(self, image, out):
        """homr main's reading of one page image -> (path of its MusicXML, what the driver heard).
        `out` is a folder of ours it may write into. Starting the process and the reading share
        one limit of `timeout` seconds."""
        t0, end = time.perf_counter(), time.monotonic() + self.timeout
        try:
            self.start(self.timeout)
            self.process.stdin.write((json.dumps(dict(image=str(Path(image).resolve()), out=str(out))) + "\n").encode())
            self.process.stdin.flush()
            answer = self._line(max(end - time.monotonic(), 0.0))
        except OSError as e:
            self.close()
            raise MainFailed(f"homr main: {type(e).__name__}")
        finally:
            self.seconds.append(round(time.perf_counter() - t0, 2))
        if not answer.get("ok"):
            raise MainFailed(answer.get("error") or "homr main failed")
        xml, taps = Path(out) / "main.musicxml", Path(out) / "taps.json"
        try:
            return xml, json.loads(taps.read_text())
        except (OSError, ValueError):
            raise MainFailed("homr main left no reading")

    def close(self):
        p, self.process = self.process, None
        if p is None:
            return
        try:
            p.stdin.close()
        except OSError:
            pass
        try:
            p.wait(timeout=0.5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        try:
            p.stdout.close()
        except OSError:
            pass


# ---- the two readings laid over each other --------------------------------------------------------

def _staff(note):
    return int(note.findtext("staff") or 1)


def _notes(measure, staff=None):
    return [n for n in measure.findall("note") if staff is None or _staff(n) == staff]


def _music(measure):
    return measure.find("note") is not None or measure.find("attributes/measure-style/multiple-rest") is not None


def _two_staves(part):
    return (part.findtext("measure/attributes/staves") or "1").strip() == "2"


def _divisions(part):
    return pairs._divisions(part)


def _scale(part, f):
    """Every duration of a part times f (its divisions too)."""
    if f == 1:
        return
    for e in part.iter("divisions"):
        e.text = str(int(e.text) * f)
    for e in part.iter("duration"):
        e.text = str(int(e.text) * f)


def _reach(measure):
    """Where a measure's writing stands after its last element, in divisions."""
    pos = 0
    for el in measure:
        d = el.findtext("duration")
        if d is None:
            continue
        if el.tag == "backup":
            pos -= int(d)
        elif el.tag == "forward" or (el.tag == "note" and el.find("chord") is None and el.find("grace") is None):
            pos += int(d)
    return pos


def _lengths(measure):
    """How far each staff's writing reaches in a measure, in divisions: {staff: reach}, over all its
    voices (what a MusicXML reader takes as the staff's bar length). Grace notes have no length."""
    pos, start, out = 0, 0, {}
    for el in measure:
        d = el.findtext("duration")
        if d is None:
            continue
        d = int(d)
        if el.tag == "backup":
            pos -= d
        elif el.tag == "forward":
            pos += d
        elif el.tag == "note" and el.find("grace") is None:
            if el.find("chord") is None:
                start, pos = pos, pos + d
            s = _staff(el)
            out[s] = max(out.get(s, 0), start + d)
    return out


def _silent(measure, staff, divisions, length=0):
    """A staff with nothing in this bar gets the bar's length as rests nobody prints (pairs.join does
    the same for a staff the first model did not find): the bar is not short on that staff.
    length: the bar's, where no other staff of the part tells it."""
    length = max(_lengths(measure).values(), default=length)
    if not length:
        return
    at = len(measure)
    for i, el in enumerate(measure):   # before the closing bar line
        if el.tag == "barline" and el.get("location") != "left":
            at = i
            break
    put, back = [], _reach(measure)
    if back > 0:
        b = ET.Element("backup")
        ET.SubElement(b, "duration").text = str(back)
        put.append(b)
    voice = str(4 * (staff - 1) + 1)
    for value, kind, dots in pairs.rest_values(length, divisions):
        if not kind:
            e = ET.Element("forward")
            ET.SubElement(e, "duration").text = str(value)
            ET.SubElement(e, "voice").text = voice
            ET.SubElement(e, "staff").text = str(staff)
        else:
            e = ET.Element("note", {"print-object": "no"})
            ET.SubElement(e, "rest")
            ET.SubElement(e, "duration").text = str(value)
            ET.SubElement(e, "voice").text = voice
            ET.SubElement(e, "type").text = kind
            for _ in range(dots):
                ET.SubElement(e, "dot")
            ET.SubElement(e, "staff").text = str(staff)
        put.append(e)
    for k, e in enumerate(put):
        measure.insert(at + k, e)


BLANK_EVENTS = 2   # a staff the picture shows blank in a bar: homr main's notes there go when they are this few


def _clear_staff(measure, staff):
    """A bar without the notes of one staff, every other one where it stood (backups and forwards made anew)."""
    at, kept, pos, start = 0, [], 0, 0
    for el in list(measure):
        d = int(el.findtext("duration") or 0)
        if el.tag in ("backup", "forward"):
            pos += d if el.tag == "forward" else -d
            measure.remove(el)
            continue
        if el.tag != "note":
            kept.append((None, 0, el))
            continue
        chord, grace = el.find("chord") is not None, el.find("grace") is not None
        if not chord:
            start = pos
            pos += 0 if grace else d
        if _staff(el) == staff:
            measure.remove(el)
        else:
            kept.append((start, 0 if chord or grace else d, el))
    for where, d, el in kept:
        if where is None:
            continue
        if where != at and el.find("chord") is None:
            move = ET.Element("backup" if where < at else "forward")
            ET.SubElement(move, "duration").text = str(abs(where - at))
            measure.insert(list(measure).index(el), move)
            at = where
        at += d


BEFORE_CLEF = ("divisions", "key", "time", "staves", "part-symbol", "instruments", "clef")


def _with_voices(root, rows, groups):
    """homr main read a song's piano and no voice at all (its staff finder lost it, a crop cut it): a part
    with no note is put in `root` for each voice of ours, on homr main's bars and lines, in its key and
    time, for build() to fill with our reading. Returns the rows of all parts, or None where the parts
    differ in any other way."""
    parts = root.findall("part")
    lost = [gi for gi, g in enumerate(groups) if len(g) == 1]
    if not lost or not parts or not all(map(_two_staves, parts)) or len(parts) + len(lost) != len(groups) or \
            not isinstance(rows, list) or len(rows) != len(parts):
        return None
    listed, first = root.find("part-list"), list(root).index(parts[0])
    rows = list(rows)
    for gi in lost:
        part = ET.Element("part")
        for m in parts[0].findall("measure"):
            mine = ET.SubElement(part, "measure", dict(m.attrib))
            for el in m:
                if el.tag == "print":
                    mine.append(copy.deepcopy(el))
                elif el.tag == "attributes":
                    attrs = ET.Element("attributes")
                    attrs.extend(copy.deepcopy(x) for x in el if x.tag in ("divisions", "key", "time"))
                    if len(attrs):
                        mine.append(attrs)
        root.insert(first + gi, part)
        entry = ET.Element("score-part")
        ET.SubElement(entry, "part-name").text = "Voice"
        if listed is not None:
            listed.insert(gi, entry)
        rows.insert(gi, [None] * len(part))
    for k, el in enumerate(root.findall("part"), 1):
        el.set("id", f"P{k}")
    for k, el in enumerate(listed.findall("score-part") if listed is not None else [], 1):
        el.set("id", f"P{k}")
        for x in el:
            if x.get("id"):
                x.set("id", f"P{k}-I1")
    return rows


def _state_clefs(part, staves, names, first_part=None, grafted=()):
    """Every staff of a part that holds a note has a clef stated before it, or Mismatch. A staff whose
    first clef comes with its first notes in a later bar (it is not on the page's first system) gets
    that clef in the first bar too: a file whose first bar states no clef for a staff reads as one
    with no clef at all. A staff whose notes before its first clef are all the first model's
    (`grafted`: (bar, staff)) gets the clef the first model read for it; so does a staff whose own
    notes come before its first clef when that clef is the one the first model read at the start
    (homr main missed the first line's clef; the two readings agree on it). A pair that starts F
    over G, and is F over G where both staves first hold notes, is refused: the staves were taken
    in pairs one staff off (none in 233 saved readings)."""
    measures = part.findall("measure")
    clefs = lambda ms, w: ((i, c) for i, m in enumerate(ms) for c in m.findall("attributes/clef")
                           if (c.get("number") or "1") == str(w))
    signs = {}
    for w in range(1, staves + 1):
        pitched = [i for i, m in enumerate(measures) if any(n.find("pitch") is not None for n in _notes(m, w))]
        if not pitched:
            continue
        at, clef = next(clefs(measures, w), (None, None))
        if at is None or at > pitched[0]:
            before = [i for i in pitched if at is None or i < at]
            theirs = next(clefs(first_part.findall("measure"), w), None) if first_part is not None else None
            same = lambda a, b: (a.findtext("sign"), a.findtext("line")) == (b.findtext("sign"), b.findtext("line"))
            agreed = theirs is not None and clef is not None and same(theirs[1], clef)
            if theirs is None or (not agreed and any((i, w) not in grafted for i in before)):
                raise Mismatch(f"no clef read before the {names[w - 1]} staff's notes")
            clef = theirs[1]
        signs[w] = clef.findtext("sign")
        if at == 0:
            continue
        attrs = measures[0].find("attributes")
        if attrs is None:
            attrs = ET.Element("attributes")
            measures[0].insert(sum(1 for el in measures[0] if el.tag == "print"), attrs)
        where = max((i + 1 for i, el in enumerate(attrs) if el.tag in BEFORE_CLEF), default=0)
        attrs.insert(where, copy.deepcopy(clef))
    if (signs.get(1), signs.get(2)) == ("F", "G"):
        # a pair's hands the other way round: the staves were taken in pairs one staff off. Judged
        # where both staves first hold notes: a first line with one staff (the photo cuts the other)
        # is written on staff 1 whichever hand it is
        both = next((i for i, m in enumerate(measures)
                     if all(any(n.find("pitch") is not None for n in _notes(m, w)) for w in (1, 2))), None)
        if both is not None:
            there = [[c.findtext("sign") for i, c in clefs(measures, w) if i <= both][-1] for w in (1, 2)]
            if there == ["F", "G"]:
                raise Mismatch("its upper staff starts in an F clef and its lower in a G clef")


OFF_SHARE, OFF_MIN_BARS = 0.75, 4


def _off_metre(parts, staves_of, expected, line=None):
    """(bars that do not fill their time on a staff, bars checked): a staff's reach in the bar against
    `expected` (a length in quarters a bar, None where no time is in force), as the server measures
    it. A short first or last bar is a pickup or a closing bar. A bar with no expected length or no
    note at all is not checked. A staff with nothing in a bar does not fill it when the staff holds
    notes elsewhere in the bar's line (`line`: the line of each bar); a staff a whole line lacks is
    another matter (`missing`, or a quiet staff)."""
    measures = [p.findall("measure") for p in parts]
    total = len(measures[0])
    held = {(gi, w, line[i]) for gi in range(len(parts)) for i in range(total)
            for w in range(1, staves_of[gi] + 1) if _notes(measures[gi][i], w)} if line else set()
    div = [1] * len(parts)
    off = checked = 0
    for i in range(total):
        got, empty = [], False
        for gi in range(len(parts)):
            for e in measures[gi][i].iter("divisions"):
                div[gi] = int(e.text)
            reach = _lengths(measures[gi][i])
            for w in range(1, staves_of[gi] + 1):
                if reach.get(w):
                    got.append(Fraction(reach[w], div[gi]))
                elif line and not _notes(measures[gi][i], w) and (gi, w, line[i]) in held:
                    empty = True
        exp = expected[i]
        if exp is None or not got:
            continue
        checked += 1
        edge = i == 0 or i == total - 1
        off += empty or any(g != exp and not (edge and g < exp) for g in got)
    return off, checked


COMMON_SHARE = 0.8


def _common_length(part):
    """The length, in quarters, that four in five bars of a part's upper staff share (the first and
    the last bar aside), or None. The upper figure of homr main's time signature is its own guess
    from the bars; where the bars agree on another length the server restates the time from them
    (its infer_misread_metres, same share), so such a page is not one whose bars do not add up."""
    div, lengths = 1, []
    for m in part.findall("measure"):
        for e in m.iter("divisions"):
            div = int(e.text)
        lengths.append(Fraction(_lengths(m).get(1, 0), div))
    body = lengths[1:-1] if len(lengths) > OFF_MIN_BARS + 1 else lengths
    if len(body) < OFF_MIN_BARS:
        return None
    length, count = Counter(body).most_common(1)[0]
    return length if length > 0 and count >= COMMON_SHARE * len(body) else None


def _graft(target, source, staff, f):
    """Put `source`'s notes of `staff` (the first model's joined bar: the staff's notes, with the
    backups and forwards between them) into `target`, durations times f."""
    kids = list(source)
    first = next((i for i, el in enumerate(kids) if el.tag == "note" and _staff(el) == staff), None)
    if first is None:
        return 0
    for n in _notes(target, staff):
        target.remove(n)
    back = _reach(target)
    at = len(target)
    for i, el in enumerate(target):   # before the closing bar line
        if el.tag == "barline" and el.get("location") != "left":
            at = i
            break
    put = []
    if back > 0:
        b = ET.Element("backup")
        ET.SubElement(b, "duration").text = str(back)
        put.append(b)
    count = 0
    for el in kids[first:]:
        if el.tag == "note" and _staff(el) != staff:
            break
        if el.tag not in ("note", "backup", "forward"):
            continue
        e = copy.deepcopy(el)
        d = e.find("duration")
        if d is not None:
            d.text = str(int(d.text) * f)
        put.append(e)
        count += el.tag == "note"
    while put and put[-1].tag in ("backup", "forward"):
        put.pop()
    for k, e in enumerate(put):
        target.insert(at + k, e)
    return count


def _in_force(measures, upto, staff, tag, whole=False, first=False):
    """The <clef> or <key> in force on a staff where its notes begin in bar `upto` (whole: after the whole bar):
    the last one stated before (a clef with no number is staff 1's, a key with no number every staff's), or None.
    A clef changed after the bar's first note of the staff does not count: it would hide a line begun in another.
    first: the first one stated up to bar `upto`, whole bars."""
    found = None
    for k, m in enumerate(measures[:upto + 1]):
        for e in m:
            if not whole and not first and k == upto and e.tag == "note" and _staff(e) == staff:
                return found
            if e.tag == "attributes":
                for c in e.findall(tag):
                    if (c.get("number") or ("1" if tag == "clef" else str(staff))) == str(staff):
                        if first:
                            return c
                        found = c
    return found


def _clef_name(clef):
    """Sign and line: an octave clef is the plain one (our model has none, homr main writes one with its pitches)."""
    return None if clef is None else "".join(clef.findtext(t) or "" for t in ("sign", "line"))


def _key_steps(key):
    """{(step, alteration)} a key gives; no key and a key of no sign are both empty."""
    if key is None:
        return frozenset()
    fifths = key.findtext("fifths")
    if fifths is not None:
        f = int(fifths)
        return frozenset((s, 1.0) for s in "FCGDAEB"[:f]) if f > 0 else frozenset((s, -1.0) for s in "BEADGCF"[:-f])
    return frozenset(zip((e.text for e in key.findall("key-step")), (float(e.text) for e in key.findall("key-alter"))))


def _header_differs(main_measures, main_bars, first_measures, first_bars, staff, clefs=True):
    """What the two readings of one staff's line put in force differently where the line's notes begin:
    ["clef"], ["key"], both or none. Where homr main has stated no clef yet, the clef it gets is the first model's
    first one on the staff (_state_clefs pastes it into bar 1): that one is compared. A clef the first model never
    states is not compared; nor is any clef when not `clefs`."""
    a = next((i for i in main_bars if _notes(main_measures[i], staff)), None)
    b = next((j for j in first_bars if j < len(first_measures) and _notes(first_measures[j], staff)), None)
    if a is None or b is None:
        return []
    out = []
    ca, cb = (_clef_name(_in_force(ms, at, staff, "clef")) for ms, at in ((main_measures, a), (first_measures, b)))
    if ca is None:
        ca = _clef_name(_in_force(first_measures, len(first_measures) - 1, staff, "clef", first=True))
    if clefs and ca and cb and ca != cb:
        out.append("clef")
    if _key_steps(_in_force(main_measures, a, staff, "key")) != _key_steps(_in_force(first_measures, b, staff, "key")):
        out.append("key")
    return out


HEADERS = True   # record each line's clef and key as both readings have them (`header` on the line's first row)


def _header(measures, at, staff, whole=False):
    """[clef, key] in force on a staff in bar `at` (_in_force), the key as its sorted steps ("B-1")."""
    clef = _clef_name(_in_force(measures, at, staff, "clef", whole))
    return [clef, sorted(f"{s}{a:+g}" for s, a in _key_steps(_in_force(measures, at, staff, "key", whole)))]


def _header_record(main_measures, main_bars, first_measures, first_bars, staff, before):
    """For the record only (nothing is doubted from it): the clef and key each reading has where the staff's
    line begins, and after the whole previous line (`before`: the last bar of it in each reading, or None).
    {"at": the bar it is written on, main, first, mainBefore, firstBefore}, or None when homr main has no note."""
    a = next((i for i in main_bars if _notes(main_measures[i], staff)), None)
    b = next((j for j in first_bars if j < len(first_measures) and _notes(first_measures[j], staff)), None)
    if a is None:
        return None
    out = dict(at=a, main=_header(main_measures, a, staff), first=None if b is None else _header(first_measures, b, staff))
    pa, pb = before or (None, None)
    out["mainBefore"] = None if pa is None else _header(main_measures, pa, staff, whole=True)
    out["firstBefore"] = None if pb is None or pb >= len(first_measures) else _header(first_measures, pb, staff, whole=True)
    return out


def _signed(notes):
    return {(n["pitch"][0], n["lift"]) for n in notes or [] if n.get("lift") in pairs.SIGNS and n.get("pitch")}


# A staff's line the two readings count differently (0.7.11). Up to 0.7.10 a sign our model alone read went on
# every bar of the line: one half-sharp doubted them all. Its bar is found by its notes: the two lists of bars
# are laid side by side, in order, on the pitches they share, a pair held only by ANCHOR_NOTES pitches or more
# and ANCHOR_LIKE of the two bars' notes. A bar no pair holds may stand anywhere between the pairs beside it.
ANCHOR_NOTES = 3
ANCHOR_LIKE = 0.6


def _bars_for(first_rows, main_rows):
    """For each of our model's bars of a staff's line, the places in `main_rows` (homr main's bars of the same
    line, another number of them) where it may stand: its pair's place, and every place of the line that is as
    much like it (a figure played again), and the bars beside it no pair holds that share a pitch with it (one
    bar of ours, two of theirs); without a pair, the places between the pairs before and after it, or those
    pairs' own when nothing lies between them. Every place when the line holds no pair."""
    def names(row):
        return Counter(n["pitch"] for n in (row or {}).get("notes") or [] if n.get("pitch"))
    a, b = [names(r) for r in first_rows], [names(r) for r in main_rows]

    def like(x, y):
        shared = sum((x & y).values())
        return 2 * shared / (sum(x.values()) + sum(y.values())) if shared >= ANCHOR_NOTES else 0.0
    likes = [[like(x, y) for y in b] for x in a]
    # the pairs, in order on both sides, that are most alike together
    best = [[0.0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for j in range(len(a) - 1, -1, -1):
        for i in range(len(b) - 1, -1, -1):
            pair = likes[j][i] + best[j + 1][i + 1] if likes[j][i] >= ANCHOR_LIKE else 0.0
            best[j][i] = max(best[j + 1][i], best[j][i + 1], pair)
    held, j, i = {}, 0, 0
    while j < len(a) and i < len(b):
        if likes[j][i] >= ANCHOR_LIKE and best[j][i] == likes[j][i] + best[j + 1][i + 1]:
            held[j] = i
            j, i = j + 1, i + 1
        elif best[j][i] == best[j + 1][i]:
            j += 1
        else:
            i += 1
    out, taken = [], set(held.values())
    for j in range(len(a)):
        if not held:
            out.append(set(range(len(b))))
        elif j in held:
            at = held[j]
            places = {i for i in range(len(b)) if likes[j][i] >= likes[j][at]}
            for step in (-1, 1):   # one bar of ours may be two of theirs
                i = at + step
                while 0 <= i < len(b) and i not in taken and a[j] & b[i]:
                    places.add(i)
                    i += step
            out.append(places)
        else:
            before = max((held[k] for k in held if k < j), default=None)
            after = min((held[k] for k in held if k > j), default=None)
            between = set(range(0 if before is None else before + 1, len(b) if after is None else after))
            out.append(between or {i for i in (before, after) if i is not None})
    return out


def _note_places(first_rows, main_rows):
    """[(a note of our model's, the places in `main_rows` it may stand in)]: its bar's (_bars_for), and the bars
    that hold the same note no further from one of those than the two counts differ, and one: a figure played again
    may be paired with the wrong one of its times, and a bar one of the readings cut or joined with its neighbour."""
    reach = abs(len(first_rows) - len(main_rows)) + 1
    holds = [{n.get("pitch") for n in (r or {}).get("notes") or []} for r in main_rows]
    return [(n, places | {i for i, held in enumerate(holds)
                          if n.get("pitch") in held and any(abs(i - k) <= reach for k in places)})
            for row, places in zip(first_rows, _bars_for(first_rows, main_rows)) for n in (row or {}).get("notes") or []]


def _signs_differ(first_rows, main_rows):
    """Per bar, the signs the first model read on a staff and homr main did not (pairs.sign_check, on
    conf rows): the two lists hold one row per bar of a system's staff; when they are not as long, the
    signs homr main read nowhere on the staff go on the bars where their notes may stand (_note_places)."""
    if len(first_rows) == len(main_rows):
        out = []
        for a, b in zip(first_rows, main_rows):
            missing = _signed((a or {}).get("notes")) - _signed((b or {}).get("notes"))
            out.append(sorted(f"{step}{lift}" for step, lift in missing))
        return out
    theirs = set().union(*[_signed((r or {}).get("notes")) for r in main_rows]) if main_rows else set()
    out = [set() for _ in main_rows]
    for note, places in _note_places(first_rows, main_rows):
        for i in places:
            out[i] |= _signed([note]) - theirs
    return [sorted(f"{step}{lift}" for step, lift in signs) for signs in out]


def own_rows(part_rows, roles, lines):
    """Our model's own rows of each staff before pairs.join (page.PART_ROWS: one entry per role, in plan
    order, its rows one per bar segment and the line each starts on), with the system each is in:
    {role: [(system number, row)]}. `lines`: plan["lines"] (line k of a role is the k-th system that
    holds it). A row on no system of the plan is left out."""
    out = {}
    for i, r in enumerate(roles or []):
        pr = part_rows[i] if part_rows and i < len(part_rows) else None
        held = (lines or {}).get(r) or []
        if not pr:
            continue
        out[r] = [(held[line], row) for row, line in zip(pr.get("rows") or [], pr.get("lines") or [])
                  if isinstance(line, int) and 0 <= line < len(held)]
    return out


# ---- our model's quarter tones the comparison could not see (0.7.4) --------------------------------
#
# `_signs_differ` compares our model's joined rows with homr main's. Two ways leave it blind on a staff
# of a system, and up to 0.7.3 a quarter tone our model read there went out as homr main's sharp or
# natural with no word (the owner's photo of acc-iso-chord4-f2, v7: E4 and B2 half-sharps at p 0.90
# and 0.80): pairs.join keeps only the skeleton staff of a system whose staves our model counted
# differently (the other staff's rows are None), and pairs.staff_rows gives no notes to any row of a
# staff whose bar segments are not homr's measures. There, our model's own rows of that staff (before
# the join) say which quarter tones it read in that system; they go on homr main's bars of the system,
# bar for bar when our model's bars holding music are as many, else where they may stand (_bars_for), as
# `signsDiffer` (the server's `signs_differ` doubt). They are only said: M1 does not see them.
def _unseen_quarter_tones(own, system, a, mm, b=()):
    """{homr main's bar: sorted signs} for one staff of one system: our model's quarter tones read there
    (`own`: [(system, row)] of that staff) when none of its joined rows `a` holds a note. `b`: homr main's
    rows of the bars `mm`, to find a quarter tone's bar when the counts differ (_note_places)."""
    if any((x or {}).get("notes") for x in a):
        return {}
    mine = [row for k, row in own if k == system and (row or {}).get("events")]
    signs = [sorted({f"{n['pitch'][0]}{n['lift']}" for n in (row.get("notes") or [])
                     if n.get("lift") in QT_ALTER and n.get("pitch")}) for row in mine]
    if not any(signs) or not mm:
        return {}
    if len(mine) == len(mm):
        return {i: s for i, s in zip(mm, signs) if s}
    out = {}
    for n, places in _note_places(mine, b if len(b) == len(mm) else [None] * len(mm)):
        for k in places if n.get("lift") in QT_ALTER and n.get("pitch") else ():
            out.setdefault(mm[k], set()).add(f"{n['pitch'][0]}{n['lift']}")
    return {i: sorted(s) for i, s in sorted(out.items())}


UNSIGNED_FLOOR = 0.9


def _unsure_unsigned(row):
    """The notes of a homr main row it gave no sign, with less than UNSIGNED_FLOOR for "no sign", as
    "<letter>?": a sign may be there that homr main does not know (a half-flat, a half-sharp). They
    go with `signsDiffer`."""
    return sorted({f"{n['pitch'][0]}?" for n in (row or {}).get("notes") or []
                   if n.get("lift") == "_" and n.get("pitch") and (n.get("p") or 0) < UNSIGNED_FLOOR})


# ---- our model's quarter tones written into homr main's notes (M1, 0.7.3) ----------------------------
#
# homr main reads no quarter tone: up to 0.7.2 a half-sharp our model read on a page homr main reads
# was only said (`signsDiffer`), and homr's note stayed a sharp or a natural. Where the two readings
# agree on the note, our model's quarter tone is now written into homr main's: the note of the same
# letter and octave, on that staff, in that bar. The bar keeps its doubt (the sign is still one homr
# main did not read). Nothing is written where the note is not plain to find:
#   - homr main read no note of that letter and octave there;
#   - homr main read several, and our model read another number of them (which one is it?), unless
#     homr read one and our model read every one of its notes of that letter and octave with that sign;
#   - homr main read the note the other way (a flat where our model read a half-sharp) or doubled;
#   - our model gave the quarter tone less than QT_MIN_P (it was not even sure of it), or the
#     quarter tone is one of a quarter-tone key our model read on too few staves to keep the page
#     (pairs.quarter_tone_keys: that key is doubted on every bar of its system, mark_key_doubts).
#     On the quarter-tone set a real one rarely is (p >= 0.5: 60 of 61 on renders, 54 of 56 on photos);
#   - the page holds our model's quarter tones (each at QT_MIN_P or more) in fewer than QT_PAGE_BARS
#     bars, a bar of each staff counted. A Western page's stray sign is a single one: replayed on the
#     gate's stored readings, every v7 stray and 7 of v8's 8 that M1 would write are single. On the
#     quarter-tone set, whose generated pages print as few as one, this keeps 41 of the 61 quarter tones
#     M1 gets right on renders and 35 of 56 on photos (reader-073/strays); the rest stay doubted;
#   - the note is tied on from the bar before (its pitch is that note's), or its tie runs out of the
#     bar: the whole tie would not sound one pitch. A note tied within the bar takes its partners along.
# An error inside M1 leaves homr main's bar as it was (the doubts stay).
# homr's sharp under our half-sharp (and its flat under our half-flat) becomes the quarter step; so
# does its natural. Both models read a note's sounding alteration (the key's and the bar's included),
# so homr's notes are matched to ours one for one, in the order they sound.
QT_ALTER = {"q#": 0.5, "qb": -0.5}
QT_MIN_P = 0.5
QT_PAGE_BARS = 2
ACCIDENTAL = {0: "natural", 1: "sharp", -1: "flat", 2: "double-sharp", -2: "flat-flat",
              0.5: "quarter-sharp", -0.5: "quarter-flat"}
BEFORE_ACCIDENTAL = ("grace", "cue", "chord", "pitch", "unpitched", "rest", "tie", "duration", "instrument",
                     "footnote", "level", "voice", "type", "dot")


def _alter(note):
    try:
        return float(note.findtext("pitch/alter") or 0)
    except ValueError:
        return None


def _ties(note):
    """The tie types of a note: <tie> (homr main) and <notations><tied> (both writers)."""
    return {t.get("type") for t in note.findall("tie")} | {t.get("type") for t in note.findall("notations/tied")}


def _tie_chain(notes, k):
    """notes[k] and the notes tied on from it, among one letter and octave of a staff in sounding
    order: [k, ...]. None when its tie runs past the last of them (out of the bar)."""
    chain = [k]
    while "start" in _ties(notes[chain[-1]]):
        nxt = next((j for j in range(chain[-1] + 1, len(notes)) if "stop" in _ties(notes[j])), None)
        if nxt is None:
            return None
        chain.append(nxt)
    return chain


def _timed(measure):
    """Every <note> of a measure with the time it starts at (divisions from the bar's start): a chord
    note starts with the note before it, a grace note takes no time."""
    pos, start, out = 0, 0, []
    for el in measure:
        d = el.findtext("duration")
        if el.tag == "backup" and d is not None:
            pos -= int(d)
        elif el.tag == "forward" and d is not None:
            pos += int(d)
        elif el.tag == "note":
            if el.find("chord") is None:
                start = pos
            out.append((el, start))
            if el.find("chord") is None and el.find("grace") is None and d is not None:
                pos += int(d)
    return out


def _sounding(measure, staff, step, octave):
    """A staff's notes of one letter and octave in a bar, in the order they sound (a grace note before
    the note it leads to)."""
    got = [(n, t, k) for k, (n, t) in enumerate(_timed(measure))
           if _staff(n) == staff and n.findtext("pitch/step") == step and n.findtext("pitch/octave") == octave]
    return [n for n, _t, _k in sorted(got, key=lambda x: (x[1], x[0].find("grace") is None, x[2]))]


def _key_alters(measures, upto):
    """{letter: alteration} of the key in force at bar `upto` (homr main writes <fifths>)."""
    fifths = 0
    for m in measures[:upto + 1]:
        for k in m.findall("attributes/key"):
            try:
                fifths = int(k.findtext("fifths"))
            except (TypeError, ValueError):
                pass
    if fifths > 0:
        return dict.fromkeys(FIFTHS_SHARP[:fifths], 1)
    return dict.fromkeys(FIFTHS_FLAT[:-fifths], -1) if fifths < 0 else {}


def _set_alter(note, alter):
    pitch = note.find("pitch")
    el = pitch.find("alter")
    if el is None:
        el = ET.Element("alter")
        pitch.insert(1 if pitch.find("step") is not None else 0, el)
    el.text = str(alter)


def _respell(measure, staff, step, octave, key):
    """The printed signs of one letter and octave on a staff in a bar, from the notes' alterations,
    as homr main prints them (homr.music_xml.accidentals: a sign holds to the bar's end; a tied note's
    continuation and the second voice's note at the same time print none)."""
    active, printed = key.get(step, 0), set()
    start = {id(n): t for n, t in _timed(measure)}
    for n in _sounding(measure, staff, step, octave):
        if "stop" in _ties(n):
            continue
        alter = _alter(n)
        if alter is not None and alter not in ACCIDENTAL:
            alter = None
        if alter is None:   # an alteration it cannot name: its sign is left as it is
            continue
        old = n.find("accidental")
        at = start[id(n)]
        if alter != active and (n.find("grace") is not None or (at, alter) not in printed):
            if old is None:
                old = ET.Element("accidental")
                n.insert(max((i + 1 for i, el in enumerate(n) if el.tag in BEFORE_ACCIDENTAL), default=0), old)
            old.text = ACCIDENTAL[alter]
            if n.find("grace") is None:
                printed.add((at, alter))
        elif old is not None:
            n.remove(old)
        active = alter


def quarter_tones_into(measure, staff, first_row, key, skip=()):
    """M1: our model's quarter tones of one bar of one staff (`first_row`: its conf row of that staff
    and bar, notes in reading order) written into homr main's notes of that bar (`measure`, staff
    number `staff` in it; `key`: {letter: alteration} in force). A quarter tone our model gave less
    than QT_MIN_P, or whose sign is in `skip` (a quarter-tone key's signs), is not written. Returns
    the signs written ("<letter><lift>"), sorted; the measure is changed in place."""
    def lift_of(n):
        lift, p = n.get("lift"), n.get("p")
        if lift in QT_ALTER and ((p is not None and p < QT_MIN_P) or f"{n['pitch'][0]}{lift}" in skip):
            return "unsure"   # counts as a note of ours, is not written
        return lift
    ours = [(n.get("pitch"), lift_of(n)) for n in (first_row or {}).get("notes") or [] if n.get("pitch")]
    places = sorted({(p[0], p[1:]) for p, lift in ours if lift in QT_ALTER})
    written = set()
    for step, octave in places:
        mine = [lift for p, lift in ours if p == f"{step}{octave}"]
        theirs = _sounding(measure, staff, step, octave)
        if not theirs:
            continue
        if len(mine) == len(theirs):
            plan = {k: lift for k, lift in enumerate(mine) if lift in QT_ALTER}
        elif len(theirs) == 1 and len(set(mine)) == 1:
            plan = {0: mine[0]}
        else:
            continue   # two candidates: which of homr's notes is ours?
        allowed = lambda a, q: a is not None and (a == 0 or a == math.copysign(1, q))
        if not all(allowed(_alter(theirs[k]), QT_ALTER[lift]) for k, lift in plan.items()):
            continue   # homr read it the other way, or doubled
        if any("stop" in _ties(theirs[k]) for k in plan):
            continue   # tied on from the bar before: that note decides its pitch
        chains = {k: _tie_chain(theirs, k) for k in plan}
        if any(c is None for c in chains.values()):
            continue   # its tie runs out of the bar
        tied = {j for c in chains.values() for j in c[1:]}
        if any(_alter(theirs[j]) is None or not allowed(_alter(theirs[j]), QT_ALTER[lift])
               for k, lift in plan.items() for j in chains[k][1:]):
            continue   # a tied partner homr read the other way
        if any(j in plan and plan[j] != plan[k] for k in plan for j in chains[k][1:]):
            continue
        for k, lift in plan.items():
            for j in chains[k]:
                _set_alter(theirs[j], QT_ALTER[lift])
            written.add(f"{step}{lift}")
        _respell(measure, staff, step, octave, key)
    return sorted(written)


# ---- a page homr main failed on: our model's quarter tones held back (0.7.3) ------------------------
#
# Such a page stays our model's ("first: pair model failed"). Up to 0.7.2 its quarter tones went out
# as our model wrote them, although they were too few to keep the page off homr main
# (pairs.quarter_tones_hold): a stray half-flat was delivered as a half-flat. They are now treated as
# on a page homr main reads: the note is written with our model's best reading that is no quarter
# tone (the next lift it gave the note, else the half step the same way), and the bar says
# `signsDiffer` on that staff, a doubt.
HELD_ALTER = {"_": None, "N": 0, "#": 1, "##": 2, "b": -1, "bb": -2}


def _held_lift(row_note, lift):
    alts = (row_note or {}).get("alts") or {}
    other = [(p, k) for k, p in alts.items() if k in HELD_ALTER and isinstance(p, (int, float))]
    return max(other)[1] if other else ("#" if lift == "q#" else "b")


def _tied_on(measures, i, note, staff):
    """The notes tied on from `note` (bar i of `measures`, its staff), across bar lines: same letter and
    octave, the next one with a tie stop each time."""
    out, cur, at = [], note, i
    key = (note.findtext("pitch/step"), note.findtext("pitch/octave"))
    while "start" in _ties(cur):
        seen, nxt = False, None
        for j in range(at, min(at + 2, len(measures))):
            for n in _sounding(measures[j], staff, *key):
                if j == at and not seen:
                    seen = n is cur
                    continue
                if "stop" in _ties(n):
                    nxt, at = n, j
                    break
            if nxt is not None:
                break
        if nxt is None:
            break
        out.append(nxt)
        cur = nxt
    return out


def hold_back_keys(tree):
    """A quarter-tone key our model wrote (<key-alter> +-0.5) on a page whose quarter tones are too few:
    each such alteration written as the half step the same way. Returns how many."""
    held = 0
    for el in tree.getroot().iter("key-alter"):
        try:
            a = float(el.text)
        except (TypeError, ValueError):
            continue
        if a in (0.5, -0.5):
            el.text = str(int(math.copysign(1, a)))
            held += 1
    return held


def hold_back_quarter_tones(xml_path, joined, bars):
    """On a page that stays our model's although its quarter tones are too few: every quarter tone of
    page.musicxml (`xml_path`, rewritten) written as our model's best reading that is none (the notes
    tied on from it the same), the sign added to its bar's `signsDiffer` on that staff (`bars`:
    conf.json bars, changed in place), and a quarter-tone key written as the half step the same way.
    `joined`: pairs.join's record (which part and staff each role is). Returns (notes, keys) held."""
    tree = ET.parse(xml_path)
    parts = tree.getroot().findall("part")
    where = {(gi, w): joined["staffOf"][r] for gi, g in enumerate(joined["groups"]) for w, r in enumerate(g, 1)}
    held, done = 0, set()
    for gi, part in enumerate(parts):
        measures = part.findall("measure")
        for i, measure in enumerate(measures):
            bar = bars[i] if i < len(bars) else None
            for w in sorted({_staff(n) for n in measure.findall("note")}):
                pitched = [n for n in _notes(measure, w) if n.find("pitch") is not None]
                qt = [k for k, n in enumerate(pitched) if _alter(n) in (0.5, -0.5) and id(n) not in done]
                if not qt:
                    continue
                s = where.get((gi, w))
                rows = (bar or {}).get("staves") or []
                row = rows[s - 1] if s is not None and 0 < s <= len(rows) else None
                notes = (row or {}).get("notes") or []
                same = [f"{n.findtext('pitch/step')}{n.findtext('pitch/octave')}" for n in pitched] == \
                       [x.get("pitch") for x in notes]
                signs = set()
                for k in qt:
                    n = pitched[k]
                    lift = "q#" if _alter(n) > 0 else "qb"
                    new = HELD_ALTER[_held_lift(notes[k] if same else None, lift)]
                    for t in [n] + _tied_on(measures, i, n, w):
                        el = t.find("pitch/alter")
                        if new is None:
                            if el is not None:
                                t.find("pitch").remove(el)
                        else:
                            _set_alter(t, new)
                        done.add(id(t))
                    signs.add(f"{n.findtext('pitch/step')}{lift}")
                    held += 1
                if row is not None:
                    row["signsDiffer"] = sorted(set(row.get("signsDiffer") or []) | signs)
                    row["quarterTonesHeld"] = sorted(signs)
    keys = hold_back_keys(tree)
    if held or keys:
        ET.indent(tree)
        tmp = Path(str(xml_path) + ".tmp")
        tree.write(tmp, encoding="UTF-8", xml_declaration=True)
        tmp.replace(xml_path)
    return held, keys


FIFTHS_FLAT, FIFTHS_SHARP = "BEADGCF", "FCGDAEB"


def _key_token(key):
    """A <key> of homr main as the key token the first model's pages state (staves.keys)."""
    if key is None:
        return None
    try:
        fifths = int(key.findtext("fifths") or 0)
    except ValueError:
        return None
    signs = [f"{s}:-1" for s in FIFTHS_FLAT[:-fifths]] if fifths < 0 else [f"{s}:1" for s in FIFTHS_SHARP[:fifths]]
    return "keySignature_" + ",".join(signs)


# ---- a pair homr main wrote as two parts of one staff (0.7.6) ----------------------------------------
#
# A hymn's two staves stand under one system line with no brace: homr main then reads each staff alone and
# writes two parts. Up to 0.7.5 that reading was thrown away ("parts differ: [2] against [1, 1]") and every
# bar of the page doubted. Where our model read the page as pairs, the two parts are that pair.

def _as_pair(root, rows):
    """The two one-staff parts of homr main's reading (`root`, changed in place) written as one part of
    two staves, as homr main writes a braced pair: the first part is staff 1, the second staff 2, its
    voices numbered from 5. rows: what the driver heard of each part's bars (taps "parts").
    Returns (rows of the one part, bars where the two staves have different keys in force). The two
    must hold the same bars on the same lines: anything else is a Mismatch."""
    upper, lower = root.findall("part")
    above, below = upper.findall("measure"), lower.findall("measure")
    if len(above) != len(below):
        raise Mismatch("its parts hold different numbers of bars")
    if pairs._lines_from_prints(above) != pairs._lines_from_prints(below):
        raise Mismatch("its parts break lines at different bars")
    if not isinstance(rows, list) or len(rows) != 2 or any(not isinstance(r, list) or len(r) != len(above) for r in rows):
        raise Mismatch("probabilities not heard for every bar")
    a, b = _divisions(upper), _divisions(lower)
    common = a * b // math.gcd(a, b)
    _scale(upper, common // a)
    _scale(lower, common // b)
    force, differ = [None, None], set()
    for i, (m, n) in enumerate(zip(above, below)):
        if (m.find("attributes/measure-style/multiple-rest") is None) != (n.find("attributes/measure-style/multiple-rest") is None):
            raise Mismatch("a rest of several bars on one of its staves only")
        stated = [x.find("attributes/key") for x in (m, n)]
        force = [k if k is not None else old for k, old in zip(stated, force)]
        texts = {pairs._key_text(k) for k in force if k is not None}
        if len(texts) > 1:
            differ.add(i)
        attrs = m.find("attributes")
        if attrs is None and (i == 0 or any(k is not None for k in stated)):
            attrs = ET.Element("attributes")
            m.insert(sum(1 for el in m if el.tag == "print"), attrs)
        if any(k is not None for k in stated):
            for k in attrs.findall("key"):
                attrs.remove(k)
            at = sum(1 for el in attrs if el.tag == "divisions")
            keys = [copy.deepcopy(k) for k in force if k is not None]
            if len(texts) > 1:
                for number, k in enumerate(keys, 1):
                    k.set("number", str(number))
            else:
                keys = keys[:1]
            for k in reversed(keys):
                attrs.insert(at, k)
        if i == 0:
            at = max((j + 1 for j, el in enumerate(attrs) if el.tag in ("divisions", "key", "time")), default=0)
            symbol = ET.Element("part-symbol")
            symbol.text = "none"
            attrs.insert(at, symbol)
            staves = ET.Element("staves")
            staves.text = "2"
            attrs.insert(at, staves)
        put = []
        for el in n:
            if el.tag == "attributes":   # the key and the time are the first staff's
                kept = ET.Element("attributes")
                for clef in el.findall("clef"):
                    clef = copy.deepcopy(clef)
                    clef.set("number", "2")
                    kept.append(clef)
                if len(kept):
                    put.append(kept)
            elif el.tag in ("note", "forward", "backup"):
                el = copy.deepcopy(el)
                voice = el.find("voice")
                if voice is not None:
                    voice.text = str(int(voice.text) + 4)
                if el.tag == "note":
                    pairs._set_staff(el, 2)
                elif el.find("staff") is not None:
                    el.find("staff").text = "2"
                put.append(el)
        if i == 0:   # both clefs where the part opens
            first = next((k for k, el in enumerate(put) if el.tag == "note"), len(put))
            for el in [el for el in put[:first] if el.tag == "attributes"]:
                put.remove(el)
                for clef in el:
                    attrs.append(clef)
        back = _reach(m)
        if back > 0 and any(el.tag in ("note", "forward") for el in put):
            rewind = ET.Element("backup")
            ET.SubElement(rewind, "duration").text = str(back)
            put.insert(0, rewind)
        at = next((k for k, el in enumerate(m) if el.tag == "barline" and el.get("location") != "left"), len(m))
        for k, el in enumerate(put):
            m.insert(at + k, el)
    root.remove(lower)
    listed = root.find("part-list")
    if listed is not None:
        for sp in listed.findall("score-part"):
            listed.remove(sp)
        listed.append(pairs._score_part(upper.get("id") or "P1", 0, True))
    joined = []
    for one, two in zip(*rows):
        row = {"1": (one or {}).get("1"), "2": (two or {}).get("1")}
        joined.append({k: v for k, v in row.items() if v is not None})
    return [joined], differ


def _from_lines(root, rows, systems):
    """homr main read a page of pairs staff by staff, as one melody: one part of one staff whose lines are the
    page's staves from top to bottom (a hymn: words between the two staves, no brace). Where it has as many
    lines as our systems hold staves, the first line of every two is the upper staff and the second the lower:
    `root` (changed in place) gets the two parts _as_pair takes. Returns the rows of both, or None."""
    part, = root.findall("part")
    measures = part.findall("measure")
    line = pairs._lines_from_prints(measures)
    if any(list(s["staves"]) != ["upper", "lower"] for s in systems) or (max(line) + 1 if line else 0) != 2 * len(systems) \
            or not isinstance(rows, list) or len(rows) != 1 or len(rows[0]) != len(measures):
        return None
    text = lambda el: ET.tostring(el, encoding="unicode").strip() if el is not None else None
    order = lambda el: BEFORE_CLEF.index(el.tag) if el.tag in BEFORE_CLEF else len(BEFORE_CLEF)
    divisions = _divisions(part)
    force, last = {}, [{}, {}]   # what is in force in homr main's one melody, and in each of the two parts
    halves, told = [[], []], [[], []]
    for i, m in enumerate(measures):
        hand, opens = line[i] % 2, i == 0 or line[i] != line[i - 1]
        attrs = m.find("attributes")
        if opens:
            if attrs is None or list(m).index(attrs) > next((k for k, el in enumerate(m) if el.tag == "note"), len(m)):
                attrs = ET.Element("attributes")
                m.insert(0, attrs)
            for tag in ("key", "time", "clef"):   # what the lines between changed, or this part never stated
                stated = attrs.find(tag)
                if stated is None and tag in force and text(force[tag]) != text(last[hand].get(tag)):
                    attrs.append(copy.deepcopy(force[tag]))
                elif stated is not None and text(stated) == text(last[hand].get(tag)):
                    force[tag] = stated   # back to this hand's own after the other's line: not a change
                    attrs.remove(stated)
            if not halves[hand] and attrs.find("divisions") is None:
                ET.SubElement(attrs, "divisions").text = str(divisions)
            attrs[:] = sorted(attrs, key=order)
        for el in (el for a in m.findall("attributes") for el in a if el.tag in ("key", "time", "clef")):
            force[el.tag] = last[hand][el.tag] = el
        for el in m.findall("print"):
            m.remove(el)
        if opens and halves[hand]:
            m.insert(0, ET.Element("print", {"new-system": "yes"}))
        if attrs is not None and not len(attrs):
            m.remove(attrs)
        halves[hand].append(m)
        told[hand].append(rows[0][i])
    lower = ET.Element("part", {"id": "P2"})
    for one, bars in zip((part, lower), halves):
        one[:] = bars
        for n, m in enumerate(bars, 1):
            m.set("number", str(n))
    root.insert(list(root).index(part) + 1, lower)
    return told


def _level(root, rows):
    """The two one-staff parts of homr main's reading (`root`, changed in place) with as many bars on every
    line: where they count a line differently, the shorter gets empty bars at that line's end. Returns
    (rows, how many bars were put in), or (rows, 0) and nothing changed where they hold other lines."""
    parts = root.findall("part")
    measures = [p.findall("measure") for p in parts]
    lines = [pairs._lines_from_prints(m) for m in measures]
    if not all(lines) or max(lines[0]) != max(lines[1]) or not isinstance(rows, list) or \
            [len(r) for r in rows] != [len(m) for m in measures]:
        return rows, 0
    out, told, put = [[], []], [[], []], 0
    for k in range(max(lines[0]) + 1):
        mine = [[i for i, l in enumerate(line) if l == k] for line in lines]
        most = max(map(len, mine))
        for h in (0, 1):
            out[h] += [measures[h][i] for i in mine[h]] + [ET.Element("measure") for _ in range(most - len(mine[h]))]
            told[h] += [rows[h][i] for i in mine[h]] + [None] * (most - len(mine[h]))
            put += most - len(mine[h])
    for part, bars in zip(parts, out):
        part[:] = bars
        for n, m in enumerate(bars, 1):
            m.set("number", str(n))
    return told, put


def build(first_xml, joined, first_bars, main_xml, taps, metre_fit, adds_up, layout=None, quarter_tone_keys=None,
          own=None, blanks=None):
    """homr main's reading checked against the first model's and made the page's.

    first_xml: the first model's page.musicxml (joined); joined: pairs.join's record of it;
    first_bars: its conf.json bars; main_xml, taps: homr main's file and what the driver heard;
    metre_fit, adds_up: page.py's; layout: the first model's layout.json (dict) or None;
    own: our model's own rows of each staff (own_rows), for the quarter tones the comparison missed.
    blanks: the bars of each system one staff is blank in, from the picture (blank_bars.blank_bars).
    Returns dict(tree, bars, staves, layout, signsDiffer, mended) or raises Mismatch."""
    first_parts = ET.parse(first_xml).getroot().findall("part")
    tree = ET.parse(main_xml)   # the parser drops homr's position comments
    root = tree.getroot()
    parts = root.findall("part")
    groups = joined["groups"]
    rows = taps.get("parts") if isinstance(taps, dict) else None
    two_parts, keys_differ, unsure = False, set(), None
    if [len(g) for g in groups] == [2] and len(parts) == 1 and not _two_staves(parts[0]):
        split = _from_lines(root, rows, joined["systems"])
        if split is not None:
            rows, parts, unsure = split, root.findall("part"), "parts differ: [2] against [1]"
    if [len(g) for g in groups] == [2] and len(parts) == 2 and not any(map(_two_staves, parts)):
        rows, put = _level(root, rows)
        if put:
            unsure = unsure or "its parts hold different numbers of bars"
        rows, keys_differ = _as_pair(root, rows)
        parts, two_parts = root.findall("part"), True
    if [len(g) for g in groups] != [2 if _two_staves(p) else 1 for p in parts]:
        unsure = f"parts differ: {[len(g) for g in groups]} against {[2 if _two_staves(p) else 1 for p in parts]}"
        rows = _with_voices(root, rows, groups)
        if rows is None:
            raise CountsDiffer(unsure)
        parts = root.findall("part")
    if root.find(".//pitch") is None:
        raise Mismatch("no note read")
    measures = [p.findall("measure") for p in parts]
    if len({len(m) for m in measures}) != 1:
        raise Mismatch("its parts hold different numbers of bars")
    total = len(measures[0])
    if not isinstance(rows, list) or len(rows) != len(parts) or any(not isinstance(r, list) or len(r) != total for r in rows):
        raise Mismatch("probabilities not heard for every bar")
    lines = [pairs._lines_from_prints(m) for m in measures]
    if any(l != lines[0] for l in lines):
        raise Mismatch("its parts break lines at different bars")
    line = lines[0]
    systems = joined["systems"]
    if (max(line) + 1 if line else 0) != len(systems):
        raise CountsDiffer(f"systems differ: {len(systems)} against {max(line) + 1 if line else 0}")

    staff_of = joined["staffOf"]
    where = {r: (gi, w) for gi, g in enumerate(groups) for w, r in enumerate(g, 1)}   # role -> part, staff in it
    first_measures = [p.findall("measure") for p in first_parts]
    entries = joined["entries"]
    scale = {}
    for gi in range(len(groups)):
        a, b = _divisions(parts[gi]), _divisions(first_parts[gi])
        common = a * b // math.gcd(a, b)
        scale[gi] = (common // a, common // b)

    bar_info = [dict() for _ in range(total)]
    for i in keys_differ:
        bar_info[i]["keysDiffer"] = True
    mended, out_systems, differ_total = {}, [], 0
    remap = {}   # homr main's bar -> the first model's bar (layout)
    differ = {}  # (bar, role) -> signs
    unseen = {}  # (bar, role) -> our model's quarter tones the joined rows did not hold (0.7.4)
    unseen_failed = 0
    qt_jobs = []  # (part, bar, staff, role, the first model's row there): M1
    silent = []  # (part, bar, staff): a staff neither reading holds there
    header = {}  # (bar, role) -> ["clef"] / ["key"]: the two readings start the staff's line otherwise
    header_failed = 0
    record, ends = {}, {}   # (bar, role) -> _header_record; role -> the last bar of its previous line in each reading
    for k, system in enumerate(systems):
        mine = [i for i in range(total) if line[i] == k]
        mm = [i for i in mine if any(_music(m[i]) for m in measures)]
        theirs = [j for j, e in enumerate(entries) if e["system"] == k]
        vm = [j for j in theirs if any(_music(m[j]) for m in first_measures if j < len(m))]
        same = len(mm) == len(vm)
        if same:
            remap.update(zip(mm, vm))
        present = []
        for r in joined["roles"]:
            gi, w = where[r]
            has = any(_notes(measures[gi][i], w) for i in mm)
            first_has = r in system["staves"]
            if (two_parts and has and not any(n.find("pitch") is not None for i in mm for n in _notes(measures[gi][i], w))
                    and any(n.find("pitch") is not None for j in theirs if j < len(first_measures[gi])
                            for n in _notes(first_measures[gi][j], w))):
                raise Mismatch(f"a system's {r} staff read as rests")   # rests are no hand that was read
            if has:
                present.append(r)
            elif first_has and r == "lower":
                # homr main found one staff of this system: if it is in an F clef it is the lower one,
                # and its notes would sit on the upper staff
                clef = next((c for i in mine for c in measures[gi][i].findall("attributes/clef")
                             if (c.get("number") or "1") == "1"), None)
                if clef is not None and (clef.findtext("sign") or "") == "F":
                    raise Mismatch("a system's upper staff not found")
                if same and system["paired"]:
                    for i, j in zip(mm, vm):
                        mended.setdefault(gi, []).append((i, j, w, r))
                    present.append(r)
                else:
                    silent += [(gi, i, w) for i in mm]   # not mended: nothing to play, and the bars are not short
                for i in mm:
                    bar_info[i].setdefault("missing", []).append(r)
            elif first_has and len(groups[gi]) == 1 and same and system["bars"].get(r) == len(mm):
                # a song's voice homr main lost, on this line or on every one: ours, which reads single staves
                # well. The server says nothing of a voice that is `missing`, so the whole page is doubted
                mended.setdefault(gi, []).extend((i, j, w, r) for i, j in zip(mm, vm))
                present.append(r)
                unsure = unsure or f"a system's {r} staff not read"
            elif first_has:
                # homr main read a piano's left hand and not its right: as for a lower staff, the first model's
                # reading of it where the two count the same bars, else silence, and every bar of the line says
                # so (0.7.11)
                if not (len(groups[gi]) == 2 and any(_notes(measures[gi][i], 3 - w) for i in mm)):
                    raise Mismatch(f"a system's {r} staff not read")
                if same and system["paired"]:
                    mended.setdefault(gi, []).extend((i, j, w, r) for i, j in zip(mm, vm))
                    present.append(r)
                else:
                    silent += [(gi, i, w) for i in mm]
                for i in mm:
                    bar_info[i].setdefault("missing", []).append(r)
            elif r in (system.get("missing") or []) and len(groups[gi]) > 1:
                # neither reading holds this staff of the system: its bars say so, as in 0.6.0
                for i in mm:
                    bar_info[i].setdefault("missing", []).append(r)
                    silent.append((gi, i, w))
            elif len(groups[gi]) == 1 and unsure:   # a part put in by _with_voices, with no voice on this line
                silent += [(gi, i, w) for i in mm]
        if two_parts and unsure:   # a bar one of the two parts does not have (_level): silent on that staff
            held = {(i, where[r][1]) for gi, items in mended.items() for i, _j, _w, r in items} | {(i, w) for _gi, i, w in silent}
            silent += [(0, i, w) for i in mm for w in (1, 2)
                       if (i, w) not in held and not _notes(measures[0][i], w) and _notes(measures[0][i], 3 - w)]
        seen = (blanks or {}).get(k) or {}
        for r in present if seen.get("bars") == len(mm) else ():
            gi, w = where[r]
            empty, inside = seen.get(r) or [], (seen.get("unsure") or {}).get(r) or []
            for n in sorted({*empty, *inside}):
                i = mm[n]
                if (gi, i, w) in silent or any(i == x[0] and r == x[3] for x in mended.get(gi, [])):
                    continue
                heads = [x for x in _notes(measures[gi][i], w) if x.find("chord") is None and x.find("grace") is None]
                if not any(x.find("pitch") is not None for x in heads):
                    continue
                # our model read this bar and no note in it on this staff either
                none = same and gi < len(first_measures) and vm[n] < len(first_measures[gi]) and not any(
                    x.find("pitch") is not None for x in _notes(first_measures[gi][vm[n]], w))
                ledgers = ((seen.get("ledger") or {}).get(r) or {}).get(n, ()) if none else None
                if n not in empty and blank_bars.beside(measures[gi], i, w, ledgers):
                    continue   # ink beside the staff that may be the note: both read it, or a ledger line is there
                bar_info[i].setdefault("blankUnsure", []).append(staff_of[r])
                if none and n in empty and len(heads) <= BLANK_EVENTS and any(_notes(measures[gi][i], v) for v in (1, 2) if v != w):
                    bar_info[i].setdefault("blank", []).append(r)   # a note nobody printed: a rest, doubted all the same
                    _clear_staff(measures[gi][i], w)
                    silent.append((gi, i, w))
                    rows[gi][i] = {s: row for s, row in (rows[gi][i] or {}).items() if s != str(w)}
        if not same and system["paired"]:
            for i in mm:
                bar_info[i]["barCounts"] = dict(pair=len(mm), first=len(vm))
        out_systems.append(dict(kind=system["kind"], staves=present, bars={r: len(mm) for r in present},
                                paired=True, first=dict(system["bars"]),
                                **({"quiet": True} if system.get("quiet") else {})))
        # signs: the first model's rows of each staff against homr main's
        for r in present:
            gi, w = where[r]
            if any(i == x[0] and r == x[3] for x in mended.get(gi, []) for i in mm):
                continue
            # the clef and key each reading has in force where the staff's line begins: one reading's notes
            # are a third off, or lost the key's signs. A lower staff's clef is not compared: it changes often,
            # and on the pair pages read, where the two differed there, homr main's clef was the right one
            if r in system["staves"]:
                try:   # an extra: an error here leaves the line undoubted, and counted
                    kinds = _header_differs(measures[gi], mm, first_measures[gi], theirs, w, clefs=r != "lower")
                except Exception:
                    kinds, header_failed = [], header_failed + 1
                for i in mm if kinds else ():
                    header[(i, r)] = kinds
                if HEADERS:
                    try:
                        got = _header_record(measures[gi], mm, first_measures[gi], theirs, w, ends.get(r))
                        if got:
                            record[(got.pop("at"), r)] = got
                    except Exception:
                        pass
            s = staff_of[r]
            a = [next((row for row in (first_bars[j].get("staves") or []) if row and row.get("staff") == s), None)
                 for j in vm if j < len(first_bars)]
            b = [(rows[gi][i] or {}).get(str(w)) for i in mm]
            try:   # an extra: an error here leaves the bars as _signs_differ marks them
                for i, signs in _unseen_quarter_tones((own or {}).get(r) or [], k, a, mm, b).items():
                    unseen[(i, r)] = signs
            except Exception:
                unseen_failed += 1
            for n, (i, found, row) in enumerate(zip(mm, _signs_differ(a, b), b)):
                found = found + _unsure_unsigned(row)
                if found:
                    differ[(i, r)] = found
                    differ_total += 1
                    # M1: bar for bar only (a staff compared whole has no bar to write into)
                    if len(a) == len(b) and a[n] and any(x[1:] in QT_ALTER for x in found):
                        qt_jobs.append((gi, i, w, r, a[n]))
        if mm:
            for r in system["staves"]:
                ends[r] = (mm[-1], theirs[-1] if theirs else None)

    # the first model's staff where homr main read none
    grafted = {}
    for gi, items in mended.items():
        fm, ff = scale[gi]
        _scale(parts[gi], fm)
        for i, j, w, r in items:
            if _graft(measures[gi][i], first_measures[gi][j], w, ff):
                grafted[(i, r)] = j
            elif len(groups[gi]) == 1:
                silent.append((gi, i, w))
    for gi, i, w in silent:
        long = max((Fraction(max(_lengths(m[i]).values(), default=0), _divisions(p)) for m, p in zip(measures, parts)), default=0)
        long *= _divisions(parts[gi])
        _silent(measures[gi][i], w, _divisions(parts[gi]), int(long) if long == int(long) else 0)
    # our model's quarter tones into homr main's notes (M1); the bars keep `signsDiffer`
    added, m1_failed = {}, 0
    key_signs = set().union(*map(set, (quarter_tone_keys or {}).values()))
    qt_bars = {(j, row.get("staff")) for j, b in enumerate(first_bars) for row in (b.get("staves") or []) if row
               for n in row.get("notes") or [] if n.get("lift") in QT_ALTER and (n.get("p") is None or n["p"] >= QT_MIN_P)
               and f"{(n.get('pitch') or '?')[0]}{n['lift']}" not in key_signs}
    for gi, i, w, r, first_row in (qt_jobs if len(qt_bars) >= QT_PAGE_BARS else []):
        m = measures[gi][i]
        before = copy.deepcopy(m)
        try:
            got = quarter_tones_into(m, w, first_row, _key_alters(measures[gi], i), key_signs)
        except Exception:   # M1 is an extra: homr main's bar as it was, its doubts kept
            m[:] = list(before)
            m.attrib.clear()
            m.attrib.update(before.attrib)
            m1_failed += 1
            continue
        if got:
            added[(i, r)] = got
    # our model's quarter tones the comparison could not see: said, never written (M1 is done)
    told = {}
    for key, signs in unseen.items():
        gi, w = where[key[1]]
        if (gi, key[0], w) in silent or not _notes(measures[gi][key[0]], w):
            continue   # no row of that staff in that bar (as below)
        new = sorted(set(signs) - set(differ.get(key) or []))
        if new:
            differ_total += key not in differ
            differ[key] = sorted(set(differ.get(key) or []) | set(new))
            told[key] = new
    unseen_rows = 0
    for gi, g in enumerate(groups):
        _state_clefs(parts[gi], len(g), g, first_parts[gi],
                     {(i, where[r][1]) for i, r in grafted if where[r][0] == gi})
    ET.indent(tree)

    # conf.json rows
    tmp = Path(tempfile.mkstemp(suffix=".musicxml", dir=str(Path(first_xml).parent))[1])
    try:
        tree.write(tmp, encoding="UTF-8", xml_declaration=True)
        fits = {staff_of[r]: metre_fit(tmp, str(where[r][1]), where[r][0]) for r in joined["roles"]}
    finally:
        tmp.unlink(missing_ok=True)
    sizes = [len(g) for g in groups]
    off, checked = _off_metre(parts, sizes, [f[0] for f in fits[1]], line)
    if checked >= OFF_MIN_BARS and off >= OFF_SHARE * checked:
        common = _common_length(parts[0])
        again = _off_metre(parts, sizes, [common] * total, line) if common is not None else None
        if again is None or again[0] >= OFF_SHARE * again[1]:
            unsure = unsure or f"{off} of {checked} bars do not fill the time it states"
    bars = []
    for i in range(total):
        staves = []
        for r in joined["roles"]:
            gi, w = where[r]
            s = staff_of[r]
            exp, got = fits[s][i][:2]
            base = dict(staff=s, role=r)
            if (i, r) in grafted:
                old = next((row for row in (first_bars[grafted[(i, r)]].get("staves") or [])
                            if row and row.get("staff") == s), None) or {}
                row = dict(base, minProb=old.get("minProb"), minSignProb=old.get("minSignProb"), events=old.get("events"),
                           worst=old.get("worst"), length=str(got), expected=None if exp is None else str(exp),
                           notes=old.get("notes"), readBy="first", addsUp=adds_up(fits[s], i))
            elif (gi, i, w) in silent or not _notes(measures[gi][i], w):
                row = None
            else:
                tap = (rows[gi][i] or {}).get(str(w)) or {}
                row = dict(base, minProb=tap.get("min"), minSignProb=tap.get("sign"), events=tap.get("events"),
                           worst=tap.get("worst"), length=str(got), expected=None if exp is None else str(exp),
                           notes=tap.get("notes"), addsUp=adds_up(fits[s], i))
                if (i, r) in differ:
                    row["signsDiffer"] = differ[(i, r)]
                if (i, r) in header:
                    row["headerDiffers"] = header[(i, r)]
                if (i, r) in record:
                    row["header"] = record[(i, r)]
                if (i, r) in added:
                    row["quarterTonesAdded"] = added[(i, r)]
                if (i, r) in told:
                    row["quarterTonesUnseen"] = told[(i, r)]
                    unseen_rows += 1
            staves.append(row)
        top = staves[0] or {}
        exp, got, number, new_system = fits[1][i]
        bar = dict(index=i, number=number, minProb=top.get("minProb"), minSignProb=top.get("minSignProb"),
                   addsUp=adds_up(fits[1], i) if staves[0] is not None else None, events=top.get("events"),
                   worst=top.get("worst"), startsStaff=i == 0 or new_system, length=str(got),
                   expected=None if exp is None else str(exp), notes=top.get("notes"), staves=staves)
        bar.update(bar_info[i])
        bars.append(bar)

    # the key in force on each line
    keys, in_force = [], None
    first_part = measures[0]
    for k in range(len(systems)):
        for i in (i for i in range(total) if line[i] == k):
            key = first_part[i].find("attributes/key")
            if key is not None:
                in_force = key
        keys.append(_key_token(in_force))

    # the first model's boxes, for the bars of every line both read as many bars on; a line they
    # count differently has none (its bars are not the first model's), the others keep theirs
    new_layout = None
    if layout and remap and isinstance(layout.get("bars"), list):
        old = layout["bars"]
        if all(j < len(old) for j in remap.values()):
            back = {j: i for i, j in remap.items()}
            new_bars = [dict(old[remap[i]], index=i) if i in remap
                        else dict(index=i, staff=None, box=None, trust=None, left=None, right=None) for i in range(total)]
            new_staves = [dict(s, bars=sorted(back[j] for j in s.get("bars") or [] if j in back))
                          for s in layout.get("staves") or []]
            new_layout = dict(layout, bars=new_bars, staves=new_staves, aligned=True)
    return dict(tree=tree, bars=bars, keys=keys, systems=out_systems, layout=new_layout, signsDiffer=differ_total,
                headerDiffers=sum(1 for b in bars for r in b["staves"] if r and r.get("headerDiffers")),
                headerFailed=header_failed, unsure=unsure, staffOf=staff_of, groups=groups,
                mended=len(grafted), twoParts=two_parts, missing=sum(1 for b in bars if b.get("missing")),
                barCounts=sum(1 for b in bars if b.get("barCounts")), blank=sum(1 for b in bars if b.get("blank")),
                quarterTonesAdded=sum(len(v) for v in added.values()), quarterTonesFailed=m1_failed,
                quarterTonesUnseen=unseen_rows, quarterTonesUnseenFailed=unseen_failed)


# ---- homr main's reading where the two cannot be compared (0.7.11) ------------------------------------
#
# Up to 0.7.10 the page was then our model's, every bar doubted. Our model reads a piano's staves badly:
# on seven strips of the piano sets refused so, it had 6 staff bars right and homr main's answer 23,
# never fewer on any. So homr main's reading is the page's, every bar doubted as before, when
#   - its bars do not fill the time it states (build, `unsure`), or
#   - it read other parts or systems than ours (CountsDiffer), and as many systems as our staff finder
#     found or more, each of as many staves or more: nothing our model read is lost.
def own_record(main_xml):
    """homr main's reading as pairs.join's record of a page, for build() to lay over itself: its parts, its
    systems, and which staves hold a note in each. A second piano's roles carry "#<part>"."""
    parts = ET.parse(main_xml).getroot().findall("part")
    groups, staff_of = [], {}
    for p in parts:
        group = []
        for role in (("upper", "lower") if _two_staves(p) else ("voice",)):
            name = role if role not in staff_of else f"{role}#{len(groups) + 1}"
            staff_of[name] = len(staff_of) + 1
            group.append(name)
        groups.append(group)
    measures = [p.findall("measure") for p in parts]
    line = pairs._lines_from_prints(measures[0]) if measures else []
    systems = []
    for k in range(max(line) + 1 if line else 0):
        mine = [i for i, l in enumerate(line) if l == k]
        held = [r for g, ms in zip(groups, measures) for w, r in enumerate(g, 1)
                if any(_notes(ms[i], w) for i in mine if i < len(ms))]
        lost = [r for g in groups if len(g) == 2 and len(set(g) & set(held)) == 1 for r in g if r not in held]
        systems.append(dict(kind="pair" if len(staff_of) == 2 else "song", staves=held,
                            bars={r: len(mine) for r in held}, paired=True, missing=lost))
    roles = [r for g in groups for r in g]
    return dict(roles=roles, planRoles=roles, groups=groups, staffOf=staff_of,
                entries=[dict(system=k) for k in line], systems=systems, aligned=True)


def stand_alone(main_xml, taps, systems, metre_fit, adds_up):
    """homr main's reading by itself (build's result), or None when it holds no piano or less than ours.
    systems: pairs.join's systems of our reading."""
    own = own_record(main_xml)
    if not any(len(g) == 2 for g in own["groups"]) or len(own["systems"]) < len(systems) or \
            min((len(s["staves"]) for s in own["systems"]), default=0) < max((len(s["staves"]) for s in systems), default=0):
        return None
    try:
        got = build(main_xml, own, [], main_xml, taps, metre_fit, adds_up)
    except Mismatch:   # nor is it whole by itself
        return None
    plain = lambda roles: [r.partition("#")[0] for r in roles]
    for bar in got["bars"]:
        if bar.get("missing"):
            bar["missing"] = plain(bar["missing"])
        for row in bar["staves"]:
            if row:
                row.pop("header", None)   # nothing was compared
                row["role"] = plain([row["role"]])[0]
    for system in got["systems"]:
        system.pop("first", None)
        system["staves"] = plain(system["staves"])
        system["bars"] = {r.partition("#")[0]: n for r, n in system["bars"].items()}
    return got


def mark_key_doubts(bars, marks, systems):
    """A quarter-tone key our model read on too few staves to keep the page (pairs.quarter_tone_keys:
    {system number: signs}): every bar of those systems, on every staff it has a row for, lists the key's
    signs in `signsDiffer`, as a sign homr main did not read (it reads no quarter tone). The systems are
    counted by the bars' `startsStaff`; when that count is not the page's, every bar is marked. Returns
    how many staff rows gained a mark."""
    if not marks:
        return 0
    starts = [k for k, bar in enumerate(bars) if k == 0 or bar.get("startsStaff")]
    every = sorted(set().union(*map(set, marks.values())))
    added, number = 0, -1
    for k, bar in enumerate(bars):
        if k == 0 or bar.get("startsStaff"):
            number += 1
        signs = every if len(starts) != systems else marks.get(number)
        if not signs:
            continue
        for row in bar.get("staves") or []:
            if row:
                row["signsDiffer"] = sorted(set(row.get("signsDiffer") or []) | set(signs))
                added += 1
    return added


def _grey(image):
    if image.ndim == 2:
        return image
    import cv2
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _quiet_piano(plan, joined):
    """A page of piano pairs whose every lower staff our model read as holding no note (pairs.join
    then writes it as a melody, its upper staves alone). Up to 0.7.2 such a page skipped homr main
    and said nothing: a left hand our model lost went quietly, and a printed empty left hand (the
    right hand in two voices over it) was read by our model alone, wrong and not doubted (OLiMPiC
    6482032-p21-s3, v8b). homr main now reads it as any page of pairs (0.7.3): what it reads on the
    lower staves is the page's, and a page it fails on stays our model's, every bar doubted. Not a
    song's piano, not two instruments, not a page of single staves with a pair among them."""
    return (plan.get("pairPage", True) and "voice" not in plan["roles"] and not plan.get("twoParts")
            and any(s.get("kind") == "pair" and s.get("quiet") for s in joined["systems"]))


def _with_lower(joined):
    """pairs.join's record of a quiet piano page with its lower staff given back: one part of two
    staves, as homr main writes it (the systems still say our model read no lower staff)."""
    return dict(joined, roles=["upper", "lower"], groups=[["upper", "lower"]], staffOf={"upper": 1, "lower": 2})


def _failed(doc, joined, xml_path, why, plan=None):
    """The page stays the first model's: every bar of it doubted (the server's pair_model_failed), and
    its quarter tones, too few to keep it off homr main, held back as on a page homr main reads
    (hold_back_quarter_tones), its quarter-tone key too; that key's signs go on its systems' bars
    (mark_key_doubts), as on a page homr main reads."""
    st = doc["staves"]
    st["pairModel"], st["signsDiffer"] = FAILED, 0
    st["pairFailure"] = why
    plan = plan or {}
    if plan.get("quarterToneKeys"):
        mark_key_doubts(doc["bars"], plan["quarterToneKeys"], len(plan.get("systems") or []))
    try:
        held, keys = hold_back_quarter_tones(xml_path, joined, doc["bars"])
        if keys:
            st["quarterToneKeysHeld"] = keys
    except Exception as e:   # the page as the first model wrote it, its quarter tones doubted
        held = 0
        st["quarterTonesHeldFailed"] = type(e).__name__
        for bar in doc["bars"]:
            for row in bar.get("staves") or []:
                signs = {f"{(n.get('pitch') or '?')[0]}{n.get('lift')}" for n in (row or {}).get("notes") or []
                         if n.get("lift") in QT_ALTER}
                if signs:
                    row["signsDiffer"] = sorted(set(row.get("signsDiffer") or []) | signs)
    if held:
        st["quarterTonesHeld"] = held
    return doc


def route(P, reader, image, out, xml_name, layout_name, doc, metre_fit=None, adds_up=None):
    """After the first model read a page (doc: its conf.json): leave it, or make homr main's reading
    the page's. Returns doc."""
    joined = P.JOINED[0] if P.JOINED else None
    plan = P.PLAN[-1] if P.PLAN else None
    if not joined or not plan or not pairs.pair_staves(plan):
        return doc
    st = doc["staves"]
    if plan.get("quarterTones"):
        st["pairModel"], st["signsDiffer"] = "first: quarter tones", 0
        return doc
    if plan.get("twoParts"):
        st["pairModel"], st["signsDiffer"] = "first: two instruments", 0
        return doc
    quiet_piano = False
    if not any(len(g) == 2 for g in joined["groups"]):
        if not _quiet_piano(plan, joined):
            return doc   # no lower staff holds a note: a melody, read as one
        joined, quiet_piano = _with_lower(joined), True
    out = Path(out)
    work = Path(tempfile.mkdtemp(prefix=".reader-main-", dir=out))
    try:
        try:
            main_xml, taps = reader.read(image, work)
            try:
                layout = json.loads((out / layout_name).read_text())
            except (OSError, ValueError):
                layout = None
            try:   # an extra (0.7.4): without it the page is read as by 0.7.3
                own = own_rows(getattr(P, "PART_ROWS", None), joined.get("planRoles") or plan.get("roles"),
                               plan.get("lines"))
            except Exception:
                own = None
            try:   # an extra (0.7.11): the bars one staff is printed blank in
                blanks = blank_bars.blank_bars(_grey(P.PAGE_IMAGE[0]), plan)
            except Exception:
                blanks = None
            alone = None
            try:
                got = build(out / xml_name, joined, doc["bars"], main_xml, taps,
                            metre_fit or P.metre_fit, adds_up or P.adds_up, layout, plan.get("quarterToneKeys"), own, blanks)
            except CountsDiffer as e:
                got = stand_alone(main_xml, taps, joined["systems"], metre_fit or P.metre_fit, adds_up or P.adds_up)
                if got is None:
                    raise
                alone = got["unsure"] = str(e)
        except (MainFailed, Mismatch) as e:
            return _failed(doc, joined, out / xml_name, " ".join(str(e).split())[:200], plan)
        except Exception as e:   # never lose a page the first model read
            return _failed(doc, joined, out / xml_name, f"{type(e).__name__}", plan)
        times = _times(taps)
        invented = bool(times and times["invented"]) and _drop_first_time(got["tree"])
        tmp = out / (xml_name + ".tmp")
        got["tree"].write(tmp, encoding="UTF-8", xml_declaration=True)
        tmp.replace(out / xml_name)
        if got["layout"] is not None:
            tmp = out / (layout_name + ".tmp")
            tmp.write_text(json.dumps(got["layout"]))
            tmp.replace(out / layout_name)
        else:
            (out / layout_name).unlink(missing_ok=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    got["signsDiffer"] += mark_key_doubts(got["bars"], plan.get("quarterToneKeys"), len(plan["systems"]))
    doc["bars"] = got["bars"]
    doc["measures"] = len(got["bars"])
    doc["aligned"] = True
    doc["segments"] = len(got["bars"])
    try:
        doc["signatures"] = signatures(out / xml_name, times)
    except Exception:
        doc["signatures"] = None
    st["keys"] = got["keys"]
    st["byStaff"] = {str(s): list(got["keys"]) for s in sorted(joined["staffOf"].values())}
    if alone:   # homr main's own parts: ours are others
        st["byStaff"] = {str(s): list(got["keys"]) for s in sorted(got["staffOf"].values())}
        st["parts"] = [dict(part=f"P{i}", staves=[got["staffOf"][r] for r in g], roles=[r.partition("#")[0] for r in g])
                       for i, g in enumerate(got["groups"], 1)]
        st["pairAlone"] = True
    elif quiet_piano:   # homr main's part: the piano's two staves, the lower as homr main read it
        st["parts"] = [dict(part="P1", staves=[1, 2], roles=["upper", "lower"])]
        st["quietPiano"] = True
    st["firstSystems"] = st.get("systems")
    st["systems"] = got["systems"]
    st["unpaired"] = 0
    st["pairModel"] = "pair"
    st["pairReader"] = "homr main"
    if got["unsure"]:   # homr main's reading, but no bar of it is trusted: the doubt a refused page had
        st["pairModel"], st["pairFailure"] = FAILED, got["unsure"]
    if got["twoParts"]:   # homr main wrote the pair as two parts of one staff (_as_pair)
        st["pairFromTwoParts"] = True
    if invented:   # the page begins with no time signature: homr main's guess from the bars is not stated
        st["timeNotRead"] = True
    st["signsDiffer"] = got["signsDiffer"]
    st["mended"] = got["mended"]
    st["missing"] = got["missing"]
    st["barCounts"] = got["barCounts"]
    if got["blank"]:
        st["blank"] = got["blank"]
    st["quarterTonesAdded"] = got["quarterTonesAdded"]
    if got["quarterTonesFailed"]:
        st["quarterTonesFailed"] = got["quarterTonesFailed"]
    if got["quarterTonesUnseen"]:
        st["quarterTonesUnseen"] = got["quarterTonesUnseen"]
    if got["quarterTonesUnseenFailed"]:
        st["quarterTonesUnseenFailed"] = got["quarterTonesUnseenFailed"]
    if got["headerDiffers"]:
        st["headerDiffers"] = got["headerDiffers"]
    if got["headerFailed"]:
        st["headerFailed"] = got["headerFailed"]
    return doc


def _times(taps):
    """What the driver heard of the first part's time signatures (homr_main_driver.time_rows), or None."""
    rows = taps.get("times") if isinstance(taps, dict) else None
    row = rows[0] if isinstance(rows, list) and rows else None
    return row if isinstance(row, dict) and isinstance(row.get("read"), list) else None


def _drop_first_time(tree):
    """Remove the <time> of every part's first measure: homr main's writer made it up from the bars' lengths,
    the page prints none there (a page that continues a piece, or a signature that was not read)."""
    dropped = False
    for part in tree.getroot().findall("part"):
        first = part.find("measure")
        for attributes in first.findall("attributes") if first is not None else ():
            for time in attributes.findall("time"):
                attributes.remove(time)
                dropped = True
            if len(attributes) == 0:
                first.remove(attributes)
    return dropped


SURE_FIGURES = 0.9   # signature_figures.SURE: both figures read by the number model


def signatures(xml_path, times=None):
    """conf.json "signatures" of a page homr main read: every time signature its file states on part
    1, with the bar it opens and the line it is on. `times` (`_times`) gives each the decoder's probability
    and "figures" (signature_figures.py) as homr main's number model read them, once, at the place the decoder
    gives: null where it read none and the writer filled in the upper figure. One reading is never `sure` by
    itself: `reads` counts the signatures of the page (the other hand's, a later line's) that read the same two
    figures surely, and two are needed. Without `times` neither is known."""
    measures = ET.parse(xml_path).getroot().find("part").findall("measure")
    line = pairs._lines_from_prints(measures)
    heard = {r["bar"]: r for r in (times or {}).get("read", ())}
    surely = [(r["upper"], r["lower"]) for r in (times or {}).get("read", ())
              if r["upper"] and r["p"] is not None and r["p"] >= SURE_FIGURES and r["seen"] == r["lower"]]
    out = []
    for i, m in enumerate(measures):
        t = m.find("attributes/time")
        if t is None:
            continue
        row = dict(bar=i, staff=line[i] + 1, lowerFigure=t.findtext("beat-type"), prob=None,
                   startsStaff=line.index(line[i]) == i, atBarStart=True, inFile=True)
        read = heard.get(i)
        if times is not None:
            row["figures"] = None
        if read is not None:
            row["prob"] = read["prob"] if read["seen"] == read["lower"] else None
            if read["upper"] and read["p"] is not None and (t.findtext("beats"), t.findtext("beat-type")) == (read["upper"], read["lower"]):
                same = surely.count((read["upper"], read["lower"]))
                row["figures"] = dict(beats=int(read["upper"]), beatType=int(read["lower"]), p=read["p"], reads=max(1, same),
                                      sure=same >= 2 and read["p"] >= SURE_FIGURES and read["seen"] == read["lower"])
        out.append(row)
    return out
