"""A page of braced pairs read by homr `main` in a second process (--pair-homr, 0.7.0).

The first model (ours, with homr 0.7.0 in this process) reads every page as before. A page it reads as
two-staff systems (pairs.py), with no quarter tone on any staff and not two instruments, is then also
given, whole, to an unedited homr `main` tree with homr's own weights (homr_main_driver.py), which
reads a braced pair as one image and writes one part with two staves itself. Its reading is what
page.musicxml then holds; the first model's reading stays the yardstick and the fallback:

  route()   decides, asks homr main, and rewrites page.musicxml, layout.json and the conf.json rows
  build()   compares the two readings system by system, and refuses (Mismatch) what cannot be checked

Nothing short is delivered quietly:
  - homr main fails, takes too long, reads no note, writes other parts or staves than the first model
    found, or another number of systems: the page stays the first model's, every bar of its pairs
    doubted (conf.json staves.pairModel "first: pair model failed", staves.pairFailure says why);
  - homr main read no lower staff in a system where the first model read one (homr's staff finder
    lost it): the first model's reading of that staff is put into those bars when both read as many
    bars there, and the bars say so (`missing` names the staff, its row has readBy "first"); when the
    bar counts differ the staff stays empty and the bars say `missing`;
  - the two readings hold different numbers of bars in a system: its bars say `barCounts`. This is
    for the record, not a doubt (the first model miscounts dense piano bars);
  - a sign the first model read on a staff in a bar and homr main did not: `signsDiffer`, as in 0.6.0;
    a note homr main was not sure has no sign is listed there too, as "<letter>?".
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
from pathlib import Path

from . import pairs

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


def _signed(notes):
    return {(n["pitch"][0], n["lift"]) for n in notes or [] if n.get("lift") in pairs.SIGNS and n.get("pitch")}


def _signs_differ(first_rows, main_rows):
    """Per bar, the signs the first model read on a staff and homr main did not (pairs.sign_check, on
    conf rows): the two lists hold one row per bar of a system's staff; when they are not as long,
    the whole staff is compared and every bar gets the difference."""
    if len(first_rows) == len(main_rows):
        out = []
        for a, b in zip(first_rows, main_rows):
            missing = _signed((a or {}).get("notes")) - _signed((b or {}).get("notes"))
            out.append(sorted(f"{step}{lift}" for step, lift in missing))
        return out
    union = lambda rows: set().union(*[_signed((r or {}).get("notes")) for r in rows]) if rows else set()
    missing = sorted(f"{step}{lift}" for step, lift in union(first_rows) - union(main_rows))
    return [list(missing) for _ in main_rows]


UNSIGNED_FLOOR = 0.9


def _unsure_unsigned(row):
    """The notes of a homr main row it gave no sign, with less than UNSIGNED_FLOOR for "no sign", as
    "<letter>?": a sign may be there that homr main does not know (a half-flat, a half-sharp). They
    go with `signsDiffer`."""
    return sorted({f"{n['pitch'][0]}?" for n in (row or {}).get("notes") or []
                   if n.get("lift") == "_" and n.get("pitch") and (n.get("p") or 0) < UNSIGNED_FLOOR})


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


def build(first_xml, joined, first_bars, main_xml, taps, metre_fit, adds_up, layout=None):
    """homr main's reading checked against the first model's and made the page's.

    first_xml: the first model's page.musicxml (joined); joined: pairs.join's record of it;
    first_bars: its conf.json bars; main_xml, taps: homr main's file and what the driver heard;
    metre_fit, adds_up: page.py's; layout: the first model's layout.json (dict) or None.
    Returns dict(tree, bars, staves, layout, signsDiffer, mended) or raises Mismatch."""
    first_parts = ET.parse(first_xml).getroot().findall("part")
    tree = ET.parse(main_xml)   # the parser drops homr's position comments
    root = tree.getroot()
    parts = root.findall("part")
    groups = joined["groups"]
    if [len(g) for g in groups] != [2 if _two_staves(p) else 1 for p in parts]:
        raise Mismatch(f"parts differ: {[len(g) for g in groups]} against {[2 if _two_staves(p) else 1 for p in parts]}")
    if root.find(".//pitch") is None:
        raise Mismatch("no note read")
    measures = [p.findall("measure") for p in parts]
    if len({len(m) for m in measures}) != 1:
        raise Mismatch("its parts hold different numbers of bars")
    total = len(measures[0])
    rows = taps.get("parts") if isinstance(taps, dict) else None
    if not isinstance(rows, list) or len(rows) != len(parts) or any(not isinstance(r, list) or len(r) != total for r in rows):
        raise Mismatch("probabilities not heard for every bar")
    lines = [pairs._lines_from_prints(m) for m in measures]
    if any(l != lines[0] for l in lines):
        raise Mismatch("its parts break lines at different bars")
    line = lines[0]
    systems = joined["systems"]
    if (max(line) + 1 if line else 0) != len(systems):
        raise Mismatch(f"systems differ: {len(systems)} against {max(line) + 1 if line else 0}")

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
    mended, out_systems, differ_total = {}, [], 0
    remap = {}   # homr main's bar -> the first model's bar (layout)
    whole = True
    differ = {}  # (bar, role) -> signs
    for k, system in enumerate(systems):
        mine = [i for i in range(total) if line[i] == k]
        mm = [i for i in mine if any(_music(m[i]) for m in measures)]
        theirs = [j for j, e in enumerate(entries) if e["system"] == k]
        vm = [j for j in theirs if any(_music(m[j]) for m in first_measures if j < len(m))]
        same = len(mm) == len(vm)
        if same:
            remap.update(zip(mm, vm))
        else:
            whole = False
        present = []
        for r in joined["roles"]:
            gi, w = where[r]
            has = any(_notes(measures[gi][i], w) for i in mm)
            first_has = r in system["staves"]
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
                for i in mm:
                    bar_info[i].setdefault("missing", []).append(r)
            elif first_has:
                raise Mismatch(f"a system's {r} staff not read")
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
            s = staff_of[r]
            a = [next((row for row in (first_bars[j].get("staves") or []) if row and row.get("staff") == s), None)
                 for j in vm if j < len(first_bars)]
            b = [(rows[gi][i] or {}).get(str(w)) for i in mm]
            for i, found, row in zip(mm, _signs_differ(a, b), b):
                found = found + _unsure_unsigned(row)
                if found:
                    differ[(i, r)] = found
                    differ_total += 1

    # the first model's staff where homr main read none
    grafted = {}
    for gi, items in mended.items():
        fm, ff = scale[gi]
        _scale(parts[gi], fm)
        for i, j, w, r in items:
            if _graft(measures[gi][i], first_measures[gi][j], w, ff):
                grafted[(i, r)] = j
    ET.indent(tree)

    # conf.json rows
    tmp = Path(tempfile.mkstemp(suffix=".musicxml", dir=str(Path(first_xml).parent))[1])
    try:
        tree.write(tmp, encoding="UTF-8", xml_declaration=True)
        fits = {staff_of[r]: metre_fit(tmp, str(where[r][1]), where[r][0]) for r in joined["roles"]}
    finally:
        tmp.unlink(missing_ok=True)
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
            elif not _notes(measures[gi][i], w):
                row = None
            else:
                tap = (rows[gi][i] or {}).get(str(w)) or {}
                row = dict(base, minProb=tap.get("min"), minSignProb=tap.get("sign"), events=tap.get("events"),
                           worst=tap.get("worst"), length=str(got), expected=None if exp is None else str(exp),
                           notes=tap.get("notes"), addsUp=adds_up(fits[s], i))
                if (i, r) in differ:
                    row["signsDiffer"] = differ[(i, r)]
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

    new_layout = None
    if layout and whole and isinstance(layout.get("bars"), list):
        old = layout["bars"]
        if all(j < len(old) for j in remap.values()):
            back = {j: i for i, j in remap.items()}
            new_bars = [dict(old[remap[i]], index=i) if i in remap
                        else dict(index=i, staff=None, box=None, trust=None, left=None, right=None) for i in range(total)]
            new_staves = [dict(s, bars=sorted(back[j] for j in s.get("bars") or [] if j in back))
                          for s in layout.get("staves") or []]
            new_layout = dict(layout, bars=new_bars, staves=new_staves, aligned=True)
    return dict(tree=tree, bars=bars, keys=keys, systems=out_systems, layout=new_layout, signsDiffer=differ_total,
                mended=len(grafted), missing=sum(1 for b in bars if b.get("missing")),
                barCounts=sum(1 for b in bars if b.get("barCounts")))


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
    if not any(len(g) == 2 for g in joined["groups"]):
        return doc   # no lower staff holds a note: a melody, read as one
    out = Path(out)
    work = Path(tempfile.mkdtemp(prefix=".reader-main-", dir=out))
    try:
        try:
            main_xml, taps = reader.read(image, work)
            try:
                layout = json.loads((out / layout_name).read_text())
            except (OSError, ValueError):
                layout = None
            got = build(out / xml_name, joined, doc["bars"], main_xml, taps,
                        metre_fit or P.metre_fit, adds_up or P.adds_up, layout)
        except (MainFailed, Mismatch) as e:
            st["pairModel"], st["signsDiffer"] = FAILED, 0
            st["pairFailure"] = " ".join(str(e).split())[:200]
            return doc
        except Exception as e:   # never lose a page the first model read
            st["pairModel"], st["signsDiffer"] = FAILED, 0
            st["pairFailure"] = f"{type(e).__name__}"
            return doc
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
    doc["bars"] = got["bars"]
    doc["measures"] = len(got["bars"])
    doc["aligned"] = True
    doc["segments"] = len(got["bars"])
    try:
        doc["signatures"] = signatures(out / xml_name)
    except Exception:
        doc["signatures"] = None
    st["keys"] = got["keys"]
    st["byStaff"] = {str(s): list(got["keys"]) for s in sorted(joined["staffOf"].values())}
    st["firstSystems"] = st.get("systems")
    st["systems"] = got["systems"]
    st["unpaired"] = 0
    st["pairModel"] = "pair"
    st["pairReader"] = "homr main"
    st["signsDiffer"] = got["signsDiffer"]
    st["mended"] = got["mended"]
    st["missing"] = got["missing"]
    st["barCounts"] = got["barCounts"]
    return doc


def signatures(xml_path):
    """conf.json "signatures" of a page homr main read: every time signature its file states on part
    1, with the bar it opens and the line it is on. homr main states what it wrote, so there is no
    probability and every one is in the file."""
    measures = ET.parse(xml_path).getroot().find("part").findall("measure")
    line = pairs._lines_from_prints(measures)
    out = []
    for i, m in enumerate(measures):
        t = m.find("attributes/time")
        if t is None:
            continue
        out.append(dict(bar=i, staff=line[i] + 1, lowerFigure=t.findtext("beat-type"), prob=None,
                        startsStaff=line.index(line[i]) == i, atBarStart=True, inFile=True))
    return out
