#!/usr/bin/env python3
"""A second process that runs homr `main`, unedited, on one page at a time.

    python -I homr_main_driver.py TREE THREADS

TREE holds homr's `homr/` package at its `main` commit (NOTICE names it) with homr's own model files
beside the code. nawtara-reader's own process holds homr 0.7.0, and two packages named `homr` cannot
be loaded together: that is why this is a process of its own (nawtara_reader/main_pairs.py starts
it and talks to it).

One request per line on stdin, {"image": PATH, "out": DIR}; one answer per line on stdout,
{"ok": true, "seconds": s} or {"ok": false, "error": "..."}. For a page it reads, DIR gets
  main.musicxml   what homr's own command line wrote for the image, byte for byte
  taps.json       what this driver heard on the way (below)

What this driver does to homr, and only this (homr's files are not edited; NOTICE lists it):
  - `rapidocr`, `requests` and `pypdfium2` are not installed: stand-ins take their place, so no
    title is read (homr's own --no-title is given too), nothing is downloaded, no PDF is opened;
  - every onnxruntime session gets THREADS threads, and so do OpenCV and the BLAS thread variables;
  - homr's log, which prints the reading, goes to stderr (the caller drops it unless --verbose);
  - it listens. The decoder session is wrapped to keep, for each step, the softmax of the rhythm,
    pitch and lift outputs homr takes the arg max of; `PartBuilder.note` and the builder's other
    handlers are wrapped to remember which symbol became which note and measure; `write_part` is
    wrapped to list, per measure and staff, the lowest of those probabilities, and which time
    signatures were read (`time_rows`); the number model's probabilities are kept for those. Every value is
    handed on unchanged: main.musicxml is what homr alone writes.
"""
import json
import math
import os
import sys
import time
import types
from pathlib import Path

SIGNS = frozenset(("#", "##", "N", "b", "bb"))   # lift classes that are an accidental sign
LIFT_FLOOR = 0.005
# A note homr main gave no sign, with less than this for "no sign", counts in the bar's lowest sign
# probability too: a sign may be there (a half-flat or half-sharp, which homr main does not know).
UNSIGNED_FLOOR = 0.9


def stand_ins():
    def stub(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    class NoText:   # an OCR result with no text
        txts = None
        boxes = ()
        scores = ()

        def __bool__(self):
            return False

    class NoOCR:
        def __init__(self, *a, **k):
            pass

        def __call__(self, *a, **k):
            return NoText()

    class Blocked(Exception):
        pass

    def blocked(*a, **k):
        raise Blocked("nawtara-reader: network use is blocked")

    r = stub("rapidocr", RapidOCR=NoOCR)
    u = stub("rapidocr.utils")
    o = stub("rapidocr.utils.output", RapidOCROutput=NoText)
    r.utils, u.output = u, o
    stub("requests", get=blocked, exceptions=types.SimpleNamespace(RequestException=Blocked))
    stub("pypdfium2")


def softmax(v):
    import numpy as np
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    if v.size and abs(float(v.sum()) - 1.0) < 1e-3 and float(v.min()) >= 0:
        return v   # already probabilities
    e = np.exp(v - v.max())
    return e / e.sum()


class Heard:
    """What the taps keep of the page being read."""

    def __init__(self):
        self.steps = []      # the decoder steps of the staff being read
        self.notes = {}      # id(model note) -> (note, symbol)
        self.others = {}     # id(model measure) -> (measure, [symbols that are no note])
        self.parts = []      # per part written: per measure, per staff, the row
        self.times = []      # per part written: the time signatures read, and whether the first was not (time_rows)
        self.numbers = []    # the number model's readings of the staff being read, call by call
        self.staves = 0      # staff images read

    def reset(self):
        self.steps.clear()
        self.notes.clear()
        self.others.clear()
        self.parts.clear()
        self.times.clear()
        self.numbers.clear()
        self.staves = 0


class Net:
    """homr's decoder session, listening to each step's outputs."""

    def __init__(self, session, heard, lifts):
        self._session, self._heard, self._lifts = session, heard, lifts

    def run_with_iobinding(self, iobinding, *a, **k):
        out = self._session.run_with_iobinding(iobinding, *a, **k)
        try:
            outs = iobinding.get_outputs()
            r, p, l = (softmax(outs[i].numpy()[0, -1]) for i in range(3))
            dist = {self._lifts.get(i, str(i)): round(float(v), 4) for i, v in enumerate(l) if v >= LIFT_FLOOR}
            self._heard.steps.append((float(r.max()), float(p.max()), float(l.max()), dist))
        except Exception:
            self._heard.steps.append(None)
        return out

    def __getattr__(self, name):
        return getattr(self._session, name)


def install(heard):
    """The taps. Returns homr.main."""
    import homr.main as M
    import homr.music_xml.builder as B
    import homr.music_xml_generator as G
    import homr.number_recognition as N
    import homr.transformer.decoder_inference as D

    _init = D.ScoreDecoder.__init__

    def init(self, *a, **k):
        _init(self, *a, **k)
        self.net = Net(self.net, heard, dict(self.inv_lift_vocab))
    D.ScoreDecoder.__init__ = init

    _generate = D.ScoreDecoder.generate

    def generate(self, *a, **k):
        heard.steps.clear()
        symbols = _generate(self, *a, **k)
        heard.staves += 1
        for s, row in zip(symbols, heard.steps):
            if row is not None:
                s.nw = row
        return symbols
    D.ScoreDecoder.generate = generate

    _note = B.PartBuilder.note

    def note(self, symbol, *a, **k):
        made = _note(self, symbol, *a, **k)
        heard.notes[id(made)] = (made, symbol)
        return made
    B.PartBuilder.note = note

    _builder = B.PartBuilder.__init__

    def builder(self, *a, **k):
        _builder(self, *a, **k)

        def listen(kind, handler):
            def run(group, index):
                target = self.measure
                if kind == "barline" and not target.has_notes() and self.part.measures:
                    target = self.part.measures[-1]   # the sign closes the bar before (builder.on_barline)
                heard.others.setdefault(id(target), (target, []))[1].extend(group.symbols)
                return handler(group, index)
            return run
        for kind, handler in list(self.handlers.items()):
            if kind not in ("notes", "unsupported"):
                self.handlers[kind] = listen(kind, handler)
    B.PartBuilder.__init__ = builder

    _numbers, _read = N.read_numbers, N.NumberReader.read

    def read(self, crops):
        out = _read(self, crops)
        heard.numbers.append(out)
        return out
    N.NumberReader.read = read

    def read_numbers(gray, symbols, staff):
        heard.numbers.clear()
        times = [(s, s.rhythm.split("/")[1]) for s in symbols
                 if s.rhythm.startswith("timeSignature/") and N._symbol_x(s) is not None]
        out = _numbers(gray, symbols, staff)
        if heard.numbers and len(heard.numbers[0]) == len(times):   # the signatures are its first call
            for (s, lower), reading in zip(times, heard.numbers[0]):
                s.figures = (round(float(reading.probability_time_signature), 4), lower)
        return out
    for module in (N, *(m for name, m in sys.modules.items() if name.startswith("homr."))):
        if getattr(module, "read_numbers", None) is _numbers:
            module.read_numbers = read_numbers

    _write = G.write_part

    def write_part(part):
        try:
            heard.times.append(time_rows(part, heard))
        except Exception:
            heard.times.append(None)
        try:
            heard.parts.append([measure_rows(m, heard) for m in part.measures])
        except Exception:
            heard.parts.append(None)
        return _write(part)
    G.write_part = write_part
    return M


def time_rows(part, heard):
    """{"invented": the first measure states a time homr read nowhere (its builder writes one from the
    measures' lengths when the page begins with none), "read": [{"bar", "prob": the decoder's, "upper",
    "lower", "p": both figures as its number model read them, "seen": the lower figure the decoder read
    by itself}]}. "upper" is None where the number model read none: the builder filled it in."""
    import homr.music_xml.model as m
    read = []
    for bar, measure in enumerate(part.measures):
        for s in (heard.others.get(id(measure)) or (None, []))[1]:
            if not s.rhythm.startswith("timeSignature"):
                continue
            upper, lower = s.rhythm[len("timeSignature"):].split("/")
            prob = conf_of(s)
            p, seen = getattr(s, "figures", (None, lower))
            read.append(dict(bar=bar, prob=None if prob is None else round(prob, 4), upper=upper or None,
                             lower=lower, p=p, seen=seen))
    first = part.measures[0] if part.measures else None
    stated = first is not None and any(isinstance(item, m.Time) for item in first.items)
    return dict(invented=stated and not any(r["bar"] == 0 for r in read), read=read)


def conf_of(symbol):
    row = getattr(symbol, "nw", None)
    if row is None:
        return None
    r, p, l, _dist = row
    return min(r, p, l) if symbol.rhythm.startswith("note") else r


def measure_rows(measure, heard):
    """{"1": row, "2": row} of one measure: per staff, what conf.json says of a bar (page.py
    build_measures): the lowest probability of its symbols, of its accidental signs, its events,
    its notes with their lift and the lift's distribution. A staff with no note or rest of the
    model in the measure has no row. `sign` also counts a note with no sign that the model was not
    sure has none (UNSIGNED_FLOOR)."""
    by_staff = {}
    for n in measure.notes():
        kept = heard.notes.get(id(n))
        if kept is None:
            continue
        by_staff.setdefault(n.staff, []).append(kept[1])
    shared = []   # bar lines, keys, time signatures: both staves; a clef: its staff
    for s in (heard.others.get(id(measure)) or (None, []))[1]:
        staff = 2 if (getattr(s, "position", "") or "").startswith("lower") else 1 if s.rhythm.startswith("clef") else None
        shared.append((staff, s))
    out = {}
    for staff, symbols in by_staff.items():
        every = symbols + [s for st, s in shared if st in (None, staff)]
        known = [(c, s) for c, s in ((conf_of(s), s) for s in every) if c is not None]
        signs = [s.nw[2] for s in symbols if s.rhythm.startswith("note") and getattr(s, "nw", None)
                 and (s.lift in SIGNS or s.nw[2] < UNSIGNED_FLOOR)]
        worst = min(known, key=lambda t: t[0])[1] if known else None
        notes = []
        for s in symbols:
            if not s.rhythm.startswith("note"):
                continue
            dist = (getattr(s, "nw", None) or (0, 0, 0, {}))[3]
            notes.append(dict(pitch=s.pitch, lift=s.lift, p=round(dist.get(s.lift, 0.0), 4),
                              alts={k: v for k, v in sorted(dist.items(), key=lambda kv: -kv[1]) if k != s.lift}))
        out[str(staff)] = dict(
            min=round(min(c for c, _ in known), 4) if known else None,
            sign=round(min(signs), 4) if signs else None,
            logp=round(sum(-math.log(max(c, 1e-9)) for c, _ in known), 4),
            low=sum(1 for c, _ in known if c < 0.9), n=len(known), unknown=len(every) - len(known),
            events=len(symbols),
            worst=f"{worst.rhythm} {worst.pitch} {worst.lift}" if worst is not None else "",
            notes=notes)
    return out


def read(M, heard, image, out):
    """homr's own command line on one image. Returns the error, or None."""
    heard.reset()
    image, out = Path(image), Path(out)
    link = out / ("main" + image.suffix.lower())
    link.unlink(missing_ok=True)
    try:
        link.symlink_to(image.resolve())
    except OSError:
        import shutil
        shutil.copyfile(image, link)
    xml = out / "main.musicxml"
    xml.unlink(missing_ok=True)
    argv = sys.argv
    sys.argv = ["homr", "--no-title", "--gpu", "no", str(link)]
    try:
        M.main()
    except SystemExit as e:
        if e.code not in (None, 0):
            return f"homr main stopped with exit code {e.code}"
    except Exception as e:   # homr's own main() catches its errors; this is ours
        return f"{type(e).__name__}: {e}"
    finally:
        sys.argv = argv
        link.unlink(missing_ok=True)
        for extra in out.glob("main_*"):   # homr's teaser image of the page
            extra.unlink(missing_ok=True)
    if "torch" in sys.modules:
        return "PyTorch was imported"
    if not xml.is_file():
        return "homr main wrote no MusicXML"
    (out / "taps.json").write_text(json.dumps(dict(parts=heard.parts, times=heard.times, staves=heard.staves)))
    return None


def main():
    tree, threads = sys.argv[1], int(sys.argv[2])
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = str(threads)
    sys.dont_write_bytecode = True
    answer = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)   # whatever homr prints goes with its log
    stand_ins()
    import cv2
    import onnxruntime as ort
    cv2.setNumThreads(threads)
    _session = ort.InferenceSession

    class Session(_session):
        def __init__(self, path, sess_options=None, *a, **k):
            so = sess_options or ort.SessionOptions()
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = 1
            super().__init__(path, so, *a, **k)
    ort.InferenceSession = Session
    sys.path.insert(0, tree)
    heard = Heard()
    try:
        M = install(heard)
    except Exception as e:
        answer.write(json.dumps(dict(ok=False, error=f"homr main not loaded: {type(e).__name__}: {e}")) + "\n")
        answer.flush()
        return 2
    answer.write(json.dumps(dict(ok=True, ready=True)) + "\n")
    answer.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        t0 = time.perf_counter()
        try:
            request = json.loads(line)
            error = read(M, heard, request["image"], request["out"])
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        reply = dict(ok=error is None, seconds=round(time.perf_counter() - t0, 2))
        if error:
            reply["error"] = " ".join(str(error).split())[:300]
        answer.write(json.dumps(reply) + "\n")
        answer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
