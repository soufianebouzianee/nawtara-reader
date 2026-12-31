"""One page image -> MusicXML + per-bar confidence, with homr's page pipeline and our ONNX model.

The runtime changes to homr are listed in NOTICE. The staff model is swapped for the ONNX loop of
onnx_loop.py. homr's sources (vendor/homr) are not edited: every change is made here, at import time.

  - vocabulary: lifts qb and q#, rhythm token keySign (must be patched before homr.transformer.configs)
  - Staff2Score.predict -> our encoder/decoder through onnxruntime, empty-context loop
  - LIFT_TO_ALTER gains qb -0.5 and q# +0.5; a grace note in a tuplet value gets a note type (0.7.3)
  - a run of keySign symbols becomes one key with <key-step>/<key-alter>
  - where homr's cutter joins a braced pair of staves, the model is given each staff alone, and
    the two readings are written as one part with two staves (pairs.py, 0.6.0; before, the upper
    staff alone); a page of pairs where homr missed one pair is completed by spacing (split_systems)
  - per measure of part 1: the lowest probability of the tokens the model chose, and the lowest
    accidental-branch probability among the notes that carry a sign
  - title OCR off (rapidocr is not installed), every download raises, no teaser image is written
  - homr's segmentation session is opened once and kept, so a run of several pages loads it once
  - every time-signature token the model read on part 1 is kept with its bar and staff, also the
    ones homr's clean-up drops as a repeat of the last (signatures_read; conf.json "signatures").
    It is worked out on a copy of the tokens: what homr writes is not changed
No PyTorch: nothing here or in homr's inference path imports it (cli.py refuses to run if it got loaded).
"""
import copy
import json
import math
import os
import sys
import time
import types
import xml.etree.ElementTree as ET
from concurrent.futures import Future
from fractions import Fraction
from pathlib import Path

from . import layout, line_clefs, pairs, systems

HERE = Path(__file__).resolve().parent
HOMR_SRC = Path(os.environ.get("NAWTARA_READER_HOMR") or HERE.parent / "vendor")

STAVES_MODE = "pairs"   # "top": a pair's upper staff alone (0.5.3); "merge": homr's own joining (research only)
ALTER = {"b": -1, "#": 1, "qb": -0.5, "q#": 0.5, "bb": -2, "##": 2, "N": 0}
SIGNS = frozenset(ALTER)   # lift classes that are an accidental sign (a natural included)

STAFF_KEYS = []   # key token each staff read, in reading order
STAFFS = []       # what homr's cutter found and what was fed to the model
RUNAWAY_NOTES = 100  # notes and rests of one bar, on a page with two endings on one bar line: over it, not read
MEASURES = []     # per-measure confidence rows of part 1
SIGNATURES = []   # [rows] of the first voice: every time-signature token read (signatures_read)
STAFF_SECONDS = []
PLAN = []         # [plan] of a page read in pairs (pairs.plan): its systems, each staff's role
PART_ROWS = []    # per part homr wrote, in order: its rows and the line of each (pairs.py)
JOINED = []       # [what pairs.join did] once page.musicxml was rewritten with two staves
CLEFS = []        # [line_clefs.Page] while a page of one-staff lines is read
PAGE_IMAGE = []   # [the page homr reads, as an image] (pairs.page_edges)
STAFF_MAP = []    # [homr's staff map of the page being read] (pairs.complete)
PREDICTIONS = []  # [homr's segmentation of the page being read] (systems.settle)
RELATIONS = []    # [homr main's small model of the left margin] for the run, or nothing (systems.load, cli.py)
# the first model reads the lower staves too before the pair model is trusted with a page (a
# quarter-tone sign in a left hand alone); NAWTARA_READER_PROBE_LOWERS=0 reads the upper staves only
PROBE_LOWERS = os.environ.get("NAWTARA_READER_PROBE_LOWERS", "1") != "0"
FIRST_READS = {}   # the first model's readings of a page's staves (pair cut), for a read again (cli.py)
PAIR_OFF = False  # the page is read again by the first model alone: the pair model failed on it (cli.py)


def setup(threads, verbose=False):
    """Import homr with the patches. Returns the modules the caller needs.
    homr logs the whole reading to stderr; unless verbose, its log is dropped (a caller's log file
    must not hold a user's music)."""
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = str(threads)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(HOMR_SRC))
    import cv2
    import numpy as np  # noqa: F401
    import onnxruntime as ort
    cv2.setNumThreads(threads)

    # homr's segmentation net opens its session with onnxruntime's default (every core): give it ours
    _session = ort.InferenceSession
    def session(path, sess_options=None, *a, **k):
        if sess_options is None:
            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = threads
            sess_options.inter_op_num_threads = 1
        return _session(path, sess_options, *a, **k)
    ort.InferenceSession = session

    # not installed and never used: title OCR and the weight downloader
    sys.modules["rapidocr"] = types.SimpleNamespace(RapidOCR=type("RapidOCR", (), {}))
    sys.modules["requests"] = types.SimpleNamespace(
        exceptions=types.SimpleNamespace(RequestException=Exception), get=_blocked)

    if not verbose:
        import homr.simple_logging as SL
        SL.eprint = lambda *a, **k: None

    import homr.transformer.vocabulary as V  # patch before configs is imported
    _old_rhythm = V.build_rhythm
    V.build_lift = lambda: V.build_dict([V.nonote, V.empty, "#", "##", "N", "b", "bb", "qb", "q#"])
    V.build_rhythm = lambda: {**_old_rhythm(), "keySign": len(_old_rhythm())}
    V.has_rhythm_symbol_a_position = lambda r: r == "keySign" or r.startswith(("note", "rest", "clef"))

    import homr.download_utils as DU
    DU.download_file = _blocked
    import homr.main as M
    from . import page_scale; page_scale.install(M)
    from . import border_trim; border_trim.install(M)
    import homr.model as HM
    import homr.brace_dot_detection as BD
    import homr.music_xml_generator as G
    import homr.staff_parsing_tromr as SPT
    import homr.debug as DBG
    import homr.segmentation.inference_segnet as SEG
    import musicxml.xmlelement.xmlelement as mxl
    from homr.transformer.configs import Config
    from homr.transformer.vocabulary import EncodedSymbol

    # homr counts a part's divisions from each chord's shortest value only, so a longer note held inside a
    # chord in a finer value (a dotted half over triplet eighths) is written with a backup of 0 and the
    # page is lost ("XMLDuration.value '0'"). 0.5.3 never met it: it came with the left hands of 0.6.0
    # (a scanned piano page). Every note's value now counts; a page where they already
    # did gets the same divisions, so its output is unchanged.
    _division = G.find_division_and_time_signature_nominator
    def find_division(voice):
        division, nominator = _division(voice)
        for chord in voice:
            for s in chord.symbols:
                if s.rhythm.startswith(("note", "rest")):
                    f = s.get_duration().fraction
                    if f > 0:
                        division = division * f.denominator // math.gcd(division, f.denominator)
        return division, nominator
    G.find_division_and_time_signature_nominator = find_division

    segnet = os.environ.get("NAWTARA_READER_SEGNET")
    if segnet:
        SEG.segnet_path_onnx = segnet

    # homr opens its segmentation session anew for every page: the first one is kept for the run
    _Segnet, kept = SEG.Segnet, {}
    def keep_segnet(use_gpu_inference):
        if use_gpu_inference not in kept:
            kept[use_gpu_inference] = _Segnet(use_gpu_inference)
        return kept[use_gpu_inference]
    SEG.Segnet = keep_segnet

    G.LIFT_TO_ALTER.update({"qb": -0.5, "q#": 0.5})

    # A grace note read with a tuplet's value ("note_12G": a grace in a run of triplet eighths; seen
    # on two pages read by v8 models) keeps that number as its kern (vocabulary.kern_to_symbol_duration
    # brings a tuplet's other notes to the power of two below, not a grace), and homr's writer has
    # no note type for 12 or 6: the page was lost ("page not read: KeyError: 12", 0.7.2). Such a
    # grace is written with the value it is printed with, the power of two below (12 an eighth, 6 a
    # quarter), as homr writes a tuplet's notes. Every note value homr knows is looked up as before.
    class NoteTypes(dict):
        def __missing__(self, kern):
            if isinstance(kern, int) and kern > 0 and V.prior_power_of_two(kern) != kern:
                return self[V.prior_power_of_two(kern)]
            raise KeyError(kern)
    G.DURATION_NAMES = NoteTypes(G.DURATION_NAMES)

    # Two ending brackets read on one bar line (two starts, or two stops): MusicXML holds one ending a bar
    # line, the second raised and the whole page was lost ("page not read: XMLChildContainerMaxOccursError",
    # 0.7.5). The first is kept, as homr does with a second repeat. One of the two pages it came from then
    # held a bar of 564 notes (the model repeating itself): such a page is still not read, as before.
    _build_ending, left_out = G.build_barline_ending, []
    def build_barline_ending(volta, xml, volta_number):
        if xml.get_children_of_type(mxl.XMLEnding):
            print("barline already has an ending", file=sys.stderr)
            left_out.append(volta_number)
            return
        _build_ending(volta, xml, volta_number)
    G.build_barline_ending = build_barline_ending

    def build_key(model_key, attributes):
        key = mxl.XMLKey()
        code = model_key.rhythm.split("_", 1)[1]
        if code.lstrip("-").isdigit():
            key.add_child(mxl.XMLFifths(value_=int(code)))
        else:
            for item in code.split(","):
                if not item:
                    continue
                step, alt = item.split(":")
                key.add_child(mxl.XMLKeyStep(value_=step))
                key.add_child(mxl.XMLKeyAlter(value_=float(alt)))
            if not code:
                key.add_child(mxl.XMLFifths(value_=0))
        attributes.add_child(key)
    G.build_key = build_key

    def collapse_keys(symbols):
        out, run = [], []
        def flush():
            if run:
                signs = []
                for s in run:
                    if s.lift in ALTER and ALTER[s.lift] and s.pitch and s.pitch[0] in "ABCDEFG":
                        signs.append(f"{s.pitch[0]}:{ALTER[s.lift]}")
                k = EncodedSymbol("keySignature_" + ",".join(signs), position=run[0].position)
                k.conf = min(getattr(s, "conf", 1.0) for s in run)
                out.append(k)
                run.clear()
        for s in symbols:
            if s.rhythm == "keySign":
                run.append(s)
                continue
            flush()
            out.append(s)
        flush()
        return out

    # ---- per-measure confidence of part 1 -----------------------------------------------------
    def note_row(s):
        """One note of the bar, in reading order (chord notes included): its pitch, the lift the
        model chose and that lift's probability, and every other lift it gave at least
        onnx_loop.LIFT_FLOOR."""
        lifts = getattr(s, "lifts", None) or {}
        return dict(pitch=s.pitch, lift=s.lift, p=round(lifts.get(s.lift, 0.0), 4),
                    alts={k: round(v, 4) for k, v in sorted(lifts.items(), key=lambda kv: -kv[1]) if k != s.lift})

    _build_measures = G.build_measures
    def build_measures(args, voice, is_first_part, has_two_staves=False):
        left_out.clear()
        measures = _build_measures(args, voice, is_first_part, has_two_staves)
        if left_out and max(len(m.get_children_of_type(mxl.XMLNote)) for m in measures) > RUNAWAY_NOTES:
            raise ValueError(f"two endings on one bar line and a bar of over {RUNAWAY_NOTES} notes")
        if voice or is_first_part:
            segs, cur = [], []
            for s in voice:
                r = s.rhythm
                if r in ("repeatStart",):
                    segs.append(cur)
                    cur = [s]
                    continue
                cur.append(s)
                if "barline" in r or r in ("repeatEnd", "repeatEndStart"):
                    segs.append(cur)
                    cur = []
            if cur:
                segs.append(cur)
            rows = []
            for seg in segs:
                real = [s for s in seg if s.rhythm not in ("chord", "newline")]
                cs = [getattr(s, "conf", None) for s in real]
                known = [c for c in cs if c is not None]
                notes = [s for s in seg if s.rhythm.startswith(("note", "rest"))]
                signs = [s.sign for s in seg if getattr(s, "sign", None) is not None]
                rows.append(dict(
                    min=round(min(known), 4) if known else None,
                    sign=round(min(signs), 4) if signs else None,
                    logp=round(sum(-math.log(max(c, 1e-9)) for c in known), 4),
                    low=sum(1 for c in known if c < 0.9), n=len(known), unknown=len(cs) - len(known),
                    events=len(notes),
                    worst=min(((getattr(s, "conf", 2), f"{s.rhythm} {s.pitch} {s.lift}") for s in real),
                              default=(None, ""))[1],
                    notes=[note_row(s) for s in seg if s.rhythm.startswith("note")],
                    **dict(zip(("rhythms", "end"), rhythm_rows(seg))),
                    **clef_mark(real),
                    **({"signsDiffer": sorted({x for s in seg for x in getattr(s, "signs_differ", None) or []})}
                       if any(getattr(s, "signs_differ", None) for s in seg) else {})))
            # a trailing segment with no note may not have become a measure
            while len(rows) > len(measures) and rows and rows[-1]["events"] == 0:
                rows.pop()
            if is_first_part:
                MEASURES.append(dict(measures=len(measures), segments=len(rows), rows=rows))
            # pairs.join, part_lines.level: the line (staff of the voice) each bar starts on
            PART_ROWS.append(dict(measures=len(measures), segments=len(rows), rows=rows,
                                  lines=pairs.lines_of(segs[:len(rows)])))
        return measures
    G.build_measures = build_measures

    # ---- every time signature read, the repeated ones too --------------------------------------
    import homr.staff_parsing as SP
    from . import staff_region; staff_region.install(SP)
    _dedup = SP.remove_duplicated_symbols
    def remove_duplicated_symbols(symbols, cleanup_tuplets=True):
        copied = copy.deepcopy(symbols)   # before homr's pass: it may change symbols in place
        out = _dedup(symbols, cleanup_tuplets)
        if not SIGNATURES:   # the first voice is part 1
            try:
                SIGNATURES.append(signatures_read(V, copied, out, cleanup_tuplets))
            except Exception:
                SIGNATURES.append(None)
        return out
    SP.remove_duplicated_symbols = remove_duplicated_symbols

    _same_number = SP._ensure_same_number_of_staffs
    def _ensure_same_number_of_staffs(staffs, image):
        # systems of unequal size: homr leaves a line out, or reads all staves as one melody. The page says so (0.7.11)
        kept = _same_number(staffs, image)
        said = systems.lost(staffs, kept)
        if said and STAFFS and said not in STAFFS[-1].setdefault("groupedTwoWays", []):
            STAFFS[-1]["groupedTwoWays"].append(said)
        return kept
    SP._ensure_same_number_of_staffs = _ensure_same_number_of_staffs

    # ---- one staff at a time where homr joins a pair ------------------------------------------
    _merge = HM.Staff.merge
    def merge(self, other):
        res = _merge(self, other)
        res._pair = tuple(sorted((self, other), key=lambda s: s.min_y))
        return res
    HM.Staff.merge = merge

    def box(s):
        return dict(min_y=round(float(s.min_y)), max_y=round(float(s.max_y)), min_x=round(float(s.min_x)),
                    max_x=round(float(s.max_x)), unit=round(float(s.average_unit_size), 2))

    def split_systems(multi):
        """homr's MultiStaff list -> the list fed to the model.

        A joined pair (homr merges a braced pair of staves into one) is split again into its two
        staves. Of a bracketed group of staves, its top staff is looked at; in mode "pairs" a group
        of a single staff over a joined pair (a song: the voice over the piano) is a system of
        three. When most staves of a page sit in joined pairs (a page of two-staff systems), a
        staff left single is matched with its neighbour when the gap between them is no wider than
        the widest gap inside a joined pair (+15%).

        Mode "pairs" (0.6.0): on a page with a pair every staff of a system is fed to the model
        alone and pairs.join writes the system's staves as one part with two staves (pairs.plan); a
        pair whose lower staff holds no note is delivered as its upper staff alone. Where single
        staves outnumber the pairs two to one, no pair is completed and a single staff is a melody,
        not a pair missing a staff. Mode "top" (0.5.3): only the upper staff of each pair is read.
        A page with no joined pair is read as before in both modes; see pairs.py."""
        mode = STAVES_MODE
        pairs_gap, flat, grouped = [], [], 0
        for m in multi:
            staves = m.staffs[:1] if mode in ("top", "pairs") else m.staffs  # a bracketed group: its top staff
            if (mode == "pairs" and len(m.staffs) == 2 and not getattr(m.staffs[0], "_pair", None)
                    and getattr(m.staffs[1], "_pair", None)):
                up, lo = m.staffs[1]._pair
                pairs_gap.append(lo.min_y - up.max_y)
                flat.append(("song", m.staffs[0], (up, lo)))
                continue
            if (mode == "pairs" and len(m.staffs) == 2
                    and not any(getattr(s, "_pair", None) for s in m.staffs)):
                # two staves joined by their bar lines whose brace homr did not take for one (it
                # joins only a pair its brace clearly spans): a system of two staves all the same
                up, lo = m.staffs
                pairs_gap.append(lo.min_y - up.max_y)
                flat.append(("pair", up, lo))
                grouped += 1
                continue
            for s in staves:
                if len(m.staffs) > 1:   # the staves of the group that are not read: its bars say so (pairs.mark_left_out)
                    (s._pair[0] if getattr(s, "_pair", None) else s)._left_out = sum(
                        2 if getattr(x, "_pair", None) else 1 for x in m.staffs if x is not s)
                if getattr(s, "_pair", None):
                    up, lo = s._pair
                    pairs_gap.append(lo.min_y - up.max_y)
                    flat.append(("pair", up, lo))
                else:
                    flat.append(("single", s, None))
        STAFFS.append(dict(groups=[[box(x) for x in m.staffs] for m in multi],
                           pairs=[dict(upper=box(u), lower=box(l)) for k, u, l in flat if k == "pair"],
                           singles=[box(s) for k, s, _ in flat if k == "single"]))
        if grouped:
            STAFFS[-1]["grouped"] = grouped
            if grouped == len(pairs_gap):
                # no staves the brace joins, no song: staves joined by their bar lines alone are a
                # melody's lines that a volta or a long line ties together (seen on a printed melody page),
                # not a piano; the page is read as 0.5.3 read it
                STAFFS[-1].update(pairs=[], groupedIgnored=grouped)
                return multi
        if any(k == "song" for k, *_ in flat):
            STAFFS[-1]["songs"] = [dict(voice=box(v), upper=box(p[0]), lower=box(p[1]))
                                   for k, v, p in flat if k == "song"]
        if mode not in ("top", "pairs") or not pairs_gap:
            return multi
        n_pair, n_single = len(pairs_gap), sum(1 for k, *_ in flat if k == "single")
        flat.sort(key=lambda t: t[1].min_y)
        fed, systems = [], []
        if mode == "pairs" and 2 * n_pair >= n_single:
            # a staff whose partner homr's staff finder missed (pairs.complete)
            offsets = [lo.min_y - up.min_y for k, up, lo in flat if k == "pair"]
            found = [s for k, a, b in flat for s in ([a] + ([b] if k == "pair" else list(b) if k == "song" else []))]
            for i, (k, a, b) in enumerate(flat):
                if k != "single":
                    continue
                if any(f[0] == "single" and 0 < abs(f[1].min_y - a.min_y) <= max(pairs_gap) * 1.15 + (a.max_y - a.min_y)
                       for f in flat if f[1] is not a):
                    continue   # a neighbour close enough to be its partner: the gap rule below pairs them
                got = pairs.complete(a, offsets, STAFF_MAP[0] if STAFF_MAP else None, found, HM)
                if got is None:
                    continue
                sign, staff = got
                flat[i] = ("pair", a, staff) if sign > 0 else ("pair", staff, a)
                found.append(staff)
                STAFFS[-1].setdefault("completed", []).append(dict(found=box(a), added=box(staff)))
        if 2 * n_pair >= n_single:  # a page of two-staff systems: complete the pairs homr missed
            limit = max(pairs_gap) * 1.15
            i = 0
            while i < len(flat):
                k, a, b = flat[i]
                if (k == "single" and i + 1 < len(flat) and flat[i + 1][0] == "single"
                        and 0 < flat[i + 1][1].min_y - a.max_y <= limit):
                    fed.append(a)
                    systems.append(("pair", a, flat[i + 1][1]))
                    STAFFS[-1].setdefault("paired_by_gap", []).append([box(a), box(flat[i + 1][1])])
                    i += 2
                    continue
                fed.append(a)
                systems.append(flat[i])
                i += 1
            if mode == "pairs":
                plan = pairs.plan(systems)
                PLAN.append(plan)
                STAFFS[-1]["fed"] = [box(s) for s in plan["fed"]]
                return [HM.MultiStaff([s], []) for s in plan["fed"]]
        elif mode == "pairs":
            # single staves outnumber the pairs: no pair is completed, but every pair's lower staff is
            # read too; pairs.join delivers it when it holds notes, and leaves it out (no notes, a lead
            # sheet's empty staff) otherwise
            plan = pairs.plan(flat, pair_page=False)
            PLAN.append(plan)
            STAFFS[-1]["fed"] = [box(s) for s in plan["fed"]]
            return [HM.MultiStaff([s], []) for s in plan["fed"]]
        else:
            fed = [a for k, a, b in flat if k != "song"]
        STAFFS[-1]["fed"] = [box(s) for s in fed]
        return [HM.MultiStaff([s], []) for s in fed]

    # ---- a page read in pairs: every staff of a system alone, in reading order --------------
    import homr.staff_regions as SR
    _parse_staffs = M.parse_staffs
    def parse_staffs(debug, staffs, image, config, selected_staff=-1):
        from . import bar_repeats, multi_rests
        # rests of several bars and their numbers, on the page as printed (multi_rests.look); a page read
        # in pairs is not looked at
        if PLAN:
            multi_rests.FOUND.clear()
        else:
            multi_rests.look(image, staffs, PAGE_IMAGE[0] if PAGE_IMAGE else None)
        # the bar repeat signs painted over before the model reads (bar_repeats.paint)
        bar_repeats.paint(image, staffs, PAGE_IMAGE[0] if PAGE_IMAGE else None)
        if not PLAN:
            def whole():
                return _parse_staffs(debug, staffs, image, config=config, selected_staff=selected_staff)
            CLEFS.clear()
            # homr takes a page apart into single staves when its systems differ (a lead sheet that ends on two)
            if SP._get_number_of_voices(SP._ensure_same_number_of_staffs(staffs, image)) != 1:
                return whole()
            # every staff a line of its own: one that prints no clef keeps the last printed one (line_clefs.py).
            # The lines are read, decided on together, and handed out again only when one of them changed
            CLEFS.append(line_clefs.Page())
            t0 = time.perf_counter()
            voices = whole()
            preparing = time.perf_counter() - t0 - sum(STAFF_SECONDS)   # what handing the staves out again costs
            first = [list(STAFF_KEYS), list(SIGNATURES), layout.staves_again(keep=True)]
            try:
                inference = SPT.inference

                def read(picture):
                    reading = inference.reader.predict(inference.tensor(picture))
                    return reading, layout.heard()
                page = CLEFS[0]
                page.reserve = max(0.0, preparing)
                if page.decide(read):
                    t0 = time.perf_counter()
                    STAFF_KEYS.clear()
                    SIGNATURES.clear()
                    layout.staves_again()
                    voices = whole()
                    page.seconds += time.perf_counter() - t0
            except Exception as e:   # whatever goes wrong here, the page as it was first read stands
                print(f"nawtara-reader: lines with no clef left as first read: {type(e).__name__}", file=sys.stderr)
                STAFF_KEYS[:], SIGNATURES[:] = first[:2]
                layout.staves_again(first[2])
                CLEFS.clear()
            return voices
        plan = PLAN[-1]
        regions = SR.StaffRegions(staffs)
        pairs.half_gap_cuts(plan)   # each staff of a pair cut at half the gap to the other
        fed = plan["fed"]
        tokens, plan["keys"] = [None] * len(fed), [None] * len(fed)

        inference = SPT.inference
        # --pair-models (0.6.0): the staves of a braced pair are read by a second model (homr's own
        # published weights, which read chords and second voices our model lost), every other staff by
        # the first. The second model has no quarter tones: the first model reads the page's pair staves
        # (and its voices and single staves) first; a quarter tone there (a key, the first or a later
        # one, or a sign) keeps the page on the first model; else each bar where the first read an
        # accidental the second did not is marked (pairs.sign_check: `signsDiffer`, a doubt). A page
        # the pair model failed on is read again without it, from the first model's readings kept
        # here (cli.py)
        has_pair_model = getattr(inference, "pair_paths", None) is not None
        paired = pairs.pair_staves(plan) if has_pair_model and not PAIR_OFF else set()
        if has_pair_model and PAIR_OFF and pairs.pair_staves(plan):
            plan["pairModel"] = "first: pair model failed"
        done = set()
        cut = regions   # the regions of the pair cut, the only ones whose readings are kept

        def read(i, where):
            key = (i, tuple(sorted(box(fed[i]).items())))
            if PAIR_OFF and where is cut and key in FIRST_READS:
                tokens[i], plan["keys"][i] = copy.deepcopy(FIRST_READS[key][0]), FIRST_READS[key][1]
                done.add(i)
                return
            before = len(STAFF_KEYS)
            inference.use_pair = i in paired
            try:
                tokens[i] = SP.parse_staff_image(debug, i, fed[i], image, where, config)
            finally:
                inference.use_pair = False
            plan["keys"][i] = STAFF_KEYS[before] if len(STAFF_KEYS) > before else None
            if i not in paired and where is cut and has_pair_model:
                FIRST_READS[key] = (copy.deepcopy(tokens[i]), plan["keys"][i])
            done.add(i)

        first, key_marks = {}, {}
        if paired:
            plan["pairModel"] = "pair"
            probe = pairs.quarter_tone_probe(plan, lowers=PROBE_LOWERS)
            held, paired = paired, set()
            for i in probe:
                read(i, regions)          # by the first model
            # a stray sign is not enough (pairs.QT_KEY_STAVES, QT_SIGN_BARS); below it the pair
            # model reads, sign_check marks the bars where only the first saw a quarter-tone sign, and
            # a quarter-tone key the first read on one staff marks every bar of its system
            probed = [(tokens[i], plan["keys"][i]) if i in probe else (None, None) for i in range(len(fed))]
            if pairs.quarter_tones_hold(pairs.quarter_tone_evidence([probed[i] for i in probe])):
                plan["pairModel"] = "first: quarter tones"
            else:
                paired = held
                first = {i: tokens[i] for i in probe if i in paired}
                key_marks = pairs.quarter_tone_keys(plan, probed)
                done -= paired            # a probed pair staff is read again, by the pair model

        # the lower staves first: a pair whose lower staff is in no F clef anywhere on the page is two
        # instruments over each other (a solo over a chorus, a melody over an accordion), not a piano:
        # each is its own part (pairs.two_parts) and the upper staves are cut as 0.5.3 cut them
        lowers = pairs.lower_staves(plan)
        for i in lowers:
            if i not in done:
                read(i, regions)
        if pairs.two_parts(plan, [tokens[i] for i in lowers]):
            plan["twoParts"] = True
            if paired:   # two instruments are melodies: the first model reads them, as without a second
                paired = set()
                plan["pairModel"] = "first: two instruments"
                for i in lowers:
                    read(i, regions)
            uppers = [i for i in range(len(fed)) if i not in lowers]
            for i in uppers:
                if hasattr(fed[i], "_pair_cut"):
                    del fed[i]._pair_cut
            regions = SR.StaffRegions([HM.MultiStaff([fed[i]], []) for i in uppers])
        for i in range(len(fed)):
            if i not in lowers and (i not in done or plan.get("twoParts")):
                read(i, regions)
        flagged = 0
        for i in sorted(paired):
            if i in first:
                found = pairs.sign_check(first[i], tokens[i])
                for k in range(len(pairs._bars(tokens[i])) if pairs.system_of(plan, i) in key_marks else 0):
                    found[k] = sorted(set(found.get(k, [])) | set(key_marks[pairs.system_of(plan, i)]))
                pairs.mark_sign_doubts(tokens[i], found)
                flagged += len(found)
        if paired:
            plan["signsDiffer"] = flagged
        # --pair-homr (main_pairs.py): whether the page's staves read enough quarter tone to keep it
        # off homr main (pairs.quarter_tones_hold; 0.7.1 took any one). Below that, homr main reads
        # the page and main_pairs marks the bars where only our model read a quarter tone (signsDiffer)
        evidence = pairs.quarter_tone_evidence([(tokens[i], plan["keys"][i]) for i in range(len(fed))])
        plan["quarterTones"] = pairs.quarter_tones_hold(evidence)
        if evidence["keyStaves"] or evidence["signBars"]:
            plan["quarterToneEvidence"] = evidence
        plan["quarterToneKeys"] = {} if plan["quarterTones"] else pairs.quarter_tone_keys(
            plan, [(tokens[i], plan["keys"][i]) for i in range(len(fed))])
        return [remove_duplicated_symbols(voice) for voice in pairs.voices(plan, tokens, h_symbol)]
    M.parse_staffs = parse_staffs
    def h_symbol(name):
        return EncodedSymbol(name)

    _predictions = M.load_and_preprocess_predictions
    def load_and_preprocess_predictions(*a, **k):
        out = _predictions(*a, **k)
        PAGE_IMAGE[:] = [out[0].preprocessed]   # the page as homr reads it, for pairs.page_edges
        PREDICTIONS[:] = [out[0]]               # and what its segmentation saw, for systems.settle
        return out
    M.load_and_preprocess_predictions = load_and_preprocess_predictions

    _detect = M.detect_staff
    def detect_staff(debug, image, *a, **k):
        STAFF_MAP[:] = [image]   # homr's staff map, for pairs.complete
        return _detect(debug, image, *a, **k)
    M.detect_staff = detect_staff

    _find = BD.find_braces_brackets_and_grand_staff_lines
    def find(debug, staffs, brace_dot):
        # an edge of the page is no brace (pairs.page_edges, 0.7.6)
        edges, cuts, grey = set(), 0, None
        lines = systems.ledgers(staffs) if STAVES_MODE == "pairs" else []   # ledger lines are no staff (0.7.11)
        staffs = [s for s in staffs if not any(s is x for x in lines)]
        if PAGE_IMAGE and staffs:
            grey = PAGE_IMAGE[0]
            grey = grey if grey.ndim == 2 else cv2.cvtColor(grey, cv2.COLOR_BGR2GRAY)
            edges = pairs.page_edges(grey, staffs, brace_dot)
        multi = _find(debug, staffs, [b for i, b in enumerate(brace_dot) if i not in edges])
        if grey is not None and STAVES_MODE == "pairs":   # a stroke from system to system is no bracket (0.7.7)
            multi, cuts = pairs.untie(multi, grey, lambda staves: HM.MultiStaff(staves, []))
        marks = {}
        if STAVES_MODE == "pairs":   # homr main's small model, the picture and the other systems asked (0.7.11)
            multi, marks = systems.regroup(multi, grey, RELATIONS[0] if RELATIONS else None,
                                           PREDICTIONS[0] if PREDICTIONS else None, STAFF_MAP[0] if STAFF_MAP else None, HM,
                                           lambda groups: _same_number(groups, grey))
        planned = len(PLAN)
        out = split_systems(multi)
        STAFFS[-1].update(marks)
        if lines:
            STAFFS[-1]["ledgerLines"] = len(lines)
            STAFFS[-1].setdefault("groupedTwoWays", []).append("ledger lines")
        if marks.get("systemsCut") and len(PLAN) == planned:   # no bar of the page can say it (pairs.mark_left_out)
            STAFFS[-1].setdefault("groupedTwoWays", []).append("line cut")
        if edges:
            STAFFS[-1]["pageEdges"] = len(edges)
        if cuts:
            STAFFS[-1]["systemsUntied"] = cuts
        return out
    M.find_braces_brackets_and_grand_staff_lines = find

    done = Future()
    done.set_result("")
    M.detect_title = lambda *a, **k: done
    DBG.Debug.write_teaser = lambda self, *a, **k: None

    return types.SimpleNamespace(M=M, G=G, SPT=SPT, Config=Config, EncodedSymbol=EncodedSymbol,
                                 collapse_keys=collapse_keys, P=sys.modules[__name__])


def signatures_read(V, symbols, out, cleanup_tuplets=True):
    """Every time-signature token in homr's clean-up of one voice, with the measure it falls in.

    homr's clean-up (vocabulary.remove_duplicated_symbols) drops a time signature equal to the last
    one kept: 4/4 then 3/4 are both "timeSignature/4" for this model, so the second goes. Here the
    clean-up is run again on a copy with that one rule changed (the token is kept and marked), and
    the measures are counted as homr's writer counts them (build_measures). Returns a list of
    dict(bar, line, lowerFigure, prob, startsLine, atBarStart, kept), or None when the copy's tokens,
    marked ones left out, are not the tokens homr wrote."""
    original = V._remove_redudant_clefs_keys_and_time_signatures

    def keep_and_mark(chords):
        time = ""
        for chord in chords:
            for symbol in chord:
                if symbol.rhythm.startswith("timeSignature"):
                    if symbol.rhythm == time:
                        symbol._dropped = True
                    time = symbol.rhythm
        # homr's own rule on the rest; it only removes symbols, so what it kept is found by identity
        result = original([[s for s in chord if not getattr(s, "_dropped", False)] for chord in chords])
        kept = {id(s) for chord in result for s in chord}
        return [[s for s in chord if getattr(s, "_dropped", False) or id(s) in kept] for chord in chords]

    V._remove_redudant_clefs_keys_and_time_signatures = keep_and_mark
    try:
        full = V.remove_duplicated_symbols(symbols, cleanup_tuplets)
    finally:
        V._remove_redudant_clefs_keys_and_time_signatures = original

    def plain(seq):
        return [str(s) for s in seq if s.rhythm != "chord"]
    if plain([s for s in full if not getattr(s, "_dropped", False)]) != plain(out):
        return None

    rows, bar, line, note_in_bar, note_in_line = [], 0, 1, False, False
    for chord in V.sort_token_chords(full):
        for s in chord:
            if s.rhythm.startswith("timeSignature"):
                conf = getattr(s, "conf", None)
                rows.append(dict(bar=bar, line=line, lowerFigure=s.rhythm.split("/", 1)[1],
                                 prob=None if conf is None else round(float(conf), 4),
                                 startsLine=not note_in_line, atBarStart=not note_in_bar,
                                 kept=not getattr(s, "_dropped", False), place=getattr(s, "_lay", None)))
        r = chord[0].rhythm
        if r.startswith(("note", "rest")):
            note_in_bar = note_in_line = True
        elif r == "newline":
            line += 1
            note_in_line = False
        elif "barline" in r or r in ("repeatStart", "repeatEnd", "repeatEndStart"):
            bar += 1
            note_in_bar = False
    return rows


# ---- the rhythm choices of each bar (0.7.5) ---------------------------------------------------------

def rhythm_row(s, chord):
    """One note or rest of the bar, in reading order (chord notes included), for a bar that does not
    fill its metre (0.7.5): the rhythm the file writes ("r"), the probability of the class the model
    chose ("p"), the other classes it gave at least onnx_loop.RHYTHM_FLOOR (0.001) ("alts": a duration, a
    rest, "chord", "barline", ...), "chord" when the symbol joins the one before it, and "model" when
    homr's clean-up wrote another rhythm than the model chose (a tuplet taken out of its bar)."""
    dist = getattr(s, "rhythms", None) or {}
    chosen = max(dist, key=dist.get) if dist else None
    row = dict(r=s.rhythm, p=round(dist.get(chosen, 0.0), 4) if chosen else None,
               alts={k: round(v, 4) for k, v in sorted(dist.items(), key=lambda kv: -kv[1]) if k != chosen})
    if s.rhythm.startswith("note"):
        row["pitch"] = s.pitch
    if chord:
        row["chord"] = True
    if chosen is not None and chosen != s.rhythm:
        row["model"] = chosen
    return row

def rhythm_rows(seg):
    """conf.json rows "rhythms" of one bar segment (rhythm_row), and its "end": the choices at the
    barline that closes it, when one does."""
    out, chord = [], False
    for s in seg:
        if s.rhythm == "chord":
            chord = True
            continue
        if s.rhythm.startswith(("note", "rest")):
            out.append(rhythm_row(s, chord))
        chord = False
    last = seg[-1] if seg else None
    end = None
    if last is not None and ("barline" in last.rhythm or last.rhythm in ("repeatEnd", "repeatEndStart")):
        dist = getattr(last, "rhythms", None) or {}
        if dist:
            chosen = max(dist, key=dist.get)
            end = dict(r=last.rhythm, p=round(dist[chosen], 4),
                       alts={k: round(v, 4) for k, v in sorted(dist.items(), key=lambda kv: -kv[1]) if k != chosen})
    return out, end


def signature_rows(xml_path):
    """conf.json "signatures": every time signature the model read on part 1, each with the bar it
    opens (index into "bars"), the staff it was read on (from 1, in reading order), its lower figure,
    the model's probability, and whether page.musicxml states it ("inFile"; homr's writer drops one
    whose lower figure is the same as the last). None when they could not be placed."""
    rows = SIGNATURES[0] if SIGNATURES else None
    if rows is None:
        return None
    part = ET.parse(xml_path).getroot().find("part")
    stated = [m.find("attributes/time") is not None for m in part.findall("measure")]
    out = []
    for r in rows:
        in_file = r["kept"] and r["bar"] < len(stated) and stated[r["bar"]]
        out.append(dict(bar=r["bar"], staff=r["line"], lowerFigure=r["lowerFigure"], prob=r["prob"],
                        startsStaff=r["startsLine"], atBarStart=r["atBarStart"], inFile=bool(in_file),
                        place=r.get("place")))
    return out


def reset():
    """Forget the last page (the lists above): call before each page of a run of several."""
    for kept in (STAFF_KEYS, STAFFS, MEASURES, STAFF_SECONDS, SIGNATURES, PLAN, PART_ROWS, JOINED, STAFF_MAP, PAGE_IMAGE, PREDICTIONS, CLEFS):
        kept.clear()


def _blocked(*a, **k):
    raise RuntimeError("nawtara-reader: network use is blocked")


class OnnxStaff2Score:
    """What homr calls for each staff image (the role of homr's Staff2Score)."""
    MEAN, STD = 0.7931, 0.1738

    def __init__(self, h, encoder, decoder, threads, dump=None, pair=None):
        from .onnx_loop import OnnxStaffReader
        self.h = h
        self.reader = OnnxStaffReader(encoder, decoder, h.Config(), threads)
        self.dump = dump
        # --pair-models: a second model for the staves of a braced pair only, used while `use_pair` is
        # set (parse_staffs above); every other staff is read by the first. Loaded on the first page
        # that sends it a staff, so a reader that meets no piano never holds it
        self.pair_paths, self.threads, self._pair_reader = pair, threads, None
        self.use_pair = False

    @property
    def pair_reader(self):
        if self._pair_reader is None and self.pair_paths:
            from .onnx_loop import OnnxStaffReader
            self._pair_reader = OnnxStaffReader(self.pair_paths[0], self.pair_paths[1], self.h.Config(), self.threads)
        return self._pair_reader

    @classmethod
    def tensor(cls, image):
        """The model input: float32 [1, 1, H, W], numpy only (same arithmetic as the research path,
        which did it in float64 and cast at the end)."""
        import numpy as np
        x = (np.array(image) / 255 - cls.MEAN) / cls.STD
        return x[np.newaxis, np.newaxis].astype(np.float32)

    def predict(self, image):
        import time
        import numpy as np
        x = self.tensor(image)
        if self.dump is not None and not (CLEFS and CLEFS[0].replay is not None):
            self.dump.append(x)
        t0 = time.perf_counter()
        reader = self.pair_reader if (self.use_pair and self.pair_reader is not None) else self.reader
        mark, alike, page = None, None, CLEFS[0] if CLEFS else None
        if page is not None and page.replay is not None:
            line = page.next()   # decided already (line_clefs.py): no second decoding
            (symbols, probs), mark, alike = line["reading"], line["mark"], line["alike"]
            layout.heard(line["state"])
        else:
            symbols, probs = reader.predict(x)
            if page is not None:
                page.hear(np.array(image), (symbols, probs), layout.heard())
        if page is None or page.replay is None:
            STAFF_SECONDS.append(round(time.perf_counter() - t0, 3))
        raw = []
        for n, (s, (r, p, l, lifts, rhythms)) in enumerate(zip(symbols, probs)):
            e = self.h.EncodedSymbol(*s)
            e.rhythms = rhythms   # the rhythm branch's top classes (conf.json rows "rhythms", 0.7.5)
            e.conf = min(r, p, l) if e.rhythm.startswith("note") else r
            if e.rhythm.startswith("note") and e.lift in SIGNS:
                e.sign = l   # how sure the model is of the sign it chose for this note
            if e.rhythm.startswith("note"):
                e.lifts = lifts   # the lift branch's distribution (conf.json "notes")
            if mark:
                e.clef_mark = "carried" if alike and alike[n] else mark   # a bar both readings hold alike: no doubt
            raw.append(e)
        out = self.h.collapse_keys(raw)
        STAFF_KEYS.append(next((o.rhythm for o in out if o.rhythm.startswith("keySignature_")), None))
        return out


# ---- does each bar add up to the metre? --------

def metre_fit(path, staff="1", part_index=0):
    """Per measure of part 1 (or of part `part_index`): (quarter length the last <time> asks for,
    length of the staff's voice-1 notes and rests, grace and chord notes left out)."""
    part = ET.parse(path).getroot().findall("part")[part_index]
    div, expect, out = 1, None, []
    for meas in part.findall("measure"):
        for e in meas.iter("divisions"):
            div = int(e.text)
        t = meas.find("attributes/time")
        if t is not None and t.findtext("beats"):
            try:
                expect = Fraction(int(t.findtext("beats").split("+")[0]) * 4, int(t.findtext("beat-type")))
            except ValueError:
                pass
        total = Fraction(0)
        for n in meas.findall("note"):
            if n.find("grace") is not None or n.find("chord") is not None:
                continue
            if staff is not None and (n.findtext("staff") or "1") != staff:
                continue
            if (n.findtext("voice") or "1") != ("1" if staff in (None, "1") else str(4 * (int(staff) - 1) + 1)):
                continue
            total += Fraction(int(n.findtext("duration") or 0), div)
        new_system = any(p.get("new-system") == "yes" for p in meas.findall("print"))
        out.append((expect, total, meas.get("number"), new_system))
    return out


def adds_up(fit, i):
    """True / False, or None when the reader read no time signature. A short first or last bar
    counts as adding up (a pickup, a closing bar)."""
    exp, got = fit[i][:2]
    if exp is None:
        return None
    if got == exp:
        return True
    if (i == 0 or i == len(fit) - 1) and 0 < got < exp:
        return True
    return False


def clef_mark(symbols):
    """{"clef": "unsure" | "moved" | "changed" | "carried"} for a bar of a line that prints no clef (line_clefs.py), else {}."""
    marks = {getattr(s, "clef_mark", None) for s in symbols} - {None}
    return {"clef": next(m for m in ("unsure", "moved", "changed", "carried") if m in marks)} if marks else {}


def bar_rows(xml_path, conf):
    """conf.json "bars": one row per <measure> of part 1, in file order."""
    fit = metre_fit(xml_path)
    rows = conf["rows"] if conf and conf["segments"] == len(fit) else None
    out = []
    for i, (exp, got, number, new_system) in enumerate(fit):
        row = rows[i] if rows else {}
        out.append(dict(index=i, number=number, minProb=row.get("min"),
                        minSignProb=row.get("sign"), addsUp=adds_up(fit, i),
                        events=row.get("events"), worst=row.get("worst"),
                        startsStaff=i == 0 or new_system,
                        length=str(got), expected=None if exp is None else str(exp),
                        notes=row.get("notes"),
                        **({"clef": row["clef"]} if "clef" in row else {}),   # 0.7.7 (clef_mark)
                        # 0.7.5: the rhythm choices of the bar's notes and rests, and of its closing barline
                        **({"rhythms": row["rhythms"], "end": row.get("end")} if "rhythms" in row else {})))
    return out


# ---- a page read in pairs (pairs.py): conf.json ---------------------------------------------------

def joined_bar_rows(xml_path, joined):
    """conf.json "bars" of a page read in pairs: one row per bar of part 1, as for any page, from its
    first staff (staff 1: the upper staff, a song's voice), and for every bar `staves`, the rows of
    each staff of the page (`staff` numbered across the parts, `role`; null for a staff left out of
    the bar), `unpaired` on every bar of a system whose staves did not hold as many bars, `untied`
    on every bar of a system cut from one homr had tied it to (pairs.untie), and
    `keysDiffer` where two staves of one part read different keys."""
    fits = {}
    for r in joined["roles"]:
        s = joined["staffOf"][r]
        part_index = next(i for i, g in enumerate(joined["groups"]) if r in g)
        within = joined["groups"][part_index].index(r) + 1
        fits[s] = metre_fit(xml_path, str(within), part_index)
    per_staff = pairs.staff_rows(joined, PART_ROWS, fits)
    fit = fits[1]
    out = []
    for i, (exp, got, number, new_system) in enumerate(fit):
        row = per_staff[1][i] or {}
        e = joined["entries"][i] if i < len(joined["entries"]) else {}
        staves = []
        for s in sorted(per_staff):
            r = per_staff[s][i] if i < len(per_staff[s]) else None
            if r is not None:
                r = dict(r, addsUp=adds_up(fits[s], i))
            staves.append(r)
        bar = dict(index=i, number=number, minProb=row.get("minProb"), minSignProb=row.get("minSignProb"),
                   addsUp=adds_up(fit, i) if per_staff[1][i] is not None else None,
                   events=row.get("events"), worst=row.get("worst"),
                   startsStaff=i == 0 or new_system, length=str(got),
                   expected=None if exp is None else str(exp), notes=row.get("notes"), staves=staves)
        if e.get("unpaired"):
            bar["unpaired"] = e["unpaired"]
        if e.get("missing"):
            bar["missing"] = e["missing"]
        if e and PLAN and PLAN[-1]["systems"][e["system"]].get("untied"):
            bar["untied"] = True
        if e.get("keysDiffer"):
            bar["keysDiffer"] = True
        out.append(bar)
    return out


def joined_conf(doc, joined):
    """conf.json of a page read in pairs, beside what every page has: `staves.keys` holds the key of
    each line of staff 1 (the server's line rule reads lines of one staff), `staves.byStaff` every
    staff's keys line by line, `staves.parts` the parts written and their staves, `staves.systems`
    each system's staves, how many bars holding music each read, and whether they were paired.
    `rows` and `aligned` stay those of part 1 as homr wrote it before the join (not bar for bar)."""
    plan = PLAN[-1]
    st = doc["staves"]
    by_role = {r: [] for r in plan["roles"]}
    for system in plan["systems"]:
        for r, i in system["staves"].items():
            by_role[r].append(plan["keys"][i] if i < len(plan["keys"]) else None)
    first = plan["roles"][0]
    st["keys"] = [plan["keys"][s["staves"][first]] if first in s["staves"] and s["staves"][first] < len(plan["keys"]) else None
                  for s in plan["systems"]]
    st["byStaff"] = {str(joined["staffOf"][r]): by_role[r] for r in plan["roles"] if r in joined["staffOf"]}
    st["parts"] = [dict(part=f"P{i + 1}", staves=[joined["staffOf"][r] for r in g], roles=g)
                   for i, g in enumerate(joined["groups"])]
    st["systems"] = [dict(kind=s["kind"], staves=s["staves"], bars=s["bars"], paired=s["paired"],
                          **({"quiet": True} if s.get("quiet") else {}),
                          **({"untied": True} if p.get("untied") else {}))
                     for s, p in zip(joined["systems"], plan["systems"])]
    st["pairPage"] = plan.get("pairPage", True)
    st["quiet"] = sum(1 for s in joined["systems"] if s.get("quiet"))
    st["unpaired"] = sum(1 for s in joined["systems"] if not s["paired"])
    st["groups"] = [len(g) for g in STAFFS[0]["groups"]] if STAFFS else None
    st["pairedByBarLines"] = STAFFS[0].get("grouped", 0) if STAFFS else 0
    st["completed"] = len(STAFFS[0].get("completed", [])) if STAFFS else 0
    if STAFFS and STAFFS[0].get("systemsUntied"):   # systems homr had tied into one, cut apart (pairs.untie)
        st["systemsUntied"] = STAFFS[0]["systemsUntied"]
    st["twoParts"] = bool(plan.get("twoParts"))
    if plan.get("quarterToneEvidence"):   # what quarter tone our model read on the page (pairs.py)
        st["quarterToneEvidence"] = plan["quarterToneEvidence"]
    if plan.get("pairModel"):
        st["pairModel"] = plan["pairModel"]   # which model read the pairs (--pair-models)
        st["signsDiffer"] = plan.get("signsDiffer", 0)
    doc["aligned"] = bool(doc["aligned"] and joined["aligned"]
                          and all(p["segments"] == p["measures"] for p in PART_ROWS))
    doc["measures"] = len(doc["bars"])
    doc["segments"] = len(doc["bars"]) if doc["aligned"] else None
    doc["rows"] = None   # homr's rows of part 1 are not the joined bars: `bars` and `bars[].staves` hold them
