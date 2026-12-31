#!/usr/bin/env python3
"""nawtara-reader PAGE_IMAGE OUT_DIR
nawtara-reader PAGE_IMAGE PAGE_IMAGE [...] OUT_DIR

Reads one page image (photo or scan of sheet music) and writes into OUT_DIR:
  page.musicxml   the reading (homr's MusicXML; part 1 staff 1 is the melody; a piano's two staves
                  are one part with two staves, a song's voice is part 1 and its piano part 2)
  conf.json       per bar of part 1: lowest token probability, lowest probability of an accidental
                  sign, whether the bar adds up to the metre; "signatures": every time signature the
                  model read on part 1 (bar, staff, lower figure), the ones page.musicxml leaves out too
  layout.json     where each bar of part 1 is on the image (nawtara_reader/layout.py); absent when
                  it could not be worked out

Given several page images, it reads them one after the other in the order given, with the models
loaded once, and writes for the Nth page (N = 001, 002, ...):
  page-N.musicxml, conf-N.json and layout-N.json   the same files as for one page, or
  page-N.error                                     one line saying why that page was not read; the run goes on
conf-N.json is written last (after layout-N.json, when there is one), so a page is complete once it exists. Each page is read on its own:
nothing (key, metre, repeats) is carried from one page to the next.

Model files: --models DIR or NAWTARA_READER_MODELS (a folder with encoder.onnx and
decoder_fused.onnx); --encoder / --decoder name single files. homr's segmentation model is taken from
vendor/homr/segmentation, or from NAWTARA_READER_SEGNET. Threads: --threads or NAWTARA_READER_THREADS
(default 2). No network is used; nothing is downloaded.

Exit codes: 0 read (several pages: every page was read); 2 bad arguments or missing files; 3 the
page could not be read (no staff found, or homr failed; several pages: at least one was not read,
see the .error files); 4 PyTorch got loaded (must not happen).
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

# onnxruntime reports its use to its maker unless told not to (0.7.8): off before it is loaded, for
# homr main's process too (it inherits this environment); a value set by the caller is kept
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

VERSION = "0.7.12"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def sha12(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:12]


def in_background(fn):
    """Start fn() in a thread; the returned function waits for it and gives its value (or raises its
    error). Used for the model files' hashes, which take as long as loading the models."""
    box = {}

    def run():
        try:
            box["value"] = fn()
        except BaseException as e:  # handed to the caller below
            box["error"] = e
    thread = threading.Thread(target=run, daemon=True)
    thread.start()

    def result():
        thread.join()
        if "error" in box:
            raise box["error"]
        return box["value"]
    return result


def read_page(h, image, out, xml_name):
    """read_one, and when it fails on a page whose pairs the pair model read (--pair-models), or
    reads not one note there, the page again by the first model alone (conf.json staves.pairModel
    "first: pair model failed"): never an empty page where the first model reads one. The second read
    takes the first model's readings of the staves it already read (page.FIRST_READS)."""
    h.P.FIRST_READS.clear()
    code, message = read_one(h, image, out, xml_name)
    plan = h.P.PLAN[-1] if h.P.PLAN else None
    empty = not code and b"<pitch>" not in (out / xml_name).read_bytes()
    if (code or empty) and plan and plan.get("pairModel") == "pair":
        if empty:
            (out / xml_name).unlink(missing_ok=True)
        from nawtara_reader import layout as L
        h.P.reset()
        L.reset()
        h.P.PAIR_OFF = True
        try:
            code, message = read_one(h, image, out, xml_name)
        finally:
            h.P.PAIR_OFF = False
    return code, message


def read_one(h, image, out, xml_name):
    """One page image through homr -> OUT_DIR/xml_name. Returns (exit code, message)."""
    # homr writes next to the image it is given: hand it a link in a private folder
    work = Path(tempfile.mkdtemp(prefix=".reader-", dir=out))
    try:
        link = work / ("page" + image.suffix.lower())
        try:
            link.symlink_to(image.resolve())
        except OSError:
            shutil.copyfile(image, link)
        cfg = h.M.ProcessingConfig(False, False, False, False, -1, False, False, False)
        try:
            h.M.process_image(str(link), cfg, h.G.XmlGeneratorArguments(False, None, None))
        except Exception as e:  # homr raises on a page with no staff
            return 3, f"page not read: {type(e).__name__}: {e}"
        xml = work / "page.musicxml"
        if not xml.is_file():
            return 3, "homr wrote no MusicXML"
        if h.P.PLAN:   # a page of two-staff systems: its staves as one part (pairs.py)
            try:
                h.P.JOINED.append(h.P.pairs.join(xml, h.P.PLAN[-1], h.P.PART_ROWS))
            except Exception as e:
                return 3, f"page not read: staves not joined: {type(e).__name__}: {e}"
        shutil.move(str(xml), out / xml_name)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if "torch" in sys.modules:
        return 4, "PyTorch was imported"
    return 0, ""


def write_conf(P, out, xml_name, conf_name, a, models, seconds, image=None, layout_name=None, main=None):
    """conf.json of the page just read (P holds what the reader kept of it). With --pair-homr, a page
    of braced pairs is first given to homr main (main_pairs.route), which may rewrite page.musicxml
    and layout.json; conf.json is still written last."""
    conf = P.MEASURES[0] if P.MEASURES else None
    joined = P.JOINED[0] if P.JOINED else None
    levelled = uneven = None
    if joined:
        bars = P.joined_bar_rows(out / xml_name, joined)
    else:
        from nawtara_reader import part_lines   # several parts of one staff: kept in step, every part's bars told (0.7.11)
        try:
            levelled = part_lines.of_page(out / xml_name, out / layout_name if layout_name else None, P.PART_ROWS)
        except Exception as e:   # an extra: the page as homr wrote it
            uneven = type(e).__name__
        if conf and levelled and (None in levelled["rows"][0] or levelled["cut"]):   # bars put into part 1, or left out: what counts them follows
            conf = dict(conf, rows=[row or {} for row in levelled["rows"][0]], measures=len(levelled["rows"][0]),
                        segments=len(levelled["rows"][0]) if conf["segments"] == conf["measures"] else conf["segments"])
            stated = (P.SIGNATURES[0] if P.SIGNATURES else None) or []
            if levelled["cut"]:
                stated[:] = [row for row in stated if row["bar"] in levelled["place"]]
            for row in stated:
                row["bar"] = levelled["place"].get(row["bar"], row["bar"])
        bars = P.bar_rows(out / xml_name, conf)
        if levelled:
            part_lines.conf_rows(bars, levelled, [P.metre_fit(out / xml_name, "1", k) for k in range(len(levelled["rows"]))],
                                 P.adds_up)
    import onnxruntime
    doc = dict(
        reader="nawtara-reader", version=VERSION,
        models=models,
        runtime=dict(onnxruntime=onnxruntime.__version__, threads=a.threads),
        staves=dict(mode=a.staves, read=len(P.STAFF_KEYS), keys=P.STAFF_KEYS,
                    pairs=len(P.STAFFS[0]["pairs"]) if P.STAFFS else 0,
                    pairedByGap=len(P.STAFFS[0].get("paired_by_gap", [])) if P.STAFFS else 0,
                    **({"clefs": P.CLEFS[0].record, "clefSeconds": round(P.CLEFS[0].seconds, 2)}
                       if P.CLEFS and P.CLEFS[0].record else {}),
                    **({"groupedIgnored": P.STAFFS[0]["groupedIgnored"]} if P.STAFFS and P.STAFFS[0].get("groupedIgnored") else {}),
                    **({k: P.STAFFS[0][k] for k in ("groupedTwoWays", "systemsChanged", "regrouped", "staffParts", "stavesFilled", "systemsCut", "ledgerLines") if P.STAFFS[0].get(k)} if P.STAFFS else {})),
        aligned=bool(conf and conf["segments"] == len(bars) and (levelled is None or levelled["known"])),
        measures=conf["measures"] if conf else len(bars),
        segments=conf["segments"] if conf else None,
        bars=bars,
        signatures=signatures(P, out / xml_name),
        rows=conf["rows"] if conf else None,
        seconds=seconds(),
    )
    if uneven:
        doc["staves"]["partLinesError"] = uneven
    if levelled:
        doc["staves"].update(parts=part_lines.listed(levelled),
                             unpaired=len({id(c) for c in levelled["counts"] if c}))
    if joined:
        P.joined_conf(doc, joined)
        if main is not None:
            from nawtara_reader import main_pairs
            before = len(main.seconds)
            main_pairs.route(P, main, image, out, xml_name, layout_name, doc)
            doc["seconds"] = dict(seconds(), **({"pair": main.seconds[-1]} if len(main.seconds) > before else {}))
        if doc["staves"].get("pairModel") in (None, "first: two instruments", "first: quarter tones"):
            doubt_blank_bars(P, out / xml_name, joined, doc)
        if not doc["staves"].get("pairAlone"):   # (homr main's own parts otherwise, which hold them)
            P.pairs.mark_left_out(doc["bars"], P.PLAN[-1])   # staves found and not read: their systems' bars say so
    from nawtara_reader import bar_repeats, multi_rests, systems
    systems.mark(doc)
    key, layout_path = P.PAGE_IMAGE[0] if P.PAGE_IMAGE else None, out / layout_name if layout_name else None
    multi_rests.mark(doc, key, out / xml_name, layout_path)   # the rests of several bars found, into the reading
    bar_repeats.mark_bars(doc, key, layout_path)   # the bar repeat signs painted over, and their bars
    tmp = out / (conf_name + ".tmp")
    tmp.write_text(json.dumps(doc))
    tmp.replace(out / conf_name)


def doubt_blank_bars(P, xml_path, joined, doc):
    """The bars our model wrote a note in where the picture shows an empty staff, on a page whose pairs are its
    reading (0.7.11): they are marked. An extra: when it fails the page stays as read."""
    import xml.etree.ElementTree as ET
    from nawtara_reader import blank_bars, main_pairs
    try:
        blanks = blank_bars.blank_bars(main_pairs._grey(P.PAGE_IMAGE[0]), P.PLAN[-1])
        many = blank_bars.doubt(ET.parse(xml_path).getroot(), joined, blanks, doc["bars"]) if blanks else 0
        if many:
            doc["staves"]["blankUnsure"] = many
    except Exception as e:
        doc["staves"]["blankError"] = type(e).__name__


def signatures(P, xml_path):
    """conf.json "signatures" (page.signature_rows); None when they could not be placed. Never fails
    the page: the MusicXML is the reading, this list only says where signatures were seen."""
    try:
        rows = P.signature_rows(xml_path)
    except Exception:
        return None
    try:   # both figures of each, from the picture (signature_figures.py)
        from nawtara_reader import layout, signature_figures
        signature_figures.read(P.PAGE_IMAGE[0] if P.PAGE_IMAGE else None, layout.RAW, rows)
    except Exception:
        pass
    for row in rows or []:
        row.pop("place", None)
    return rows


def one_line(text, limit=300):
    return " ".join(str(text).split())[:limit]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nawtara-reader", description=__doc__.split("\n\n", 1)[1].split("\n\nModel files")[0],
                                 usage="%(prog)s [options] PAGE_IMAGE [PAGE_IMAGE ...] OUT_DIR",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", metavar="PAGE_IMAGE ... OUT_DIR",
                    help="one or more page images, then the folder to write into")
    ap.add_argument("--models", default=os.environ.get("NAWTARA_READER_MODELS"))
    ap.add_argument("--encoder")
    ap.add_argument("--decoder")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("NAWTARA_READER_THREADS") or 2))
    ap.add_argument("--staves", choices=("pairs", "top", "merge"), default="pairs",
                    help="pairs (default): each staff of a joined pair alone, written as one part with two "
                         "staves; top: the upper staff of a pair alone (0.5.3); merge: homr's own (research)")
    ap.add_argument("--pair-models", default=os.environ.get("NAWTARA_READER_PAIR_MODELS"),
                    help="a second model folder (encoder.onnx, decoder_fused.onnx), used only for the staves "
                         "of a braced pair, unless the page reads a quarter tone (README, \"Piano: two staves\")")
    ap.add_argument("--pair-homr", default=os.environ.get("NAWTARA_READER_PAIR_HOMR"),
                    help="a folder holding homr's `homr/` package at its main commit with homr's own model "
                         "files (NOTICE): a page of braced pairs with no quarter tone is read by it, in a "
                         "second process (README, \"Piano: homr main\"). Takes the place of --pair-models; "
                         "vendor/homr-main is used when it holds the model files and neither option is given")
    ap.add_argument("--dump-tensors", help="research, one page only: save every staff's input tensor to this .npz")
    ap.add_argument("--verbose", action="store_true", help="keep homr's own log on stderr (it prints the reading)")
    ap.add_argument("--version", action="version", version=VERSION)
    a = ap.parse_intermixed_args(argv)
    if len(a.paths) < 2:
        ap.error("the following arguments are required: OUT_DIR")
    images = [Path(p) for p in a.paths[:-1]]
    out = Path(a.paths[-1])
    several = len(images) > 1
    if several and a.dump_tensors:
        ap.error("--dump-tensors takes one page")

    encoder = Path(a.encoder) if a.encoder else Path(a.models or "") / "encoder.onnx"
    decoder = Path(a.decoder) if a.decoder else Path(a.models or "") / "decoder_fused.onnx"
    needed = ((encoder, "encoder model"), (decoder, "decoder model"))
    if not several:
        needed = ((images[0], "page image"),) + needed
    for f, what in needed:
        if not f.is_file():
            print(f"nawtara-reader: {what} not found: {f}", file=sys.stderr)
            return 2
    out.mkdir(parents=True, exist_ok=True)
    if several:
        names = [(f"page-{n:03d}.musicxml", f"conf-{n:03d}.json", f"page-{n:03d}.error", f"layout-{n:03d}.json")
                 for n in range(1, len(images) + 1)]
    else:
        names = [("page.musicxml", "conf.json", None, "layout.json")]
    for group in names:
        for name in group:
            if name:
                (out / name).unlink(missing_ok=True)

    t0 = time.perf_counter()
    main_reader = None
    from nawtara_reader import main_pairs
    if not a.pair_homr and not a.pair_models:
        a.pair_homr = main_pairs.default_tree()   # vendor/homr-main, when its model files are there
    if a.pair_homr:
        a.pair_models = None   # homr main reads the pairs: the 0.6.0 pair model is not loaded
        pair_files = main_pairs.model_files(a.pair_homr)
        for f in main_pairs.missing_files(a.pair_homr):
            print(f"nawtara-reader: homr main not found: {f}", file=sys.stderr)
            return 2
        main_reader = main_pairs.MainReader(a.pair_homr, a.threads, a.verbose)
    models = in_background(lambda: dict(encoder=sha12(encoder), decoder=sha12(decoder), **(
        dict(pairEncoder=sha12(Path(a.pair_models) / "encoder.onnx"),
             pairDecoder=sha12(Path(a.pair_models) / "decoder_fused.onnx")) if a.pair_models else
        dict(pairEncoder=sha12(pair_files[0]), pairDecoder=sha12(pair_files[1])) if a.pair_homr else {})))
    from nawtara_reader import page as P
    P.STAVES_MODE = a.staves
    h = P.setup(a.threads, a.verbose)
    if a.pair_homr:
        from nawtara_reader import systems
        try:   # homr main's small model of the left margin (systems.settle): an extra
            P.RELATIONS[:] = [m for m in [systems.load(a.pair_homr)] if m is not None]
        except Exception as e:
            print(f"nawtara-reader: staff relations not loaded: {type(e).__name__}", file=sys.stderr)
    dump = [] if a.dump_tensors else None
    pair = None
    if a.pair_models:
        pair = (Path(a.pair_models) / "encoder.onnx", Path(a.pair_models) / "decoder_fused.onnx")
        for f in pair:
            if not f.is_file():
                print(f"nawtara-reader: pair model not found: {f}", file=sys.stderr)
                return 2
    h.SPT.inference = P.OnnxStaff2Score(h, encoder, decoder, a.threads, dump, pair)
    from nawtara_reader import layout as L   # where each bar is on the page (layout.json); listens only
    L.install(h, h.SPT.inference)
    t_load = time.perf_counter() - t0

    if not several:
        xml_name, conf_name, _, layout_name = names[0]
        code, message = read_page(h, images[0], out, xml_name)
        if code:
            print(f"nawtara-reader: {message}", file=sys.stderr)
            return code
        if dump is not None:
            import numpy as np
            np.savez(a.dump_tensors, **{f"staff{i}": x for i, x in enumerate(dump)})
        L.write(out / layout_name, out / xml_name, VERSION, P.JOINED[0] if P.JOINED else None)   # never an error
        try:
            write_conf(P, out, xml_name, conf_name, a, models(), lambda: dict(
                total=round(time.perf_counter() - t0, 2), load=round(t_load, 2), staves=P.STAFF_SECONDS),
                images[0], layout_name, main_reader)
        finally:
            if main_reader is not None:
                main_reader.close()
        return 0

    # several pages: each on its own, a failure is written down and the run goes on
    failed = 0
    for n, (image, (xml_name, conf_name, error_name, layout_name)) in enumerate(zip(images, names), 1):
        t_page = time.perf_counter()
        P.reset()
        L.reset()
        try:
            if not image.is_file():
                code, message = 2, f"page image not found: {image}"
            else:
                code, message = read_page(h, image, out, xml_name)
            if code == 0:
                L.write(out / layout_name, out / xml_name, VERSION, P.JOINED[0] if P.JOINED else None)
                # total: this page alone; load: the one load of the run, the same figure on every page
                write_conf(P, out, xml_name, conf_name, a, models(), lambda: dict(
                    total=round(time.perf_counter() - t_page, 2), load=round(t_load, 2), staves=P.STAFF_SECONDS),
                    image, layout_name, main_reader)
        except Exception as e:
            code, message = 3, f"page not read: {type(e).__name__}: {e}"
        if code:
            failed += 1
            (out / xml_name).unlink(missing_ok=True)
            (out / layout_name).unlink(missing_ok=True)
            (out / error_name).write_text(one_line(message) + "\n")
            print(f"nawtara-reader: page {n}: {one_line(message)}", file=sys.stderr)
            if code == 4:
                break
    if main_reader is not None:
        main_reader.close()
    if code == 4:
        return 4
    return 3 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
