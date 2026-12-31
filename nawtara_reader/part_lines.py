"""A page of several parts of one staff each (four voices, two pianos, a few instruments): the parts are kept
in step line by line, and every part's bars are told (0.7.11).

homr writes each part from its own staves, one line after the other, and nothing holds the parts together: a
part that reads a bar too many or too few on one line is out of step from there to the end of the page, and in
every page after it once pages are joined. Up to 0.7.10 nothing said so, and conf.json held the bars of part 1
alone, so an unsure bar of another part was delivered as a sure one. (A page read in pairs has all this from
pairs.join.)

level() puts silent bars at the end of a line into the parts that read fewer bars there, and conf_rows() writes,
as for a page read in pairs, `staves` on every bar (a row per part, None where the part has no bar of its own)
and `unpaired` on every bar of a line whose parts do not hold as many bars. Which of them is right is not known:
the server doubts them all. A part whose reading of a line ran away (RUNAWAY) keeps as many bars there as the
others hold, so the page does not end in bars of silence (0.7.12)."""
import copy
import json
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path

from . import pairs


# More bars than a printed line holds, and over three times those of any other part: homr wrote on and on.
RUNAWAY = 16


def ran_away(held):
    """(the part whose reading of a line ran away, the most bars another part holds there), or None."""
    k = max(range(len(held)), key=held.__getitem__)
    others = max(held[:k] + held[k + 1:])
    return (k, others) if held[k] > RUNAWAY and held[k] > 3 * others > 0 else None


def _restate(bar, left):
    """The key, time and clef stated in bars left out (`left`: tag, element), at the start of the next bar kept,
    where that one states none of its kind."""
    said = {e.tag for a in bar.findall("attributes") for e in a}
    more = [copy.deepcopy(left[tag]) for tag in ("key", "time", "clef") if tag in left and tag not in said]
    if not more:
        return
    holder = bar.find("attributes")
    if holder is None:
        holder = ET.Element("attributes")
        bar.insert(1 if bar.find("print") is bar[0] else 0, holder) if len(bar) else bar.append(holder)
    order = ("divisions", "key", "time", "staves", "part-symbol", "instruments", "clef")
    holder[:] = sorted([*holder, *more], key=lambda e: order.index(e.tag) if e.tag in order else len(order))


def role(k):
    return f"part{k + 1}"


def _silent(like, quarters, divisions):
    """A bar of `quarters` with rests nobody prints, for a part that has none beside the bar `like`."""
    bar = ET.Element("measure", dict(like.attrib))
    length = quarters * divisions
    for value, kind, dots in pairs.rest_values(int(length), divisions) if length.denominator == 1 and length > 0 else ():
        rest = ET.SubElement(bar, "note" if kind else "forward", {"print-object": "no"} if kind else {})
        if kind:
            ET.SubElement(rest, "rest")
        ET.SubElement(rest, "duration").text = str(value)
        ET.SubElement(rest, "voice").text = "1"
        if kind:
            ET.SubElement(rest, "type").text = kind
            for _ in range(dots):
                ET.SubElement(rest, "dot")
    return bar


def _by_music(bars, here):
    """A part's bars of one line, split at its bars with music (pairs.counted): (before the first, that one),
    (before the second, that one), ..., and those after the last. The others are empty ones homr's writer made."""
    music, out, empty = set(pairs.counted(bars, here)), [], []
    for i in here:
        if i in music:
            out.append((empty, i))
            empty = []
        else:
            empty.append(i)
    return out, empty


def level(root, part_rows):
    """The parts under `root` (changed in place) with as many bars on every line: the k-th bar with music of
    a line stands beside the k-th of every other part, and a part that has fewer gets silent ones at the
    line's end. part_rows: page.PART_ROWS. Returns None for a page of one part or with a part of two staves, else dict(rows: per part,
    per bar, what the model read there, None for a bar put in; place: where each bar of part 1 went;
    counts: per bar None, or how many each part holds on its line where they differ; known: whether every
    part's rows are its bars'; cut: how many bars were left out)."""
    parts = root.findall("part")
    if len(parts) < 2 or any((p.findtext("measure/attributes/staves") or "1") != "1" for p in parts):
        return None
    everyone, bars, rows, lines, known = range(len(parts)), [p.findall("measure") for p in parts], [], [], []
    for k, mine in enumerate(bars):
        read = part_rows[k] if k < len(part_rows) else None
        known.append(read is not None and read["segments"] == read["measures"] == len(mine))
        rows.append(list(read["rows"]) if known[k] else [{} for _ in mine])
        lines.append(list(read["lines"]) if known[k] and len(read["lines"]) == len(mine) else pairs._lines_from_prints(mine))
    if len({max(line, default=-1) for line in lines}) > 1:   # which line is which cannot be told: the page is one
        lines = [[0] * len(line) for line in lines]
    divisions = [pairs._divisions(p) for p in parts]
    new, told, counts, cut, left = [[] for _ in parts], [[] for _ in parts], [], 0, [{} for _ in parts]

    def put(k, bar, row=None):
        if row is not None and left[k]:
            _restate(bar, left[k])
            left[k] = {}
        new[k].append(bar)
        told[k].append(row)

    for number in range(max(max(line, default=-1) for line in lines) + 1):
        here = [_by_music(bars[k], [i for i, line in enumerate(lines[k]) if line == number]) for k in everyone]
        held = [len(music) for music, _after in here]
        first, differ = len(new[0]), {role(k): held[k] for k in everyone} if len(set(held)) > 1 else None
        away = ran_away(held)
        if away:
            long, most = away
            out = [i for empty, i in here[long][0][most:] for i in (*empty, i)] + here[long][1]
            here[long], held[long], cut = (here[long][0][:most], []), most, cut + len(out)
            stated = {e.tag: e for i in out for a in bars[long][i].findall("attributes") for e in a if e.tag in ("key", "time", "clef")}
        for n in range(max(held) + 1):
            empty = [here[k][0][n][0] if n < held[k] else here[k][1] if n == held[k] else [] for k in everyone]
            for k in everyone:
                for i in empty[k]:
                    put(k, bars[k][i], rows[k][i])
                for _ in range(max(map(len, empty)) - len(empty[k])):
                    put(k, ET.Element("measure"))
            if n == max(held):
                break
            like = next(k for k in everyone if n < held[k])
            for k in everyone:
                if n < held[k]:
                    i = here[k][0][n][1]
                    put(k, bars[k][i], rows[k][i])
                    continue
                source = bars[like][here[like][0][n][1]]
                put(k, _silent(source, Fraction(pairs._put(ET.Element("m"), source, 1, 1, 0), divisions[like]), divisions[k]))
        if away:   # for its next line
            left[long] = stated
        counts += [differ] * (len(new[0]) - first)
    where = {id(bar): i for i, bar in enumerate(bars[0])}
    place = {where[id(bar)]: i for i, bar in enumerate(new[0]) if id(bar) in where}
    for part, mine in zip(parts, new):
        part[:] = mine
        for n, bar in enumerate(mine, 1):
            bar.set("number", str(n))
    return dict(rows=told, place=place, counts=counts, known=all(known), cut=cut)


def conf_rows(bars, levelled, fits, adds_up):
    """conf.json `bars` (part 1's, page.bar_rows over the levelled file) with `staves` and `unpaired`.
    fits: page.metre_fit of every part; adds_up: page.adds_up."""
    for i, bar in enumerate(bars):
        staves = []
        for k, rows in enumerate(levelled["rows"]):
            row = rows[i]
            if row is None:
                staves.append(None)
                continue
            exp, got = fits[k][i][:2]
            staves.append(dict(staff=k + 1, role=role(k), minProb=row.get("min"), minSignProb=row.get("sign"),
                               events=row.get("events"), worst=row.get("worst"), length=str(got),
                               expected=None if exp is None else str(exp), notes=row.get("notes"),
                               addsUp=adds_up(fits[k], i)))
        bar["staves"] = staves
        if levelled["counts"][i]:
            bar["unpaired"] = dict(why="bar counts differ", bars=levelled["counts"][i])
    return bars


def lay_out(layout, levelled):
    """layout.json (changed in place) with a row for each bar put into part 1: its line's whole staff."""
    old = {bar["index"]: bar for bar in layout["bars"]}
    at = {new: old[i] for i, new in levelled["place"].items() if i in old}
    out = []
    for i in range(len(levelled["rows"][0])):
        if i in at:
            out.append(dict(at[i], index=i))
            continue
        before = out[-1] if out else {}
        n = before.get("staff")
        silent = any(rows[i] is not None for rows in levelled["rows"][1:])   # else an empty bar: it has no place
        if silent and n is None:
            n = next((bar.get("staff") for bar in reversed(out) if isinstance(bar.get("staff"), int)), None)
        box = layout["staves"][n]["box"] if silent and isinstance(n, int) and n < len(layout["staves"]) else None
        n = n if box else None
        out.append(dict(index=i, staff=n, box=box, trust=box and "staff", left=box and "staff", right=box and "staff"))
    layout["bars"] = out
    for n, staff in enumerate(layout["staves"]):
        staff["bars"] = [bar["index"] for bar in out if n in (bar.get("staves") or [bar["staff"]])]
    return layout


def of_page(xml_path, layout_path, part_rows):
    """level() on the page just written: its MusicXML and layout.json are rewritten where bars were put in.
    Returns what level() returns."""
    tree = ET.parse(xml_path)
    levelled = level(tree.getroot(), part_rows)
    if levelled is None or not levelled["cut"] and all(row is not None for rows in levelled["rows"] for row in rows):
        return levelled
    ET.indent(tree)
    tree.write(xml_path, encoding="UTF-8", xml_declaration=True)
    if (None in levelled["rows"][0] or levelled["cut"]) and layout_path is not None and Path(layout_path).is_file():
        layout = lay_out(json.loads(Path(layout_path).read_text()), levelled)
        Path(layout_path).write_text(json.dumps(layout))
    return levelled


def listed(levelled):
    """conf.json `staves.parts`: the parts written and their staves, as a page read in pairs states them."""
    return [dict(part=f"P{k + 1}", staves=[k + 1], roles=[role(k)]) for k in range(len(levelled["rows"]))]
