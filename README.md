# nawtara-reader

A command that reads page images of sheet music, including Arabic quarter
tones (half-flats and half-sharps), and writes MusicXML.

    nawtara-reader PAGE_IMAGE OUT_DIR
    nawtara-reader PAGE_IMAGE PAGE_IMAGE [...] OUT_DIR

It is built on [homr](https://github.com/liebharc/homr) 0.7.0 (page layout,
staff finding, dewarping, MusicXML writer), with a different staff model in
place of homr's, run on onnxruntime. From 0.7.0 a page of braced pairs (a
piano) can be read by homr's `main` branch with homr's own weights, run beside
it in a second process ("Piano: homr main" below). See `NOTICE` for what is
homr's, what is ours, and the full list of run-time changes to homr.

## Important: the model files are not included

The staff model (`encoder.onnx` and `decoder_fused.onnx`) is **not** in this
repository. The command cannot read anything without it. Point to the folder
holding both files with `NAWTARA_READER_MODELS` (or `--models DIR`; or name the
two files with `--encoder` and `--decoder`).

homr's own segmentation model (about 55 MB, from homr's repository, 0.7.0) is
also not included here; see "Segmentation model" in `NOTICE`. Put it at
`vendor/homr/segmentation/segnet_308-3296ccd40960f90ca6ab9c035cca945675d30a0f.onnx`
or name your copy with `NAWTARA_READER_SEGNET`.

## Install

Python 3.11. PyTorch is not needed.

    python3.11 -m venv .venv
    .venv/bin/pip install -r requirements.txt

(or with uv: `uv venv --python 3.11 .venv` and
`uv pip install --python .venv/bin/python -r requirements.txt`).

## Run

    export NAWTARA_READER_MODELS=/path/to/folder/with/the/two/models
    ./nawtara-reader page.jpg out/

The launcher uses `NAWTARA_READER_PYTHON` if set, otherwise `.venv/bin/python`
beside it, otherwise `python3`.

Options: `--threads N` (or `NAWTARA_READER_THREADS`; default 2) sets the threads
of the model, the segmentation net and OpenCV. `--staves pairs|top|merge`: of a
braced pair of staves, read each staff alone and write them as one part with
two staves (default, from 0.6.0; "Piano: two staves" below), read the upper
one alone (`top`, 0.5.3 and earlier) or use homr's own joining (`merge`).
`--pair-homr DIR` (or `NAWTARA_READER_PAIR_HOMR`): a folder holding homr main
and its model files, for pages of braced pairs ("Piano: homr main" below).
`--verbose` keeps homr's own log, which prints the whole reading to stderr.
`--version`. No network is used; nothing is downloaded.

Exit codes: 0 read; 2 bad arguments or a missing file; 3 the page could not be
read (no staff found, or homr failed); 4 PyTorch was loaded.

## Several pages in one run

    ./nawtara-reader page1.jpg page2.jpg page3.jpg out/

The models are loaded once and the pages are read one after the other, in the
order given. For the Nth page (`001`, `002`, ...) `OUT_DIR` gets:

- `page-N.musicxml`, `conf-N.json` and `layout-N.json`: the same files as for
  one page, with the same content a run on that page alone would write (apart
  from the seconds). `layout-N.json` is missing when the layout could not be
  worked out; the page still counts as read. `conf-N.json` is written last,
  after the layout, so a page is complete once its conf exists.
- or `page-N.error`: one line saying why the page was not read (no staff
  found, the image file is missing, homr failed). The run goes on with the
  next page.

Exit code 0 when every page was read, 3 when at least one was not (2 for bad
arguments or missing model files, 4 if PyTorch was loaded, as for one page). A
page with neither a conf nor an error file was not reached: the run stopped before it.

Each page is read on its own. Nothing is carried from one page to the next:
a page with no printed time signature has none in its file,
and repeats are not matched across pages. Joining the pages is the caller's
work. Files of the same names left by an earlier run are removed first; files
with other numbers are not, so give each run its own folder.

In `conf-N.json`, `seconds.total` is that page alone and `seconds.load` the
one model load of the run (the same figure on every page).

## Output files

Written into `OUT_DIR`:

- `page.musicxml`: the reading. Part 1, staff 1 is the melody.
- `conf.json`: one row per bar of part 1 (`bars`), in file order: `minProb`
  (lowest probability among the symbols the model chose in that bar),
  `minSignProb` (lowest probability, in the model's accidental branch, of the
  sign chosen for a note that carries one: flat, sharp, natural, half-flat,
  half-sharp or a double; null when no note in the bar carries a sign), `addsUp`
  (true or false; null if no time signature was read; a short first or last bar
  counts as adding up), `startsStaff`, `length` and `expected` (in quarter
  notes), plus the model files' short hashes, the thread count and timings.
  From 0.7.5 each row of `bars` (and of `rows`) also has `rhythms`: one entry
  per note and rest of the bar in reading order, chord notes included, with the
  rhythm the file writes (`r`), the probability of the class the model chose
  (`p`), the rhythm branch's other classes at or over 0.001, the five most
  probable in all (`alts`: other durations, a rest, `chord`, `barline`),
  `chord` when the note joins the one before it, and `model` when homr's
  clean-up wrote another rhythm than the model chose; and `end`, the same
  choices at the barline that closes the bar. The reading is unchanged: the
  choices are only kept, for the server to decode a bar that does not fill its
  metre again.
  `signatures` (from 0.4.0): every time signature the model read on part 1,
  in reading order: `bar` (the bar it opens, an index into `bars`), `staff`
  (the staff it was read on, from 1, top to bottom), `lowerFigure`, `prob`
  (the model's probability), `startsStaff`, `atBarStart` and `inFile`. The
  model reads only the lower figure of a time signature, and the MusicXML
  writer states one only where that figure changes, so a signature read with
  the same lower figure as the last (3/4 after 4/4) has `inFile` false: it is
  not in `page.musicxml`, but it was seen there. `signatures` is null when
  the signatures could not be placed on bars.
  `figures` (from 0.7.11, on each of them): both figures, read on the page
  image with homr main's number model: `beats`, `beatType` (a C is 4/4, a cut
  C 2/2), `p`, `reads` (the cuts of the staff that read them) and `sure`; null
  when they were not read. `page.musicxml` does not change.
  `notes` (from 0.5.0, on each row of `bars`): the bar's notes in reading
  order, chord notes included: `pitch` (as `A4`), `lift` (the alteration the
  model chose: `_` none, `N` natural, `b`, `#`, `bb`, `##`, `qb` half-flat,
  `q#` half-sharp; the sounding one, the key's included), `p` (its
  probability) and `alts` (every other lift given at least 0.005). Null when the model's bars could not be
  matched to the file's measures (like `minProb`). A bar may list a note the
  writer left out of `page.musicxml`. `page.musicxml` does not change.
- `layout.json`: where each bar is on the image. `page` is the image's size in
  pixels, upright (EXIF orientation applied). `staves`: each staff read, with
  its `box` `[x0, y0, x1, y1]` in those pixels and the bars on it. `bars`: one
  row per bar of part 1, in file order like `conf.json`: `staff`, `box` (the
  staff's five lines between the bar's two bar lines) and `trust`: `bar` (both
  edges are the staff's end or a bar line found on the page), `near` (an edge
  is only known to lie between two note heads; `reach` is the widest the bar
  can be) or `staff` (no edge found: `box` is the whole staff). A bar with
  nothing in it has no box. The file is not written when the layout could not
  be worked out; `page.musicxml` and `conf.json` never depend on it.

## Piano: two staves (0.6.0)

A page of two-staff systems (a piano, or a voice over a piano) is read one
staff at a time: the upper and the lower staff of each braced pair are each
given to the model alone, and `page.musicxml` holds one part named Piano with
two staves (the right hand on staff 1, the left hand on staff 2, its voices
numbered from 5). A voice over a piano is a part of its own, before the piano.

The bars of the two staves are matched by position between their shared bar
lines, line by line: the n-th bar of the lower staff is the n-th of the upper,
a bar of rests or an empty bar included (only the empty bars homr's writer adds
itself, at the head of a line or before a start-repeat, are not counted). When the two staves of a line do not hold as many bars, that line is
not paired: its bars are those of the upper staff, the lower staff's notes are
left out of them (its clef and key are kept), and every bar of the line says
so in `conf.json` (`unpaired`). Nothing is paired quietly. Two staves that read
different keys keep each its own key (`<key number="...">`) and their bars say
`keysDiffer`. A staff of a pair that homr's staff finder missed is looked for
where the page's other pairs put it; a line left with one staff says which is
`missing`.

In `conf.json` of such a page each row of `bars` (one per bar of part 1, its
first staff) also has `staves`: the row of every staff of the page in that bar
(`staff` numbered across the parts, `role` upper, lower or voice; null for a
staff left out of it). `staves.keys` lists the key of each line of staff 1;
`staves.byStaff` every staff's, `staves.parts` the parts and their staves,
`staves.systems` each line's staves and bar counts. `rows` is null (the joined
bars are in `bars`). In `layout.json` each bar's box spans every staff it was
made from (`staves`: their indexes).

A lower staff that holds no note (a lead sheet's empty staff) is left out, with
no doubt. Two staves homr joins that are two instruments (a solo over a chorus,
a melody over an accordion: no lower staff of the page in an F clef) are two
parts of one staff each, the upper first, read as 0.5.3 read it
(`staves.twoParts`). Staves joined only by their bar lines count as a pair only
on a page that has a braced pair.

## Piano: homr main (0.7.0, checks 0.7.1, quarter tones 0.7.2 to 0.7.4)

    ./nawtara-reader --pair-homr vendor/homr-main page.jpg out/

`--pair-homr DIR` (or `NAWTARA_READER_PAIR_HOMR`) names a folder that holds
homr's `homr/` package at its `main` commit (`vendor/homr-main` in this
repository, unedited) with homr's six model files put where homr looks for
them (`NOTICE`, "homr main's model files"; nothing is downloaded). Without the
option, `vendor/homr-main` is used when it holds all six files; when it does
not, pairs are read by our model alone, or by `--pair-models` if given. A
folder named with the option that lacks a file stops the command (exit code 2).

Every page is first read by our model exactly as before. A page that has
braced pairs, where our model reads no more than a stray quarter tone (see
below) and the pairs are not two instruments, is then also
given whole to homr main, in a second process started on the first such page
and kept for the run. homr main reads a braced pair as one image and writes
one part with two staves itself; a voice over the piano is its own part. Its
reading becomes `page.musicxml` (voices of the lower staff numbered from 5, as
before), and `conf.json` says `staves.pairModel` "pair" and `staves.pairReader`
"homr main". In that file the notes carry `<accidental>`, beams, and
directions (dynamics, an 8va as `<octave-shift>` with the notes at their
sounding pitch) as homr main writes them; `<alter>` is still the sounding
alteration of every note.

Our model's reading stays the yardstick. Nothing short is delivered quietly:

- Quarter tones keep the page on our model (`staves.pairModel` "first: quarter
  tones"), as two instruments do ("first: two instruments"): homr main has no
  quarter tones. From 0.7.2 that takes a quarter-tone key (the first or a
  later one) on two staves or more, or one quarter-tone sign on one letter (a
  half-flat on E, say, in any octave) in three bars or more, a bar of each
  staff counted. Our model writes a false half-sharp now and then, and up to
  0.7.1 one such sign anywhere moved a whole piano page off homr main. Below
  that, homr main reads the page and each bar where only our model read a
  quarter tone says so (`signsDiffer`, below); a quarter-tone key it read on
  one staff only puts the key's signs on every bar of that staff's system.
  `staves.quarterToneEvidence`
  says what our model read when it read any: `keyStaves`, `signBars` and the
  `sign` that has them.
- In such a bar (0.7.3) our model's quarter tone is also written into homr
  main's note when one note can take it: a note of that letter and octave on
  that staff in that bar, as many as our model read there (or a single one,
  where every note of ours of that letter has the sign), with no sign or a
  sign the same way (homr main reads a half-sharp as a sharp now and then).
  Its `<alter>` becomes 0.5 or -0.5 and its `<accidental>` quarter-sharp or
  quarter-flat, and the later signs of that letter in the bar are set again
  as homr main sets them. The bar still says `signsDiffer`; its row says
  `quarterTonesAdded` and `staves.quarterTonesAdded` counts them. Where homr
  main read no such note, two that could take it, or one with a sign the
  other way, nothing is written; nor where our model gave the quarter tone
  less than 0.5, or read it in a quarter-tone key on too few staves to keep
  the page (that key already doubts every bar of its line). Nothing is
  written on a page where our model read such a quarter tone (0.5 or more,
  not a weak key's sign) in fewer than two bars, a bar of each staff
  counted: a lone false half-sharp on a Western page stays a doubt. A note
  tied on from the bar before, or tied out of the bar, is left; a note tied
  on within the bar takes the same alteration, and when homr main read the
  tied note the other way nothing is written. Should writing fail, the bar
  is left as homr main read it, with its doubts (`staves.quarterTonesFailed`
  counts such bars).
- Our model's own reading of a staff can miss that comparison: when it
  counted the two staves of a system differently, the page keeps only one
  of them there, and when its bars of a staff are not the bars homr wrote,
  that staff's rows hold no notes. Up to 0.7.3 a quarter tone our model read
  there went out as homr main's sharp or natural, with no doubt. From 0.7.4
  the quarter tones our model read on such a staff of a system (its own
  reading of that staff, bar by bar when it read as many bars there as homr
  main, else on every bar of the system) are said in `signsDiffer` on homr
  main's bars, and the row lists them in `quarterTonesUnseen`
  (`staves.quarterTonesUnseen` counts the rows). They are never written.
- When homr main fails, gives no answer within `NAWTARA_READER_PAIR_TIMEOUT`
  seconds (default 45), reads no note, or writes other parts, staves or
  systems than our model found, the page is our model's reading and says
  "first: pair model failed" (`staves.pairFailure`: why, in a few words).
  From 0.7.3 that reading delivers none of the quarter tones our model read
  (they were too few to keep the page on our model): each is written as the
  half step our model gave next most, or a sharp for a half-sharp and a flat
  for a half-flat, and its bar and staff says `signsDiffer` with the sign
  (`staves.quarterTonesHeld`: how many). A note tied to it takes the same
  half step. A quarter-tone key in that reading becomes the half-step key
  the same way, and its line's bars say the key's signs as above
  (`staves.quarterToneKeysHeld`: how many keys).
- A page of braced pairs whose lower staves hold no note in our model's
  reading (the left hand rests on the page, or our model lost it) was read
  as a melody up to 0.7.2, with no doubt. From 0.7.3 it goes to homr main as
  any piano page does (`staves.quietPiano`); when homr main fails, it is
  "first: pair model failed" as above.
- A lower staff homr main did not read in a line where our model read one
  (homr's staff finder lost it) is filled with our model's notes of that staff
  when both read as many bars in the line. Those bars say `missing` (the
  staff) and that staff's row has `readBy` "first". When the bar counts
  differ, the bars say `missing` and the staff is a rest nobody prints there
  (0.7.1; 0.7.0 left it empty, so every such bar was short on that staff).
- A staff of a line that neither reading holds (the photo cuts it, or both
  staff finders lost it) is said as 0.6.0 said it (0.7.1): the line's bars say
  `missing`, the staff is a rest nobody prints there, and its clef, which the
  file first states where the staff's notes begin, is stated in the first bar
  too. A filled staff gets the clef our model read for it.
- homr main's reading is held to three checks of its own (0.7.1). A page that
  fails one is not delivered: it stays our model's reading and says "first:
  pair model failed", with the reason in `pairFailure`.
  - Clef: a staff holds notes before any clef is stated for it. Kept when the
    clef homr main states later for that staff is the one our model read at
    the start (homr main missed the first line's clef): the first bar then
    states it.
  - Hands: a pair starts with an F clef over a G clef, and is F over G where
    both staves first hold notes (the staves were taken in pairs one staff
    off; a first line with one staff, cut by the photo, is not that). None
    in 233 saved readings.
  - Time: on a page of four bars or more (`OFF_MIN_BARS`), three bars in four
    or more (`OFF_SHARE` 0.75) do not fill the time the file states on some
    staff (a staff's longest voice, as a MusicXML reader measures it; a short
    first or last bar is a pickup or a closing bar; a staff with nothing in a
    bar of a line it plays in does not fill it). homr main reads a time
    signature's lower figure only and takes the upper one from the bars, and
    the server restates a time that four bars in five of the upper staff
    contradict by one same length; so when the upper staff's bars agree so
    (`COMMON_SHARE` 0.8) the count is taken against that length instead. On
    214 saved readings the share of such bars is 0 to 0.38.
- A line where the two read different numbers of bars says so on each of its
  bars (`barCounts`: `pair` and `first`).
- A bar and staff where our model read an accidental sign homr main did not
  says `signsDiffer`, as in 0.6.0. A note homr main gave no sign, with less
  than 0.9 for "no sign", is listed there too as its letter and a question
  mark (`E?`): a sign may be there that homr main does not know.
- A staff's line that the two begin in another clef or key (the clef and key
  in force where its notes begin; a key of no sign and no key are alike; an
  octave clef is the plain one) says so on every bar of that line, on that
  staff (`headerDiffers`: `clef`, `key` or both): one of the two readings has
  its notes a third off, or lost the key's signs (a staff read in another
  clef and with no key passed with no doubt). The key is compared on every
  staff; the clef on every staff but a pair's lower staff, whose clef changes
  often: on the pair pages read, where the two readings differed on a lower
  staff's clef, homr main's was the right one. A lower staff's clef misread
  passes with no doubt, as before. Where homr main states no clef
  before a line, the clef it will be given (our model's first on that staff)
  is the one compared. Not compared: a clef or key changed from a line's second
  bar on, a line our model has no row for on that staff, and the clef of a line
  where our model states none. For the record only, each line's
  first row on a staff keeps `header`: the clef and key both readings have
  where the line begins (`main`, `first`) and after the line before
  (`mainBefore`, `firstBefore`); nothing is doubted from it.

`conf.json` keeps its shape: per bar and staff `minProb`, `minSignProb` and
`notes` are homr main's own (the softmax of its decoder's outputs; its rhythm
probabilities peak near 0.9). On such a page `minSignProb` also counts a note
homr main gave no sign when it gave "no sign" less than 0.9: a sign may be
there (a half-flat it does not know). `barCounts` is for the record, not a
doubt: our model miscounts dense piano bars. `staves.keys` state its keys the way our model's
pages do, `signatures` lists the time signatures its file states (from 0.7.11
with their probability and `figures`, sure only where two of the page's signatures read the same; before,
with none), `staves.firstSystems` is what our model found, and `seconds.pair`
is the time homr main took. `layout.json` holds our model's bar boxes for the
lines both read as many bars on; the bars of a line they count differently
have no box (0.7.0 left the file out when any line differed). `models.pairEncoder`
and `models.pairDecoder` are the short hashes of homr main's staff model.

A page that begins with no time signature: homr main writes one all the same,
made up from the bars' lengths. From 0.7.11 it is taken out of `page.musicxml`
(`staves.timeNotRead` is true): the page states no metre, as a page our model
reads alone does. The rows' `expected` and `addsUp` still measure the bars
against it.

A page with no braced pair is read exactly as by 0.6.0: the same
`page.musicxml` and `conf.json`, byte for byte but for the version, the model
hashes and the seconds.

## The 0.6.0 pair model (optional)

`--pair-models DIR` (or `NAWTARA_READER_PAIR_MODELS`), used only when
`--pair-homr` is not given, names a second model
folder (`encoder.onnx`, `decoder_fused.onnx`) that reads the staves of a braced
pair (and a song's piano); every other staff is read by `--models`. It is meant
for homr 0.7.0's own published weights, which read chords and second voices
better than a model fine-tuned on melodies (NOTICE: where they come from;
`tools/export_homr_onnx.py` converts them). They have no quarter tones: the
first model reads every staff of the page's pairs, its single staves and a
song's voice first, and quarter tones in them (as for homr main above: a key on
two staves, or one sign in three bars; 0.7.1 and earlier took any one) keep the
whole page on the first model
(`NAWTARA_READER_PROBE_LOWERS=0` checks the upper staves only). Otherwise each
bar where the first model read an accidental sign the second did not (a
half-flat the second took for nothing) says so in its staff's row
(`signsDiffer`), for the caller to doubt. A page the second model fails on, or
reads with no note, is read by the first model alone, from the readings it
already made (`staves.pairModel` "first: pair model failed"). The second model
is loaded on the first page that sends it a staff. `conf.json` says which read the pairs
(`staves.pairModel`) and names both model sets (`models.pairEncoder`,
`models.pairDecoder`).

From 0.6.0 every note's value counts in a part's divisions, not only each
chord's shortest (homr wrote a backup of 0 for a longer note held in a chord in
a finer value, and the page was lost).

From 0.7.3 a grace note read in a tuplet value (a grace in a triplet) gets the
note type homr gives the other notes of that value; 0.7.2 lost the page to it
(`page not read: KeyError`).

A page with no braced pair is read exactly as by 0.5.3.

## Reading the MusicXML

Every note states its sounding alteration in `<alter>`, the key's included. A
page our model read has no `<accidental>` element (a page homr main read has
them, and they add nothing to `<alter>`): a bare E under a key that flattens E
by a half is a natural E. Do not apply the key signature to bare notes again. A
start-repeat sign closes the bar it is met in, so a staff that begins with one
has an empty bar in front.

## Small music on a wide image

From 0.5.1, a one-line strip or a page whose music is small for the image's
width (wide margins, two pages side by side, a screen capture) is padded or
scaled before homr looks for staves, so its staff spacing reaches about 20 px
at the net. Other images are read as before (NOTICE, item 17).

From 0.5.2, a page where homr finds two staves that overlap is read instead of
stopping with an OpenCV resize error (NOTICE, item 18).

From 0.5.3, the dark bands of a phone screenshot (a sheet shown in a dark app,
with the status bar above and the app's buttons below) are cut off before the
page is read; boxes in `layout.json` are still on the image you gave
(NOTICE, item 19).

From 0.7.6, a page is enlarged more than about three times only where five
lines that close together, and no more than five, are seen side by side: the
grain or the pixel rows of a photo of a phone screen, or a page in uneven
light, no longer make it 6000 px wide and minutes slow. And where the light falls off towards a dark edge, the dim part
of the page stays when the dark beside it is cut off (NOTICE, items 17 and 19).

From 0.7.6, the edge of a page is not taken for a brace. A screenshot's border
or a black frame runs past every staff; homr saw pieces of it as strokes that
join staves, so a melody's lines came back as a piano's two hands, or several
of them as one group of which only the top line was read. A stroke that goes on
more than five staff spaces beyond the staves it touches joins nothing
(`pairs.page_edges`). A long line that ends on a staff still joins: it is the
system's line of a song whose voice staff was cut off or not found.

From 0.7.7, a pencil stroke from one piano system down to the next does not make
them one. homr took the two for one bracketed group, of which only the first system
was read. A group of two pairs or more is now cut wherever no line at the staves'
left end joins two neighbours (`pairs.untie`); two pianos under one system line stay
one group, also where that line is worn or broken. `conf.json` says how many cuts were
made (`staves.systemsUntied`) and, unless homr main read the page with the same
systems, marks every bar of the systems concerned (`bars[].untied`). A page cropped so
that its left line is gone is cut too, and a straight stroke drawn along the left end
still ties two systems.

From 0.7.11, which staves make a system is checked before they are read (NOTICE,
item 31; needs `--pair-homr`): a song's voice and right hand are no longer taken
for its piano, a staff homr lost in a system of three or more is looked for, and a
page of four voices or two pianos is read whole. `conf.json` says so
(`staves.regrouped`, `stavesFilled`, `staffParts`), and the bars of a system with
staves that were found and not read carry how many (`bars[].partsLeftOut`).
Every page grouped otherwise than homr 0.7.0 groups it, or of which a line is left
out, holds `staves.groupedTwoWays` (what happened, a list) and the same mark on its
bars (`bars[].groupedTwoWays`): doubt those. From 0.7.12 only the bars of the systems
grouped otherwise have it (`staves.systemsChanged`: which `lines`, `of` how many), every
bar where a line is left out or the bars do not tell their line; and a line at the left
end that runs on past the staves, a screenshot's frame, joins nothing. A page of which homr reads the same single
staves from both groupings does not.

From 0.7.11, a piano page on which homr main's reading and our model's cannot be
compared, or whose bars do not fill their time, is delivered as homr main read it,
no longer as our model did. It still says "first: pair model failed": doubt every
bar (`staves.pairFailure` has the reason; NOTICE, item 32).

From 0.7.6, where homr main reads a page of pairs as two parts of one staff (a
hymn, its two staves under one line with no brace), the two parts are taken as
that pair, under the same checks as any other (`main_pairs._as_pair`;
conf.json `staves.pairFromTwoParts`). Parts with different numbers of bars are
still refused and the page doubted.

From 0.7.7, a page of one-staff lines that prints its clef and key on the first
line only (a lead sheet, a jazz chart) keeps them on the lines below: each such
line is read once more with a picture of the last printed clef and key in front
of it, at most 14 lines a page. Where most lines print their clef, none is read so; one
whose clef is unsure is only marked. A line with something left of its staff (a boxed
number) is first read with that blanked, nothing put in, and is left unmarked when that names
surely the clef of the line above, with its key and the same notes. All of it together
adds about 15 seconds to a page at most; lines over the limit are "unsure". An error
leaves the page as first read. conf.json says it per bar (`clef`: "carried", the same clef
and notes, the key's signs aside; "changed", the same clef with other notes in this bar, or in the line
where the two readings hold another number of bars; "moved", it
had been read in another clef; "unsure", the clef or key could not be told and the first
reading stands) and per line (`staves.clefs`, `staves.clefSeconds`). See `nawtara_reader/line_clefs.py` (NOTICE, item 23).

From 0.7.8, a frame drawn in grey, a frame line that leans on a tilted photo,
or the paper's edge is not taken for a brace either: a stroke followed as pale
ink that runs past the staves on to the top or the foot of the picture joins
nothing. A shaded margin or a crease beside a system line never makes that line
an edge. A tablature under a staff (six evenly spaced lines, fret numbers) is
left out, as an empty lower staff is: its music is on the staff above
(`pairs.page_edges`, `pairs.tablature`; NOTICE, item 25).

From 0.7.8, the reader switches off onnxruntime's usage events
(`ORT_DISABLE_TELEMETRY=1`, unless it is set already), for homr main's process
too (NOTICE, item 26).

From 0.7.9, bar repeat signs: the sign that repeats the bar before (a slash between two
dots), or the two or four before (two or four slashes over a bar line), is a word the model
does not have. It is found on the page with rules on the image, no model
(`nawtara_reader/bar_repeats.py`), and painted over before the model reads: a whole-bar rest
in each of its bars on its line, the bar line through a sign of two or four bars kept. A sign
is painted only when its bars hold nothing on the staff but the sign (what stands above or
below the staff is not looked at); else nothing is painted (`painted` false). conf.json lists
every sign found, painted or not (`barRepeats`, with `bars`: their places in the reading,
null where they could not be told), and marks the bars of each sign it could place
(`barRepeat` on their rows of `bars`: `count`, how many bars the sign stands for; `of`, which
of them this is; `sure`, whether the count is certain; `slashes`, `onBarLine`). Unlike the
rest of conf.json, the places are taken from `layout.json` (the box of the bar read around
the sign, when none of homr's bar lines stands inside that box, 1.5 spaces or more from both
its edges, the bar line under the sign, the line's closing bar line and a start repeat opening
the line's first bar, the sign's, within 12 spaces of the staff's start, left out; else the bar
lines before it). A sign placed by the bar lines before it after the box that held it was
refused is not sure (`boxRefused`), and the bars beside its bars are marked
`{"sign", "placed": false}`. A painted sign whose bars cannot be told marks every
bar of its staff `{"sign", "placed": false}`, for the server to doubt; an unpainted one whose
bars cannot be told marks nothing. A sign's bars stop at a bar line closer than 12 spaces to
the end of homr's staff: the stretch past it is taken for margin, unless it is 8 spaces or
wider, four of its five staff lines stand out inked over most of it, and a bar line stands
at its end (then it is a bar). Such a sign stands for fewer
bars on its line than it shows, its count is not sure, `next` on the sign says how many of its
bars fall on the next line, and nothing past the bar line where its bars stop is touched. A
sign whose last bar ends where homr's staff ends, with no bar line seen there, is not sure
either, nor is a sign found inside a bar with a figure printed above it (a number of one or
two digits, perhaps in brackets: a count, or a number of a series; or the "2" or "4" of a sign
of two or four whose bar line was not seen; not a word, and not the "2" over a sign of two
centred on its bar line, its own count), nor is a sign in a bar of the reading that a rest of
several bars was also placed in (`multiRest.read`: the bar line between them missed; its mark has
`multiRest`; a bar only stated near a rest that could not be placed is not one). A figure is looked for wholly below 4.5 spaces above
the staff and below the middle of the gap to the staff above. A sign with `next`, a sign over a bar line whose count is not sure, and a painted sign
over a bar line that could not be placed mark, when their staff is known, every bar after
them on it `{"placed": false, "after": true}` and the next line's first bars `{"placed":
false, "next": true}`, for the server to doubt. On a page's last line there is no next line:
how many bars fall past it goes to `barRepeatsNextPage`. A column inked over most of the
staff's height in the middle of a sign (a bar line the finder missed) makes the sign one over
that bar line, its count not sure; such a column more than a space from the bar line under a
sign makes its count not sure. The bar line through a sign, and such columns, are redrawn by
the paint; a fainter or more broken bar line in the sign's box may be painted out. Ink beside
two strokes that may be a sign of four makes a two-stroke count not sure. A two-stroke sign
whose bars beyond both of its own hold nothing on the staff is taken as a sign of four, count
not sure: all four bars are marked and a rest is painted into the two it was found over only.
Two signs in one bar of the reading (a piano's two staves) are both kept (`others`). An error
while painting after a sign was painted (`barRepeatsError` "painting stopped") or while
marking after a paint marks every bar of the page `{"placed": false, "error": true}`; one
before anything was painted leaves the page as it stands ("not looked for").
`page.musicxml` holds the rests: the server copies the bars repeated.

Rests of several bars (`nawtara_reader/multi_rests.py`): a part that rests for several bars
prints one bar for them, a thick bar on the middle line closed by a short stroke at each end,
the number of bars over it. The model reads that bar as one bar of rest, or a rest of the wrong
length, and does not read the number. The shape is found on the page with rules on the image
(a page read in pairs is not looked at). **What this version delivers:** the bar the shape stands
in becomes a rest with no number (`<multiple-rest/>`), which the server delivers as one bar and
doubts, so the bars missing there are said, never hidden. Its number is read with homr main's
number model, `numbers_v1.onnx` (NOTICE, "homr main's model files"), loaded only when a shape is
found, once a run: the file named by `NAWTARA_READER_NUMBERS`, else the one in homr main's tree
(`NAWTARA_READER_PAIR_HOMR`, else vendor/homr-main). The number read is recorded in conf.json and
not used: no number is taken as sure in this version (`COUNTS_MAY_BE_SURE` off), as a faint digit
can be lost with nothing on the page to show it. The model's own rests of N bars (a `rest_Nm` it read,
a shape found there or not) lose their N too: one bar, doubted (`multiRestsModel` and the row's
`multiRest.model` keep the N read; a number the finder read is the row's `multiRest.count`; the
record's `done` says "count not used" when a number was read, "count not read" when none was). With it on (not shipped), a number read surely (of
three reads half a space apart, two or more give it at 0.6 or more and none gives another, and
the figure over the rest agrees: as many marks side by side as the number has digits, no other
ink touching them, and as wide as that many digits: the model can lose a digit; a 1 is never
sure) makes the bar the shape stands in (the bar box of layout.json that holds it) a rest
of that many bars in `page.musicxml` (`<multiple-rest>N</multiple-rest>`, no note), which the
server makes N bars. A number not read surely makes the bar a rest with no number
(`<multiple-rest/>`): the server makes it one bar and doubts it. A shape in
a bar read with notes too leaves that bar as read with the rest stated, no number: the server
doubts it. A shape no bar box holds (the bars of that part of its staff not placed, or between two
boxes) makes no bar longer: the bars it may be in are stated the same way and doubted: the two
boxes beside it (or both boxes holding it, or a box of notes holding it and its neighbour on the
rest's side), notes read in them or not. Where the bars of its part of the staff have no box, those are the bar of its estimated place (the bars
there taken as equally wide) and both its neighbours, notes read in them or not (the model can
read the rest's own bar as one long note), and the bars read as rests up to three bars from it;
all of those bars when they are four or fewer. Else, those read with no pitched note or as one long note (the rest can be read as either), else all.
conf.json lists every shape
(`multiRests`: where it is, the reads, the figure's width for its height, `count`, `sure`, its bar
and what was done) and keeps the
model's own fields of a row it changed (`multiRest.read`). An error is said in `multiRestsError`:
"not looked for" (finding failed) leaves the page as read, as a reader without the finder
would; any later failure ("not written", "not finished") has the server doubt every bar, of the
whole piece when it has several pages. Not covered: rests printed in the old style (separate signs for 2, 3, 4 or 8
bars) are not found and go out as the model reads them; a number over the server's limit (32) is
delivered as one bar, doubted.

## Licence

GNU Affero General Public License v3.0 (`LICENSE`), because it contains homr,
which is under the same licence (`vendor/HOMR-LICENSE`). If you run a modified
version as a network service you must offer its source to its users. See
`NOTICE`.
