"""The page's scale before homr finds staves (0.5.1).

Installed by page.setup() right after `import homr.main as M`; homr's files are not edited.

Why: homr resizes every image to 1920 px wide before its segmentation net.
Music that is small relative to the image's width (a page padded or framed wide, two pages side by side, a desktop or
video frame, a one-line strip) then reaches the net with a staff spacing of 3.5-6 px; at about 6 px staves start to
drop out, at 3.5-4 px homr says "No staffs found". Measured on 12 corpus pages padded 2-5x wide: staves found
102/83/35/0 of 103 -> 103/103/103/103 with this change; one-staff strips 31 -> 35 of 40 pages read.

What it does:
  1. a short image (height < 1/4 of its width: one or two staves cropped tight) gets a white margin of one image
     height above and below and 5 % left and right;
  2. the staff spacing is estimated from the image (run-length vote: commonest dark run = line, commonest light run
     between dark runs = space); when it would be under 12 px at homr's 1920 px width, the image is resized to the
     width that brings it to 20 px instead (at most 6000 px wide). Otherwise homr's own resize runs unchanged, so a
     page read today is read exactly as today.
"""
import cv2
import numpy as np
from PIL import Image

TARGET_SPACE = 20.0
MIN_SPACE_AT_1920 = 12.0
MAX_WIDTH = 6000
SMALL_AT_1920 = 6.0   # a space under this at 1920 px wide (enlarged over 3 times) is dropped where no staff shows it (0.7.6)
BLOCK = 12            # a staff is looked for in the mean of this many columns: grain goes, a line stays, also a blurred one
BLOCKS = 5            # ...in at least so many blocks side by side (one in between may miss)
STEP = 1.0            # ...each line darker than the spaces beside it by this many grey levels
ALONE = 0.5           # ...and the pitch under this share as strong above and below them: a staff ends, the pixel
                      # rows of a photographed screen go on
INK = 0.85            # ink is darker than this share of the paper around it


def _grey(img):
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return 255 - g if np.median(g) < 110 else g


def _runs(column):
    """Where the dark runs of a 0/1 column start and end."""
    d = np.diff(np.concatenate([[0], column, [0]]).astype(np.int8))
    return np.where(d == 1)[0], np.where(d == -1)[0]


def _vote(b):
    """The staff space of a 0/1 page (1: dark): commonest dark run + commonest light run between dark runs."""
    h, w = b.shape
    dark, light = np.zeros(h + 1, np.int64), np.zeros(h + 1, np.int64)
    for c in b[:, :: max(1, w // 400)].T:
        st, en = _runs(c)
        if len(st) < 3: continue
        np.add.at(dark, np.clip(en - st, 0, h), 1); np.add.at(light, np.clip(st[1:] - en[:-1], 0, h), 1)
    if light[1:].sum() < 50: return None
    t = int(np.argmax(dark[1: max(2, h // 20)]) + 1); sp = int(np.argmax(light[2: max(3, h // 10)]) + 2)
    if light[sp] < 0.02 * light[1:].sum(): return None
    return t + sp


def _ink(g):
    """The page's ink against the paper around it (not one threshold for the whole picture): 0/1. Thin grey
    lines in falling light, on a dim screen or beside black bars stay ink."""
    h, w = g.shape
    small = cv2.resize(g, (max(8, w // 8), max(8, h // 8)), interpolation=cv2.INTER_AREA)
    paper = cv2.resize(cv2.medianBlur(small, 31), (w, h), interpolation=cv2.INTER_LINEAR)
    return (g < INK * paper.astype(np.float32)).astype(np.uint8)


def _longest(hit):
    """The most blocks side by side that hold a hit, at heights 1 px apart at most from one to the next (a staff
    may slope or curl); one block in between may miss (a bar line, a chord)."""
    def near(r): return np.maximum(r, np.maximum(np.append(r[1:], 0), np.append(0, r[:-1])))
    best, before, last = 0, np.zeros(len(hit), int), np.zeros(len(hit), int)
    for column in hit.T:
        now = np.where(column, 1 + np.maximum(near(last), near(before)), 0)
        best, before, last = max(best, int(now.max())), last, now
    return best


def five_lines(g, space):
    """In how many blocks of BLOCK columns side by side the grey picture shows a staff: five lines `space` px
    apart (dark or light ones), and not the same pitch going on above and below. 0 where such a pattern runs on
    further than the staff does."""
    h, w = g.shape
    if w < BLOCK: return 0
    mean = g[:, : w // BLOCK * BLOCK].astype(np.float32).reshape(h, w // BLOCK, BLOCK).mean(2)
    pad, staff = int(np.ceil(6 * space)) + 3, int(round(5 * space))
    mean = np.pad(mean, ((pad, pad + staff), (0, 0)), mode="edge")
    n = h + 2 * pad - 2                                       # every height the first line may have
    def at(y):
        i = int(y); return mean[i:i + n] * (1 - y + i) + mean[i + 1:i + 1 + n] * (y - i)
    half = [at(k * space / 2) for k in range(9)]              # line, space, line, ... line
    steps = np.stack([half[k] - half[k - 1] if k % 2 else half[k - 1] - half[k] for k in range(1, 9)])
    strength = np.abs(steps.mean(0))
    around = strength.copy()                                  # the strongest within half a space
    for j in range(1, int(np.ceil(space / 2)) + 1):
        around[j:] = np.maximum(around[j:], strength[:-j]); around[:-j] = np.maximum(around[:-j], strength[j:])
    above, below = np.zeros_like(around), np.zeros_like(around)
    above[staff:], below[:-staff] = around[:-staff], around[staff:]
    alone = np.maximum(above, below) < ALONE * strength
    goes_on = np.minimum(above, below) >= ALONE * strength
    best = 0
    for five in (steps.min(0) > STEP, steps.max(0) < -STEP):
        if not (five & alone).any(): continue
        found = _longest(five & alone)
        if found > best and found > _longest(five & goes_on): best = found
    return best


def _staff_at(g, space):
    """Whether a staff is seen at a voted space, which may be a px off."""
    return any(five_lines(g, space + off) >= BLOCKS for off in (0, 0.5, -0.5, 1, -1) if space + off >= 2.5)


def _on_its_side(g):
    """Whether staves are seen running down the picture: of any space, for the vote across them says nothing."""
    lying = np.ascontiguousarray(g.T)
    most = round(18 * lying.shape[1] / 1920) + 1              # large music on a page: 18 px at 1920 along its lines
    return any(five_lines(lying, space) >= BLOCKS for space in range(3, most + 1))


def _black(g):
    """One threshold for the whole picture (Otsu's): 0/1."""
    return cv2.threshold(g, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]


def staff_space(img):
    """The staff space in px, or None when it cannot be told (homr's own resize then runs).

    A vote that would enlarge the page is also what other things vote: the grain of a photo of a phone screen, a page
    in uneven light (read at 6000 px wide until the time ran out, 0.7.6), and the beams and letters of a small
    screenshot whose staff lines are too pale for one threshold (enlarged too much, a staff comes apart into two). So
    such a vote counts only where a staff of that space is seen in the grey picture (five_lines: a small blurred page
    in a wide frame still shows one). Else the vote is taken again on the ink against the paper around it, and needs
    its staff too. With no staff at either, the first vote stands unless it is under SMALL_AT_1920: a small soft
    picture shows no staff line by line, and not enlarged it loses whole staves. Not on a page on its side
    (_on_its_side): enlarging it takes most of a minute, and nothing can be read of it as it lies."""
    raw = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    space = _vote(_black(_grey(raw)))
    if space is None: return None
    at_1920 = space * 1920 / raw.shape[1]
    if at_1920 >= MIN_SPACE_AT_1920 or _staff_at(raw, space): return space
    again = _vote(_ink(raw))
    if again is not None and _staff_at(raw, again): return again
    return space if at_1920 >= SMALL_AT_1920 and not _on_its_side(raw) else None


def add_margin(img):
    h, w = img.shape[:2]
    if h >= 0.25 * w: return img
    g = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); bg = int(np.percentile(g, 90))
    return cv2.copyMakeBorder(img, h, h, int(0.05 * w), int(0.05 * w), cv2.BORDER_CONSTANT, value=(bg, bg, bg))


def install(M):
    """Patch homr.main (imported as M): margin at load, spacing-aware resize."""
    _imread, _resize = M.cv2.imread, M.resize_image

    def imread(path, *a):
        im = _imread(path, *a)
        return im if im is None else add_margin(im)

    def resize_image(im):
        sp = staff_space(im)
        if sp and sp * 1920 / im.shape[1] < MIN_SPACE_AT_1920:
            tw = int(min(MAX_WIDTH, 1920 * TARGET_SPACE / (sp * 1920 / im.shape[1])))
            return np.array(Image.fromarray(im).resize((tw, round(im.shape[0] * tw / im.shape[1]))))
        return _resize(im)

    M.cv2.imread = imread
    M.resize_image = resize_image
