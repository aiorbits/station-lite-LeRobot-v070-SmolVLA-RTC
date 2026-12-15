"""DUPLO recognizer: from ONE head-camera picture, list every piece on the three grids and the pad.

    pieces = recognize(head_image)
    -> [{"grid": "right", "cell": "R2", "colour": "yellow", "shape": "2x4", "angle_deg": 45,
         "on_pad": False, "confidence": "high", "note": "", "px": 301, "cx": 355.1, "cy": 223.4}, ...]

Rules (all numbers measured 25 Nov on 163 labelled recordings + 37 labelled test photos):
  colour    duplo_detect.colour_mask (yellow ignores the darker brown pad, teal hue >= 70)
  cell      nearest cell centre: R1-R9 (teacher's), L1-L9 (median of the 64 left recordings,
            spread +-1 px), M1-M3 (middle strip between L3 and R1), PAD = the cork pad box
  shape     by colour, from pixel count + outline length/width:
              yellow  2x2 141-201 px, square | 2x4 249-332 px, long
              teal    1x2 38-69 px | 2x2 103-120 px, square | 2x4 139-250 px, long
              red     squares only: plate 137-164 px vs 2x2 159-183 px in one photo session
                      -> best guess + confidence "check": the wrist camera settles it at grip
                      height (outline 57 px plate vs 69 px 2x2, 9/9 vs 9/9 apart in the demos)
  angle     long pieces: outline direction 0 / 90 / -45 -> "45" / +45 -> "135" (the naming of
            the 25 Nov photos; the right-arm recordings call +45 "45")
            squares: straight 0, or diamond 45 when the faces are turned > 22 deg
  touching  a blob too big for one piece of its colour is split by eroding it until it breaks
            into parts, then giving every pixel to the nearest part (24 Nov photo: teal 2x4 R4 +
            teal 1x2 R5 came out as one 295 px blob)
  lying     NOT detectable from the head camera (a 2x4 on its side measured like an upright
            one); flagged later with the wrist camera.
"""
from __future__ import annotations

import math

import numpy as np

import duplo_detect
from build_grasp_replay_cases import HIGH_CAM_GRID_CENTERS_PX

CELLS = dict(HIGH_CAM_GRID_CENTERS_PX)
CELLS.update({
    "L1": (275.7, 218.8), "L2": (291.8, 219.2), "L3": (308.0, 219.2),
    "L4": (274.8, 234.0), "L5": (291.3, 233.7), "L6": (307.8, 234.1),
    "L7": (273.7, 249.2), "L8": (291.1, 249.5), "L9": (307.3, 249.7),
    "M1": (323.0, 221.0), "M2": (323.0, 235.5), "M3": (323.0, 251.0),
})
PAD_BOX = (304, 174, 341, 208)          # cork pad in the head image (u0, v0, u1, v1)
TABLE_ROI = (255, 170, 392, 270)
# 8 Dec (run 094413, the freeze before the last brick): with the hand over the middle box, the red CONTAINER (~4,500 px)
# counted as touching bricks and was split pixel by pixel in every look, by several threads at once: 20-28 s a look on
# the robot. All 9 cells full of touching red 2x2s = ~2,000 px, so a bigger blob is never bricks. None = as before.
BIG_BLOB_PX = 2500
# 8 Dec (user: "anything after the grids is not a brick"): container mode looks only at the grids. The picture above this
# row is ignored (container's lower edge ~197, top cells' centres 219-223). Cork pad mode still needs that area: the pad.
GRIDS_ONLY_TOP = 200
MAX_DIST_TO_CELL_PX = 12.0
MIN_PIXELS = 20
GRID_OF = {"R": "right", "L": "left", "M": "middle"}

# per colour: largest single piece (px; split above this), smallest real piece (px; smaller blobs
# are the red "SP" logo, 61-69 px, or bits of the cork pad that pass as yellow, 24-91 px), and
# typical piece sizes used to cut touching pieces apart (photos + recordings, 25 Nov).
MAX_SINGLE_PX = {"yellow": 360, "blue": 285, "red": 230}
YELLOW_2X4_MIN_PX = 235      # below this a yellow brick is 2x2-sized (2x2 <= 201, 2x4 >= 283 px)
TEAL_2X4_MIN_PX = 130        # teal 2x2 <= 120, teal 2x4 >= 139 px
LONG_ASPECT = 1.9            # a really long, thin outline (a 2x4 cut off at the image edge) stays a 2x4
# 27 Nov: a yellow 2x4 that is partly hidden (arm, cable) or at 90 deg in the middle strip (grey table) shows only
# 186-231 px, under the 2x4 size, and was called a 2x2 (5 robot photos + middle take M5: 222 px, 12 x 21 px, 1.75
# long). From YELLOW_LONG_MIN_PX up, an outline LONG_ASPECT_BIG longer than wide is a 2x4; a 2x2 stays under ~1.3
# even lying on its side. Smaller blobs (74-110 px: a 2x2 mostly under the arm) keep the 1.9 rule.
YELLOW_LONG_MIN_PX = 150
LONG_ASPECT_BIG = 1.55
MIN_PIECE_PX = {"yellow": 70, "blue": 20, "red": 110}
# yellow was 120 until 26 Nov: under the robot-room light a yellow 2x2 turned 45 deg measured only 74-111 px
# (part of it falls into the red mask), so it vanished from the map (run 121143: R1, L4, L5). Cork bits that
# pass as yellow sit on/next to the pad (strict mask there) or >30 px from any cell centre. Scores unchanged.
MIN_PIECE_PX_ON_PAD = {"yellow": 75, "blue": 20, "red": 110}   # strict yellow there: 2x2 ~84-100 px
TYPICAL_PX = {"yellow": {"2x4": 300, "2x2": 175}, "blue": {"2x4": 235, "2x2": 112, "1x2": 55},
              "red": {"2x2": 165, "plate": 150}}
RED_PLATE_MAX_PX = 158                  # guess only; 150-168 = "check"
RED_UNSURE = (150, 168)


PAD_STRICT_MARGIN_PX = 5


def _masks(img):
    import cv2
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    masks = {c: (duplo_detect.colour_mask(hsv, c) > 0).astype(np.uint8) for c in ("yellow", "blue", "red")}
    # On and right around the cork pad, yellow must be strongly saturated and bright: the cork's
    # bright spots pass the normal yellow (and leaked into a 2x4 at M1/L3 just below the pad).
    u0, v0, u1, v1 = PAD_BOX
    m = PAD_STRICT_MARGIN_PX
    ys, ye, xs, xe = max(0, v0 - m), v1 + m, max(0, u0 - m), u1 + m
    strict = cv2.inRange(hsv[ys:ye, xs:xe], (16, duplo_detect.YELLOW_STRICT_MIN_SAT, duplo_detect.YELLOW_STRICT_MIN_VALUE),
                         (36, 255, 255))
    masks["yellow"][ys:ye, xs:xe] = (strict > 0).astype(np.uint8)
    return masks


def _size_error(parts, colour):
    """Worst part's distance to the nearest real piece size (0 = every part is exactly a piece)."""
    sizes = list(TYPICAL_PX[colour].values())
    return max(min(abs(int(p.sum()) - k) / k for k in sizes) for p in parts)


THREE_WAY_GAIN = 0.02     # three parts must fit the piece sizes at least this much better than two


def _split(component, colour):
    """Split a blob of touching pieces. First try straight cuts along and across the blob's main
    axis and keep the cut whose two halves best match real piece sizes (works for pieces end to
    end or side by side, 25 Nov scenes 26/29/30); fall back to erosion seeds (a thin neck).
    27 Nov: three touching pieces of one colour (teal 2x4 + 2x2 + 1x2, run 130613 looks 20-21) were cut
    into only two '2x4's; now one half may be cut again when three parts fit the piece sizes better."""
    best = _cut_split(component, colour)
    if best is None:
        return _erosion_split(component)
    err2 = _size_error(best, colour)
    three = None
    for i in (0, 1):
        sub = _cut_split(best[i], colour)
        if sub is None:
            continue
        parts = [best[1 - i]] + sub
        if min(int(q.sum()) for q in parts) < MIN_PIECE_PX.get(colour, MIN_PIXELS):
            continue
        e = _size_error(parts, colour)
        if three is None or e < three[0]:
            three = (e, parts)
    if three is not None and three[0] + THREE_WAY_GAIN <= err2:
        return three[1]
    return best


def _width_step_split(component, colour):
    """Pieces end to end with different widths (2x4 + 1x2): cut where the blob's width steps
    (25 Nov scene 29: 11-12 px wide for the 2x4, then 5-7 px for the 1x2)."""
    ys, xs = np.nonzero(component)
    pts = np.stack([xs, ys], 1).astype(float)
    centre = pts.mean(0)
    _, evecs = np.linalg.eigh(np.cov((pts - centre).T))
    proj = (pts - centre) @ evecs[:, 1]
    bins = np.round(proj - proj.min()).astype(int)
    width = np.bincount(bins).astype(float)
    if len(width) < 8:
        return None
    # step = the split into two runs of steady width (least spread on each side), each >= 4 px
    best = None
    for k in range(4, len(width) - 3):
        cost = k * width[:k].var() + (len(width) - k) * width[k:].var()
        if best is None or cost < best[0]:
            best = (cost, k)
    if best is None:
        return None
    k = best[1]
    a, b = np.median(width[:k]), np.median(width[k:])
    if max(a, b) / max(min(a, b), 1.0) < 1.4:
        return None
    parts = [np.zeros_like(component), np.zeros_like(component)]
    for (x, y), bn in zip(np.stack([xs, ys], 1), bins):
        parts[0 if bn < k else 1][y, x] = 1
    sizes = list(TYPICAL_PX[colour].values())
    if any(min(abs(int(p.sum()) - t) / t for t in sizes) > 0.65 for p in parts):
        return None
    return parts


def _cut_split(component, colour):
    step = _width_step_split(component, colour)
    if step is not None:
        return step
    ys, xs = np.nonzero(component)
    pts = np.stack([xs, ys], 1).astype(float)
    centre = pts.mean(0)
    cov = np.cov((pts - centre).T)
    evals, evecs = np.linalg.eigh(cov)
    sizes = list(TYPICAL_PX[colour].values())
    best = None
    for axis, other in ((evecs[:, 1], evecs[:, 0]), (evecs[:, 0], evecs[:, 1])):   # along, then across
        proj = (pts - centre) @ axis
        side = (pts - centre) @ other
        for t in np.linspace(proj.min() + 2, proj.max() - 2, 60):
            left = proj < t
            a = int(left.sum())
            b = len(proj) - a
            if a < 5 or b < 5:
                continue
            err = max(min(abs(a - k) / k for k in sizes), min(abs(b - k) / k for k in sizes))
            # the smaller piece must also be the narrower one (a 1x2 is half a 2x4's width; 25 Nov
            # scene 29: without this the 1x2 was cut from the wrong end of a teal 2x4 + 1x2 row)
            wa = np.percentile(side[left], 90) - np.percentile(side[left], 10)
            wb = np.percentile(side[~left], 90) - np.percentile(side[~left], 10)
            if (a < b and wa > wb + 1.0) or (b < a and wb > wa + 1.0):
                err += 0.5
            if best is None or err < best[0]:
                best = (err, axis, t, proj)
    if best is None or best[0] > 0.35:
        return None
    _, axis, t, proj = best
    parts = [np.zeros_like(component), np.zeros_like(component)]
    for (x, y), pr in zip(np.stack([xs, ys], 1), proj):
        parts[0 if pr < t else 1][y, x] = 1
    return parts


def _erosion_split(component):
    """Split by eroding until the blob breaks at a thin neck, then nearest-seed assignment."""
    import cv2
    kernel = np.ones((3, 3), np.uint8)
    m = component.copy()
    for _ in range(4):
        m = cv2.erode(m, kernel)
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        seeds = [i for i in range(1, n) if st[i, 4] >= 6]
        if len(seeds) >= 2:
            ys, xs = np.nonzero(component)
            seed_pts = [np.stack(np.nonzero(lab == i), 1) for i in seeds]
            parts = [np.zeros_like(component) for _ in seeds]
            for y, x in zip(ys, xs):
                d = [np.min(np.abs(sp[:, 0] - y) + np.abs(sp[:, 1] - x)) for sp in seed_pts]
                parts[int(np.argmin(d))][y, x] = 1
            return parts
        if n <= 1:
            break
    return [component]


def _describe(mask):
    import cv2
    ys, xs = np.nonzero(mask)
    px = len(xs)
    (cx, cy), (w, h), ang = cv2.minAreaRect(np.stack([xs, ys], 1).astype(np.float32))
    L, W = max(w, h), min(w, h)
    long_ang = ((ang if w >= h else ang + 90) + 90) % 180 - 90
    return px, float(xs.mean()), float(ys.mean()), L, W, long_ang, _pca_angle(xs, ys)


def _pca_angle(xs, ys):
    """Direction of the pixel spread (steadier than the outline box for a 5 x 9 px 1x2)."""
    pts = np.stack([xs, ys], 1).astype(float)
    if len(pts) < 3:
        return 0.0
    _, evecs = np.linalg.eigh(np.cov((pts - pts.mean(0)).T))
    v = evecs[:, 1]
    return float((np.degrees(np.arctan2(v[1], v[0])) + 90) % 180 - 90)


def _shape(colour, px, L, W, from_split=False):
    aspect = L / max(W, 1.0)
    if from_split:      # a cut piece's outline is unreliable: go by size, plus width for teal
        if colour == "blue" and W < 8.5:     # a teal 1x2 is ~5-7 px wide, a teal 2x2 ~10-11
            return "1x2", "high"
        sizes = TYPICAL_PX[colour]
        name = min(sizes, key=lambda k: abs(px - sizes[k]) / sizes[k])
        return name, ("check" if colour == "red" else "high")
    # Size first (26 Nov): a 2x2 lying on its side or on a grid line has a longer outline (length/width
    # up to ~1.3) but stays 2x2-sized, so a long outline alone must not make it a 2x4 (photo 51: a
    # lying yellow 2x2 at R6, 155 px, 1.26, flipped to "2x4" on some looks and was picked wrongly).
    # Measured upright: yellow 2x2 169-201 px, 2x4 283-356 (one cut-off 197 px at length 2.1);
    # teal 2x2 103-120, 2x4 139-243, 1x2 23-87. The head camera cannot see lying / upside down at all.
    if colour == "yellow":
        long_cut = LONG_ASPECT_BIG if px >= YELLOW_LONG_MIN_PX else LONG_ASPECT
        if px < YELLOW_2X4_MIN_PX and aspect < long_cut:
            return "2x2", "high"
        return ("2x2" if (aspect < 1.3 and px < 230) else "2x4"), "high"
    if colour == "blue":
        if px < 85:
            return "1x2", "high"
        if px < TEAL_2X4_MIN_PX and aspect < LONG_ASPECT:
            return "2x2", "high"
        return ("2x2" if aspect < 1.3 else "2x4"), "high"
    if colour == "red":
        guess = "plate" if px <= RED_PLATE_MAX_PX else "2x2"
        return guess, "check"            # always confirmed by the wrist camera at grip height
    return "unknown", "low"


def _angle(shape, long_ang, pca_ang=None):
    if shape in ("2x2", "plate"):
        face = ((long_ang + 45) % 90) - 45
        return 45 if abs(face) > 22 else 0
    a = long_ang if pca_ang is None else pca_ang
    if abs(a) <= 22:
        return 0
    if abs(a) >= 68:
        return 90
    return 45 if a < 0 else 135


def _join_line_fragments(mask, colour):
    """A brick lying on a black grid line is cut in two by the line (26 Nov photos: a yellow 2x2 on the R5/R8
    line = 27 + 57 px, both below the minimum, so the brick vanished on some looks). Only bits that are each
    too small to be a piece are joined, when a line's width (<= 3 px) separates them; big pieces are untouched."""
    import cv2
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
    small = np.zeros_like(mask)
    for i in range(1, n):
        if MIN_PIXELS // 2 <= st[i, 4] < MIN_PIECE_PX[colour]:
            small[lab == i] = 1
    if not small.any():
        return mask
    grown = cv2.dilate(small, np.ones((3, 3), np.uint8), iterations=2)     # bridges a gap up to ~4 px
    gn, glab = cv2.connectedComponents(grown)
    out = mask.copy()
    for g in range(1, gn):
        bits = (glab == g) & (small > 0)
        parts = len(np.unique(lab[bits]))
        if parts >= 2 and bits.sum() >= MIN_PIECE_PX[colour]:
            # fill the line between the bits so the joined brick is one blob (its outline gives the angle)
            fill = cv2.morphologyEx(bits.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            out[fill > 0] = 1
    return out


def recognize(head_image, grids_only=False):
    """List every piece seen on the grids (R, L, M) and the pad. grids_only (container mode): the grids, no pad."""
    import cv2
    img = duplo_detect._load_bgr(head_image)
    if img is None or img.ndim != 3:
        return []
    found = []
    for colour, mask in _masks(img).items():
        if grids_only:
            mask[:GRIDS_ONLY_TOP] = 0
        mask = _join_line_fragments(mask, colour)
        n, lab, st, cents = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n):
            px0 = int(st[i, 4])
            cx0, cy0 = cents[i]
            if px0 < MIN_PIXELS or not (TABLE_ROI[0] <= cx0 <= TABLE_ROI[2] and TABLE_ROI[1] <= cy0 <= TABLE_ROI[3]):
                continue
            if BIG_BLOB_PX and px0 > BIG_BLOB_PX:
                continue
            comp = (lab == i).astype(np.uint8)
            parts = _split(comp, colour) if px0 > MAX_SINGLE_PX[colour] else [comp]
            if len(parts) == 1 and colour == "blue" and TEAL_2X4_MIN_PX <= px0 <= MAX_SINGLE_PX[colour]:
                # 27 Nov (run 130613): a teal 2x2 and a teal 1x2 touching (R5 + R2) are 2x4-sized and were read
                # as one teal 2x4 at 90 deg. A real 2x4 is the same width all along; the pair is wide, then
                # narrow (11 px, then 4-5 px). Only that width step splits it (same test as the big-blob split).
                step = _width_step_split(comp, colour)
                # ... and only when the wide part is 2x2-sized: a real 2x4 with a tapered end (perspective,
                # shadow) also shows a small step, but then the wide part is most of a 2x4 (rec 40, photo 17)
                if step is not None and max(int(q.sum()) for q in step) < TEAL_2X4_MIN_PX:
                    parts = step
            parent_pca = _describe(comp)[6] if len(parts) > 1 else None
            for part in parts:
                px, cx, cy, L, W, long_ang, pca_ang = _describe(part)
                on_pad = not grids_only and PAD_BOX[0] <= cx <= PAD_BOX[2] and PAD_BOX[1] <= cy <= PAD_BOX[3]
                if px < max(MIN_PIXELS, (MIN_PIECE_PX_ON_PAD if on_pad else MIN_PIECE_PX)[colour]):
                    continue
                cell = min(CELLS, key=lambda k: math.hypot(cx - CELLS[k][0], cy - CELLS[k][1]))
                dist = math.hypot(cx - CELLS[cell][0], cy - CELLS[cell][1])
                if not on_pad and dist > MAX_DIST_TO_CELL_PX:
                    continue
                shape, conf = _shape(colour, px, L, W, from_split=len(parts) > 1)
                # pieces cut apart along a line share the blob's direction
                ang_src = parent_pca if (parent_pca is not None and abs(((pca_ang - parent_pca) + 90) % 180 - 90) < 30) else pca_ang
                note = "split from touching pieces" if len(parts) > 1 else ""
                if colour == "red" and RED_UNSURE[0] <= px <= RED_UNSURE[1]:
                    note = (note + "; " if note else "") + "plate or 2x2 close call"
                found.append({
                    "grid": "pad" if on_pad else GRID_OF[cell[0]], "cell": "PAD" if on_pad else cell,
                    "colour": "teal" if colour == "blue" else colour, "shape": shape,
                    "angle_deg": _angle(shape, long_ang, ang_src), "on_pad": on_pad, "confidence": conf,
                    "note": note, "px": px, "cx": round(cx, 1), "cy": round(cy, 1),
                })
    _one_piece_per_cell(found)
    found.sort(key=lambda d: (d["grid"], d["cell"]))
    return found


def _one_piece_per_cell(found):
    """Two pieces never share a cell: the one further from the centre moves to its next cell
    (a small piece pushed against a 2x4 can sit across the cell border, 25 Nov scene 29)."""
    taken = {}
    for p in sorted(found, key=lambda d: math.hypot(d["cx"] - CELLS.get(d["cell"], (d["cx"], 0))[0],
                                                     d["cy"] - CELLS.get(d["cell"], (0, d["cy"]))[1])):
        if p["on_pad"]:
            continue
        if p["cell"] in taken:
            order = sorted(CELLS, key=lambda k: math.hypot(p["cx"] - CELLS[k][0], p["cy"] - CELLS[k][1]))
            for k in order:
                if k not in taken and math.hypot(p["cx"] - CELLS[k][0], p["cy"] - CELLS[k][1]) <= 2 * MAX_DIST_TO_CELL_PX:
                    p["cell"], p["grid"] = k, GRID_OF[k[0]]
                    p["note"] = (p["note"] + "; " if p["note"] else "") + "moved to the free neighbour cell"
                    break
        taken[p["cell"]] = p


def describe(pieces):
    """One line per piece, for printing."""
    return "\n".join(
        f"{p['cell']:>4}  {p['colour']:6s} {p['shape']:5s} {p['angle_deg']:>3}deg  "
        f"({p['px']} px{', ' + p['note'] if p['note'] else ''})" for p in pieces) or "(no pieces)"
