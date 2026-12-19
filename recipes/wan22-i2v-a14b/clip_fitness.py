"""Three cheap measurements of whether a generated clip can drive
`puppeteer-anim`, which fits a rig to a video and assumes a white
background, a camera that does not move, and a first frame that is the
rest pose it was given.

    background   how white the outer band of the frame stays, frame by frame
    camera       how far the subject's bounding box wanders and how much it
                 grows or shrinks, and how much the outer band changes
    first frame  how close frame 0 is to the image the model was given

None of them judges the motion. They are arithmetic on pixels: a walk in
place moves the box a little under a perfectly still camera, and a subject
that reaches the edge of the frame reads as a background that is not
white. The verdicts use this recipe's own thresholds, stated below, and
are a first sieve for a person, not a finding.

Needs numpy; frames are uint8 arrays of shape (frames, height, width, 3).
"""
import numpy as np

# A pixel is white when every channel is at least this.
WHITE = 235
# The outer band, as a share of the frame's side, taken as background.
BAND = 0.04
# A row or column belongs to the subject when this share of it is not
# white: a few stray pixels of compression noise are not a subject.
SPECK = 0.005
# The verdicts' thresholds: this recipe's choices, not upstream's.
WHITE_SHARE = 0.99      # of the band, in the worst frame
CENTRE_DRIFT = 0.03     # of the frame's side, the box centre's farthest move
SIZE_CHANGE = 0.10      # the box's width or height against frame 0
FIRST_FRAME_IOU = 0.90  # frame 0's silhouette against the input's
FIRST_FRAME_ERROR = 10  # mean absolute difference, of 255


def band(height, width, share=BAND):
    """True on the outer band of a frame."""
    edge = max(1, round(min(height, width) * share))
    mask = np.ones((height, width), dtype=bool)
    mask[edge:height - edge, edge:width - edge] = False
    return mask


def subject(frame):
    """True where a frame is not white."""
    return frame.min(axis=2) < WHITE


def box(frame):
    """The subject's bounding box as (left, top, right, bottom), right and
    bottom exclusive, or None for a frame that is all white."""
    mask = subject(frame)
    rows = np.flatnonzero(mask.mean(axis=1) > SPECK)
    columns = np.flatnonzero(mask.mean(axis=0) > SPECK)
    if not len(rows) or not len(columns):
        return None
    return int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1


def background(frames):
    """How white the outer band is, per frame: its mean level of 255 and
    the share of its pixels that are white."""
    mask = band(*frames.shape[1:3])
    levels = [float(frame[mask].mean()) for frame in frames]
    shares = [float((~subject(frame))[mask].mean()) for frame in frames]
    worst = int(np.argmin(shares))
    return {
        "band_share_of_side": BAND, "white_level": WHITE,
        "band_mean_first": round(levels[0], 2), "band_mean_lowest": round(min(levels), 2),
        "band_white_share_first": round(shares[0], 4), "band_white_share_mean": round(float(np.mean(shares)), 4),
        "band_white_share_lowest": round(shares[worst], 4), "worst_frame": worst,
    }


def camera(frames):
    """What a moving camera would show: the subject's box sliding or
    changing size, and the outer band changing. Distances are shares of
    the frame's side; sizes are ratios to frame 0's box."""
    side = float(max(frames.shape[1:3]))
    boxes = [box(frame) for frame in frames]
    mask = band(*frames.shape[1:3])
    first_band = frames[0][mask].astype(np.int16)
    change = [float(np.abs(frame[mask].astype(np.int16) - first_band).mean()) for frame in frames]
    found = {"frames_without_subject": sum(1 for one in boxes if one is None),
             "band_change_highest": round(max(change), 2), "box_first": boxes[0], "box_last": boxes[-1]}
    if boxes[0] is None:
        return found
    left, top, right, bottom = boxes[0]
    centre = ((left + right) / 2, (top + bottom) / 2)
    drift, widths, heights, touching = [], [], [], 0
    for one in boxes:
        if one is None:
            continue
        drift.append((((one[0] + one[2]) / 2 - centre[0]) / side, ((one[1] + one[3]) / 2 - centre[1]) / side))
        widths.append((one[2] - one[0]) / (right - left))
        heights.append((one[3] - one[1]) / (bottom - top))
        touching += one[0] == 0 or one[1] == 0 or one[2] == frames.shape[2] or one[3] == frames.shape[1]
    distance = [float(np.hypot(x, y)) for x, y in drift]
    found.update(
        centre_drift_highest=round(max(distance), 4), centre_drift_last=round(distance[-1], 4),
        centre_drift_last_xy=[round(drift[-1][0], 4), round(drift[-1][1], 4)],
        box_width_ratio=[round(min(widths), 3), round(max(widths), 3)],
        box_height_ratio=[round(min(heights), 3), round(max(heights), 3)],
        frames_touching_edge=int(touching),
    )
    return found


def first_frame(source, frame):
    """Frame 0 against the input image at the same size: the mean absolute
    difference of 255, the PSNR, and how far the two silhouettes overlap."""
    difference = source.astype(np.float64) - frame.astype(np.float64)
    error = float(np.mean(difference ** 2))
    one, two = subject(source), subject(frame)
    union = int((one | two).sum())
    return {
        "mean_abs_difference": round(float(np.abs(difference).mean()), 2),
        "psnr_db": round(10 * float(np.log10(255.0 ** 2 / error)), 2) if error else None,
        "silhouette_iou": round(int((one & two).sum()) / union, 4) if union else None,
    }


def verdicts(found):
    """The three measurements against this recipe's thresholds."""
    moved, start, back = found["camera"], found["first_frame"], found["background"]
    white = back["band_white_share_lowest"] >= WHITE_SHARE
    steady = (
        white and "centre_drift_highest" in moved and moved["frames_without_subject"] == 0
        and moved["centre_drift_highest"] <= CENTRE_DRIFT
        and all(1 - SIZE_CHANGE <= ratio <= 1 + SIZE_CHANGE
                for ratio in moved["box_width_ratio"] + moved["box_height_ratio"])
    )
    same = (start["silhouette_iou"] is not None and start["silhouette_iou"] >= FIRST_FRAME_IOU
            and start["mean_abs_difference"] <= FIRST_FRAME_ERROR)
    return {
        "background_stays_white": bool(white), "camera_appears_fixed": bool(steady),
        "starts_on_the_input": bool(same),
        "thresholds": {"band_white_share": WHITE_SHARE, "centre_drift": CENTRE_DRIFT, "box_size_change": SIZE_CHANGE,
                       "first_frame_iou": FIRST_FRAME_IOU, "first_frame_mean_abs_difference": FIRST_FRAME_ERROR},
        "note": "pixel arithmetic against this recipe's own thresholds; the motion itself is not judged",
    }


def measure(frames, source):
    """All three, for frames (n, h, w, 3) and the input image (h, w, 3)."""
    frames, source = np.asarray(frames, dtype=np.uint8), np.asarray(source, dtype=np.uint8)
    if frames.ndim != 4 or frames.shape[3] != 3 or source.shape != frames.shape[1:]:
        raise ValueError("fitness is measured on RGB frames and an input image of the same size")
    found = {"background": background(frames), "camera": camera(frames),
             "first_frame": first_frame(source, frames[0])}
    found["verdicts"] = verdicts(found)
    return found
