"""Cheap measurements of whether a generated clip can drive puppeteer-anim.

That recipe's optimiser assumes a square clip of one object on a white
background, seen by a camera that does not move, starting in the pose of
the image the clip was made from. A video model promises none of that, so
three things are measured from the frames, without any model:

    background   how white the frame's border stays, frame by frame
    camera       how far the subject's centre and size wander
    first_frame  how close frame 0 is to the input image

They are numbers for a person to read, not a verdict: nothing here knows
whether the motion is the one asked for. numpy only; frames are uint8
arrays of shape (height, width, 3).
"""
import numpy as np

# A pixel is background when every channel is at least this.
WHITE = 235
# The border is this share of the side, on all four edges.
BORDER = 0.04
# A row or column belongs to the subject when this share of it is not
# white: single stray pixels do not move a bounding box.
ROW_SHARE = 0.004


def subject(frame):
    """Where the frame is not white."""
    return (np.asarray(frame)[..., :3] < WHITE).any(axis=-1)


def border(frame):
    """The ring of pixels along the four edges, as one flat array of
    pixels."""
    frame = np.asarray(frame)[..., :3]
    height, width = frame.shape[:2]
    rim = max(1, round(min(height, width) * BORDER))
    ring = np.ones((height, width), dtype=bool)
    ring[rim:height - rim, rim:width - rim] = False
    return frame[ring]


def box(mask):
    """The subject's bounding box as (left, top, right, bottom) in shares
    of the frame, or None for an empty frame."""
    height, width = mask.shape
    rows = np.flatnonzero(mask.sum(axis=1) >= max(2, width * ROW_SHARE))
    columns = np.flatnonzero(mask.sum(axis=0) >= max(2, height * ROW_SHARE))
    if not len(rows) or not len(columns):
        return None
    return (float(columns[0] / width), float(rows[0] / height), float((columns[-1] + 1) / width),
            float((rows[-1] + 1) / height))


def centroid(mask):
    """The mean position of the subject's pixels, in shares of the frame."""
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    return (float(xs.mean()) / mask.shape[1], float(ys.mean()) / mask.shape[0])


def background(frames):
    """How white the border is in each frame. A border that greys, takes
    a shadow or fills with scenery shows as a falling share or level."""
    shares, levels = [], []
    for frame in frames:
        ring = border(frame)
        shares.append(float((ring >= WHITE).all(axis=-1).mean()))
        levels.append(float(ring.mean()) / 255)
    return {
        "border_share_of_side": BORDER, "white_threshold": WHITE,
        "border_white_share_first": round(shares[0], 4), "border_white_share_min": round(min(shares), 4),
        "border_white_share_mean": round(float(np.mean(shares)), 4),
        "border_level_min": round(min(levels), 4), "border_level_mean": round(float(np.mean(levels)), 4),
        "worst_frame": int(np.argmin(shares)),
    }


def camera(frames):
    """How far the subject wanders, against frame 0. A pan moves the
    centroid, a zoom changes the box's size, and a subject that reaches
    the edge has left a frame the camera should have held. An animal
    stepping in place moves these a little by itself."""
    masks = [subject(frame) for frame in frames]
    first_box, first_centre = box(masks[0]), centroid(masks[0])
    if first_box is None:
        return {"measured": False, "why": "frame 0 is all white: there is no subject to follow"}
    diagonal = lambda b: float(np.hypot(b[2] - b[0], b[3] - b[1]))  # noqa: E731
    middle = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)  # noqa: E731
    centre_drift, box_drift, scales, lost, at_edge = [], [], [], 0, 0
    for mask in masks:
        found, centre = box(mask), centroid(mask)
        if found is None:
            lost += 1
            continue
        centre_drift.append(float(np.hypot(centre[0] - first_centre[0], centre[1] - first_centre[1])))
        here, start = middle(found), middle(first_box)
        box_drift.append(float(np.hypot(here[0] - start[0], here[1] - start[1])))
        scales.append(diagonal(found) / diagonal(first_box))
        at_edge += found[0] <= 0 or found[1] <= 0 or found[2] >= 1 or found[3] >= 1
    return {
        "measured": True, "unit": "share of the frame's side",
        "centroid_drift_max": round(max(centre_drift), 4), "centroid_drift_last": round(centre_drift[-1], 4),
        "box_centre_drift_max": round(max(box_drift), 4),
        "box_scale_min": round(min(scales), 4), "box_scale_max": round(max(scales), 4),
        "box_scale_last": round(scales[-1], 4),
        "frames_subject_at_edge": int(at_edge), "frames_without_subject": lost,
    }


def first_frame(frame, image):
    """How close the clip's first frame is to the image it was made from,
    both at the frame's size. The model re-encodes the image, so some
    difference is expected; a different pose or framing is a large one."""
    frame = np.asarray(frame)[..., :3].astype(np.float64)
    image = np.asarray(image)[..., :3].astype(np.float64)
    if frame.shape != image.shape:
        raise ValueError(f"frame 0 is {frame.shape[1]}x{frame.shape[0]} and the image {image.shape[1]}x{image.shape[0]}")
    error = float(((frame - image) ** 2).mean())
    ours, theirs = subject(frame), subject(image)
    union = int((ours | theirs).sum())
    return {
        "mean_abs_difference": round(float(np.abs(frame - image).mean()) / 255, 4),
        "psnr_db": round(float(10 * np.log10(255 ** 2 / error)), 2) if error else None,
        "silhouette_iou": round(int((ours & theirs).sum()) / union, 4) if union else None,
    }


def fitness(frames, image):
    """The three measurements together."""
    if not len(frames):
        raise ValueError("the clip has no frames")
    return {"background": background(frames), "camera": camera(frames), "first_frame": first_frame(frames[0], image),
            "note": "measurements for a person to read; none of them judges the motion"}


def driving_frames(count, fps, target_fps=10, most=60):
    """Which source frames make the clip puppeteer-anim reads: one every
    1/target_fps seconds from frame 0, at most `most` of them."""
    if count < 1 or fps <= 0:
        raise ValueError("a clip has frames and a frame rate")
    picked = []
    for slot in range(most):
        index = round(slot * fps / target_fps)
        if index >= count:
            break
        picked.append(index)
    return picked


def spread(count, slots):
    """`slots` frame numbers spread from the first frame to the last."""
    if count <= 1 or slots <= 1:
        return [0]
    return sorted({round(slot * (count - 1) / (slots - 1)) for slot in range(slots)})
