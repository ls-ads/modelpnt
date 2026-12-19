"""Three cheap measurements of whether a generated clip can drive a rig,
and the clip cut down to what the rig-animation recipe reads.

That recipe fits a skeleton to a video and assumes things no video model
promises: the background is white, the camera does not move, and the first
frame is the picture the mesh was rendered to. Nothing here judges the
motion. Each measurement is a few numbers and one plain yes or no against
a threshold that is this file's own choice, stated beside it.

Frames are numpy arrays of shape (frames, height, width, 3), 0 to 255.
numpy at import; imageio and Pillow only in the functions that read and
write files.
"""
import math

import numpy as np

# A pixel is white when its darkest channel is at least this. H.264 leaves
# a rendered 255 within a few levels of itself.
WHITE = 235
# The outer ring of the frame taken as background, as a share of its side.
BORDER = 0.04
# What the yes-or-no answers are held to.
BORDER_WHITE_AT_LEAST = 0.99   # share of border pixels that are white, in every frame
CENTRE_DRIFT_AT_MOST = 0.03    # the subject's box centre, in frame sides
SCALE_CHANGE_AT_MOST = 0.08    # the subject's box size against frame 0
FIRST_FRAME_ERROR_AT_MOST = 0.03  # mean absolute difference from the input, 0 to 1
# What the rig-animation recipe reads: 10 poses a second, 60 at most.
DRIVING_FPS, DRIVING_FRAMES = 10, 60


def white(frames):
    """Which pixels are white: (frames, height, width) of booleans."""
    return np.asarray(frames).min(axis=-1) >= WHITE


def border(height, width):
    """The outer ring of a frame, as a mask."""
    ring = max(1, round(min(height, width) * BORDER))
    mask = np.ones((height, width), dtype=bool)
    mask[ring:height - ring, ring:width - ring] = False
    return mask


def spread(values, digits=4):
    values = [float(value) for value in values]
    return {"first": round(values[0], digits), "least": round(min(values), digits),
            "most": round(max(values), digits), "last": round(values[-1], digits)}


def whiteness(frames):
    """How white the background stays. The border is where a subject kept
    in the middle never is, so anything not white there is scenery, a
    shadow or a colour cast. The share of the whole frame that is not
    white is the subject's own area while the background holds, and grows
    when a shadow or a floor appears under it."""
    lit = white(frames)
    ring = border(*lit.shape[1:])
    share = lit[:, ring].mean(axis=1)
    level = np.asarray(frames)[:, ring].mean(axis=(1, 2)) / 255
    covered = 1 - lit.mean(axis=(1, 2))
    return {
        "border_px": max(1, round(min(lit.shape[1:]) * BORDER)), "white_level": WHITE,
        "border_white_share": spread(share), "border_brightness": spread(level),
        "worst_frame": int(share.argmin()),
        "not_white_share_of_frame": spread(covered),
        "border_stays_white": bool(share.min() >= BORDER_WHITE_AT_LEAST),
    }


def box(lit):
    """The subject's bounding box in one frame as (left, top, right,
    bottom), or None for an all-white frame. A row or column counts once a
    few pixels in it are not white, so a compression speck is no subject."""
    dark = ~lit
    few = max(2, round(min(dark.shape) * 0.003))
    rows, columns = np.flatnonzero(dark.sum(axis=1) >= few), np.flatnonzero(dark.sum(axis=0) >= few)
    if not len(rows) or not len(columns):
        return None
    return int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1


def camera(frames):
    """How much the camera appears to move, from the subject's bounding
    box: a pan carries the box across the frame and a zoom changes its
    size, while a subject moving in place leaves both about where they
    were. Positions are in frame sides, sizes against frame 0. A subject
    that really walks off, or rears up, reads as camera motion too."""
    lit = white(frames)
    height, width = lit.shape[1:]
    boxes = [box(frame) for frame in lit]
    if boxes[0] is None:
        return {"subject_found": False, "camera_holds": False,
                "note": "frame 0 is all white: there is no subject to follow"}
    lost = [index for index, found in enumerate(boxes) if found is None]
    seen = [found for found in boxes if found is not None]
    x0, y0 = (boxes[0][0] + boxes[0][2]) / 2, (boxes[0][1] + boxes[0][3]) / 2
    size0 = math.sqrt((boxes[0][2] - boxes[0][0]) * (boxes[0][3] - boxes[0][1]))
    drift = [math.hypot(((l + r) / 2 - x0) / width, ((t + b) / 2 - y0) / height) for l, t, r, b in seen]
    scale = [math.sqrt((r - l) * (b - t)) / size0 for l, t, r, b in seen]
    change = max(abs(value - 1) for value in scale)
    edge = sum(1 for l, t, r, b in seen if l == 0 or t == 0 or r == width or b == height)
    return {
        "subject_found": True, "frames_without_subject": len(lost),
        "box_first": list(boxes[0]), "box_last": list(seen[-1]),
        "centre_drift": {"most": round(max(drift), 4), "last": round(drift[-1], 4)},
        "scale": spread(scale), "scale_change_most": round(change, 4),
        "frames_touching_edge": edge,
        "camera_holds": bool(not lost and max(drift) <= CENTRE_DRIFT_AT_MOST and change <= SCALE_CHANGE_AT_MOST),
    }


def first_frame(frame, image):
    """How close frame 0 is to the input picture, both as arrays of one
    size: the mean absolute difference (0 is identical, 1 is black against
    white) and the same as a signal-to-noise ratio in decibels."""
    a, b = np.asarray(frame, dtype=np.float64), np.asarray(image, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"frame 0 is {a.shape} and the input picture {b.shape}")
    error = float(np.abs(a - b).mean() / 255)
    squared = float(((a - b) ** 2).mean())
    return {
        "mean_abs_error": round(error, 5),
        "psnr_db": None if squared == 0 else round(10 * math.log10(255 ** 2 / squared), 2),
        "starts_on_the_input": bool(error <= FIRST_FRAME_ERROR_AT_MOST),
    }


def thresholds():
    return {"border_white_share_at_least": BORDER_WHITE_AT_LEAST, "centre_drift_at_most": CENTRE_DRIFT_AT_MOST,
            "scale_change_at_most": SCALE_CHANGE_AT_MOST, "first_frame_error_at_most": FIRST_FRAME_ERROR_AT_MOST,
            "note": "this recipe's own choices, not upstream's: they say what was measured against what"}


def fitness(frames, image):
    """The three measurements of a clip against the picture it began from."""
    found = {"background": whiteness(frames), "camera": camera(frames), "first_frame": first_frame(frames[0], image)}
    found["thresholds"] = thresholds()
    found["fit_to_drive_a_rig"] = bool(found["background"]["border_stays_white"] and found["camera"]["camera_holds"]
                                       and found["first_frame"]["starts_on_the_input"])
    found["not_checked"] = "whether the subject moves as asked, keeps its shape, or grows or loses a limb"
    return found


def driving_indices(count, fps, target_fps=DRIVING_FPS, most=DRIVING_FRAMES):
    """Which source frames make the driving clip: the one nearest each
    tenth of a second, from the start, never blended (a blend of two poses
    is a ghost with eight legs), and no more than `most`. A longer clip is
    cut at that point, not sped up."""
    if count < 1 or fps <= 0:
        raise ValueError("a clip has frames and a frame rate")
    last = (count - 1) / fps
    wanted = int(math.floor(last * target_fps + 1e-9)) + 1
    kept = min(wanted, most)
    return [min(count - 1, round(step / target_fps * fps)) for step in range(kept)], wanted > most


def preview_indices(count, previews=4):
    """Frames spread over the clip, first and last included."""
    if count < 2:
        return [0]
    return sorted({round(slot * (count - 1) / (previews - 1)) for slot in range(previews)})


def as_picture(image, size):
    """The input picture as upstream's pipeline sees it: anything
    transparent put on white, then scaled to the frame with the filter
    upstream uses. Returns a Pillow RGB image."""
    from PIL import Image

    if image.mode in ("RGBA", "LA") or "transparency" in image.info:
        image = image.convert("RGBA")
        ground = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(ground, image)
    image = image.convert("RGB")
    return image if image.size == (size, size) else image.resize((size, size), Image.LANCZOS)


def read_video(path):
    """Every frame of a video, and its frame rate."""
    import imageio.v2 as imageio

    with imageio.get_reader(str(path), format="ffmpeg") as reader:
        fps = float(reader.get_meta_data()["fps"])
        frames = np.stack([np.asarray(frame)[..., :3] for frame in reader])
    return frames, fps


def write_video(path, frames, fps):
    """H.264 at the quality upstream's own writer uses."""
    import imageio.v2 as imageio

    with imageio.get_writer(str(path), format="ffmpeg", fps=fps, codec="libx264", quality=8) as writer:
        for frame in frames:
            writer.append_data(np.asarray(frame))
