"""What a generated clip must be before it can drive an animation fit, as
arithmetic on its frames.

The clip this recipe makes is meant for a step that fits a rig to a video
(`puppeteer-anim`): square, on white, from a camera that does not move,
starting on the picture it was given, at most 60 frames at 10 a second.
Nothing here judges the motion. Three cheap measurements say whether the
clip kept to those terms, and one function picks the frames of the
shorter clip.

numpy only, and Pillow where an image file is opened. modelpnt copies this
file next to the entry script.
"""
import math

import numpy as np

# MiniMax-H3 generates at 24 frames a second, 5 to 15 seconds, and its
# video VAE decodes 17 * n + 5 frames (diffusers' documentation of it).
FPS = 24
FRAME_STEP, FRAME_REST = 17, 5
MIN_SECONDS, MAX_SECONDS = 5, 15
# Both sides are multiples of 32, and the canvas holds at most 768 x 1344.
SIDE_STEP, MAX_PIXELS = 32, 768 * 1344
# The fit takes one frame in ten a second, and at most sixty.
DRIVING_FPS, DRIVING_FRAMES = 10, 60
# A pixel is background when every channel is at least this.
WHITE = 235
BORDER = 0.04


def frame_counts():
    """Every frame count the model can make, shortest first."""
    low, high = MIN_SECONDS * FPS, MAX_SECONDS * FPS
    return [n for n in range(low, high + 1) if n % FRAME_STEP == FRAME_REST]


def check_frames(frames):
    if frames not in frame_counts():
        counts = frame_counts()
        raise ValueError(
            f"recipe param `frames` is 17 * n + 5 from {counts[0]} to {counts[-1]} "
            f"({counts[0] / FPS:.1f} to {counts[-1] / FPS:.1f} seconds at {FPS} a second)")
    return frames


def check_side(side):
    if side % SIDE_STEP or side < 256 or side * side > MAX_PIXELS:
        largest = math.isqrt(MAX_PIXELS) // SIDE_STEP * SIDE_STEP
        raise ValueError(f"recipe param `size` is a multiple of {SIDE_STEP} from 256 to {largest}")
    return side


def driving_indices(frames, fps=FPS, out_fps=DRIVING_FPS, limit=DRIVING_FRAMES):
    """Which frames make the shorter clip: the one nearest each tenth of a
    second, from the first, until the clip or the limit ends."""
    if frames < 1:
        raise ValueError("a clip has at least one frame")
    picked = []
    for step in range(limit):
        index = round(step * fps / out_fps)
        if index >= frames:
            break
        picked.append(index)
    return picked


def preview_indices(frames, count=4):
    """`count` frames spread from the first to the last."""
    if frames < count:
        return list(range(frames))
    return [round(step * (frames - 1) / (count - 1)) for step in range(count)]


def to_uint8(video):
    """The pipeline's video as (frames, height, width, 3) bytes, whether
    it came as floats from 0 to 1, as bytes, or as a list of images."""
    array = np.stack([np.asarray(frame) for frame in video]) if isinstance(video, (list, tuple)) else np.asarray(video)
    if array.ndim != 4 or array.shape[-1] != 3:
        raise ValueError(f"expected frames of height x width x 3, got an array of shape {array.shape}")
    if array.dtype != np.uint8:
        if not np.isfinite(array).all():
            raise ValueError("the generated video holds values that are not finite numbers")
        array = (np.clip(array, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return array


def first_frame(path, side):
    """The caller's picture as the model's first frame: square, on white,
    at the canvas size. A picture that is not square is refused, not
    cropped: the fit compares pixels with a render from a known camera."""
    from PIL import Image

    with Image.open(path) as image:
        if image.width != image.height:
            raise ValueError(f"source.png must be square; this one is {image.width} x {image.height}")
        image = image.convert("RGBA")
        canvas = Image.new("RGBA", image.size, (255, 255, 255, 255))
        canvas.alpha_composite(image)
        return canvas.convert("RGB").resize((side, side), Image.LANCZOS)


def _subject(frame):
    return frame.min(axis=-1) < WHITE


def border_whiteness(frames):
    """How white the outer band of every frame is. The fit takes whatever
    is not near white as the object, so a background that greys, gains a
    shadow or a floor shows up here."""
    side = min(frames.shape[1:3])
    band = max(1, round(side * BORDER))
    edge = np.ones(frames.shape[1:3], dtype=bool)
    edge[band:-band, band:-band] = False
    pixels = frames[:, edge, :]
    brightness = pixels.mean(axis=(1, 2)) / 255.0
    white = (pixels.min(axis=-1) >= WHITE).mean(axis=1)
    return {
        "band_fraction_of_side": BORDER,
        "white_threshold": WHITE,
        "brightness_first": round(float(brightness[0]), 4),
        "brightness_min": round(float(brightness.min()), 4),
        "white_share_first": round(float(white[0]), 4),
        "white_share_min": round(float(white.min()), 4),
        "white_share_mean": round(float(white.mean()), 4),
        "least_white_frame": int(white.argmin()),
    }


def subject_drift(frames):
    """How far the subject's centre and size wander from the first frame.

    On a white background there is nothing but the subject to see a camera
    move by, so this cannot tell a pan from an animal walking off, or a
    zoom from one walking closer. For a driving clip the two are the same
    fault: a walk in place from a locked camera keeps both near zero."""
    side = float(min(frames.shape[1:3]))
    centres, sizes, touching = [], [], 0
    for frame in frames:
        mask = _subject(frame)
        count = int(mask.sum())
        if not count:
            centres.append(None)
            sizes.append(0.0)
            continue
        rows, columns = np.nonzero(mask)
        centres.append((float(columns.mean()) / side, float(rows.mean()) / side))
        sizes.append(math.sqrt(count) / side)
        touching += bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
    if centres[0] is None:
        return {"measured": False, "why": "the first frame has no pixel darker than the white threshold"}
    seen = [(centre, size) for centre, size in zip(centres, sizes) if centre is not None]
    shifts = [math.dist(centre, centres[0]) for centre, _size in seen]
    scales = [abs(size / sizes[0] - 1.0) for _centre, size in seen]
    return {
        "measured": True,
        "centre_shift_max": round(max(shifts), 4),
        "centre_shift_last": round(shifts[-1], 4),
        "size_change_max": round(max(scales), 4),
        "frames_without_subject": len(centres) - len(seen),
        "frames_touching_edge": touching,
        "unit": "centre shift in fractions of the frame's side; size as the square root of the subject's area",
        "note": "a pan or zoom and a subject that travels look alike here: both move these figures",
    }


def first_frame_match(frame, source):
    """How close the clip's first frame is to the picture it was given,
    both as (height, width, 3) bytes of one size."""
    if frame.shape != source.shape:
        raise ValueError(f"the first frame is {frame.shape} and the source picture {source.shape}")
    difference = frame.astype(np.float64) - source.astype(np.float64)
    squared = float((difference ** 2).mean())
    ours, theirs = _subject(frame), _subject(source)
    union = int((ours | theirs).sum())
    return {
        "mean_abs_difference": round(float(np.abs(difference).mean()) / 255.0, 4),
        "psnr_db": None if squared == 0 else round(10.0 * math.log10(255.0 ** 2 / squared), 2),
        "silhouette_iou": round(int((ours & theirs).sum()) / union, 4) if union else None,
    }


def fitness(frames, source):
    """The three measurements, for validation.json. They are figures to
    read, not a verdict: no threshold here has been tried against a fit."""
    return {
        "background": border_whiteness(frames),
        "camera": subject_drift(frames),
        "first_frame": first_frame_match(frames[0], source),
        "judged": False,
    }
