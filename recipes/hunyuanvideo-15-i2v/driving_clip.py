"""What a generated clip is worth as the video the puppeteer-anim recipe
follows, measured cheaply, and the copy of it cut down to what that
recipe takes.

puppeteer-anim fits a rig to a video and assumes the video is square, on
a white background, shot by a camera that does not move, and starts in
the rig's rest pose. A video model promises none of that. Three numbers
say how far a clip is from each:

    border_white   how much of the frame's outer band is still white,
                   frame by frame
    camera         where the subject's bounding box is and how large,
                   against the first frame: a pan or a zoom moves it.
                   The subject here is what stands apart from each
                   frame's own background, white or not
    first_frame    how close frame 0 is to the image that was given

They are measurements, not a verdict: a subject that walks across the
frame moves its box exactly as a pan would.

numpy and Pillow for the arithmetic; imageio only where a file is read
or written. modelpnt copies this file next to the entry script.
"""
import math

import numpy as np

# puppeteer-anim reads ten poses a second and at most sixty of them.
DRIVING_FPS = 10
DRIVING_FRAMES = 60
# A pixel is white when its darkest channel is at least this. Video
# compression leaves a pure white a few levels short.
WHITE = 235
# A pixel is part of the figure when a channel is this far from the
# background's. A soft shadow on the ground is mostly nearer than that.
FIGURE = 40
# The outer band of the frame, as a share of its side.
BAND = 0.06
PREVIEWS = 4


def prepare_source(source, target):
    """The first frame as upstream will read it: square, and with any
    transparency put on white. Upstream drops an alpha channel as it
    stands, which turns a transparent background into whatever colour
    lies under it. Returns the side in pixels."""
    from PIL import Image

    with Image.open(source) as image:
        width, height = image.size
        if width != height:
            raise ValueError(f"source.png is {width}x{height}: this recipe takes a square image and gives a square video")
        if image.mode in ("RGBA", "LA", "P"):
            image = image.convert("RGBA")
            white = Image.new("RGBA", image.size, (255, 255, 255, 255))
            image = Image.alpha_composite(white, image)
        image.convert("RGB").save(target)
    return width


def read_video(path):
    """Every frame as height x width x 3 bytes, and the frame rate."""
    import imageio

    reader = imageio.get_reader(str(path))
    try:
        fps = float(reader.get_meta_data()["fps"])
        frames = [np.asarray(frame)[..., :3] for frame in reader]
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"{path} holds no frames")
    return frames, fps


def write_video(path, frames, fps):
    import imageio

    # quality 9 of 10: the background has to stay white through the codec.
    imageio.mimwrite(str(path), frames, fps=fps, quality=9, macro_block_size=1)


def write_previews(run, frames):
    """A few frames spread over the clip, so a person can look at the
    motion without playing the file."""
    from PIL import Image

    kept = []
    for slot in range(PREVIEWS):
        frame = round(slot * (len(frames) - 1) / (PREVIEWS - 1))
        Image.fromarray(frames[frame]).save(run.path(f"preview-{slot}.png"))
        kept.append({"file": f"preview-{slot}.png", "frame": frame})
    return kept


def driving_indices(count, fps, target_fps=DRIVING_FPS, most=DRIVING_FRAMES):
    """Which source frames make the clip puppeteer-anim reads: the one
    nearest each tenth of a second, from the first, for at most sixty."""
    picked = []
    for slot in range(most):
        frame = round(slot * fps / target_fps)
        if frame > count - 1:
            break
        picked.append(frame)
    return picked


def subject(frame, white=WHITE):
    """Which pixels are not background."""
    return frame.min(axis=2) < white


def border(frame, band=BAND):
    """The frame's outer band as one flat list of pixels."""
    height, width = frame.shape[:2]
    edge = max(1, round(min(height, width) * band))
    inner = np.zeros((height, width), dtype=bool)
    inner[edge:height - edge, edge:width - edge] = True
    return frame[~inner]


def border_white(frames):
    """The share of the outer band that is white in each frame, and its
    mean colour at the two ends of the clip."""
    shares = [float((border(frame).min(axis=1) >= WHITE).mean()) for frame in frames]
    colour = lambda frame: [round(float(value), 1) for value in border(frame).mean(axis=0)]  # noqa: E731
    return {
        "band": BAND, "white_is_at_least": WHITE,
        "first": round(shares[0], 4), "last": round(shares[-1], 4),
        "lowest": round(min(shares), 4), "lowest_at_frame": int(np.argmin(shares)),
        "mean": round(float(np.mean(shares)), 4),
        "mean_colour_first": colour(frames[0]), "mean_colour_last": colour(frames[-1]),
        # The whole frame, for a shadow or scenery that stays off the band.
        "frame_white_first": round(float((~subject(frames[0])).mean()), 4),
        "frame_white_last": round(float((~subject(frames[-1])).mean()), 4),
    }


def figure(frame, apart=FIGURE):
    """Which pixels stand apart from the frame's own background, taken as
    the middle colour of its outer band. A background that has greyed
    over the clip is then still background, which `subject` would call
    object: a first live run's box grew to the frame's edge that way while
    the animal stayed where it was."""
    ground = np.median(border(frame), axis=0)
    return np.abs(frame.astype(np.int16) - ground.astype(np.int16)).max(axis=2) > apart


def box(frame):
    """The subject's bounding box as centre and size, each a share of the
    frame, or None for a frame with no subject at all."""
    mask = figure(frame)
    height, width = mask.shape
    # A row or column belongs to the subject when it holds more than a
    # stray pixel or two: the codec leaves specks on a white ground.
    few = max(2, round(min(height, width) * 0.005))
    rows, columns = np.where(mask.sum(axis=1) >= few)[0], np.where(mask.sum(axis=0) >= few)[0]
    if not len(rows) or not len(columns):
        return None
    left, right, top, bottom = columns[0], columns[-1] + 1, rows[0], rows[-1] + 1
    return {"x": (left + right) / 2 / width, "y": (top + bottom) / 2 / height,
            "width": (right - left) / width, "height": (bottom - top) / height}


def camera(frames):
    """How far the subject's box moves and how much it grows or shrinks,
    against the first frame. A locked camera on a subject moving in place
    leaves both near nothing."""
    boxes = [box(frame) for frame in frames]
    first = boxes[0]
    if first is None or any(found is None for found in boxes):
        return {"measured": False, "why": "a frame has nothing darker than white, so there is no subject to follow"}
    drift = [math.hypot(found["x"] - first["x"], found["y"] - first["y"]) for found in boxes]
    size = lambda found: math.hypot(found["width"], found["height"])  # noqa: E731
    growth = [size(found) / size(first) for found in boxes]
    return {
        "measured": True,
        "centre_drift_max": round(max(drift), 4), "centre_drift_max_at_frame": int(np.argmax(drift)),
        "centre_drift_last": round(drift[-1], 4),
        "size_ratio_lowest": round(min(growth), 4), "size_ratio_highest": round(max(growth), 4),
        "size_ratio_last": round(growth[-1], 4),
        "box_first": {name: round(value, 4) for name, value in first.items()},
        "box_last": {name: round(value, 4) for name, value in boxes[-1].items()},
        "figure_is_apart_by_more_than": FIGURE,
        "unit": "shares of the frame's side; the size is the box's diagonal against the first frame's",
        "note": "a subject crossing the frame moves its box as a pan would: this cannot tell them apart",
    }


def first_frame(frame, source):
    """How close the clip's first frame is to the image it was made
    from, with the image brought to the frame's size as upstream does."""
    from PIL import Image

    height, width = frame.shape[:2]
    with Image.open(source) as image:
        given = np.asarray(image.convert("RGB").resize((width, height), Image.LANCZOS))
    difference = frame.astype(np.float64) - given.astype(np.float64)
    squared = float((difference ** 2).mean())
    ours, theirs = subject(frame), subject(given)
    union = float((ours | theirs).sum())
    return {
        "mean_absolute_difference": round(float(np.abs(difference).mean()), 3),
        "psnr_db": None if squared == 0 else round(10 * math.log10(255 ** 2 / squared), 2),
        "subject_overlap": round(float((ours & theirs).sum()) / union, 4) if union else None,
        "unit": "difference in levels of 255; overlap is intersection over union of the pixels darker than white",
    }


def fitness(frames, source):
    return {"border_white": border_white(frames), "camera": camera(frames), "first_frame": first_frame(frames[0], source)}
