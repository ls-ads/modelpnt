"""What an upscaled video is held to, and the pictures that let a person
judge it.

A super-resolution model is asked for the same clip with more pixels. Two
things can be counted: the file has the size, length and rate it should,
and each output frame, averaged back down to the input's size, is still
the input frame. The second is one number a frame, in 8-bit levels, with
the same number for a plain bicubic enlargement beside it: a broken
upscale (shifted, tinted, tiled wrongly, another frame) shows there.
Whether the result is any sharper is not a number here: two side-by-side
pictures put bicubic next to the model for a person to look at.

Frames are numpy arrays of shape (height, width, 3), 0 to 255. numpy at
import; imageio and Pillow only in the functions that read and write
files.
"""
from pathlib import Path

import numpy as np

# An output frame averaged back down is counted as the input frame when
# it differs by at most this many 8-bit levels on average. This file's own
# choice: H.264 and a restoring model each move a pixel a level or two.
SAME_WITHIN_LEVELS = 6.0
# upstream's own default quality for H.264 (`--crf`, lower is better).
CRF = 14
# The detail picture: a third of the frame's shorter side, shown with
# every pixel doubled so the difference can be seen without zooming.
DETAIL_SHARE, DETAIL_ZOOM = 3, 2
GAP = 8


def expected(frames, fps, time_scale):
    """What upstream says comes out: time_scale - 1 new frames between
    each pair of input frames, at time_scale times the rate."""
    return (frames - 1) * time_scale + 1, fps * time_scale


def picks(count):
    """The first, middle and last frame of a clip, each once."""
    return sorted({0, count // 2, count - 1})


def box_down(frame, scale):
    """A frame averaged over scale x scale blocks: the plainest way back
    to the input's size, with no filter of its own to argue about."""
    frame = np.asarray(frame, dtype=np.float64)
    height, width = frame.shape[0] // scale, frame.shape[1] // scale
    blocks = frame[:height * scale, :width * scale].reshape(height, scale, width, scale, -1)
    return blocks.mean(axis=(1, 3))


def difference(first, second):
    """Mean absolute difference of two frames of one size, in levels."""
    first, second = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    if first.shape != second.shape:
        raise ValueError(f"frames of {first.shape[1]}x{first.shape[0]} and {second.shape[1]}x{second.shape[0]}")
    return float(np.abs(first - second).mean())


def bicubic(frame, scale):
    """The input frame enlarged the plain way, for comparison."""
    from PIL import Image

    image = Image.fromarray(np.asarray(frame, dtype=np.uint8))
    return np.asarray(image.resize((image.width * scale, image.height * scale), Image.BICUBIC))


def detail_box(frame, side):
    """The side x side window of a frame with the most edges in it, as
    (left, top, right, bottom): where sharpening or damage would show.
    Windows are tried on a coarse grid; the first of equals wins."""
    grey = np.asarray(frame, dtype=np.float64).mean(axis=-1)
    height, width = grey.shape
    side = min(side, height, width)
    edges = np.zeros_like(grey)
    edges[:, 1:] += np.abs(np.diff(grey, axis=1))
    edges[1:, :] += np.abs(np.diff(grey, axis=0))
    total = np.pad(edges.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)))
    step = max(1, side // 4)
    best, found = -1.0, (0, 0)
    for top in sorted({*range(0, height - side + 1, step), height - side}):
        for left in sorted({*range(0, width - side + 1, step), width - side}):
            inside = (total[top + side, left + side] - total[top, left + side]
                      - total[top + side, left] + total[top, left])
            if inside > best:
                best, found = inside, (left, top)
    return found[0], found[1], found[0] + side, found[1] + side


def side_by_side(left, right, zoom=1):
    """Two pictures of one size on one canvas, a grey bar between them,
    each pixel repeated `zoom` times and never smoothed."""
    left, right = np.asarray(left, dtype=np.uint8), np.asarray(right, dtype=np.uint8)
    if left.shape != right.shape:
        raise ValueError("the two halves of a comparison are one size")
    if zoom > 1:
        left, right = (half.repeat(zoom, axis=0).repeat(zoom, axis=1) for half in (left, right))
    bar = np.full((left.shape[0], GAP, 3), 128, dtype=np.uint8)
    return np.concatenate([left, bar, right], axis=1)


def comparisons(source, made, scale):
    """The two pictures for one frame: the whole frame, and its busiest
    third at twice the size. Bicubic on the left, the model on the right,
    the same crop of both. Returns [(picture, crop, zoom)]."""
    plain = bicubic(source, scale)
    made = np.asarray(made, dtype=np.uint8)
    height, width = made.shape[:2]
    side = max(scale, min(height, width) // DETAIL_SHARE // scale * scale)
    left, top, right, bottom = detail_box(plain, side)
    return [
        (side_by_side(plain, made), [0, 0, width, height], 1),
        (side_by_side(plain[top:bottom, left:right], made[top:bottom, left:right], DETAIL_ZOOM),
         [left, top, right, bottom], DETAIL_ZOOM),
    ]


def round_trip(pairs, scale):
    """For (input frame number, output frame number, input frame, output
    frame): how far the output, averaged back down, is from the input,
    and how far a bicubic enlargement is by the same measure."""
    rows = []
    for before, after, source, made in pairs:
        rows.append({
            "input_frame": before, "output_frame": after,
            "model": round(difference(source, box_down(made, scale)), 3),
            "bicubic": round(difference(source, box_down(bicubic(source, scale), scale)), 3),
        })
    worst = max(row["model"] for row in rows)
    return {
        "unit": "mean absolute difference in 8-bit levels (0 to 255) between an input frame and the matching "
                "output frame averaged over scale x scale blocks; `bicubic` is the same for a bicubic enlargement",
        "frames": rows, "worst": worst, "same_within_levels": SAME_WITHIN_LEVELS,
        "output_is_the_input_enlarged": bool(worst <= SAME_WITHIN_LEVELS),
    }


def checks(before, after, scale, time_scale):
    """Whether the file is the size, length and rate that was asked for.
    `frames_and_fps_unchanged` is only a claim at time_scale 1."""
    frames, fps = expected(before["frames"], before["fps"], time_scale)
    found = {
        "expected_width": before["width"] * scale, "expected_height": before["height"] * scale,
        "expected_frames": frames, "expected_fps": round(fps, 3),
        "size_is_input_times_scale": (after["width"], after["height"]) == (before["width"] * scale,
                                                                          before["height"] * scale),
        "frames_as_expected": after["frames"] == frames,
        "fps_as_expected": abs(after["fps"] - fps) < 0.01,
        "no_audio": after["audio_codec"] is None,
    }
    if time_scale == 1:
        found["frames_and_fps_unchanged"] = (after["frames"] == before["frames"]
                                             and abs(after["fps"] - before["fps"]) < 0.01)
    return found


# --- files ---------------------------------------------------------------

def read(path, wanted=()):
    """What a video file holds, read from the file by decoding all of it:
    its size, rate and frame count, and the frames numbered in `wanted`.
    Nothing else is kept, so a long clip costs time and not memory."""
    import imageio.v2 as imageio

    kept, count = {}, 0
    with imageio.get_reader(str(path), format="ffmpeg") as reader:
        meta = reader.get_meta_data()
        for count, frame in enumerate(reader, start=1):
            if count - 1 in wanted:
                kept[count - 1] = np.asarray(frame)[..., :3].copy()
    if not count:
        raise ValueError(f"{Path(path).name} holds no video frames")
    height, width = (kept[min(kept)].shape[:2] if kept else (int(meta["size"][1]), int(meta["size"][0])))
    fps = float(meta["fps"])
    return {"width": int(width), "height": int(height), "frames": count, "fps": fps,
            "seconds": round(count / fps, 3), "audio_codec": meta.get("audio_codec") or None}, kept


def to_frames(video, folder):
    """Every frame of the input as a PNG in `folder`, named so they sort
    in order: upstream reads a folder of frames with OpenCV alone, where a
    video file needs an ffprobe on the machine. Returns what `read` does."""
    import imageio.v2 as imageio
    from PIL import Image

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    count, size = 0, None
    with imageio.get_reader(str(video), format="ffmpeg") as reader:
        meta = reader.get_meta_data()
        for count, frame in enumerate(reader, start=1):
            image = Image.fromarray(np.asarray(frame)[..., :3])
            size = image.size
            image.save(folder / f"{count - 1:06d}.png", compress_level=1)
    if count < 2:
        raise ValueError(f"{Path(video).name} holds {count} frame(s): a video to upscale has at least two")
    fps = float(meta["fps"])
    return {"width": size[0], "height": size[1], "frames": count, "fps": fps, "seconds": round(count / fps, 3),
            "audio_codec": meta.get("audio_codec") or None}


def encode(folder, target, fps):
    """The frames upstream wrote, as H.264 in an MP4 with no audio, at
    upstream's own default quality. Returns how many went in."""
    import imageio.v2 as imageio
    from PIL import Image

    files = sorted(Path(folder).glob("*.png"))
    if not files:
        raise RuntimeError("upstream wrote no frames")
    # quality=None: the rate is the -crf given here and nothing imageio
    # adds. A macro block of 2 keeps the frame at its own size.
    with imageio.get_writer(str(target), format="ffmpeg", fps=fps, codec="libx264", quality=None,
                            pixelformat="yuv420p", macro_block_size=2,
                            output_params=["-crf", str(CRF)]) as writer:
        for file in files:
            with Image.open(file) as image:
                writer.append_data(np.asarray(image.convert("RGB")))
    return len(files)


def describe(source, product, scale, time_scale, preview_path):
    """validation.json for a finished upscale, everything read back from
    the two files, and the two comparison pictures written through
    `preview_path(name)`. A file that is not the size or length asked for
    is an error, not a report."""
    from PIL import Image

    before, _ = read(source)
    chosen = picks(before["frames"])
    _, sources = read(source, chosen)
    after, made = read(product, [frame * time_scale for frame in chosen])
    found = checks(before, after, scale, time_scale)
    wrong = [name for name in ("size_is_input_times_scale", "frames_as_expected", "fps_as_expected")
             if not found[name]]
    if wrong:
        raise RuntimeError(
            f"the upscaled video is {after['width']}x{after['height']}, {after['frames']} frames at "
            f"{after['fps']:g} a second, where {found['expected_width']}x{found['expected_height']}, "
            f"{found['expected_frames']} frames at {found['expected_fps']:g} were asked for")
    pairs = [(frame, frame * time_scale, sources[frame], made[frame * time_scale]) for frame in chosen]
    middle = chosen[len(chosen) // 2]
    previews = []
    for slot, (picture, crop, zoom) in enumerate(comparisons(sources[middle], made[middle * time_scale], scale)):
        Image.fromarray(picture).save(preview_path(f"preview-{slot}.png"))
        previews.append({"file": f"preview-{slot}.png", "input_frame": middle, "output_frame": middle * time_scale,
                         "crop_in_output_pixels": crop, "pixel_zoom": zoom,
                         "left": f"the input frame enlarged x{scale} with bicubic", "right": "the model's output"})
    return {
        "file": Path(product).name, "bytes": Path(product).stat().st_size,
        "scale": scale, "time_scale": time_scale,
        "input": before, "output": after, "checks": found,
        "round_trip": round_trip(pairs, scale), "previews": previews,
    }
