"""Which joint of an unnamed skeleton is which, from its shape alone.

AnyTop reads a skeleton partly through its joint names: each name goes
through a text encoder, upstream finds the feet by `foot`, `toe` or
`hoof` in a name, and its preprocessing asks for the two hips and the two
shoulders by name to know which way the creature faces. An automatic
rigger names its joints `bone_0`, `bone_1`, ... and says none of that.

So for such a rig the names are worked out here, in the style of the
skeletons the model was trained on (`Bip01_L_Thigh`, `BN_Tail_01`). It
is a heuristic for a creature that stands on legs under a roughly
horizontal trunk, with Y up as glTF has it:

    limb     a chain that ends in a leaf and starts below a branching joint
    leg      a limb whose leaf is near the ground and that spans a good
             part of the creature's height
    sideways the direction between two legs that hang from the same joint
    front    where the bulk of the skeleton is, seen from the root (an
             automatic rig starts at the pelvis); failing that, where
             the feet point; failing that, the recipe's `front` param
    head     the limb that is not a leg and reaches furthest forward
    tail     the one that reaches furthest back

A rig that already has real names keeps them: only the legs are found
here, for the facing. numpy only.
"""
import re

import numpy

GENERIC = re.compile(r"(?i)(bone|joint|jnt|node|b|j)?[_\-. ]?\d+")
HIND = ("Thigh", "Calf", "HorseLink", "Foot", "Toe0")
FRONT = ("Clavicle", "UpperArm", "Forearm", "Hand", "Finger0")
AXES = {"+x": (1, 0, 0), "-x": (-1, 0, 0), "+z": (0, 0, 1), "-z": (0, 0, -1)}
UP = numpy.array([0.0, 1.0, 0.0])
# A leg's foot is within this share of the height above the lowest joint,
# and the leg spans at least this share of the height.
FOOT_BAND, LEG_SPAN = 0.15, 0.3


def generic(names):
    """Whether the names say nothing: bone_3, joint12, 7."""
    return all(GENERIC.fullmatch(name) for name in names)


def flat(vector):
    """A direction with its vertical part taken away."""
    vector = numpy.array(vector, dtype=float)
    vector[1] = 0.0
    return vector


def unit(vector):
    length = numpy.linalg.norm(vector)
    if length < 1e-9:
        raise ValueError("the skeleton gives no direction here: its joints coincide")
    return vector / length


def limbs(parents):
    """Every chain from just below a branching joint down to a leaf, as
    joint indices top first."""
    children = [[] for _ in parents]
    for joint, parent in enumerate(parents):
        if parent >= 0:
            children[parent].append(joint)
    found = []
    for leaf in (joint for joint, below in enumerate(children) if not below):
        chain = [leaf]
        while parents[chain[0]] > 0 and len(children[parents[chain[0]]]) == 1:
            chain.insert(0, parents[chain[0]])
        if parents[chain[0]] >= 0:
            found.append(chain)
    return found


def legs(parents, positions):
    """The limbs the creature stands on."""
    height = numpy.ptp(positions[:, 1])
    ground = positions[:, 1].min()
    return [chain for chain in limbs(parents)
            if positions[chain[-1], 1] <= ground + FOOT_BAND * height
            and positions[parents[chain[0]], 1] - positions[chain[-1], 1] >= LEG_SPAN * height]


def sideways(parents, positions, found):
    """The left-right direction, sign not yet decided."""
    feet = {}
    for chain in found:
        feet.setdefault(parents[chain[0]], []).append(positions[chain[-1]])
    total = numpy.zeros(3)
    for group in feet.values():
        if len(group) < 2:
            continue
        across = flat(max((a - b for a in group for b in group), key=lambda d: numpy.linalg.norm(flat(d))))
        total += across if across @ total >= 0 else -across
    if numpy.linalg.norm(total) > 1e-9:
        return unit(total)
    # No two legs share a joint: a body is longer than it is wide.
    points = numpy.array([positions[chain[-1]] for chain in found]) if len(found) >= 3 else positions
    spread = numpy.cov((points - points.mean(axis=0))[:, [0, 2]].T)
    minor = numpy.linalg.eigh(spread)[1][:, 0]
    return unit(numpy.array([minor[0], 0.0, minor[1]]))


def facing(parents, positions, found, front="auto"):
    """The horizontal direction the creature looks in, and how it was told."""
    forward = numpy.cross(UP, sideways(parents, positions, found))
    if front != "auto":
        if front not in AXES:
            raise ValueError(f"recipe param `front` is auto or one of {', '.join(AXES)}")
        return (forward if forward @ numpy.array(AXES[front]) >= 0 else -forward), f"the `front` param ({front})"
    along = positions @ forward
    lead = along.mean() - along[0]
    if abs(lead) > 0.15 * numpy.ptp(along):
        return (forward if lead > 0 else -forward), "the root joint is at the rear of the skeleton"
    toes = sum((positions[chain[-1]] - positions[parents[chain[-1]]]) @ forward for chain in found)
    if found and abs(toes) / len(found) > 0.02 * numpy.ptp(positions[:, 1]):
        return (forward if toes > 0 else -forward), "the feet point that way"
    raise ValueError(
        "which way this skeleton faces cannot be told from its shape: set the recipe param `front` to "
        + ", ".join(AXES))


def rows(parents, positions, found, forward):
    """Legs grouped into pairs across the body, rear row first, each leg
    with its side."""
    right = numpy.cross(forward, UP)
    length = numpy.ptp(positions @ forward) or 1.0
    ordered = sorted(found, key=lambda chain: positions[chain[0]] @ forward)
    grouped = []
    for chain in ordered:
        station = positions[chain[0]] @ forward
        same = grouped and (parents[grouped[-1][-1][0]] == parents[chain[0]]
                            or station - positions[grouped[-1][-1][0]] @ forward < 0.1 * length)
        grouped.append([chain]) if not same else grouped[-1].append(chain)
    sided = []
    for group in grouped:
        middle = numpy.mean([positions[chain[-1]] for chain in group], axis=0)
        by_side = sorted(group, key=lambda chain: (positions[chain[-1]] - middle) @ right)
        half = len(by_side) // 2
        sided.append([(chain, "L" if place < half else "R") for place, chain in enumerate(by_side)])
    return sided


# Which of a leg's five parts a shorter leg has, top first. A short hind
# leg keeps its thigh; a short front one has no collar bone.
PICKS = {
    HIND: {1: (3,), 2: (0, 3), 3: (0, 1, 3), 4: (0, 1, 2, 3)},
    FRONT: {1: (3,), 2: (1, 3), 3: (1, 2, 3), 4: (0, 1, 2, 3)},
}


def parts(count, wanted):
    """`count` names for a leg, top first, from a five-part list; a leg
    with more joints than that numbers the rest."""
    names = [wanted[index] for index in PICKS[wanted].get(count, (0, 1, 2, 3, 4))]
    return names + [f"{wanted[4]}Nub{extra}" for extra in range(count - len(names))]


def describe(names, parents, positions, front="auto", mode="auto"):
    """What the skeleton is, for the run and for the record.

    Returns the names to use (unique, plain words), the four joints that
    say which way it faces, the legs, the forward direction and where
    each of those came from."""
    positions = numpy.asarray(positions, dtype=float)
    if mode not in ("auto", "keep", "label"):
        raise ValueError("recipe param `names` is auto, keep or label")
    found = legs(parents, positions)
    if len(found) < 2:
        raise ValueError(
            f"this skeleton has {len(found)} legs that reach the ground from its body: AnyTop's preprocessing "
            "needs a left and a right hip to orient it")
    forward, told = facing(parents, positions, found, front)
    sided = rows(parents, positions, found, forward)
    relabel = mode == "label" or (mode == "auto" and generic(names))
    chosen = labels(parents, positions, sided, forward) if relabel else plain(names)

    def pair(row):
        left = [chain[0] for chain, side in row if side == "L"]
        rightward = [chain[0] for chain, side in row if side == "R"]
        # A row of one leg stands for both of its sides.
        return (rightward or left)[-1], (left or rightward)[0]

    hips, shoulders = pair(sided[0]), pair(sided[-1])
    return {
        "names": chosen,
        "names_from": "worked out from the skeleton's shape" if relabel else "the rig's own",
        "face_joints": [hips[0], hips[1], shoulders[0], shoulders[1]],
        "legs": [{"joints": chain, "side": side, "row": place} for place, row in enumerate(sided)
                 for chain, side in row],
        "forward": [round(float(value), 6) for value in forward],
        "facing_from": told,
    }


def plain(names):
    """The rig's own names as words a BVH can hold, each used once."""
    seen, out = {}, []
    for name in names:
        word = re.sub(r"\W", "_", name) or "joint"
        seen[word] = seen.get(word, 0) + 1
        out.append(word if seen[word] == 1 else f"{word}_{seen[word]}")
    return out


def labels(parents, positions, sided, forward):
    names = [None] * len(parents)
    names[0] = "Bip01_Pelvis"
    for place, row in enumerate(sided):
        front_row = len(sided) > 1 and place == len(sided) - 1
        # More than two rows: the middle ones are numbered so no name repeats.
        number = "" if place in (0, len(sided) - 1) else str(place + 1)
        counts = {}
        for chain, side in row:
            counts[side] = counts.get(side, 0) + 1
            extra = "" if counts[side] == 1 else chr(ord("a") + counts[side] - 1)
            for joint, part in zip(chain, parts(len(chain), FRONT if front_row else HIND)):
                names[joint] = f"Bip01_{side}_{part}{number}{extra}"
    taken = {id(chain) for row in sided for chain, _side in row}
    rest = sorted((chain for chain in limbs(parents) if id(chain) not in taken and names[chain[0]] is None),
                  key=lambda chain: positions[chain[-1]] @ forward)
    rest = [chain for chain in rest if all(names[joint] is None for joint in chain)]
    along = positions @ forward
    head = rest.pop() if rest and along[rest[-1][-1]] > along.mean() else None
    tail = rest.pop(0) if rest and along[rest[0][-1]] < along[0] + 1e-9 else None
    if head:
        for place, joint in enumerate(head[:-1]):
            names[joint] = "Bip01_Neck" + (str(place) if place else "")
        names[head[-1]] = "Bip01_Head"
    for place, joint in enumerate(tail or ()):
        names[joint] = f"BN_Tail_{place + 1:02d}"
    for number, chain in enumerate(rest, start=1):
        for place, joint in enumerate(chain):
            names[joint] = f"BN_Extra{number}_{place + 1:02d}"
    # The trunk: from the root to where the front legs, or the head, hang.
    front_top = sided[-1][0][0][0] if len(sided) > 1 else (head[0] if head else 0)
    trunk, joint = [], parents[front_top]
    while joint > 0:
        trunk.insert(0, joint)
        joint = parents[joint]
    for place, joint in enumerate(joint for joint in trunk if names[joint] is None):
        names[joint] = "Bip01_Spine" + (str(place) if place else "")
    for joint, name in enumerate(names):
        if name is None:
            names[joint] = f"BN_Bone_{joint:02d}"
    return names


def model_for(leg_count):
    """Upstream's checkpoint for a creature with this many legs."""
    return {2: "bipeds", 4: "quadropeds"}.get(leg_count, "millipeds_snakes" if leg_count >= 6 else "all")
