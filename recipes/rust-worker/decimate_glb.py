"""Lower one GLB's triangle count with Blender, and measure what the change cost.

runner.py starts one headless Blender per file:

    blender -b --factory-startup -noaudio --python-exit-code 3 --python decimate_glb.py -- \
        SOURCE OUT_DIR NAME MODE VALUE

MODE is `faces` (VALUE triangles for the whole file) or `percent` (VALUE in every hundred of
the file's own triangles). It writes into OUT_DIR:

- NAME.glb      the decimated file
- facts.json    counts before and after, what was kept, and how far the result moved

The method is edge collapse (Blender's Decimate modifier). It moves no vertex off the old
surface's edges, and it blends UVs and bone weights along each collapsed edge, so the
texture and the skin stay usable. Two things are done first, because without them the
result has cracks:

- A GLB stores a vertex once per UV island and per hard edge, so as imported the surface is
  open along every texture seam and a collapse pulls the two sides apart. Coincident
  vertices are welded; the UVs live on face corners and keep their seams.
- The imported per-corner normals describe the old triangles. They are dropped and the
  result is smooth-shaded, with edges sharper than SHARP_ANGLE kept hard.

Nothing is assumed about what the model is. The result is read back from the written file
and measured the same way as the source, so `after` is what a user of the file gets.
Exit codes: 0 done, 2 nothing to decimate, 3 an error, 4 written but something was lost.
Runs under Blender 4.5 and later.
"""
import json
import math
import sys

import bmesh
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
from mathutils.geometry import barycentric_transform

WELD = 1e-6                     # of the model's diagonal: only vertices in the same place
SHARP_ANGLE = math.radians(60)  # edges bent further than this stay hard
SAMPLES = 20000                 # most points compared for surface and texture change
JOINT_MOVE = 1e-4               # of the diagonal: a joint further off than this has moved
JOINT_TURN = 0.1                # degrees


def arguments():
    source, out_dir, name, mode, value = sys.argv[sys.argv.index("--") + 1:]
    if mode not in ("faces", "percent"):
        raise ValueError("mode must be faces or percent")
    return {"source": source, "out_dir": out_dir, "name": name, "mode": mode, "value": int(value)}


def say(message):
    print(f"decimate: {message}", flush=True)


def target_triangles(mode, value, triangles):
    """How many triangles the file should end with. Never more than it has."""
    wanted = value if mode == "faces" else math.ceil(triangles * value / 100)
    return max(1, min(wanted, triangles))


# ---------------------------------------------------------------- scene

def load(source):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=source)
    for obj in bpy.data.objects:
        if obj.type == "ARMATURE":
            obj.data.pose_position = "REST"
    bpy.context.view_layer.update()


def meshes():
    # The importer keeps a bone-shape sphere in a hidden collection; only what shows counts.
    return [obj for obj in bpy.context.scene.objects if obj.type == "MESH" and obj.visible_get()]


def armatures():
    return [obj for obj in bpy.context.scene.objects if obj.type == "ARMATURE"]


def bone_groups(obj):
    """The indices of the vertex groups that drive `obj` from an armature, if any do."""
    rigs = [m.object for m in obj.modifiers if m.type == "ARMATURE" and m.object]
    names = {bone.name for rig in rigs for bone in rig.data.bones}
    return {group.index for group in obj.vertex_groups if group.name in names}


def base_image(material):
    """The image feeding a material's base colour, found by walking back from the shader."""
    if not material or not material.node_tree:
        return None
    shader = next((n for n in material.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    waiting, seen = ([shader.inputs["Base Color"]] if shader else []), set()
    while waiting:
        socket = waiting.pop()
        for link in socket.links:
            node = link.from_node
            if node.type == "TEX_IMAGE" and node.image:
                return node.image
            if node.name not in seen:
                seen.add(node.name)
                waiting += list(node.inputs)
    return None


def welded_edges(mesh, distance):
    """Open and non-manifold edge counts once coincident vertices count as one."""
    shape = bmesh.new()
    shape.from_mesh(mesh)
    bmesh.ops.remove_doubles(shape, verts=shape.verts, dist=distance)
    open_edges = sum(1 for edge in shape.edges if len(edge.link_faces) == 1)
    crowded = sum(1 for edge in shape.edges if len(edge.link_faces) > 2)
    shape.free()
    return open_edges, crowded


def measure():
    """Counts for the scene as it stands, and its box in world space."""
    objects = meshes()
    points = [obj.matrix_world @ v.co for obj in objects for v in obj.data.vertices]
    low = Vector(min(p[i] for p in points) for i in range(3)) if points else Vector()
    high = Vector(max(p[i] for p in points) for i in range(3)) if points else Vector()
    diagonal = max((high - low).length, 1e-9)
    facts = {"meshes": len(objects), "vertices": 0, "faces": 0, "triangles": 0,
             "meshes_with_uvs": 0, "open_edges": 0, "non_manifold_edges": 0,
             "skinned_meshes": 0, "skinned_vertices": 0, "unweighted_vertices": 0,
             "most_influences": 0}
    materials, textured = set(), set()
    for obj in objects:
        mesh = obj.data
        facts["vertices"] += len(mesh.vertices)
        facts["faces"] += len(mesh.polygons)
        facts["triangles"] += sum(polygon.loop_total - 2 for polygon in mesh.polygons)
        facts["meshes_with_uvs"] += bool(mesh.uv_layers)
        open_edges, crowded = welded_edges(mesh, diagonal * WELD)
        facts["open_edges"] += open_edges
        facts["non_manifold_edges"] += crowded
        for slot in obj.material_slots:
            if slot.material:
                materials.add(slot.material.name)
                if base_image(slot.material):
                    textured.add(slot.material.name)
        bones = bone_groups(obj)
        if bones:
            facts["skinned_meshes"] += 1
            for vertex in mesh.vertices:
                held = sum(1 for g in vertex.groups if g.group in bones and g.weight > 0)
                facts["skinned_vertices"] += held > 0
                facts["unweighted_vertices"] += held == 0
                facts["most_influences"] = max(facts["most_influences"], held)
    images = [image for image in bpy.data.images if image.source == "FILE"]
    facts.update({
        "materials": len(materials), "textured_materials": len(textured),
        "images": len(images),
        "image_pixels": sorted(image.size[0] * image.size[1] for image in images),
        "armatures": len(armatures()),
        "joints": sum(len(rig.data.bones) for rig in armatures()),
        "animations": len(bpy.data.actions),
        "box_low": [round(v, 5) for v in low], "box_high": [round(v, 5) for v in high],
    })
    return facts


def skeleton():
    """Every joint's parent and rest placement in world space, by name."""
    joints = {}
    for rig in armatures():
        for bone in rig.data.bones:
            joints[f"{rig.name}/{bone.name}"] = (bone.parent.name if bone.parent else None,
                                                 rig.matrix_world @ bone.matrix_local)
    return joints


def skeleton_change(before, after, diagonal):
    """How far the joints moved between two readings; None when they are not the same joints."""
    if {k: v[0] for k, v in before.items()} != {k: v[0] for k, v in after.items()}:
        return None
    moved = turned = 0.0
    for name, (_, was) in before.items():
        now = after[name][1]
        moved = max(moved, (was.to_translation() - now.to_translation()).length / diagonal)
        turned = max(turned, math.degrees(was.to_quaternion().rotation_difference(
            now.to_quaternion()).angle))
    return {"moved": round(moved, 6), "turned_degrees": round(turned, 4)}


# ---------------------------------------------------------------- the surface, to compare with

def pixels_of(image):
    """An image's colours as rows of RGBA floats. Uses Blender's own numpy."""
    import numpy
    width, height = image.size
    if not width or not height:
        return None
    data = numpy.empty(width * height * 4, dtype=numpy.float32)
    image.pixels.foreach_get(data)
    return data.reshape(height, width, 4)


def colour_at(pixels, uv):
    height, width = pixels.shape[:2]
    x = min(int((uv[0] % 1.0) * width), width - 1)
    y = min(int((uv[1] % 1.0) * height), height - 1)
    return pixels[y, x, :3]


def surface():
    """The scene's triangles in world space with each corner's UV and the face's base-colour
    pixels: what a later result is laid against. Polygons are fanned, which is exact for
    the triangles this is used on."""
    corners, uvs, colours, cache = [], [], [], {}
    for obj in meshes():
        mesh, matrix = obj.data, obj.matrix_world
        layer = mesh.uv_layers.active
        world = [matrix @ v.co for v in mesh.vertices]
        slot_pixels = []
        for slot in obj.material_slots:
            image = base_image(slot.material)
            if image and image.name not in cache:
                cache[image.name] = pixels_of(image)
            slot_pixels.append(cache.get(image.name) if image else None)
        for polygon in mesh.polygons:
            loops = list(polygon.loop_indices)
            pixels = (slot_pixels[polygon.material_index]
                      if polygon.material_index < len(slot_pixels) else None)
            for a, b in zip(loops[1:], loops[2:]):
                triple = (loops[0], a, b)
                corners.append([world[mesh.loops[i].vertex_index] for i in triple])
                uvs.append([layer.data[i].uv.copy() for i in triple] if layer else None)
                colours.append(pixels)
    return {"corners": corners, "uvs": uvs, "pixels": colours}


def compare(old, new, diagonal):
    """How far the new surface lies from the old one, and how much the colour seen at the
    same place changed. Distances are in diagonals; colour is 0 (same) to 1."""
    if not old["corners"] or not new["corners"]:
        return {}
    flat = [point for triangle in old["corners"] for point in triangle]
    tree = BVHTree.FromPolygons(flat, [(i, i + 1, i + 2) for i in range(0, len(flat), 3)])
    step = max(1, len(new["corners"]) // SAMPLES)
    distances, differences = [], []
    for index in range(0, len(new["corners"]), step):
        a, b, c = new["corners"][index]
        centre = (a + b + c) / 3
        for point in (a, centre):
            nearest, _, _, distance = tree.find_nearest(point)
            if nearest is not None:
                distances.append(distance / diagonal)
        nearest, _, face, _ = tree.find_nearest(centre)
        if face is None or new["uvs"][index] is None or old["uvs"][face] is None:
            continue
        if new["pixels"][index] is None or old["pixels"][face] is None:
            continue
        n_uv = sum(new["uvs"][index], Vector((0.0, 0.0))) / 3
        o_uv = barycentric_transform(nearest, *old["corners"][face],
                                     *[uv.to_3d() for uv in old["uvs"][face]])
        was, now = colour_at(old["pixels"][face], o_uv), colour_at(new["pixels"][index], n_uv)
        differences.append(float(abs(was - now).mean()))
    found = {"samples": len(distances)}
    if distances:
        found["surface_mean"] = round(sum(distances) / len(distances), 6)
        found["surface_most"] = round(max(distances), 6)
    if differences:
        ordered = sorted(differences)
        found["colour_mean"] = round(sum(ordered) / len(ordered), 4)
        found["colour_9_in_10"] = round(ordered[len(ordered) * 9 // 10], 4)
    return found


def skin():
    """Every skinned vertex's place in world space and its bone weights, summing to one."""
    held = []
    for obj in meshes():
        bones = bone_groups(obj)
        names = {group.index: group.name for group in obj.vertex_groups}
        for vertex in obj.data.vertices if bones else ():
            weights = {names[g.group]: g.weight for g in vertex.groups
                       if g.group in bones and g.weight > 0}
            total = sum(weights.values())
            if total > 0:
                held.append((obj.matrix_world @ vertex.co,
                             {name: weight / total for name, weight in weights.items()}))
    return held


def skin_change(old, new):
    """How differently the new vertices are bound from the old vertex nearest each: the
    share of a vertex's weight that sits on other bones, 0 (same) to 1."""
    if not old or not new:
        return {}
    tree = KDTree(len(old))
    for index, (point, _) in enumerate(old):
        tree.insert(point, index)
    tree.balance()
    shifts = []
    for point, weights in new[::max(1, len(new) // SAMPLES)]:
        was = old[tree.find(point)[1]][1]
        shifts.append(sum(abs(weights.get(name, 0.0) - was.get(name, 0.0))
                          for name in set(weights) | set(was)) / 2)
    return {"skin_mean": round(sum(shifts) / len(shifts), 4), "skin_most": round(max(shifts), 4)}


# ---------------------------------------------------------------- the change

def prepare(obj, distance):
    """Weld the seams the file format split, make every face a triangle, and drop the
    normals that described the old faces."""
    mesh = obj.data
    shape = bmesh.new()
    shape.from_mesh(mesh)
    bmesh.ops.remove_doubles(shape, verts=shape.verts, dist=distance)
    bmesh.ops.triangulate(shape, faces=shape.faces)
    shape.to_mesh(mesh)
    shape.free()
    for name in ("custom_normal", "sharp_edge", "sharp_face"):
        attribute = mesh.attributes.get(name)
        if attribute:
            mesh.attributes.remove(attribute)
    mesh.validate()
    mesh.update()


def collapse(obj, ratio):
    """Blender's edge-collapse decimation, applied to the mesh itself, under any armature."""
    if obj.data.shape_keys:
        raise RuntimeError("a mesh with shape keys cannot be decimated")
    modifier = obj.modifiers.new("decimate", "DECIMATE")
    modifier.decimate_type = "COLLAPSE"
    modifier.ratio = ratio
    modifier.use_collapse_triangulate = True
    with bpy.context.temp_override(object=obj, active_object=obj, selected_objects=[obj]):
        bpy.ops.object.modifier_move_to_index(modifier=modifier.name, index=0)
        bpy.ops.object.modifier_apply(modifier=modifier.name)
    obj.data.validate()


def shade(obj):
    """Smooth normals from the new faces, hard only where the surface really bends."""
    mesh = obj.data
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.set_sharp_from_angle(angle=SHARP_ANGLE)
    mesh.update()


def decimate(target, total, distance):
    ratio = target / total
    for obj in meshes():
        prepare(obj, distance)
    if ratio < 1:
        for obj in meshes():
            collapse(obj, ratio)
    for obj in meshes():
        shade(obj)


def export(path):
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_yup=True,
                              export_skins=True, export_animations=True)


def kept(before, after, joints):
    """Each thing the source had that the result must still have."""
    return {
        "uvs": after["meshes_with_uvs"] >= min(before["meshes_with_uvs"], after["meshes"]),
        "materials": after["materials"] >= before["materials"]
                     and after["textured_materials"] >= before["textured_materials"],
        "images": after["images"] >= before["images"]
                  and after["image_pixels"] == before["image_pixels"],
        "joints": after["joints"] == before["joints"] and joints is not None
                  and joints["moved"] <= JOINT_MOVE and joints["turned_degrees"] <= JOINT_TURN,
        "skin": after["skinned_meshes"] == before["skinned_meshes"]
                and after["unweighted_vertices"] <= before["unweighted_vertices"],
        "animations": after["animations"] >= before["animations"],
    }


# ---------------------------------------------------------------- main

def main():
    args = arguments()
    out, name = args["out_dir"], args["name"]
    report = {"target": {"mode": args["mode"], "value": args["value"]}}

    def write():
        with open(f"{out}/facts.json", "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=1, sort_keys=True)

    load(args["source"])
    before = report["before"] = measure()
    say("before " + json.dumps(before, sort_keys=True))
    if not before["triangles"]:
        say("the file has no mesh to decimate")
        write()
        return 2
    diagonal = max((Vector(before["box_high"]) - Vector(before["box_low"])).length, 1e-9)
    old_joints, old_surface, old_skin = skeleton(), surface(), skin()
    target = target_triangles(args["mode"], args["value"], before["triangles"])
    report["target"]["triangles"] = target
    decimate(target, before["triangles"], diagonal * WELD)
    export(f"{out}/{name}.glb")

    # Everything below is about the file as written, read back the way the source was.
    load(f"{out}/{name}.glb")
    after = report["after"] = measure()
    say("after " + json.dumps(after, sort_keys=True))
    joints = skeleton_change(old_joints, skeleton(), diagonal)
    report["joints"] = joints
    report["change"] = compare(old_surface, surface(), diagonal)
    report["change"].update(skin_change(old_skin, skin()))
    report["change"]["box"] = [round(max(abs(after[key][i] - before[key][i])
                                         for key in ("box_low", "box_high")) / diagonal, 6)
                               for i in range(3)]
    report["kept"] = kept(before, after, joints)
    say("change " + json.dumps(report["change"], sort_keys=True))
    say("kept " + json.dumps(report["kept"], sort_keys=True))
    write()
    lost = sorted(key for key, ok in report["kept"].items() if not ok)
    if lost:
        say("lost: " + ", ".join(lost))
        return 4
    say(f"wrote {name}.glb")
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception as error:
        import traceback
        traceback.print_exc()
        say(f"failed: {type(error).__name__}")
        code = 3
    sys.stdout.flush()
    # Blender's own exit code is 0 after a script returns; leave with the script's.
    import os
    os._exit(code)
