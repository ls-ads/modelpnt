"""Render one GLB to PNG images with Blender's Cycles on the CPU, and measure it.

runner.py starts one headless Blender per file:

    blender -b --factory-startup -noaudio --python-exit-code 3 --python render_glb.py -- \
        SOURCE OUT_DIR NAME VIEWS SIZE SAMPLES WIREFRAME

and writes into OUT_DIR:

- NAME-shaded-N.png  for N in 0..VIEWS-1, a turntable starting at the model's front
- NAME-wire-N.png    with WIREFRAME 1: the same views with the mesh's edges drawn over it
- NAME-bones-N.png   for a rigged file: the mesh made see-through and the bones drawn in it
- NAME-sheet.png     every image above on one contact sheet, a row per kind
- facts.json         counts of faces, vertices, joints and the like

The model is shown as imported: an armature is put in its rest pose and nothing is fixed.
Runs under Blender 4.5 and later.
"""
import json
import math
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector

ELEVATION = math.radians(20)
FIELD_OF_VIEW = math.radians(40)
MARGIN = 1.08          # the model fills the frame but for this much room round it
BACKGROUND = (0.42, 0.43, 0.45)
WIRE_COLOUR = (0.01, 0.01, 0.012)
BONE_COLOUR = (1.0, 0.45, 0.05)


def arguments():
    argv = sys.argv[sys.argv.index("--") + 1:]
    source, out_dir, name, views, size, samples, wireframe = argv
    return {"source": source, "out_dir": out_dir, "name": name, "views": int(views),
            "size": int(size), "samples": int(samples), "wireframe": wireframe == "1"}


def say(message):
    print(f"render: {message}", flush=True)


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


def world_points(objects):
    """Every vertex of the evaluated meshes, in world space."""
    graph = bpy.context.evaluated_depsgraph_get()
    points = []
    for obj in objects:
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        matrix = evaluated.matrix_world
        points += [matrix @ vertex.co for vertex in mesh.vertices]
        evaluated.to_mesh_clear()
    return points


def bounds(points):
    low = Vector((min(p.x for p in points), min(p.y for p in points), min(p.z for p in points)))
    high = Vector((max(p.x for p in points), max(p.y for p in points), max(p.z for p in points)))
    return low, high


def facts(objects, points):
    graph = bpy.context.evaluated_depsgraph_get()
    vertices = faces = triangles = quads = ngons = 0
    skinned = 0
    for obj in objects:
        mesh = obj.evaluated_get(graph).to_mesh()
        mesh.calc_loop_triangles()
        vertices += len(mesh.vertices)
        faces += len(mesh.polygons)
        triangles += len(mesh.loop_triangles)
        for polygon in mesh.polygons:
            sides = polygon.loop_total
            quads += sides == 4
            ngons += sides > 4
        obj.evaluated_get(graph).to_mesh_clear()
        if obj.vertex_groups and any(m.type == "ARMATURE" for m in obj.modifiers):
            skinned += 1
    low, high = bounds(points) if points else (Vector(), Vector())
    return {
        "meshes": len(objects), "vertices": vertices, "faces": faces, "triangles": triangles,
        "quads": quads, "ngons": ngons,
        "armatures": len(armatures()), "joints": sum(len(a.data.bones) for a in armatures()),
        "skinned_meshes": skinned,
        "materials": len({slot.material.name for obj in objects for slot in obj.material_slots
                          if slot.material}),
        "images": len([image for image in bpy.data.images if image.source == "FILE"]),
        "animations": len(bpy.data.actions),
        "size": [round(value, 4) for value in (high - low)],
    }


def nodes_of(owner):
    # Blender 5 always uses nodes and warns when the old switch is read.
    if bpy.app.version < (5, 0, 0) and not owner.use_nodes:
        owner.use_nodes = True
    return owner.node_tree


def setup_render(size, samples):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.render.resolution_x = scene.render.resolution_y = size
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "AgX"
    world = bpy.data.worlds.new("backdrop")
    scene.world = world
    tree = nodes_of(world)
    background = tree.nodes.get("Background") or tree.nodes.new("ShaderNodeBackground")
    background.inputs["Color"].default_value = (*BACKGROUND, 1.0)
    background.inputs["Strength"].default_value = 1.0
    output = tree.nodes.get("World Output") or tree.nodes.new("ShaderNodeOutputWorld")
    tree.links.new(background.outputs["Background"], output.inputs["Surface"])


def add_camera_and_light():
    camera_data = bpy.data.cameras.new("camera")
    camera_data.angle = FIELD_OF_VIEW
    camera = bpy.data.objects.new("camera", camera_data)
    bpy.context.scene.collection.objects.link(camera)
    bpy.context.scene.camera = camera
    sun_data = bpy.data.lights.new("key", "SUN")
    sun_data.energy = 2.5
    sun_data.angle = math.radians(10)
    sun = bpy.data.objects.new("key", sun_data)
    bpy.context.scene.collection.objects.link(sun)
    return camera, sun


def place(camera, sun, centre, radius, sample, turn):
    """Put the camera at `turn` radians round the model, 0 being in front of it (glTF's +Z,
    which the importer turns into Blender's -Y), just far enough away that every sampled
    vertex is in the frame with a small margin. The key light follows the camera."""
    offset = Vector((math.sin(turn) * math.cos(ELEVATION), -math.cos(turn) * math.cos(ELEVATION),
                     math.sin(ELEVATION)))
    rotation = (-offset).to_track_quat("-Z", "Y")
    right, up = rotation @ Vector((1, 0, 0)), rotation @ Vector((0, 1, 0))
    reach = math.tan(FIELD_OF_VIEW / 2) / MARGIN
    distance = max((p - centre).dot(offset) + max(abs((p - centre).dot(right)),
                                                   abs((p - centre).dot(up))) / reach
                   for p in sample)
    camera.location = centre + offset * distance
    camera.rotation_euler = rotation.to_euler()
    camera.data.clip_start = max(distance - radius * 1.5, distance * 0.001)
    camera.data.clip_end = distance + radius * 2
    light_turn = turn - math.radians(40)
    direction = Vector((math.sin(light_turn), -math.cos(light_turn), 1.2)).normalized()
    sun.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()


def render_to(path):
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


# ---------------------------------------------------------------- the three kinds

def default_material():
    material = bpy.data.materials.new("plain")
    tree = nodes_of(material)
    shader = tree.nodes.get("Principled BSDF")
    if shader:
        shader.inputs["Base Color"].default_value = (0.7, 0.7, 0.7, 1.0)
    return material


def give_materials(objects):
    """A mesh with no material gets a plain grey one, so every overlay has a tree to go in."""
    plain = None
    for obj in objects:
        if not any(slot.material for slot in obj.material_slots):
            plain = plain or default_material()
            if obj.material_slots:
                obj.material_slots[0].material = plain
            else:
                obj.data.materials.append(plain)


def add_wire_overlay(objects, size):
    """Mix each material's surface with dark lines along every edge the renderer sees."""
    done = set()
    for obj in objects:
        for slot in obj.material_slots:
            material = slot.material
            if not material or material.name in done:
                continue
            done.add(material.name)
            tree = nodes_of(material)
            output = next((n for n in tree.nodes if n.type == "OUTPUT_MATERIAL"), None)
            if output is None or not output.inputs["Surface"].links:
                continue
            surface = output.inputs["Surface"].links[0].from_socket
            wire = tree.nodes.new("ShaderNodeWireframe")
            wire.use_pixel_size = True
            wire.inputs["Size"].default_value = max(1.0, size / 1024)
            line = tree.nodes.new("ShaderNodeEmission")
            line.inputs["Color"].default_value = (*WIRE_COLOUR, 1.0)
            mix = tree.nodes.new("ShaderNodeMixShader")
            tree.links.new(wire.outputs["Fac"], mix.inputs["Fac"])
            tree.links.new(surface, mix.inputs[1])
            tree.links.new(line.outputs["Emission"], mix.inputs[2])
            tree.links.new(mix.outputs["Shader"], output.inputs["Surface"])


def ghost_material():
    material = bpy.data.materials.new("ghost")
    tree = nodes_of(material)
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    clear = tree.nodes.new("ShaderNodeBsdfTransparent")
    body = tree.nodes.new("ShaderNodeBsdfDiffuse")
    body.inputs["Color"].default_value = (0.5, 0.55, 0.65, 1.0)
    mix = tree.nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = 0.18
    tree.links.new(clear.outputs["BSDF"], mix.inputs[1])
    tree.links.new(body.outputs["BSDF"], mix.inputs[2])
    tree.links.new(mix.outputs["Shader"], output.inputs["Surface"])
    return material


def bone_material():
    material = bpy.data.materials.new("bone")
    tree = nodes_of(material)
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    glow = tree.nodes.new("ShaderNodeEmission")
    glow.inputs["Color"].default_value = (*BONE_COLOUR, 1.0)
    glow.inputs["Strength"].default_value = 3.0
    tree.links.new(glow.outputs["Emission"], output.inputs["Surface"])
    return material


def add_bones(radius):
    """One mesh of octahedral bones, shaped like Blender's own, from each armature's rest pose."""
    shape = bmesh.new()
    for armature in armatures():
        matrix = armature.matrix_world
        for bone in armature.data.bones:
            head, tail = matrix @ bone.head_local, matrix @ bone.tail_local
            axis = tail - head
            length = axis.length
            if length < 1e-6:
                continue
            side = axis.orthogonal().normalized()
            other = axis.normalized().cross(side)
            width = max(length * 0.1, radius * 0.006)
            waist = head + axis * 0.2
            ring = [shape.verts.new(waist + (side * math.cos(a) + other * math.sin(a)) * width)
                    for a in (0, math.pi / 2, math.pi, 3 * math.pi / 2)]
            top, bottom = shape.verts.new(tail), shape.verts.new(head)
            for i in range(4):
                shape.faces.new((ring[i], ring[(i + 1) % 4], top))
                shape.faces.new((ring[(i + 1) % 4], ring[i], bottom))
    mesh = bpy.data.meshes.new("bones")
    shape.to_mesh(mesh)
    shape.free()
    mesh.materials.append(bone_material())
    obj = bpy.data.objects.new("bones", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def show_bones(objects, radius):
    ghost = ghost_material()
    for obj in objects:
        obj.visible_shadow = False
        if not obj.material_slots:
            obj.data.materials.append(ghost)
        for slot in obj.material_slots:
            slot.link = "OBJECT"
            slot.material = ghost
    add_bones(radius)


# ---------------------------------------------------------------- contact sheet

def contact_sheet(rows, path, size):
    """Every image on one sheet at half size, a row per kind. Uses Blender's own numpy."""
    import numpy
    tile = size // 2
    columns = max(len(row) for row in rows)
    sheet = numpy.zeros((tile * len(rows), tile * columns, 4), dtype=numpy.float32)
    sheet[..., :3] = BACKGROUND[0]
    sheet[..., 3] = 1.0
    # Blender's pixel rows run from the bottom, so the first row of images goes at the top.
    for r, row in enumerate(rows):
        for c, image_path in enumerate(row):
            image = bpy.data.images.load(image_path)
            width, height = image.size
            pixels = numpy.empty(width * height * 4, dtype=numpy.float32)
            image.pixels.foreach_get(pixels)
            pixels = pixels.reshape(height, width, 4)[::2, ::2][:tile, :tile]
            top = tile * (len(rows) - 1 - r)
            sheet[top:top + pixels.shape[0], c * tile:c * tile + pixels.shape[1]] = pixels
            bpy.data.images.remove(image)
    out = bpy.data.images.new("sheet", tile * columns, tile * len(rows), alpha=False)
    out.pixels.foreach_set(sheet.ravel())
    out.filepath_raw = path
    out.file_format = "PNG"
    out.save()


# ---------------------------------------------------------------- main

def main():
    args = arguments()
    out, name, size = args["out_dir"], args["name"], args["size"]
    load(args["source"])
    objects = meshes()
    points = world_points(objects)
    measured = facts(objects, points)
    with open(f"{out}/facts.json", "w", encoding="utf-8") as handle:
        json.dump(measured, handle, indent=1, sort_keys=True)
    say(json.dumps(measured, sort_keys=True))
    if not points:
        say("the file has no mesh to render")
        return 2
    low, high = bounds(points)
    centre = (low + high) / 2
    radius = max(max((p - centre).length for p in points), 1e-4)
    setup_render(size, args["samples"])
    camera, sun = add_camera_and_light()
    sample = points[::max(1, len(points) // 20000)]
    turns = [2 * math.pi * i / args["views"] for i in range(args["views"])]
    rows = []

    def turntable(kind):
        row = []
        for index, turn in enumerate(turns):
            place(camera, sun, centre, radius, sample, turn)
            path = f"{out}/{name}-{kind}-{index}.png"
            render_to(path)
            say(f"wrote {name}-{kind}-{index}.png")
            row.append(path)
        rows.append(row)

    give_materials(objects)
    turntable("shaded")
    if args["wireframe"]:
        add_wire_overlay(objects, size)
        turntable("wire")
    if measured["joints"]:
        show_bones(objects, radius)
        turntable("bones")
    try:
        contact_sheet(rows, f"{out}/{name}-sheet.png", size)
        say(f"wrote {name}-sheet.png")
    except Exception as error:          # a sheet is a convenience; the renders stand without it
        say(f"no contact sheet: {type(error).__name__}: {error}")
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
