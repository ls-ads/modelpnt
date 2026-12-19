"""python -B -m unittest discover -s recipes/batch_common

Dropping all but the largest connected piece, on small meshes whose pieces
are known: two cubes apart, and a cube with a stray quad beside it.
"""
import io
from pathlib import Path
import sys
import unittest

sys.path[:0] = [str(Path(__file__).resolve().parent)]
try:
    import numpy as np
    import mesh_pieces
except ImportError:  # the recipe's own environment has numpy; a bare checkout may not
    np = None

try:
    import trimesh
    from PIL import Image
except ImportError:  # the checks on a real mesh object need them; the rule itself does not
    trimesh = None


def arrays(rows):
    return np.array(rows) if np is not None else None


CORNERS = arrays([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)])
# Each side as two triangles, wound outward.
SIDES = arrays([
    [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
    [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
])
# A flat plate floating beside the cube: four corners, two triangles.
QUAD = arrays([[3.0, 0.0, 0.0], [3.5, 0.0, 0.0], [3.5, 0.5, 0.0], [3.0, 0.5, 0.0]])
QUAD_FACES = arrays([[0, 1, 2], [0, 2, 3]])


def together(*parts):
    """Several (vertices, faces) as one mesh."""
    vertices, faces, start = [], [], 0
    for part_vertices, part_faces in parts:
        vertices.append(part_vertices)
        faces.append(part_faces + start)
        start += len(part_vertices)
    return np.vstack(vertices), np.vstack(faces)


def seamed(vertices, faces):
    """The same surface with every triangle given corners of its own, as a
    mesh is along a texture seam, and a UV for each corner."""
    loose = vertices[faces].reshape(-1, 3)
    uv = np.linspace(0.0, 1.0, len(loose) * 2).reshape(-1, 2)
    return loose, np.arange(len(loose)).reshape(-1, 3), uv


@unittest.skipUnless(np is not None, "numpy is not installed")
class PiecesTest(unittest.TestCase):
    def test_one_cube_is_one_piece_and_nothing_is_removed(self):
        keep, record = mesh_pieces.largest(CORNERS, SIDES)
        self.assertTrue(keep.all())
        self.assertEqual((record["pieces"], record["removed_pieces"], record["removed_faces"]), (1, 0, 0))
        self.assertEqual((record["removed_face_share"], record["removed_area_share"]), (0.0, 0.0))

    def test_of_two_cubes_apart_the_one_with_more_surface_is_kept(self):
        # The small cube comes first and has as many triangles: area decides.
        vertices, faces = together((CORNERS * 0.5 + 5.0, SIDES), (CORNERS, SIDES))
        keep, record = mesh_pieces.largest(vertices, faces)
        self.assertEqual(keep.tolist(), [False] * 12 + [True] * 12)
        self.assertEqual((record["pieces"], record["removed_pieces"]), (2, 1))
        self.assertEqual((record["faces_before"], record["removed_faces"], record["removed_face_share"]), (24, 12, 0.5))
        self.assertAlmostEqual(record["removed_area_share"], 1.5 / 7.5)

    def test_a_stray_quad_beside_a_cube_is_dropped(self):
        vertices, faces = together((CORNERS, SIDES), (QUAD, QUAD_FACES))
        keep, record = mesh_pieces.largest(vertices, faces)
        self.assertEqual(keep.tolist(), [True] * 12 + [False] * 2)
        self.assertEqual((record["pieces"], record["removed_faces"]), (2, 2))
        self.assertAlmostEqual(record["removed_face_share"], 2 / 14, places=6)
        self.assertAlmostEqual(record["removed_area_share"], 0.25 / 6.25)

    def test_a_texture_seam_does_not_make_a_piece(self):
        # Every triangle with corners of its own: by the vertex list alone
        # the cube would be twelve pieces and eleven of them would go.
        vertices, faces = together((CORNERS, SIDES), (QUAD, QUAD_FACES))
        loose, loose_faces, _uv = seamed(vertices, faces)
        keep, record = mesh_pieces.largest(loose, loose_faces)
        self.assertEqual((record["pieces"], record["removed_faces"]), (2, 2))
        self.assertEqual(keep.tolist(), [True] * 12 + [False] * 2)

    def test_pieces_that_touch_at_a_point_are_one(self):
        # A second cube set corner to corner on the first: joined, so kept.
        vertices, faces = together((CORNERS, SIDES), (CORNERS + 1.0, SIDES))
        self.assertEqual(mesh_pieces.largest(vertices, faces)[1]["pieces"], 1)

    def test_a_long_strip_is_one_piece_and_an_empty_mesh_is_none(self):
        # A ribbon of 2000 triangles: found whole however long it is.
        count = 1001
        strip = np.array([[i * 0.01, side, 0.0] for i in range(count) for side in (0.0, 1.0)])
        faces = np.array([[2 * i, 2 * i + 2, 2 * i + 1] for i in range(count - 1)]
                         + [[2 * i + 1, 2 * i + 2, 2 * i + 3] for i in range(count - 1)])
        self.assertEqual(mesh_pieces.largest(strip, faces)[1]["pieces"], 1)
        keep, record = mesh_pieces.largest(np.zeros((0, 3)), np.zeros((0, 3), int))
        self.assertEqual((len(keep), record["pieces"], record["removed_face_share"]), (0, 0, 0.0))

    @unittest.skipUnless(trimesh, "trimesh or Pillow is not installed")
    def test_a_textured_mesh_keeps_its_uvs_material_and_texture(self):
        vertices, faces = together((CORNERS, SIDES), (QUAD, QUAD_FACES))
        loose, loose_faces, uv = seamed(vertices, faces)
        texture = Image.new("RGB", (4, 4), (200, 30, 30))
        material = trimesh.visual.material.PBRMaterial(baseColorTexture=texture, metallicFactor=0.0,
                                                       roughnessFactor=0.75)
        mesh = trimesh.Trimesh(loose, loose_faces, process=False,
                               visual=trimesh.visual.TextureVisuals(uv=uv, material=material))
        record = mesh_pieces.keep_largest(mesh)
        self.assertEqual((record["pieces"], record["removed_faces"]), (2, 2))
        # The cube's 36 corners are left, each with the UV it had.
        self.assertEqual((len(mesh.vertices), len(mesh.faces)), (36, 12))
        np.testing.assert_allclose(mesh.vertices, loose[:36])
        np.testing.assert_allclose(mesh.visual.uv, uv[:36])
        self.assertIs(mesh.visual.material, material)
        # And through a GLB: the same surface, UVs and texture come back.
        read = trimesh.load(io.BytesIO(mesh.export(file_type="glb")), file_type="glb", force="mesh", process=False)
        self.assertEqual((len(read.vertices), len(read.faces)), (36, 12))
        np.testing.assert_allclose(read.visual.uv, uv[:36], atol=1e-6)
        self.assertAlmostEqual(read.visual.material.roughnessFactor, 0.75)
        self.assertEqual(read.visual.material.baseColorTexture.convert("RGB").getpixel((1, 1)), (200, 30, 30))
        self.assertAlmostEqual(float(read.area), 6.0)
        # A mesh that is already one piece is not touched at all.
        again = mesh_pieces.keep_largest(mesh)
        self.assertEqual((again["pieces"], again["removed_faces"]), (1, 0))


if __name__ == "__main__":
    unittest.main()
