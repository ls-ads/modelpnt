"""python -B -m unittest discover -s recipes/batch_common

The cleanup on small meshes whose faults are known: a cube, and the same
cube taken apart in the ways the retopology models' outputs were found to
be.
"""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import mesh_tidy  # noqa: E402

CORNERS = np.array([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)])
# Each side as two triangles, wound outward.
SIDES = np.array([
    [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
    [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
])


class TidyTest(unittest.TestCase):
    def test_a_closed_outward_cube_is_left_as_it_is(self):
        vertices, faces, facts = mesh_tidy.tidy(CORNERS, SIDES)
        self.assertTrue(facts["before"]["watertight"])
        self.assertGreater(facts["before"]["volume"], 0)
        self.assertEqual(facts["before"]["against_neighbour_edges"], 0)
        self.assertEqual((facts["turned_faces"], facts["merged_vertices"], facts["dropped_faces"],
                          facts["hole_faces_added"]), (0, 0, 0, 0))
        np.testing.assert_array_equal(faces, SIDES)
        self.assertEqual(len(vertices), 8)

    def test_an_inside_out_cube_is_turned_outward(self):
        _vertices, faces, facts = mesh_tidy.tidy(CORNERS, SIDES[:, ::-1])
        self.assertLess(facts["before"]["volume"], 0)
        self.assertEqual(facts["turned_faces"], 12)
        self.assertAlmostEqual(facts["after"]["volume"], 1.0)
        self.assertEqual(mesh_tidy.enclosed(CORNERS, faces), mesh_tidy.enclosed(CORNERS, SIDES))

    def test_one_triangle_wound_against_its_neighbours_is_turned(self):
        faces = SIDES.copy()
        faces[3] = faces[3][::-1]
        _vertices, tidied, facts = mesh_tidy.tidy(CORNERS, faces)
        self.assertEqual(facts["before"]["against_neighbour_edges"], 3)
        self.assertEqual(facts["turned_faces"], 1)
        self.assertEqual(facts["after"]["against_neighbour_edges"], 0)
        self.assertTrue(facts["after"]["watertight"])
        self.assertAlmostEqual(facts["after"]["volume"], 1.0)
        self.assertEqual(len(tidied), 12)

    def test_unshared_corners_are_welded_and_empty_and_repeated_triangles_dropped(self):
        # Every triangle with corners of its own, as a mesh written face by
        # face is; one triangle twice and one with no area.
        loose = CORNERS[SIDES].reshape(-1, 3)
        faces = np.arange(len(loose)).reshape(-1, 3)
        flat = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0]])
        vertices = np.vstack([loose, flat])
        faces = np.vstack([faces, faces[:1], [[36, 37, 38]]])
        before = mesh_tidy.faults(vertices, faces)
        self.assertEqual((before["open_edges"], before["parts"]), (36, 13))
        tidied_vertices, tidied, facts = mesh_tidy.tidy(vertices, faces)
        self.assertEqual(facts["merged_vertices"], 39 - 8 - 1)
        self.assertEqual(facts["dropped_faces"], 2)
        self.assertEqual((len(tidied_vertices), len(tidied)), (8, 12))
        self.assertTrue(facts["after"]["watertight"])
        self.assertEqual(facts["after"]["parts"], 1)

    def test_a_small_hole_is_closed_facing_as_its_neighbours_and_a_large_one_is_left(self):
        _vertices, tidied, facts = mesh_tidy.tidy(CORNERS, SIDES[2:])
        self.assertEqual(facts["before"]["open_edges"], 4)
        self.assertEqual(facts["hole_faces_added"], 2)
        self.assertTrue(facts["after"]["watertight"])
        self.assertEqual(facts["after"]["against_neighbour_edges"], 0)
        self.assertAlmostEqual(facts["after"]["volume"], 1.0)
        self.assertEqual(len(tidied), 12)
        # A ring of SMALL_HOLE + 2 edges around an open tube is not closed.
        count = mesh_tidy.SMALL_HOLE + 2
        angles = np.linspace(0, 2 * np.pi, count, endpoint=False)
        ring = np.stack([np.cos(angles), np.sin(angles), np.zeros(count)], axis=1)
        tube = np.vstack([ring, ring + [0, 0, 1]])
        walls = [[i, (i + 1) % count, count + i] for i in range(count)]
        walls += [[(i + 1) % count, count + (i + 1) % count, count + i] for i in range(count)]
        _vertices, kept, facts = mesh_tidy.tidy(tube, walls)
        self.assertEqual(facts["hole_faces_added"], 0)
        self.assertEqual(facts["after"]["open_edges"], 2 * count)
        self.assertEqual(len(kept), 2 * count)

    def test_an_edge_shared_by_three_triangles_is_counted_and_left(self):
        fin = np.vstack([CORNERS, [[0.5, -1.0, 0.0]]])
        faces = np.vstack([SIDES, [[0, 1, 8]]])
        _vertices, tidied, facts = mesh_tidy.tidy(fin, faces)
        self.assertEqual(facts["before"]["non_manifold_edges"], 1)
        self.assertEqual(facts["after"]["non_manifold_edges"], 1)
        self.assertFalse(facts["after"]["watertight"])
        self.assertEqual(len(tidied), 13)


if __name__ == "__main__":
    unittest.main()
