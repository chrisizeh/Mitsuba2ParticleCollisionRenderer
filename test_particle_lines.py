import unittest
from types import SimpleNamespace

import numpy as np

from render_colliderml_event import particle_line_edges, make_scene_xml, connected_particle_tree


class ParticleLineTests(unittest.TestCase):
    def test_paths_and_ancestor_links_respect_time_and_missing_generations(self):
        xyz = np.array([(0, 0, 0), (1, 0, 0), (9, 0, 0), (2, 1, 0),
                        (3, 1, 0), (0, 5, 0), (0, 6, 0)], dtype=float)
        ids = np.array([1, 1, 1, 3, 3, -1, 4])
        time = np.array([0, 1, 9, 2, 3, 4, np.nan])
        catalog = SimpleNamespace(particle_paths={1: (1,), 3: (1, 2, 3), 4: (4,)})
        edges = particle_line_edges(xyz, ids, time, catalog)
        self.assertEqual(set(map(tuple, edges)), {(0, 1), (1, 2), (3, 4), (1, 3)})

    def test_duplicate_positions_and_unknown_times_produce_no_segments(self):
        edges = particle_line_edges(np.zeros((3, 3)), np.ones(3, dtype=int),
                                    np.array([0, 1, np.nan]),
                                    SimpleNamespace(particle_paths={1: (1,)}))
        self.assertEqual(edges.shape, (0, 2))

    def test_connected_tree_includes_parents_without_hits(self):
        catalog = SimpleNamespace(
            particle_paths={1: (1,), 2: (1, 2), 3: (1, 2, 3), 4: (1, 4)},
            particle_vertices={1: (0, 0, 0), 2: (1, 0, 0),
                               3: (2, 0, 0), 4: (0, 1, 0)},
            particle_times={1: 0., 2: 1., 3: 2., 4: 1.5})
        xyz, times, colors, edges = connected_particle_tree(
            np.array([[0., 3., 0.], [0., 0., 2.]]), np.array([3, 4]),
            np.array([3., 4.]), np.ones((2, 3)), catalog, 1., 0.)
        self.assertEqual(len(xyz), 6)
        reached = {2}  # production vertex of root 1
        for _ in range(len(xyz)):
            for a, b in edges:
                if a in reached:
                    reached.add(b)
        self.assertEqual(reached, set(range(6)))
        self.assertTrue(np.isfinite(xyz).all())

    def test_mitsuba_loads_and_renders_cylinders(self):
        import mitsuba as mi
        mi.set_variant('scalar_rgb')
        xyz = np.array([[-0.3, 0, 0], [0.3, 0, 0], [0.4, 0.3, 0.2]])
        xml = make_scene_xml(xyz, np.tile([0.1, 0.6, 0.8], (3, 1)),
                             np.full(3, 0.025), np.ones(3), 32, 32, 2,
                             ('perspective',), 1.1, 'white', 8, False, True,
                             line_edges=np.array([[0, 1], [1, 2]]), line_radius=0.01, show_points=False)
        self.assertNotIn('<shape type="instance">', xml)
        scene = mi.load_string(xml)
        rendered = np.array(mi.render(scene))
        self.assertTrue(np.isfinite(rendered).all())
        self.assertGreater(rendered[:, :, :3].max(), 0)


if __name__ == '__main__':
    unittest.main()
