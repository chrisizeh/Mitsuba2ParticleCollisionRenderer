import unittest
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from render_truth_blobs import blob_mesh, cluster_envelope, shared_energy_colors, central_truth_hits


class BlobMeshTests(unittest.TestCase):
    def test_isolated_hit_radius_and_closed_surface(self):
        center = np.array([.1, -.2, .3])
        vertices, faces = blob_mesh(center[None, :], spacing=.006, radius=.018)
        np.testing.assert_allclose(vertices.min(axis=0), center-.018, atol=.004)
        np.testing.assert_allclose(vertices.max(axis=0), center+.018, atol=.004)
        # Mitsuba requires outward-facing triangles (positive signed volume).
        a, b, c = vertices[faces[:,0]], vertices[faces[:,1]], vertices[faces[:,2]]
        self.assertGreater(np.einsum('ij,ij->i', a, np.cross(b,c)).sum(), 0)
        edges = np.sort(np.concatenate([faces[:, [0,1]], faces[:, [1,2]], faces[:, [2,0]]]), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        self.assertTrue(np.all(counts == 2))

    def test_separated_deposits_not_bridged(self):
        vertices, faces = blob_mesh(np.array([[0.,0.,0.], [.2,0.,0.]]))
        edges = np.concatenate([faces[:, [0,1]], faces[:, [1,2]], faces[:, [2,0]]])
        graph = coo_matrix((np.ones(len(edges)), (edges[:,0], edges[:,1])), shape=(len(vertices),len(vertices)))
        self.assertEqual(connected_components(graph, directed=False)[0], 2)

    def test_connected_envelope_covers_gap_without_inflation(self):
        points = np.array([[0.,0.,0.],[.02,0.,0.],[.02,.02,0.],[0.,.02,0.]])
        vertices, faces = cluster_envelope(points)
        self.assertTrue(np.all(vertices >= points.min(axis=0)-.0031-1e-9))
        self.assertTrue(np.all(vertices <= points.max(axis=0)+.0031+1e-9))
        edges = np.concatenate([faces[:, [0,1]], faces[:, [1,2]], faces[:, [2,0]]])
        graph = coo_matrix((np.ones(len(edges)), (edges[:,0], edges[:,1])),shape=(len(vertices),len(vertices)))
        self.assertEqual(connected_components(graph,directed=False)[0],1)

    def test_truth_outlier_trimming(self):
        rng = np.random.default_rng(17)
        core = rng.normal(0,.01,(80,3))
        distant = rng.normal(1,.01,(20,3))
        keep = central_truth_hits(np.vstack((core,distant)))
        self.assertEqual(len(keep),80)
        self.assertTrue(np.all(keep < 80))

    def test_shared_energy_scale(self):
        hits, groups, limits = shared_energy_colors(np.array([.001,.01]), np.array([.01,10.]), {})
        self.assertEqual(limits,(.001,10.))
        np.testing.assert_allclose(hits[1],groups[0])
        self.assertFalse(np.allclose(hits[0],hits[1]))

    def test_invalid_grid_parameters(self):
        for spacing, radius in [(0,.02), (.01,.001), (.01,np.nan)]:
            with self.assertRaises(ValueError):
                blob_mesh(np.zeros((1,3)), spacing, radius)


if __name__ == '__main__':
    unittest.main()
