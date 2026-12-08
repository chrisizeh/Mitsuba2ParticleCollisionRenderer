import unittest
import numpy as np
from render_particle_motion import collapse_samples, sample_motion, causal_path, LIGHT_SPEED_MM_NS, particle_energy_palette


class MotionTests(unittest.TestCase):
    def test_simultaneous_contributions_use_energy_centroid(self):
        t, xyz = collapse_samples([(2,4,0,0,1),(1,0,0,0,1),(1,2,0,0,3)])
        np.testing.assert_array_equal(t,[1,2])
        np.testing.assert_allclose(xyz,[[1.5,0,0],[4,0,0]])

    def test_marker_moves_and_disappears(self):
        t=np.array([1.,3.]); xyz=np.array([[0.,0.,0.],[2.,4.,0.]])
        self.assertIsNone(sample_motion(t,xyz,0.9,0.1))
        np.testing.assert_allclose(sample_motion(t,xyz,2.,0.1),[1.,2.,0.])
        self.assertIsNone(sample_motion(t,xyz,3.2,0.1))

    def test_single_sample_is_visible_for_one_frame_only(self):
        t=np.array([1.05]);xyz=np.array([[1.,2.,3.]])
        self.assertIsNone(sample_motion(t,xyz,1.,0.1))
        np.testing.assert_array_equal(sample_motion(t,xyz,1.1,0.1),xyz[0])
        self.assertIsNone(sample_motion(t,xyz,1.2,0.1))


class BranchMotionTests(unittest.TestCase):
    def test_parent_arrives_at_shared_daughter_vertex(self):
        birth=(0.,np.zeros(3))
        vertex=np.array([100.,0.,0.])
        ts, xyz, linked, missing, rejected, terminal = causal_path(
            birth, [(0.5,np.array([20.,0.,0.]))], [(2,1.,vertex),(3,1.,vertex)])
        np.testing.assert_array_equal(xyz[-1],vertex)
        self.assertEqual(linked,[2,3])
        self.assertFalse(missing)
        self.assertTrue(terminal)
        np.testing.assert_allclose(sample_motion(ts,xyz,0.75,0.1),[60.,0.,0.])

    def test_rejects_superluminal_hits_and_preserves_vertex(self):
        ts,xyz,linked,missing,rejected,terminal=causal_path(
            (0.,np.zeros(3)),[(0.1,np.array([1000.,0.,0.])),
                             (0.8,np.array([0.,200.,0.]))],
            [(2,1.,np.array([100.,0.,0.]))])
        self.assertEqual(rejected,2)
        self.assertEqual(linked,[2])
        self.assertTrue(np.all(np.linalg.norm(np.diff(xyz,axis=0),axis=1)
                               <=LIGHT_SPEED_MM_NS*np.diff(ts)+1e-3))

    def test_radiating_parent_can_continue_after_child_birth(self):
        _,xyz,_,_,_,terminal=causal_path((0.,np.zeros(3)),
            [(2.,np.array([200.,0.,0.]))],[(2,1.,np.array([100.,0.,0.]))])
        self.assertFalse(terminal)
        np.testing.assert_array_equal(xyz[-1],[200.,0.,0.])


class EnergyMotionTests(unittest.TestCase):
    def test_log_scale_and_unknown_energies(self):
        from render_colliderml_event import energy_colors, TRACKER_COLOR
        colors,limits=particle_energy_palette({'particle_id':[1,2,3,4],
                                               'energy':[0.01,1.,100.,float('nan')]},(0.01,100.))
        np.testing.assert_allclose([colors[1],colors[2],colors[3]],energy_colors(np.array([0.,0.5,1.])))
        np.testing.assert_array_equal(colors[4],TRACKER_COLOR)
        self.assertEqual(limits,(0.01,100.))
