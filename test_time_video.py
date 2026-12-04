import contextlib
import io
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import render_colliderml_event as renderer
from render_colliderml_event import render_time_video, video_time_steps


class TimeVideoTests(unittest.TestCase):
    def test_numpy_inputs_accept_t(self):
        with tempfile.TemporaryDirectory() as directory:
            npz_path = Path(directory) / "hits.npz"
            np.savez(npz_path, xyz=np.ones((2, 3)), t=np.asarray((1.0, 2.0)))
            np.testing.assert_array_equal(renderer.load_hits(npz_path).time, (1.0, 2.0))
            hits = np.zeros(2, dtype=[(name, "f8") for name in ("x", "y", "z", "t")])
            hits["t"] = (3.0, 4.0)
            npy_path = Path(directory) / "hits.npy"
            np.save(npy_path, hits)
            np.testing.assert_array_equal(renderer.load_hits(npy_path).time, (3.0, 4.0))

    def test_time_steps_use_timestamp_spacing_and_include_last_hit(self):
        np.testing.assert_array_equal(
            video_time_steps(np.asarray((9.0, 1.0, 2.0, np.nan, -99.0)), 3),
            (1.0, 5.0, 9.0),
        )
        np.testing.assert_array_equal(video_time_steps(np.asarray((1.0, 9.0)), 1), (9.0,))
        np.testing.assert_array_equal(video_time_steps(np.asarray((2.0, 2.0)), 3), (2.0,) * 3)

    def test_missing_timing_and_invalid_frame_counts_fail(self):
        with self.assertRaisesRegex(ValueError, "valid time"):
            video_time_steps(np.asarray((np.nan, np.inf, -99.0)), 3)
        with self.assertRaisesRegex(ValueError, "positive"):
            video_time_steps(np.asarray((1.0,)), 0)

    def test_reveal_keeps_camera_floor_and_hit_styles_fixed(self):
        xyz = np.asarray(
            ((0.3, 0.0, -0.4), (0.1, 0.1, 0.1), (0.4, 0.2, -0.3),
             (0.0, 0.0, 0.0), (0.2, 0.0, 0.2), (0.2, 0.1, -0.2))
        )
        time = np.asarray((3.0, 1.0, 3.0, np.nan, -99.0, 2.0))
        radii = np.arange(1, 7) * 0.001
        for camera, visible_frames in (("custom", 0), ("perspective", 0), ("custom", 10), ("perspective", 10)):
            frame_count = 13 if visible_frames else 3
            frame_time = np.asarray((12.0, 0.0, 12.0, np.nan, -99.0, 0.1)) if visible_frames else time
            with (
                self.subTest(camera=camera, visible_frames=visible_frames),
                tempfile.TemporaryDirectory() as directory,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                output = Path(directory) / "event.mp4"
                render_time_video(
                    xyz=xyz,
                    colors=np.tile((0.2, 0.6, 0.8), (len(xyz), 1)),
                    radii=radii,
                    opacities=np.ones(len(xyz)),
                    time=frame_time,
                    output=output.with_suffix(".png"),
                    video_output=output,
                    frame_count=frame_count,
                    fps=24,
                    width=320,
                    height=240,
                    spp=1,
                    zoom=1.1,
                    background="white",
                    color_levels=4,
                    ground_shadow=True,
                    target=np.zeros(3),
                    camera=camera,
                    camera_position=np.asarray((1.0, -2.0, 1.0)),
                    camera_target=np.zeros(3),
                    camera_fov=60.0,
                    exposure=0.0,
                    energy_range=None,
                    keep_exr=False,
                    direct_tone_map=True,
                    soft_floor_transition=False,
                    xml_only=True,
                    visible_frames=visible_frames,
                )
                scenes = [
                    ET.parse(path).getroot()
                    for path in sorted((Path(directory) / "event_frames").glob("*.xml"))
                ]
                self.assertEqual(len(scenes), frame_count)
                expected_indices = (
                    ((1, 3, 4),) + ((1, 3, 4, 5),) * 9 + ((3, 4, 5), (3, 4), (0, 2, 3, 4))
                    if visible_frames
                    else ((1, 3, 4), (1, 3, 4, 5), tuple(range(6)))
                )
                for scene, indices in zip(scenes, expected_indices, strict=True):
                    hits = scene.findall("shape[@type='instance']")
                    self.assertEqual(len(hits), len(indices))
                    for hit, index in zip(hits, indices, strict=True):
                        translate = hit.find("transform/translate")
                        np.testing.assert_allclose(
                            [float(translate.get(axis)) for axis in "xyz"], xyz[index]
                        )
                        style = scene.find(f"shape[@id='{hit.find('ref').get('id')}']")
                        self.assertAlmostEqual(
                            float(style.find("shape/float[@name='radius']").get("value")),
                            radii[index],
                        )
                self.assertEqual(len({ET.tostring(s.find("sensor")) for s in scenes}), 1)
                floors = [
                    s.find("shape[@type='rectangle']/transform/translate").get("z")
                    for s in scenes
                ]
                self.assertEqual(floors, ["-0.56"] * frame_count)

    def test_finite_visibility_allows_frames_without_hits(self):
        cloud = renderer.HitCloud(
            xyz=np.asarray(((0, 0, 0), (1, 1, 1))),
            time=np.asarray((0.0, 3.0)),
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "event.mp4"
            arguments = [
                "render_colliderml_event.py", "unused.npy", "--xml-only",
                "--output", str(output.with_suffix(".png")),
                "--video-output", str(output), "--video-frames", "4",
                "--video-visible-frames", "1", "--no-ground-shadow",
                "--camera-position", "1", "-2", "1", "--camera-target", "0", "0", "0",
            ]
            with (
                patch("sys.argv", arguments),
                patch.object(renderer, "load_hits", return_value=cloud),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(renderer.main(), 0)
            scenes = [
                ET.parse(path).getroot()
                for path in sorted((Path(directory) / "event_frames").glob("*.xml"))
            ]
            self.assertEqual([len(s.findall("shape[@type='instance']")) for s in scenes], [1, 0, 0, 1])
            arguments[arguments.index("--video-visible-frames") + 1] = "-1"
            with patch("sys.argv", arguments), self.assertRaisesRegex(ValueError, "cannot be negative"):
                renderer.main()

    def test_tracker_timing_survives_truth_filtering(self):
        cloud = renderer.HitCloud(
            xyz=np.asarray(((1, 0, 0), (0, 1, 0), (0, 0, 1))),
            time=np.asarray((3.0, 100.0, 1.0)),
        )
        tracker = renderer.HitCloud(
            xyz=np.asarray(((0, 0, 0), (1, 1, 1))),
            time=np.asarray((2.0, 4.0)),
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "event.mp4"
            arguments = [
                "render_colliderml_event.py", "unused.npy", "--particles", "unused.parquet",
                "--tracker-hits", "tracker.parquet", "--color-by", "truth",
                "--truth-roots", "1", "--no-show-gray-points", "--xml-only",
                "--output", str(output.with_suffix(".png")),
                "--video-output", str(output), "--video-frames", "3",
                "--camera-position", "1", "-2", "1", "--camera-target", "0", "0", "0",
            ]
            highlights = [
                (np.ones((3, 3)) * 0.5, np.asarray((True, False, True))),
                (np.ones((2, 3)) * 0.5, np.asarray((False, True))),
            ]
            with (
                patch("sys.argv", arguments),
                patch.object(renderer, "load_hits", return_value=cloud),
                patch.object(renderer, "load_tracker_hits", return_value=tracker),
                patch.object(renderer, "load_truth_catalog", return_value=SimpleNamespace(truth_depth=0)),
                patch.object(renderer, "hierarchical_truth_group_colors", return_value={}),
                patch.object(renderer, "highlighted_truth_branch_colors", side_effect=highlights),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(renderer.main(), 0)
            scenes = [
                ET.parse(path).getroot()
                for path in sorted((Path(directory) / "event_frames").glob("*.xml"))
            ]
            self.assertEqual([len(s.findall("shape[@type='instance']")) for s in scenes], [1, 1, 3])
            self.assertEqual(scenes[0].find("sensor/transform/lookat").get("origin"), "1,-2,1")


if __name__ == "__main__":
    unittest.main()
