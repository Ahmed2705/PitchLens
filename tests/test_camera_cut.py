"""Exercise shot detection and its use by the tracker."""

import unittest

import cv2
import numpy as np

from pitchlens.camera_cut import is_hard_cut, thumbnail
from pitchlens.detector import Detection
from pitchlens.tracking import Tracker, TrackingConfig


CUT_THRESHOLDS = {"appearance_threshold": .055, "low_detail_threshold": .32}


def scene(seed):
    rng = np.random.default_rng(seed)
    return cv2.resize(rng.integers(25, 205, (16, 28, 3), dtype=np.uint8), (320, 180))


class CameraCutTests(unittest.TestCase):
    def test_cuts_between_scenes_with_similar_brightness_and_a_shared_scorebug(self):
        before, after = scene(13), scene(27)
        after[:30, :100] = before[:30, :100]
        a, b = map(thumbnail, (before, after))
        legacy_difference = cv2.absdiff(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY),
                                        cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)).mean() / 255
        self.assertLess(legacy_difference, .32)
        self.assertTrue(is_hard_cut(a, b, **CUT_THRESHOLDS))

    def test_fast_pans_and_zoom_preserve_the_shot(self):
        before = scene(43)
        a = thumbnail(before)
        transforms = [
            np.array([[1., 0., 18.], [0., 1., -8.]]),
            cv2.getRotationMatrix2D((160, 90), 0., 1.2),
        ]
        for transform in transforms:
            with self.subTest(transform=transform):
                after = cv2.warpAffine(before, transform, (320, 180), borderMode=cv2.BORDER_REFLECT)
                b = thumbnail(after)
                self.assertGreater(cv2.absdiff(a, b).mean() / 255, .055)
                self.assertFalse(is_hard_cut(a, b, **CUT_THRESHOLDS))

    def test_pan_with_straight_pitch_lines_and_no_corners_preserves_the_shot(self):
        before = np.full((90, 160, 3), (35, 145, 35), np.uint8)
        before[:26] = 20
        before[49:52] = 235
        shift = np.array([[1., 0., 0.], [0., 1., 10.]])
        after = cv2.warpAffine(before, shift, (160, 90), borderMode=cv2.BORDER_REPLICATE)
        self.assertGreater(cv2.absdiff(before, after).mean() / 255, .055)
        tracker = Tracker(30)
        first = tracker.update(before, [Detection((30, 30, 50, 65), 0, .9)])
        second = tracker.update(after, [Detection((30, 40, 50, 75), 0, .9)])
        self.assertFalse(second.camera_cut)
        self.assertEqual(first.tracks[0].track_id, second.tracks[0].track_id)

    def test_pan_with_detail_at_the_edge_preserves_the_shot_in_both_directions(self):
        before = np.full((90, 160, 3), (35, 145, 35), np.uint8)
        before[:16] = 235
        for dy in (14., 13.25, 13.5, 13.75):
            with self.subTest(dy=dy):
                after = cv2.warpAffine(before, np.array([[1., 0., 0.], [0., 1., dy]]),
                                       (160, 90), borderMode=cv2.BORDER_REPLICATE)
                self.assertGreater(cv2.absdiff(before, after).mean() / 255, .055)
                for a, b in ((before, after), (after, before)):
                    self.assertFalse(is_hard_cut(a, b, **CUT_THRESHOLDS))

    def test_lower_third_appearing_and_disappearing_preserves_the_shot(self):
        before = thumbnail(scene(43))
        for scorebug in (False, True):
            with self.subTest(scorebug=scorebug):
                after = before.copy()
                after[72:, 5:-5] = 20
                if scorebug:
                    after[:9, :16] = 230
                self.assertGreater(cv2.absdiff(before, after).mean() / 255, .055)
                for a, b in ((before, after), (after, before)):
                    self.assertFalse(is_hard_cut(a, b, **CUT_THRESHOLDS))

    def test_mowing_stripes_do_not_hide_a_cut_with_different_scene_content(self):
        before = np.full((90, 160, 3), (35, 145, 35), np.uint8)
        for x in range(0, 160, 16):
            before[:, x:x+8] = (38, 163, 38)
        textured = before.copy()
        for y in range(13, 90, 18):
            for x in range(8, 160, 16):
                cv2.circle(textured, (x, y), 2, (35, 180, 35), -1)
        for image in (before, textured):
            first, second = image.copy(), image.copy()
            first[:27, :64] = 220
            second[63:, 96:] = 220
            for a, b in ((first, second), (second, first)):
                self.assertTrue(is_hard_cut(a, b, **CUT_THRESHOLDS))

    def test_refinement_keeps_conflicting_features_at_integer_overlap_boundary(self):
        before = np.full((90, 160, 3), (35, 145, 35), np.uint8)
        before[:55] = 235
        after = cv2.warpAffine(before, np.array([[1., 0., 0.], [0., 1., 9.]]),
                               (160, 90), borderMode=cv2.BORDER_REPLICATE)
        after[9, 20:140] = 0
        for a, b in ((before, after), (after, before)):
            self.assertTrue(is_hard_cut(a, b, **CUT_THRESHOLDS))

    def test_matching_field_line_does_not_hide_conflicting_pitch_details(self):
        before = np.full((90, 160, 3), (35, 145, 35), np.uint8)
        after = np.full_like(before, (15, 140, 65))
        before[:7] = 235
        after[:17] = 235
        after[:9] = (80, 25, 40)
        before[:5, ::2] = 100
        after[10:15, 1::2] = 100
        before[50:58, 40:46] = (0, 0, 210)
        after[62:70, 105:111] = (210, 0, 0)
        for a, b in ((before, after), (after, before)):
            self.assertTrue(is_hard_cut(a, b, **CUT_THRESHOLDS))

    def test_brighter_exposure_with_same_structure_stays_in_shot(self):
        before = scene(13)
        after = cv2.add(before, (48, 48, 48, 0))
        self.assertFalse(is_hard_cut(thumbnail(before), thumbnail(after), **CUT_THRESHOLDS))

    def test_cut_configuration_changes_sensitivity_and_can_disable_resets(self):
        before, after = scene(13), scene(27)
        for config, expected in (
            (TrackingConfig(), True),
            (TrackingConfig(cut_appearance_threshold=.32), False),
            (TrackingConfig(cut_threshold=1.), False),
        ):
            with self.subTest(config=config):
                tracker = Tracker(30, config)
                tracker.update(before, [])
                self.assertEqual(tracker.update(after, []).camera_cut, expected)
        tracker = Tracker(30, TrackingConfig(cut_appearance_threshold=1., cut_threshold=.1))
        tracker.update(np.full_like(before, 40), [])
        self.assertTrue(tracker.update(np.full_like(before, 80), []).camera_cut)
        with self.assertRaises(ValueError):
            TrackingConfig(cut_appearance_threshold=0.)

if __name__ == "__main__":
    unittest.main()
