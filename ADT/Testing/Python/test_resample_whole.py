# The moved volume is kept whole.
#
# AREG CBCT and ASO CBCT resampled the moved scan on its own grid, so whatever
# the transform carried outside the original box was dropped: on a medium
# field of view, the bottom of the mandible of the registered T2. These cases
# put a bright voxel at the bottom of a small volume, move it out of the box,
# and check it is still there -- and that nothing else changed.
import os
import sys
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.normpath(os.path.join(_HERE, "..", "..", ".."))
_ADT = os.path.join(_ROOT, "ADT")
if os.path.isdir(_ADT) and _ADT not in sys.path:
    sys.path.insert(0, _ADT)

import numpy as np  # noqa: E402
import SimpleITK as sitk  # noqa: E402

from ADTLib.resample import grid_holding, resample_whole  # noqa: E402


def volume():
    """20 x 20 x 20 at 0.5 mm, a flipped axis as CBCT often has, one bright voxel near the bottom."""
    a = np.zeros((20, 20, 20), np.int16)  # z, y, x
    a[1, 10, 10] = 1000
    img = sitk.GetImageFromArray(a)
    img.SetSpacing((0.5, 0.5, 0.5))
    img.SetOrigin((-5.0, 5.0, -5.0))
    img.SetDirection((1, 0, 0, 0, -1, 0, 0, 0, 1))
    return img


def bright_point(img):
    """Physical position of the brightest voxel, or None if it was lost."""
    a = sitk.GetArrayFromImage(img)
    if a.max() < 500:
        return None
    z, y, x = np.unravel_index(np.argmax(a), a.shape)
    return np.array(img.TransformIndexToPhysicalPoint((int(x), int(y), int(z))))


class ResampleWholeTest(unittest.TestCase):

    def test_content_moved_out_of_the_box_is_kept(self):
        img = volume()
        before = bright_point(img)
        # Resampling transform (output -> input): +3 mm in z reads 3 mm higher,
        # so the content goes 3 mm DOWN, out through the bottom of the box.
        shift = sitk.TranslationTransform(3, (0.0, 0.0, 3.0))

        old = sitk.Resample(img, img, shift, sitk.sitkLinear, 0)  # what the tools did
        self.assertIsNone(bright_point(old), "the old way should lose it: the test would prove nothing")

        new = resample_whole(img, shift)
        after = bright_point(new)
        self.assertIsNotNone(after)
        np.testing.assert_allclose(after, before - np.array([0, 0, 3.0]), atol=1e-6)

    def test_grid_keeps_spacing_direction_and_the_original_box(self):
        img = volume()
        rot = sitk.Euler3DTransform((0, 0, 0), 0.3, 0.1, -0.2, (2.0, -1.0, 4.0))
        new = resample_whole(img, rot)
        self.assertEqual(new.GetSpacing(), img.GetSpacing())
        self.assertEqual(new.GetDirection(), img.GetDirection())
        # every corner of the original box is still inside the output
        for i in (0, 19):
            for j in (0, 19):
                for k in (0, 19):
                    p = img.TransformIndexToPhysicalPoint((i, j, k))
                    idx = np.array(new.TransformPhysicalPointToContinuousIndex(p))
                    self.assertTrue((idx > -1e-6).all() and (idx < np.array(new.GetSize()) - 1 + 1e-6).all())

    def test_identity_changes_nothing(self):
        img = volume()
        origin, size = grid_holding(img, sitk.Transform())
        np.testing.assert_allclose(origin, img.GetOrigin())
        self.assertEqual(list(size), list(img.GetSize()))
        np.testing.assert_array_equal(
            sitk.GetArrayFromImage(resample_whole(img, sitk.Euler3DTransform())),
            sitk.GetArrayFromImage(img))


if __name__ == "__main__":
    unittest.main()
