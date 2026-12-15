"""Resample a moved volume without cutting it.

AREG CBCT and ASO CBCT both wrote their result by resampling the moved volume
onto its OWN original grid (`SetReferenceImage(image)`). Whatever the transform
carries outside that box was lost. With a medium field of view (16 x 17 cm) the
first thing to go is the bottom of the mandible: measured on a registered T2,
the cranial-base transform moved menton about 28 mm below the original box,
and the saved scan ended above it. The registration was right; only the saved
volume was cut, and the clinician had to redo it by hand.

The grid built here keeps the input's spacing and direction, and so its voxel
size and axes. Only origin and size change, enough to hold the original box
AND everything the transform moves out of it. The .tfm written next to the
volume is unchanged, so anything that applies it to the original scan gets
exactly what it got before.

Only SimpleITK and numpy: the CLIs import this from the Conda environment.
"""
import numpy as np
import SimpleITK as sitk


def grid_holding(image, transform):
    """Origin and size, on the grid of `image`, that hold all of `image` once moved.

    `transform` is the resampling transform, ITK convention: it maps a point of
    the output to the point of `image` it is read from. The content of `image`
    therefore lands where its inverse sends it. A transform with no inverse
    (a displacement field, say) keeps the original grid, as before.
    """
    size = np.array(image.GetSize())
    try:
        inverse = transform.GetInverse()
    except Exception:
        return image.GetOrigin(), image.GetSize()

    corners = [
        image.TransformContinuousIndexToPhysicalPoint(
            tuple(float(v) for v in np.array([i, j, k]) * (size - 1))
        )
        for i in (0, 1) for j in (0, 1) for k in (0, 1)
    ]
    moved = np.array([
        image.TransformPhysicalPointToContinuousIndex(inverse.TransformPoint(c))
        for c in corners
    ])
    # The union with the original box: the output never gets smaller, so a
    # caller that relied on the old extent still finds all of it.
    low = np.floor(np.minimum(moved.min(axis=0), 0)).astype(int)
    high = np.ceil(np.maximum(moved.max(axis=0), size - 1)).astype(int)

    origin = image.TransformContinuousIndexToPhysicalPoint(tuple(float(v) for v in low))
    return origin, [int(v) for v in high - low + 1]


def resample_whole(image, transform, interpolator=sitk.sitkLinear, default_value=0):
    """`image` moved by `transform`, on a grid large enough to keep all of it."""
    origin, size = grid_holding(image, transform)
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(image)
    resampler.SetOutputOrigin(origin)
    resampler.SetSize(size)
    resampler.SetInterpolator(interpolator)
    resampler.SetDefaultPixelValue(default_value)
    resampler.SetTransform(transform)
    return resampler.Execute(image)
