"""Reading a scan and adding a labels array to it, in plain vtk and numpy.

Kept out of the panel so it can be tested without Slicer.
"""

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy


def read_polydata(path):
    """A .vtk or .vtp surface as it is on disk, no coordinate change."""
    reader = vtk.vtkXMLPolyDataReader() if path.lower().endswith(".vtp") else vtk.vtkPolyDataReader()
    reader.SetFileName(path)
    reader.Update()
    return reader.GetOutput()


def write_polydata(polydata, path):
    """Write `polydata` to `path`, in the format its extension names, binary."""
    writer = vtk.vtkXMLPolyDataWriter() if path.lower().endswith(".vtp") else vtk.vtkPolyDataWriter()
    writer.SetFileName(path)
    writer.SetInputData(polydata)
    if hasattr(writer, "SetFileTypeToBinary"):
        writer.SetFileTypeToBinary()
    writer.Write()


# What the segmentation adds to a scan, and all this panel keeps of its result.
SEGMENTATION_ARRAY = "Universal_ID"

# How far a point of the segmented mesh may sit from the scan's own point of the
# same index, in mm, and still be the same point: a float32 round trip, not a
# moved vertex.
SAME_POINT_TOLERANCE = 1e-3


def add_point_array(segmented, scan, name):
    """Add the `name` array of the `segmented` surface to the `scan` file, in place.

    Only the labels are taken: the scan keeps its own geometry and every array
    it already had (a patch, the mucogingival band). Copying the segmented
    mesh over the scan, as the classic module did, replaced all of it with
    whatever came back. The labels are per point, so they only mean something
    on the same points in the same order: that is checked, point by point,
    and a mismatch is refused rather than written (ValueError).
    """
    labelled = read_polydata(segmented)
    target = read_polydata(scan)
    array = labelled.GetPointData().GetArray(name)
    if array is None:
        raise ValueError(f"the segmented scan has no '{name}' array.")
    if labelled.GetNumberOfPoints() != target.GetNumberOfPoints():
        raise ValueError(
            f"the segmented scan has {labelled.GetNumberOfPoints()} points and the scan "
            f"{target.GetNumberOfPoints()}: the labels cannot be matched to the points.")
    moved = np.abs(vtk_to_numpy(labelled.GetPoints().GetData()).astype(np.float64)
                   - vtk_to_numpy(target.GetPoints().GetData()).astype(np.float64)).max()
    if moved > SAME_POINT_TOLERANCE:
        raise ValueError(
            f"the segmented scan's points are not the scan's (up to {moved:.3g} mm apart): "
            "the labels cannot be matched to the points.")
    copy = array.NewInstance()
    copy.DeepCopy(array)
    copy.SetName(name)
    target.GetPointData().AddArray(copy)
    write_polydata(target, scan)
