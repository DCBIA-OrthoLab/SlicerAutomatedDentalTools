"""Which way Greedy's matrices point, and which way a Slicer transform node does.

Greedy's .mat files map a point of the FIXED image to the point of the MOVING
image it is read from (RAS, mm): `greedy -r warp.mat` resamples the moving
image into the fixed one with it. A transform node on the moving volume goes
the other way: its TransformToParent carries a moving point to where it sits
in the scene, i.e. over the fixed image. The two are inverses.
Checked against the greedy binary: content moved 6 mm towards patient-left in
the moving image comes back as a -6 mm RAS x translation in warp.mat.

vtk only, no Slicer: the tests import this in plain Python.
"""
import vtk


def greedy_init_from_transform_to_parent(to_parent):
    """The Greedy -ia matrix for a moving volume placed by `to_parent`."""
    m = vtk.vtkMatrix4x4()
    vtk.vtkMatrix4x4.Invert(to_parent, m)
    return m


def transform_to_parent_from_greedy_matrix(warp_path):
    """The TransformToParent that puts the moving volume where Greedy found it."""
    with open(warp_path) as f:
        rows = [[float(v) for v in line.split()] for line in f if line.strip()]
    if len(rows) != 4 or any(len(r) != 4 for r in rows):
        raise ValueError(f"Not a 4x4 Greedy matrix: {warp_path}")
    greedy = vtk.vtkMatrix4x4()
    for i in range(4):
        for j in range(4):
            greedy.SetElement(i, j, rows[i][j])
    m = vtk.vtkMatrix4x4()
    vtk.vtkMatrix4x4.Invert(greedy, m)
    return m
