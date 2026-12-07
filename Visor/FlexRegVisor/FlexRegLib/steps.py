"""What is done to an arch BEFORE FlexReg runs on it, in plain vtk and numpy.

The FlexReg tool registers on a patch that is already marked in the mesh, and
builds the palate patch from tooth labels the mesh must already carry. Getting
there takes three things the tool does not do itself and this panel does for it:

* tell whether an arch has the tooth labels (`Universal_ID`) or a patch;
* add the labels a segmentation produced, and nothing else of what it wrote
  (surfaces.add_point_array);
* turn the mucogingival landmarks into the `Bottom_MGL` band.

Everything here works on COPIES in a folder of the run's own: the user's files
are read and never written. Kept out of the panel so it is tested without Slicer.
"""

import json
import os
import shutil

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from FlexRegLib.labels import has_label_array
from FlexRegLib.mgl_patch import (DEFAULT_HEIGHT, MGL_ARRAY_NAME, MGLPatchBuilder, ReadLandmarks)
from FlexRegLib.surfaces import SEGMENTATION_ARRAY, read_polydata, write_polydata

# The array the palate patches are merged into, as the FlexReg tool names it.
PALATE_ARRAY = "Butterfly"

# Universal numbering: upper teeth are 2 to 15 (1 and 16 are the third molars,
# rarely present), lower ones 18 to 31.
UPPER_LABELS = range(2, 16)
LOWER_LABELS = range(18, 32)

SURFACE_EXTENSIONS = (".vtk", ".vtp", ".stl")


def has_array(path, name):
    """Whether the surface at `path` carries a point array called `name`."""
    return has_label_array(read_polydata(path), name)


def has_patch(path, name):
    """Whether `path` carries the `name` patch array AND it marks a point."""
    array = read_polydata(path).GetPointData().GetArray(name)
    return array is not None and bool(np.any(vtk_to_numpy(array) == 1))


def arch_of(polydata):
    """"upper", "lower", or None when the labels do not say.

    The lower teeth carry Universal_ID 18 to 31 and the upper ones 2 to 15, so
    the labels say it without trusting a file name.
    """
    scalars = polydata.GetPointData().GetArray(SEGMENTATION_ARRAY)
    if scalars is None:
        return None
    labels = vtk_to_numpy(scalars)
    lower = int(np.isin(labels, list(LOWER_LABELS)).sum())
    upper = int(np.isin(labels, list(UPPER_LABELS)).sum())
    if lower == upper:
        return None
    return "lower" if lower > upper else "upper"


def refuse_wrong_arch(polydata, patch_is_mgl):
    """A message when the labelled arch is not the one the patch exists on, else "".

    The two patches are not interchangeable: the palate does not exist on a
    mandible, and the mucogingival model was only trained on one.
    """
    arch = arch_of(polydata)
    if arch is None:
        return ""
    wanted = "lower" if patch_is_mgl else "upper"
    if arch == wanted:
        return ""
    return (f"This scan is a {arch} arch but the patch asked for is on the {wanted} arch "
            f"({'mucogingival line' if patch_is_mgl else 'palate'}). "
            f"Change \"Register on\" or use the other arch.")


def writable_copy(source, folder):
    """A copy of `source` in `folder`, with the same name, as a .vtk or .vtp.

    A .stl is converted: the patch is a point array stored in the file, and the
    format holds none (and the segmentation deletes the .stl it is given). The
    copy keeps the file's own stem, because the tool names its results after it.
    """
    os.makedirs(folder, exist_ok=True)
    stem, extension = os.path.splitext(os.path.basename(source))
    if extension.lower() == ".stl":
        reader = vtk.vtkSTLReader()
        reader.SetFileName(source)
        reader.Update()
        destination = os.path.join(folder, stem + ".vtk")
        write_polydata(reader.GetOutput(), destination)
        return destination
    destination = os.path.join(folder, os.path.basename(source))
    shutil.copyfile(source, destination)
    return destination


def produced_surfaces(folder):
    """The surfaces a tool wrote into `folder`, sorted."""
    found = []
    for root, _dirs, files in os.walk(folder):
        for name in files:
            if name.lower().endswith(SURFACE_EXTENSIONS):
                found.append(os.path.join(root, name))
    return sorted(found)


def produced_landmarks(folder):
    """The landmark files a tool wrote into `folder`, sorted (its report is not one)."""
    found = []
    for root, _dirs, files in os.walk(folder):
        for name in files:
            if name.endswith(".json") and name != "run_report.json":
                found.append(os.path.join(root, name))
    return sorted(found)


# --------------------------------------------------------------------------
# The mucogingival band
# --------------------------------------------------------------------------


def _flip_to_ras(polydata):
    """The surface as Slicer shows a .vtk it reads as LPS: x and y negated."""
    transform = vtk.vtkTransform()
    transform.Scale(-1, -1, 1)
    flip = vtk.vtkTransformPolyDataFilter()
    flip.SetInputData(polydata)
    flip.SetTransform(transform)
    flip.Update()
    out = vtk.vtkPolyData()
    out.DeepCopy(flip.GetOutput())
    return out


def read_landmarks(path):
    """The landmarks of an ALI markups file in RAS, doubtful ones left out.

    The surface is shown in RAS (a .vtk with no metadata is read as LPS), while
    the json holds the raw positions of the file: LPS landmarks are flipped the
    way Slicer's own markups loader would, or the band is a mirror of the arch.
    """
    landmarks = ReadLandmarks(path)
    with open(path) as handle:
        system = json.load(handle)["markups"][0].get("coordinateSystem", "LPS")
    if system.upper() == "LPS":
        landmarks = {name: position * np.array([-1.0, -1.0, 1.0])
                     for name, position in landmarks.items()}
    return landmarks


def add_mgl_patch(scan, landmarks, height_up=DEFAULT_HEIGHT, height_down=DEFAULT_HEIGHT):
    """Write the `Bottom_MGL` band of `landmarks` (RAS) into the `scan` file, in place.

    The band is computed here, as the classic panel did: it needs no GPU. The
    offsets of the joystick are zero (the band follows the line ALI drew) and
    the two extensions are the heights, in mm, on the crown and the vestibule
    side. Returns how many points the band holds; ValueError when the landmarks
    do not fit the scan or the band is empty.
    """
    raw = read_polydata(scan)
    builder = MGLPatchBuilder()
    if not builder.prepare(_flip_to_ras(raw), landmarks):
        raise ValueError(builder.error or "the mucogingival landmarks do not fit this scan.")
    rows = len(builder.names())
    labels, _samples = builder.compute(
        np.zeros(rows), np.zeros(rows), np.full(rows, float(height_up)),
        np.full(rows, float(height_down)), tangent_offsets=np.zeros(rows))
    if raw.GetNumberOfPoints() != len(labels):
        raise ValueError("the scan no longer matches the one the landmarks were read on.")
    if labels.sum() == 0:
        raise ValueError("the mucogingival band is empty: raise its extensions.")
    raw.GetPointData().AddArray(builder.toArray(labels, MGL_ARRAY_NAME))
    write_polydata(raw, scan)
    return int(labels.sum())


# --------------------------------------------------------------------------
# What a run keeps from one Apply to the next
# --------------------------------------------------------------------------


class WorkCache:
    """The segmentation and the landmarks of an arch, kept for the session.

    Both take minutes (two networks) and neither changes when the user moves a
    joystick and presses Apply again, so the second Apply must not pay for them
    again. An arch is recognised by its path, size and modification time: the
    same file edited is another arch.

    The labelled copies are a patient's scan, so they live in a private folder
    (mkdtemp, mode 0700) that `close` removes; the panel closes it when it goes
    away. The landmarks are kept in memory.
    """

    def __init__(self, root=None):
        self._parent = root
        self._folder = None
        self._labelled = {}
        self._landmarks = {}
        self._patched = {}

    @staticmethod
    def key(path):
        stat = os.stat(path)
        return (os.path.realpath(path), stat.st_size, stat.st_mtime_ns)

    def _folder_for(self):
        if self._folder is None:
            import tempfile

            self._folder = tempfile.mkdtemp(prefix="FlexReg_work_", dir=self._parent)
        return self._folder

    def labelled(self, key):
        """The cached labelled copy for `key`, or None."""
        path = self._labelled.get(key)
        return path if path and os.path.isfile(path) else None

    def keep_labelled(self, key, path):
        """Remember `path`, a labelled copy, under `key`; return where it is kept."""
        folder = os.path.join(self._folder_for(), str(len(self._labelled)))
        kept = writable_copy(path, folder)
        self._labelled[key] = kept
        return kept

    def landmarks(self, key):
        return self._landmarks.get(key)

    def keep_landmarks(self, key, landmarks):
        self._landmarks[key] = landmarks

    def patched(self, role, key):
        """What was built for `role` on the arch `key`: {"path", "patches": {id: signature}}, or None."""
        entry = self._patched.get(role)
        if entry and entry["key"] == key and os.path.isfile(entry["path"]):
            return entry
        return None

    def latest(self, role):
        """The last working copy built for `role`, whatever arch it was built on, or None."""
        entry = self._patched.get(role)
        return entry if entry and os.path.isfile(entry["path"]) else None

    def keep_patched(self, role, key, patch_id, signature, path, name):
        """Keep `path`, the working copy of `role` with the patch `patch_id` built from `signature`, as `name`.

        The copy is called what the arch is called: the tool names its results after it.
        """
        entry = self._patched.get(role)
        folder = os.path.join(self._folder_for(), "patched", role)
        if entry is None or entry["key"] != key:
            shutil.rmtree(folder, ignore_errors=True)
            entry = {"key": key, "path": None, "patches": {}}
        os.makedirs(folder, exist_ok=True)
        kept = os.path.join(folder, name)
        shutil.copyfile(path, kept)
        entry["path"] = kept
        entry["patches"][patch_id] = signature
        self._patched[role] = entry
        return kept

    def close(self):
        folder, self._folder = self._folder, None
        self._labelled.clear()
        self._patched.clear()
        self._landmarks.clear()
        if folder:
            shutil.rmtree(folder, ignore_errors=True)
