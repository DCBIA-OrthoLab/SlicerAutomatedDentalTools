# The Semi-Automated ASO CBCT mode must not delete the landmarks it is given.
#
# SEMI_ASO_CBCT called `MergeJson(input_dir)` on the user's own input folder.
# The merge wrote `<patient>_lm_MERGED.mrk.json` there and then removed every
# landmark file it had merged: after one run the folder no longer held the
# user's Upper and Lower files, only the merged copy, and nothing said so.
#
# The merge now writes into a folder of its own and the input is only read.
# What is pinned here: the input is left byte for byte as it was, the merged
# landmarks hold every point, a nested layout is mirrored, and the patients the
# CLI registers are pointed at the merged landmarks.
import json
import os
import shutil
import sys
import tempfile
import types
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.normpath(os.path.join(_HERE, "..", "..", ".."))
for _path in (os.path.join(_ROOT, "ADT"), os.path.join(_ROOT, "ASO_CBCT")):
    if os.path.isdir(_path) and _path not in sys.path:
        sys.path.insert(0, _path)

# `ASO_CBCT_utils.utils` imports dicom2nifti, which Slicer does not ship (the
# tool installs it at its first run). Nothing here converts DICOM.
sys.modules.setdefault("dicom2nifti", types.ModuleType("dicom2nifti"))

from ASO_CBCT_utils.utils import (                              # noqa: E402
    MergeJson,
    PatientsWithMergedLandmarks,
)


def _markups(*labels):
    return {
        "markups": [{
            "type": "Fiducial",
            "controlPoints": [
                {"label": lm, "position": [0.0, 0.0, 0.0]} for lm in labels
            ],
        }]
    }


def _snapshot(folder):
    """Every file under `folder`, relative path -> bytes."""
    found = {}
    for root, _dirs, files in os.walk(folder):
        for name in files:
            path = os.path.join(root, name)
            with open(path, "rb") as handle:
                found[os.path.relpath(path, folder)] = handle.read()
    return found


def _labels(path):
    with open(path, encoding="utf-8") as handle:
        return [p["label"] for p in json.load(handle)["markups"][0]["controlPoints"]]


class _InputFolder(unittest.TestCase):
    """A patient with Upper and Lower landmarks and its scan."""

    def setUp(self):
        self.input = tempfile.mkdtemp(prefix="aso_semi_input_")
        self.merged = tempfile.mkdtemp(prefix="aso_semi_merged_")
        self.write("P01_lm_L.mrk.json", _markups("B", "Me"))
        self.write("P01_lm_U.mrk.json", _markups("S", "N"))
        self.write("P01.nii.gz", "")

    def tearDown(self):
        shutil.rmtree(self.input, ignore_errors=True)
        shutil.rmtree(self.merged, ignore_errors=True)

    def write(self, relative, content):
        path = os.path.join(self.input, relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            if isinstance(content, str):
                handle.write(content)
            else:
                json.dump(content, handle)
        return path


class MergeKeepsInputTest(_InputFolder):

    def test_the_input_folder_is_left_as_it_was(self):
        before = _snapshot(self.input)
        MergeJson(self.input, self.merged)  # deleted both landmark files
        self.assertEqual(_snapshot(self.input), before)

    def test_the_merged_landmarks_hold_every_point(self):
        MergeJson(self.input, self.merged)
        merged = os.path.join(self.merged, "P01_lm_MERGED.mrk.json")
        self.assertEqual(_labels(merged), ["B", "Me", "S", "N"])

    def test_a_nested_layout_is_mirrored(self):
        self.write(os.path.join("clinic", "P02_lm_U.mrk.json"), _markups("S"))
        MergeJson(self.input, self.merged)
        self.assertTrue(os.path.isfile(
            os.path.join(self.merged, "clinic", "P02_lm_MERGED.mrk.json")))

    def test_running_twice_gives_the_same_landmarks(self):
        """The input is not rewritten, so a second run has nothing to double."""
        MergeJson(self.input, self.merged)
        again = tempfile.mkdtemp(prefix="aso_semi_again_")
        try:
            MergeJson(self.input, again)
            self.assertEqual(_labels(os.path.join(again, "P01_lm_MERGED.mrk.json")),
                             ["B", "Me", "S", "N"])
        finally:
            shutil.rmtree(again, ignore_errors=True)


class PatientsUseMergedLandmarksTest(_InputFolder):
    """What SEMI_ASO_CBCT registers after the merge."""

    def test_the_patient_takes_the_merged_landmarks(self):
        MergeJson(self.input, self.merged)
        entry = PatientsWithMergedLandmarks(self.input, self.merged)["P01"]
        self.assertEqual(entry["json"],
                         os.path.join(self.merged, "P01_lm_MERGED.mrk.json"))
        self.assertEqual(entry["json_root"], self.merged)

    def test_the_scan_still_comes_from_the_input(self):
        MergeJson(self.input, self.merged)
        entry = PatientsWithMergedLandmarks(self.input, self.merged)["P01"]
        self.assertEqual(entry["scan"], os.path.join(self.input, "P01.nii.gz"))

    def test_a_patient_left_unmerged_keeps_its_own_landmarks(self):
        """A merge that stopped half way must not take landmarks away."""
        entry = PatientsWithMergedLandmarks(self.input, self.merged)["P01"]
        self.assertTrue(entry["json"].startswith(self.input))
        self.assertNotIn("json_root", entry)

    def test_a_merged_file_with_no_input_patient_adds_none(self):
        os.makedirs(os.path.join(self.merged, "stray"))
        with open(os.path.join(self.merged, "stray", "P99_lm_MERGED.mrk.json"),
                  "w", encoding="utf-8") as handle:
            json.dump(_markups("S"), handle)
        self.assertNotIn("P99", PatientsWithMergedLandmarks(self.input, self.merged))


if __name__ == "__main__":
    unittest.main()
