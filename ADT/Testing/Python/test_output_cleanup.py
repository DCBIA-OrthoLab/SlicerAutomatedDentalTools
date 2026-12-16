# Cleaning an output folder removes the run's own sub-folders and nothing else.
#
# At the end of a run without "Keep intermediate files" -- the default --
# VFACE removed every sub-folder of the output folder that was not among the
# results it keeps. That included folders it had never made: an output folder
# chosen where the user already keeps patients, earlier results or anything
# else lost all of it.
#
# The folder's sub-folders are noted when the run starts; at the end only the
# ones that were not there then are candidates for removal.
import os
import shutil
import sys
import tempfile
import unittest

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "..", "..", ".."))
if os.path.join(_ROOT, "ADT") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "ADT"))

from ADTLib.io.fs import remove_subfolders_made_since, subfolders  # noqa: E402


class OutputCleanupTest(unittest.TestCase):

    def setUp(self):
        self.output = tempfile.mkdtemp(prefix="output_cleanup_")
        self.addCleanup(shutil.rmtree, self.output, True)

    def folder(self, name):
        path = os.path.join(self.output, name)
        os.makedirs(path)
        with open(os.path.join(path, "kept.txt"), "w") as handle:
            handle.write("x")
        return path

    def test_a_folder_there_before_the_run_is_left(self):
        mine = self.folder("Patients 2024")
        before = subfolders(self.output)
        self.folder("Oriented")
        remove_subfolders_made_since(self.output, before, keep=["Heatmaps"])
        self.assertTrue(os.path.isfile(os.path.join(mine, "kept.txt")))

    def test_a_folder_the_run_made_is_removed(self):
        before = subfolders(self.output)
        made = self.folder("Oriented")
        removed = remove_subfolders_made_since(self.output, before, keep=[])
        self.assertFalse(os.path.exists(made))
        self.assertEqual(removed, ["Oriented"])

    def test_a_result_the_run_keeps_is_left(self):
        before = subfolders(self.output)
        heatmaps = self.folder("Heatmaps")
        remove_subfolders_made_since(self.output, before, keep=["Heatmaps"])
        self.assertTrue(os.path.isdir(heatmaps))

    def test_files_of_the_output_folder_are_left(self):
        before = subfolders(self.output)
        report = os.path.join(self.output, "report.csv")
        with open(report, "w") as handle:
            handle.write("x")
        remove_subfolders_made_since(self.output, before, keep=[])
        self.assertTrue(os.path.isfile(report))

    def test_subfolders_of_a_missing_folder_is_empty(self):
        self.assertEqual(subfolders(os.path.join(self.output, "absent")), set())

    def test_subfolders_lists_folders_only(self):
        self.folder("A")
        with open(os.path.join(self.output, "b.txt"), "w") as handle:
            handle.write("x")
        self.assertEqual(subfolders(self.output), {"A"})


if __name__ == "__main__":
    unittest.main()
