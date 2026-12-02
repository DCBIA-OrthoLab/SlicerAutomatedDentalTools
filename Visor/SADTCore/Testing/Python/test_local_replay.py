"""The pure helpers that narrow a replay to the cases a reader sent back."""

import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from SADTCoreLib import local_client, local_replay  # noqa: E402


class NarrowToCasesTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="sadt_replay_unit_")
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.first = os.path.join(self.root, "first")
        self.second = os.path.join(self.root, "second")
        for folder, suffix in ((self.first, "T1"), (self.second, "T2")):
            os.makedirs(folder)
            for case in ("a", "b", "c"):
                with open(os.path.join(folder, f"{case}_{suffix}.nii"), "w", encoding="utf-8") as handle:
                    handle.write(case)
        self.replay = os.path.join(self.root, "replay")

    def _names(self, argument):
        return sorted(os.listdir(os.path.join(self.replay, argument)))

    def test_one_declared_input_is_narrowed_by_case_name(self):
        params = {"input": self.first, "model": "m"}

        narrowed = local_replay.narrow_to_cases(params, "input", ["b_T1.nii"], self.replay)

        self.assertEqual(self._names("input"), ["b_T1.nii"])
        self.assertEqual(narrowed["input"], os.path.join(self.replay, "input"))
        self.assertEqual(narrowed["model"], "m")
        # The request is not rewritten and the cohort keeps all its files.
        self.assertEqual(params["input"], self.first)
        self.assertEqual(len(os.listdir(self.first)), 3)

    def test_the_files_are_links_not_copies_when_the_disk_allows_it(self):
        local_replay.narrow_to_cases({"input": self.first}, "input", ["a_T1.nii"], self.replay)

        self.assertTrue(os.path.samefile(os.path.join(self.replay, "input", "a_T1.nii"),
                                         os.path.join(self.first, "a_T1.nii")))

    def test_nothing_declared_or_nothing_wanted_narrows_nothing(self):
        params = {"input": self.first}
        self.assertIsNone(local_replay.narrow_to_cases(params, "", ["a_T1.nii"], self.replay))
        self.assertIsNone(local_replay.narrow_to_cases(params, "input", [], self.replay))
        self.assertIsNone(local_replay.narrow_to_cases(params, "input", ["", None], self.replay))

    def test_an_input_that_is_not_a_folder_narrows_nothing(self):
        single = os.path.join(self.first, "a_T1.nii")
        self.assertIsNone(local_replay.narrow_to_cases(
            {"input": single}, "input", ["a_T1.nii"], self.replay))
        self.assertIsNone(local_replay.narrow_to_cases({}, "input", ["a_T1.nii"], self.replay))
        self.assertFalse(os.path.exists(self.replay))

    def test_a_case_that_is_not_there_narrows_nothing_and_leaves_nothing_behind(self):
        self.assertIsNone(local_replay.narrow_to_cases(
            {"input": self.first}, "input", ["a_T1.nii", "ghost"], self.replay))
        self.assertFalse(os.path.exists(self.replay))

    def test_a_name_that_leaves_the_folder_narrows_nothing(self):
        with open(os.path.join(self.root, "secret.txt"), "w", encoding="utf-8") as handle:
            handle.write("confidential")
        sibling = self.first + "2"
        os.makedirs(sibling)
        with open(os.path.join(sibling, "x"), "w", encoding="utf-8") as handle:
            handle.write("x")

        for name in ("../secret.txt", "../first2/x", os.path.join(self.root, "secret.txt")):
            self.assertIsNone(local_replay.narrow_to_cases(
                {"input": self.first}, "input", [name], self.replay), name)
            self.assertFalse(os.path.exists(self.replay))

    def test_a_symlink_out_of_the_folder_narrows_nothing(self):
        outside = os.path.join(self.root, "outside.txt")
        with open(outside, "w", encoding="utf-8") as handle:
            handle.write("x")
        try:
            os.symlink(outside, os.path.join(self.first, "link.nii"))
        except OSError:
            self.skipTest("no symlinks here")

        self.assertIsNone(local_replay.narrow_to_cases(
            {"input": self.first}, "input", ["link.nii"], self.replay))

    def test_a_name_that_resolves_inside_but_lands_elsewhere_narrows_nothing(self):
        # `../first/a_T1.nii` is a real file of the cohort, but its landing would
        # leave the narrowed folder and the tool would be fed an empty one.
        self.assertIsNone(local_replay.narrow_to_cases(
            {"input": self.first}, "input", ["../first/a_T1.nii"], self.replay))
        self.assertFalse(os.path.exists(self.replay))

    def test_a_relative_symlink_inside_the_cohort_lands_as_the_real_file(self):
        try:
            os.symlink("a_T1.nii", os.path.join(self.first, "alias.nii"))
        except OSError:
            self.skipTest("no symlinks here")

        local_replay.narrow_to_cases({"input": self.first}, "input", ["alias.nii"], self.replay)

        landed = os.path.join(self.replay, "input", "alias.nii")
        self.assertFalse(os.path.islink(landed))
        with open(landed, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "a")

    def test_a_disk_that_refuses_links_gets_copies(self):
        with mock.patch.object(local_replay.os, "link", side_effect=OSError("cross-device")):
            local_replay.narrow_to_cases({"input": self.first}, "input", ["b_T1.nii"], self.replay)

        landed = os.path.join(self.replay, "input", "b_T1.nii")
        self.assertFalse(os.path.samefile(landed, os.path.join(self.first, "b_T1.nii")))
        with open(landed, encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "b")

    def test_an_old_replay_folder_is_removed_when_narrowing_refuses(self):
        local_replay.narrow_to_cases({"input": self.first}, "input", ["a_T1.nii"], self.replay)
        self.assertTrue(os.path.isdir(self.replay))

        self.assertIsNone(local_replay.narrow_to_cases({"input": self.first}, "", ["a_T1.nii"], self.replay))
        self.assertFalse(os.path.exists(self.replay))

    def test_several_inputs_need_the_pairing_the_report_states(self):
        params = {"t1": self.first, "t2": self.second}
        self.assertIsNone(local_replay.narrow_to_cases(params, ["t1", "t2"], ["b"], self.replay))

        report = {"cases": {"b": {"inputs": {"t1": "b_T1.nii", "t2": "b_T2.nii"}}}}
        narrowed = local_replay.narrow_to_cases(params, ["t1", "t2"], ["b"], self.replay, report)

        self.assertEqual(self._names("t1"), ["b_T1.nii"])
        self.assertEqual(self._names("t2"), ["b_T2.nii"])
        self.assertEqual(narrowed["t2"], os.path.join(self.replay, "t2"))

    def test_a_pair_missing_on_one_side_undoes_the_other(self):
        os.remove(os.path.join(self.second, "b_T2.nii"))
        report = {"cases": {"b": {"inputs": {"t1": "b_T1.nii", "t2": "b_T2.nii"}}}}

        self.assertIsNone(local_replay.narrow_to_cases(
            {"t1": self.first, "t2": self.second}, ["t1", "t2"], ["b"], self.replay, report))
        self.assertFalse(os.path.exists(self.replay))


class ReportTest(unittest.TestCase):
    REPORT = {"cases": {
        "a": {"input": "a.nii", "produced": ["a_Or.nii", "a_lm.json"]},
        "b": {"input": "sub/b.nii", "produced": ["b_Or.nii"]},
    }}

    def test_the_cases_of_corrected_files_are_read_from_what_the_tool_produced(self):
        self.assertEqual(local_replay.cases_of(self.REPORT, ["x/b_Or.nii", "a_lm.json", "b.nii"]),
                         ["b", "a"])

    def test_two_cases_holding_the_same_file_name_are_told_apart_by_path(self):
        report = {"cases": {"a": {"produced": ["a/seg.nii.gz"]},
                            "b": {"produced": ["b/seg.nii.gz"]}}}

        self.assertEqual(local_replay.case_of(report, "b/seg.nii.gz"), "b")
        self.assertEqual(local_replay.case_of(report, "a/seg.nii.gz"), "a")
        # A bare name both claim is attributed to nobody, which refuses narrowing.
        self.assertEqual(local_replay.case_of(report, "seg.nii.gz"), "")

    def test_a_corrected_file_is_named_relative_to_its_step_output(self):
        source = tempfile.mkdtemp(prefix="sadt_corrected_")
        self.addCleanup(shutil.rmtree, source, ignore_errors=True)
        os.makedirs(os.path.join(source, "b"))
        with open(os.path.join(source, "b", "seg.nii.gz"), "w", encoding="utf-8") as handle:
            handle.write("x")

        found = local_client.LocalToolClient._corrected_files(source, source, "output")

        self.assertEqual(found, [("output", os.path.join("b", "seg.nii.gz"))])

    def test_a_file_the_report_does_not_know_belongs_to_no_case(self):
        self.assertEqual(local_replay.case_of(self.REPORT, "stranger.nii"), "")
        self.assertEqual(local_replay.case_of({}, "a.nii"), "")
        self.assertEqual(local_replay.case_of(self.REPORT, ""), "")

    def test_a_missing_or_unreadable_report_says_nothing(self):
        folder = tempfile.mkdtemp(prefix="sadt_report_")
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        self.assertEqual(local_replay.read_report(folder), {})
        with open(os.path.join(folder, "run_report.json"), "w", encoding="utf-8") as handle:
            handle.write("{not json")
        self.assertEqual(local_replay.read_report(folder), {})

    def test_a_report_older_than_the_run_is_ignored(self):
        folder = tempfile.mkdtemp(prefix="sadt_report_")
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        path = os.path.join(folder, "ASO_report.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.REPORT, handle)

        self.assertEqual(local_replay.read_report(folder), self.REPORT)
        self.assertEqual(local_replay.read_report(folder, not_before=os.path.getmtime(path) + 10), {})


if __name__ == "__main__":
    unittest.main()
