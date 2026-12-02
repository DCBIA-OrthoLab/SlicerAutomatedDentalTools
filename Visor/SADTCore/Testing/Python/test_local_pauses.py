"""A run on this machine that pauses at a checkpoint and carries on.

End to end through `LocalToolClient` and SADT-VISOR's real supervisor, with
small stand-in tools in bare virtual environments: what is under test is the
hand-over between the client and `run_tool.py` (the schema it publishes, the
checkpoint it returns, the corrections it lays over a step, the pause it
removes), not any tool.

Needs SADT-VISOR's `scripts/` folder (SADT_VISOR_SCRIPTS) at supervisor API 3 or
later, and `uv` or `venv` to build the stand-ins; skipped without.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock
import venv
import zipfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from SADTCoreLib import local_client  # noqa: E402
from SADTCoreLib.errors import ServerToolError  # noqa: E402

SCRIPTS = os.environ.get("SADT_VISOR_SCRIPTS", "")

STAND_INS = {
    "Step": '''
        from pathlib import Path

        def run(output_dir: Path, label: str = "step") -> Path:
            """Write one file.

            Args:
                output_dir: Where it is written.
                label: What the file holds.
            """
            output_dir.mkdir(parents=True, exist_ok=True)
            produced = output_dir / (label + ".txt")
            produced.write_text(label)
            return produced
    ''',
    "Chain": '''
        from pathlib import Path

        def run(output_dir: Path, note: str = "", *, sup=None) -> Path:
            """Run two steps and report what the first one holds.

            Args:
                output_dir: Where it is written.
                note: Anything, unused.
            """
            first = sup.run("Step", label="one")
            sup.run("Step", label="two")
            output_dir.mkdir(parents=True, exist_ok=True)
            report = output_dir / "report.txt"
            report.write_text(first.read_text())
            return report
    ''',
    "Cases": '''
        import json
        from pathlib import Path

        def run(input: Path, output_dir: Path) -> Path:
            """Copy every case of a cohort, and report which file is which case.

            Args:
                input: A folder with one file per case.
                output_dir: Where the copies are written.
            """
            output_dir.mkdir(parents=True, exist_ok=True)
            cases = {}
            for source in sorted(Path(input).iterdir()):
                (output_dir / (source.stem + ".txt")).write_text(source.read_text())
                cases[source.name] = {"input": source.name, "produced": [source.stem + ".txt"]}
            (output_dir / "run_report.json").write_text(json.dumps({"cases": cases}))
            return output_dir
    ''',
    "Later": '''
        import json
        from pathlib import Path

        def run(input: Path, output_dir: Path) -> Path:
            """Copy every case of a cohort, and report which file is which case.

            Args:
                input: A folder with one file per case.
                output_dir: Where the copies are written.
            """
            output_dir.mkdir(parents=True, exist_ok=True)
            cases = {}
            for source in sorted(Path(input).iterdir()):
                (output_dir / (source.stem + ".txt")).write_text(source.read_text())
                cases[source.name] = {"input": source.name, "produced": [source.stem + ".txt"]}
            (output_dir / "run_report.json").write_text(json.dumps({"cases": cases}))
            return output_dir
    ''',
    "Cohort": '''
        from pathlib import Path

        CASE_INPUT = "input"

        def run(input: Path, output_dir: Path, *, sup=None) -> Path:
            """Review a cohort, process it, and write the final results.

            Args:
                input: A folder with one file per case.
                output_dir: Where the results are written.
            """
            sup.run("Cases", input=input)
            second = sup.run("Later", input=input)
            output_dir.mkdir(parents=True, exist_ok=True)
            for produced in sorted(Path(second).iterdir()):
                if produced.suffix == ".txt":
                    (output_dir / (produced.stem + ".final")).write_text(produced.read_text())
            return output_dir
    ''',
    "Undeclared": '''
        from pathlib import Path

        def run(input: Path, output_dir: Path, *, sup=None) -> Path:
            """Review a cohort, process it, and write the final results.

            Args:
                input: A folder with one file per case.
                output_dir: Where the results are written.
            """
            sup.run("Cases", input=input)
            second = sup.run("Later", input=input)
            output_dir.mkdir(parents=True, exist_ok=True)
            for produced in sorted(Path(second).iterdir()):
                if produced.suffix == ".txt":
                    (output_dir / (produced.stem + ".final")).write_text(produced.read_text())
            return output_dir
    ''',
    "Outer": '''
        from pathlib import Path

        def run(output_dir: Path, note: str = "", *, sup=None) -> Path:
            """Call Chain.

            Args:
                output_dir: Where it is written.
                note: Anything, unused.
            """
            produced = sup.run("Chain")
            output_dir.mkdir(parents=True, exist_ok=True)
            kept = output_dir / "report.txt"
            kept.write_text(produced.read_text())
            return kept
    ''',
}


def _supervisor_api():
    try:
        with open(os.path.join(SCRIPTS, "run_tool.py"), encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("SUPERVISOR_API = "):
                    return int(line.split("=")[1])
    except (OSError, ValueError):
        pass
    return 0


def _make_venv(target):
    if shutil.which("uv"):
        subprocess.run(["uv", "venv", "--quiet", "--python", "3.12", target], check=True)
    else:
        venv.EnvBuilder(with_pip=False).create(target)


@unittest.skipUnless(_supervisor_api() >= 3, "needs SADT-VISOR scripts at supervisor API 3")
class LocalPauseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = tempfile.mkdtemp(prefix="sadt_local_pauses_")
        cls.tools = os.path.join(cls.root, "tools")
        for name, body in STAND_INS.items():
            folder = os.path.join(cls.tools, name)
            package = os.path.join(folder, "src", "sadt_" + name.lower())
            os.makedirs(package)
            with open(os.path.join(package, "__init__.py"), "w", encoding="utf-8") as handle:
                handle.write(textwrap.dedent(body))
            with open(os.path.join(folder, "pyproject.toml"), "w", encoding="utf-8") as handle:
                handle.write('[project]\nname = "sadt-%s"\n\n[tool.sadt]\ntool = true\n' % name.lower())
            _make_venv(os.path.join(folder, ".venv"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def setUp(self):
        self.work = tempfile.mkdtemp(prefix="sadt_pause_run_")
        self.addCleanup(shutil.rmtree, self.work, ignore_errors=True)
        self.out = os.path.join(self.work, "out")
        os.makedirs(os.path.join(self.work, "DATA"))
        self.client = local_client.LocalToolClient(
            scripts_dir=SCRIPTS, tools_dir=self.tools, data_dir=os.path.join(self.work, "DATA"))
        self.addCleanup(self.client.discard_pauses)

    def _pause(self, run_id="run-1"):
        result = self.client.run("Chain", args={"stop_after": {"Step": True}},
                                 output_dir=self.out, run_id=run_id)
        self.assertEqual(result.kind, "checkpoint")
        return result.checkpoint

    def test_a_tool_that_calls_another_offers_its_checkpoints(self):
        argument = self.client.get_tool_schema("Chain")["arguments"]["stop_after"]

        self.assertEqual(argument["type"], "multichoice")
        self.assertEqual(argument["choices"], {"Step": False})
        # Nothing is ticked by default: a run nobody asked to stop does not stop.
        self.assertTrue(all(ticked is False for ticked in argument["choices"].values()))

    def test_a_tool_that_calls_nobody_offers_none(self):
        self.assertNotIn("stop_after", self.client.get_tool_schema("Step")["arguments"])

    def test_a_run_nobody_armed_finishes_as_before(self):
        result = self.client.run("Chain", args={}, output_dir=self.out, run_id="run-0")

        self.assertEqual(result.kind, "file")
        with open(os.path.join(self.out, "report.txt"), encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "one")

    def test_an_armed_run_returns_a_checkpoint_with_its_steps(self):
        checkpoint = self._pause()

        self.assertEqual(checkpoint.stopped_after, "Step")
        self.assertEqual(checkpoint.produced, ("01_Step",))
        self.assertIsNone(checkpoint.path)
        steps = checkpoint.sources["intermediate/01_Step"]
        with open(os.path.join(steps, "one.txt"), encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "one")

    def test_a_resume_carries_the_run_on_with_the_reader_corrections(self):
        checkpoint = self._pause()
        archive = os.path.join(self.work, "correction.zip")
        with zipfile.ZipFile(archive, "w") as handle:
            handle.writestr("one.txt", "corrected")

        result = self.client.resume_run(
            "Chain", checkpoint.run_id, corrections={"01_Step": archive}, output_dir=self.out)

        self.assertEqual(result.kind, "file")
        with open(os.path.join(self.out, "report.txt"), encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "corrected")
        # Finished: nothing is left holding the steps.
        with self.assertRaises(ServerToolError):
            self.client.resume_run("Chain", checkpoint.run_id)

    def test_cancelling_a_paused_run_removes_what_it_kept(self):
        checkpoint = self._pause()
        kept = os.path.dirname(os.path.dirname(os.path.dirname(
            checkpoint.sources["intermediate/01_Step"])))

        self.assertTrue(self.client.cancel_run(checkpoint.run_id))

        self.assertFalse(os.path.exists(kept))
        with self.assertRaises(ServerToolError):
            self.client.resume_run("Chain", checkpoint.run_id)

    def test_a_stop_inside_a_callee_shows_its_steps_and_takes_their_corrections(self):
        result = self.client.run("Outer", args={"stop_after": {"Chain/Step": True}},
                                 output_dir=self.out, run_id="run-n")
        checkpoint = result.checkpoint
        self.assertEqual(checkpoint.stopped_after, "Chain/Step")
        # Where the panel looks for a stop inside a callee: under the callee's own
        # step, in `intermediate/<NN>_<tool>`.
        nested = checkpoint.sources["intermediate/01_Chain/intermediate/01_Step"]
        with open(os.path.join(nested, "one.txt"), encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "one")
        # What the reader edited there comes back inside the outer step's archive.
        archive = os.path.join(self.work, "nested.zip")
        with zipfile.ZipFile(archive, "w") as handle:
            handle.writestr("intermediate/01_Step/one.txt", "corrected")

        finished = self.client.resume_run(
            "Outer", checkpoint.run_id, corrections={"01_Chain": archive}, output_dir=self.out)

        self.assertEqual(finished.kind, "file")
        with open(os.path.join(self.out, "report.txt"), encoding="utf-8") as handle:
            self.assertEqual(handle.read(), "corrected")

    def test_going_back_to_a_step_that_was_never_passed_is_refused(self):
        checkpoint = self._pause()

        with self.assertRaises(ServerToolError):
            self.client.resume_run("Chain", checkpoint.run_id, rewind_to="01_Elsewhere")


@unittest.skipUnless(_supervisor_api() >= 3, "needs SADT-VISOR scripts at supervisor API 3")
class LocalReplayTest(unittest.TestCase):
    """A rewind replays only the cases the reader sent back.

    `Cohort` reviews a cohort (`Cases`, step 1), processes it (`Later`, step 2)
    and writes one final file per case from step 2. A correction in step 1
    makes step 2 run again for real in the rewound attempt, fed the narrowed
    input, which is what the listing of its folder shows.
    """

    CASES = ("a.txt", "b.txt", "c.txt")
    ALL = ["a.final", "b.final", "c.final"]

    @classmethod
    def setUpClass(cls):
        LocalPauseTest.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def setUp(self):
        self.work = tempfile.mkdtemp(prefix="sadt_replay_run_")
        self.addCleanup(shutil.rmtree, self.work, ignore_errors=True)
        self.out = os.path.join(self.work, "out")
        self.cohort = os.path.join(self.work, "cohort")
        os.makedirs(self.cohort)
        for name in self.CASES:
            with open(os.path.join(self.cohort, name), "w", encoding="utf-8") as handle:
                handle.write(name[0])
        os.makedirs(os.path.join(self.work, "DATA"))
        self.client = local_client.LocalToolClient(
            scripts_dir=SCRIPTS, tools_dir=self.tools, data_dir=os.path.join(self.work, "DATA"))
        self.addCleanup(self.client.discard_pauses)

    def _finished_before(self, names=None):
        """What an earlier, finished run left in the output folder: a final file
        per case and the report that says so."""
        os.makedirs(self.out, exist_ok=True)
        cases = {}
        for name in names or self.CASES:
            final = name.replace(".txt", ".final")
            with open(os.path.join(self.out, final), "w", encoding="utf-8") as handle:
                handle.write("earlier")
            cases[name] = {"input": name, "produced": [final]}
        with open(os.path.join(self.out, "run_report.json"), "w", encoding="utf-8") as handle:
            json.dump({"cases": cases}, handle)

    def _stopped(self, tool="Cohort", finished=None):
        """Paused after step 2, with step 1 already passed.

        `finished` names the cases that already have their final output (all of
        them when True): without it the first pass never finished for anybody.
        """
        first = self.client.run(tool, args={"input": self.cohort,
                                            "stop_after": {"Cases": True, "Later": True}},
                                output_dir=self.out, run_id="run-r")
        self.assertEqual(first.checkpoint.stopped_after, "Cases")
        second = self.client.resume_run(tool, "run-r", output_dir=self.out)
        self.assertEqual(second.checkpoint.stopped_after, "Later")
        if finished:
            self._finished_before(None if finished is True else finished)
        return second.checkpoint

    def _correction(self, *names):
        archive = os.path.join(self.work, "correction.zip")
        with zipfile.ZipFile(archive, "w") as handle:
            for name in names:
                handle.writestr(name, "corrected")
        return {"01_Cases": archive}

    def _rewound(self, tool="Cohort", cases=None, corrections=None):
        """The listing of step 2 after the rewound attempt ran it."""
        checkpoint = self.client.resume_run(
            tool, "run-r", output_dir=self.out, rewind_to="02_Later",
            cases=cases, corrections=corrections).checkpoint
        folder = checkpoint.sources["intermediate/02_Later"]
        return sorted(name for name in os.listdir(folder) if name.endswith(".txt"))

    def _finals(self):
        return sorted(name for name in os.listdir(self.out) if name.endswith(".final"))

    def _finish(self, tool="Cohort"):
        finished = self.client.resume_run(tool, "run-r", output_dir=self.out)
        self.assertEqual(finished.kind, "file")

    def test_the_rewound_attempt_runs_only_the_cases_marked_and_corrected(self):
        self._stopped(finished=True)

        listing = self._rewound(cases=["a.txt"], corrections=self._correction("c.txt"))

        self.assertEqual(listing, ["a.txt", "c.txt"])
        # The reader's own cohort is never touched.
        self.assertEqual(sorted(os.listdir(self.cohort)), list(self.CASES))

    def test_a_narrowing_that_would_lose_the_others_is_refused(self):
        # The first pass never finished: nobody has a final output, and the
        # correction makes step 2 forgotten for everybody.
        self._stopped()

        listing = self._rewound(cases=["a.txt"], corrections=self._correction("c.txt"))

        self.assertEqual(listing, list(self.CASES))

    def test_one_patient_without_a_final_output_is_enough_to_refuse(self):
        self._stopped(finished=["a.txt", "b.txt"])

        listing = self._rewound(corrections=self._correction("b.txt"))

        self.assertEqual(listing, list(self.CASES))

    def test_a_stale_report_in_the_output_folder_proves_nothing(self):
        self._stopped()
        self._finished_before()
        old = time.time() - 3600
        os.utime(os.path.join(self.out, "run_report.json"), (old, old))

        listing = self._rewound(corrections=self._correction("b.txt"))

        self.assertEqual(listing, list(self.CASES))

    def test_a_rewind_without_a_correction_narrows_whatever_the_others_hold(self):
        # Nothing is forgotten without a correction, so the others lose nothing.
        self._stopped()
        pause = self.client._pauses["run-r"]

        self.client._replay_params(pause, ["b.txt"], [])

        self.assertEqual(sorted(os.listdir(pause["replay"]["input"])), ["b.txt"])

    def test_a_correction_alone_narrows_to_its_case(self):
        self._stopped(finished=True)

        self.assertEqual(self._rewound(corrections=self._correction("b.txt")), ["b.txt"])

    def test_a_correction_no_case_claims_replays_everything(self):
        self._stopped(finished=True)

        listing = self._rewound(cases=["a.txt"], corrections=self._correction("unrelated.txt"))

        self.assertEqual(listing, list(self.CASES))

    def test_a_tool_that_declares_no_case_input_replays_everything(self):
        self._stopped("Undeclared", finished=True)

        listing = self._rewound("Undeclared", cases=["b.txt"], corrections=self._correction("b.txt"))

        self.assertEqual(listing, list(self.CASES))

    def test_a_case_that_is_not_in_the_cohort_replays_everything(self):
        self._stopped(finished=True)

        listing = self._rewound(cases=["b.txt", "nobody.txt"],
                                corrections=self._correction("b.txt"))

        self.assertEqual(listing, list(self.CASES))

    def test_a_case_that_leaves_the_cohort_replays_everything_and_links_nothing(self):
        with open(os.path.join(self.work, "secret.txt"), "w", encoding="utf-8") as handle:
            handle.write("confidential")
        self._stopped(finished=True)

        listing = self._rewound(cases=["../secret.txt"], corrections=self._correction("b.txt"))

        self.assertEqual(listing, list(self.CASES))
        pause_dir = self.client._pauses["run-r"]["dir"]
        self.assertFalse(os.path.exists(os.path.join(pause_dir, "replay")))

    def test_patients_nobody_flagged_still_get_their_final_output(self):
        checkpoint = self.client.run(
            "Cohort", args={"input": self.cohort, "stop_after": {"Cases": True}},
            output_dir=self.out, run_id="run-r").checkpoint
        self.assertEqual(checkpoint.stopped_after, "Cases")

        again = self.client.resume_run("Cohort", "run-r", output_dir=self.out,
                                       rewind_to="01_Cases", cases=["b.txt"])
        self.assertEqual(again.kind, "checkpoint")
        self._finish()

        self.assertEqual(self._finals(), self.ALL)

    def test_the_narrowing_ends_at_the_first_stop_after_the_rewind(self):
        self._stopped(finished=True)
        self._rewound(corrections=self._correction("b.txt"))

        self.assertIsNone(self.client._pauses["run-r"].get("replay"))

    def test_the_narrowed_inputs_are_removed_with_the_pause(self):
        self._stopped(finished=True)
        self._rewound(corrections=self._correction("b.txt"))
        replay = os.path.join(self.client._pauses["run-r"]["dir"], "replay")
        self.assertTrue(os.path.isdir(replay))

        self.assertTrue(self.client.cancel_run("run-r"))

        self.assertFalse(os.path.exists(replay))

    def test_the_narrowed_inputs_are_removed_when_the_run_ends(self):
        self._stopped(finished=True)
        self._rewound(corrections=self._correction("b.txt"))
        replay = os.path.join(self.client._pauses["run-r"]["dir"], "replay")

        self._finish()

        self.assertFalse(os.path.exists(replay))

    def test_a_failure_while_narrowing_replays_everything(self):
        self._stopped()
        pause = self.client._pauses["run-r"]
        with mock.patch.object(local_client.local_replay, "narrow_to_cases",
                               side_effect=OSError("disk full")):
            self.client._replay_params(pause, ["a.txt"], [])

        self.assertIsNone(pause["replay"])
        self.assertFalse(os.path.exists(os.path.join(pause["dir"], "replay")))

    def test_a_later_rewind_that_says_nothing_drops_the_earlier_narrowing(self):
        pause = {"dir": self.work, "target": "Cohort", "params": {}, "output_dir": self.out,
                 "replay": {"input": "narrowed"}}

        self.client._replay_params(pause, None, [])

        self.assertIsNone(pause["replay"])

    def test_a_report_a_moment_older_than_the_pause_is_still_read(self):
        first, second = os.path.join(self.work, "t1"), os.path.join(self.work, "t2")
        for folder in (first, second):
            os.makedirs(folder)
            for name in ("b_1", "b_2"):
                with open(os.path.join(folder, name), "w", encoding="utf-8") as handle:
                    handle.write("x")
        with open(os.path.join(self.out if os.path.isdir(self.out) else self.work,
                               "run_report.json"), "w", encoding="utf-8") as handle:
            json.dump({"cases": {"b": {"inputs": {"t1": "b_1", "t2": "b_2"}}}}, handle)
        pause = {"dir": self.work, "target": "Cohort", "params": {"t1": first, "t2": second},
                 "output_dir": self.out if os.path.isdir(self.out) else self.work,
                 "started": time.time() + 2, "replay": None}
        with mock.patch.object(self.client, "_case_input_of", return_value=["t1", "t2"]):
            self.client._replay_params(pause, ["b"], [])

        self.assertIsNotNone(pause["replay"])


if __name__ == "__main__":
    unittest.main()
