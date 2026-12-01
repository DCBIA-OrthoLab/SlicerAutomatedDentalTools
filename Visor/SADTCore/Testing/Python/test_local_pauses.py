"""A run on this machine that pauses at a checkpoint and carries on.

End to end through `LocalToolClient` and SADT-VISOR's real supervisor, with
small stand-in tools in bare virtual environments: what is under test is the
hand-over between the client and `run_tool.py` (the schema it publishes, the
checkpoint it returns, the corrections it lays over a step, the pause it
removes), not any tool.

Needs SADT-VISOR's `scripts/` folder (SADT_VISOR_SCRIPTS) at supervisor API 3 or
later, and `uv` or `venv` to build the stand-ins; skipped without.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest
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


if __name__ == "__main__":
    unittest.main()
