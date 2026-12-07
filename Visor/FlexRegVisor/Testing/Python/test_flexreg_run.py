"""The local run of FlexReg, with a fake client and a fake package.

What is asserted is the plumbing and the rules of the module's client
(FlexRegLib/client.py): FlexReg itself never goes through the extension's
client while Crown_Seg and ALI_IOS do, and only when the arch lacks what they
add; the user's files are never written; only what the tool writes is left in
the output folder and nothing in the temporary folder; the refusals come
before anything runs; the form's schema comes from the package when the
client has none. Plain Python in Slicer's interpreter (vtk and numpy), no
window.

    PythonSlicer -m unittest test_flexreg_run
"""

import glob
import json
import os
import shutil
import sys
import tempfile
import threading
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, MODULE)
sys.path.insert(0, os.path.join(os.path.dirname(MODULE), "SADTCore"))

import numpy as np  # noqa: E402
import vtk  # noqa: E402
from vtk.util.numpy_support import numpy_to_vtk  # noqa: E402

from FlexRegLib import client as flex_client  # noqa: E402
from FlexRegLib import schema, steps  # noqa: E402
from FlexRegLib.surfaces import read_polydata, write_polydata  # noqa: E402
from SADTCoreLib.errors import RunCancelled, ServerToolError  # noqa: E402

FAKE_PACKAGE = '''
"""A FlexReg of its own for the tests."""
from pathlib import Path
from typing import Literal

CALLS = []


def run(
    surfaces: Path,
    output_dir: Path,
    mode: Literal["Patch", "Register", "Patch and register", "Curve"] = "Patch and register",
    patch: Literal["Palate (butterfly)", "Mucogingival line"] = "Palate (butterfly)",
    reference: Path = "",
    tooth_anterior_right: int = 6,
    anterior_right: tuple[float, float] = (0.5, 0.0),
    anterior_left: tuple[float, float] = (0.5, 0.0),
    posterior_right: tuple[float, float] = (0.5, 0.0),
    posterior_left: tuple[float, float] = (0.5, 0.0),
    shift: tuple[float, float] = (0.0, 0.0),
    output_suffix: str = "_Reg",
    patch_index: int = 1,
    curve: str = "",
    middle_point: str = "",
    also_move: Path = "",
) -> Path:
    """Build a registration patch.

    Args:
        surfaces: One labelled surface.
        output_dir: Where it goes.
        mode: What to do,
            on two lines.
        patch: Which region.
        reference: The target.
        tooth_anterior_right: A tooth.
        anterior_right: A corner.
        shift: The whole patch.
        output_suffix: Appended.
        patch_index: Which patch.
        curve: The curve.
        middle_point: A point inside.
        also_move: The opposing arch.

    Returns:
        The folder.
    """
    import json, os
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk
    import numpy as np
    def arrays(path):
        if not path or not os.path.isfile(str(path)):
            return []
        r = vtk.vtkPolyDataReader(); r.SetFileName(str(path)); r.Update()
        data = r.GetOutput().GetPointData()
        return [data.GetArrayName(i) for i in range(data.GetNumberOfArrays())]
    CALLS.append({"arrays": arrays(surfaces), "reference_arrays": arrays(reference),
                  "surfaces": str(surfaces), "mode": mode, "patch": patch,
                  "reference": str(reference), "also_move": str(also_move),
                  "patch_index": patch_index, "output_suffix": output_suffix,
                  "curve": curve, "output_dir": str(output_dir)})
    os.makedirs(output_dir, exist_ok=True)
    stem, extension = os.path.splitext(os.path.basename(str(surfaces)))
    reader = vtk.vtkPolyDataReader(); reader.SetFileName(str(surfaces)); reader.Update()
    poly = reader.GetOutput()
    if mode in ("Patch", "Patch and register", "Curve"):
        array = numpy_to_vtk(np.ones(poly.GetNumberOfPoints(), dtype=np.float32))
        array.SetName("Butterfly")
        poly.GetPointData().AddArray(array)
    written = os.path.join(str(output_dir), stem + output_suffix + extension)
    writer = vtk.vtkPolyDataWriter(); writer.SetFileName(written); writer.SetInputData(poly); writer.Write()
    entry = {"status": "ok", "output": written}
    if mode in ("Register", "Patch and register"):
        transform = os.path.join(str(output_dir), stem + output_suffix + ".tfm")
        open(transform, "w").write("tfm")
        entry["transform"] = transform
        entry["residual_mm"] = 0.2
    with open(os.path.join(str(output_dir), "FlexReg_report.json"), "w") as handle:
        json.dump({"mode": mode, "surfaces": {os.path.basename(str(surfaces)): entry}}, handle)
    return output_dir
'''

FAKE_LAYOUT = '''
LAYOUT = {
    "surfaces": {"label": "Arches", "section": "Inputs"},
    "anterior_right": {"label": "Anterior right", "section": "Patch", "ui": "joystick",
                       "x_range": [0, 1], "y_range": [-5, 5], "visible_when": {"patch": "Palate (butterfly)"}},
    "tooth_anterior_right": {"hidden": True},
    "patch_index": {"hidden": True},
}
'''


def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as handle:
        handle.write(text)


def make_surface(path, labelled=None, patch=False, points=60):
    """A small mesh at `path`; `labelled` is a Universal_ID value for every point."""
    rng = np.random.RandomState(3)
    cloud = vtk.vtkPoints()
    for x, y, z in rng.rand(points, 3) * 20:
        cloud.InsertNextPoint(float(x), float(y), float(z))
    poly = vtk.vtkPolyData()
    poly.SetPoints(cloud)
    if labelled is not None:
        array = numpy_to_vtk(np.full(points, labelled, dtype=np.int32))
        array.SetName("Universal_ID")
        poly.GetPointData().AddArray(array)
    if patch:
        array = numpy_to_vtk(np.ones(points, dtype=np.float32))
        array.SetName("Butterfly")
        poly.GetPointData().AddArray(array)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_polydata(poly, path)
    return path


class FakeClient:
    """The extension's client: records what goes through it."""

    is_local = True

    def __init__(self, label=8):
        self.calls = []
        self.label = label
        self.landmarks_called = 0
        self.schema = None

    def has_tool(self, name):
        return name != "Missing"

    def get_tool_schema(self, name, force_refresh=False):
        if self.schema is None:
            raise ServerToolError("not offered")
        return self.schema

    def run(self, tool, args=None, files=None, output_dir=None, progress_cb=None, run_id=None,
            event_cb=None, cancel_event=None, batch=None, **_):
        self.calls.append((tool, dict(args or {}), dict(files or {}), run_id))
        os.makedirs(output_dir, exist_ok=True)
        if tool == "Crown_Seg":
            source = read_polydata(files["meshes"])
            array = numpy_to_vtk(np.full(source.GetNumberOfPoints(), self.label, dtype=np.int32))
            array.SetName("Universal_ID")
            source.GetPointData().AddArray(array)
            write_polydata(source, os.path.join(output_dir, "segmented.vtk"))
        elif tool == "ALI_IOS":
            self.landmarks_called += 1
            put(os.path.join(output_dir, "scan_lm.mrk.json"), json.dumps({"markups": [{
                "coordinateSystem": "LPS", "controlPoints": [
                    {"label": name, "position": [float(i), 0.0, 0.0], "description": ""}
                    for i, name in enumerate(flex_client.MGL_ORDER)]}]}))
        return types.SimpleNamespace(kind="file", path=os.path.join(output_dir, "x_result"), extracted=[])

    def cancel_run(self, run_id):
        self.cancelled = run_id

    def other_attribute(self):
        return "from the real client"


class Case(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        package = os.path.join(self.root, "pkg", "fake_flexreg")
        put(os.path.join(package, "__init__.py"), FAKE_PACKAGE)
        put(os.path.join(package, "layout.py"), FAKE_LAYOUT)
        sys.path.insert(0, os.path.join(self.root, "pkg"))
        self.addCleanup(sys.path.remove, os.path.join(self.root, "pkg"))
        import importlib

        self.engine = importlib.import_module("fake_flexreg")
        self.addCleanup(lambda: [sys.modules.pop(n) for n in list(sys.modules) if n.startswith("fake_flexreg")])
        self.real = FakeClient()
        self.client = flex_client.FlexRegClient(real=self.real, engine=self.engine)
        self.addCleanup(self.client.cache.close)
        self.out = os.path.join(self.root, "out")
        self.leftovers = len(glob.glob(os.path.join(tempfile.gettempdir(), "FlexReg_run_*")))

    def arch(self, name, **kwargs):
        return make_surface(os.path.join(self.root, "in", name), **kwargs)

    def run_it(self, args=None, files=None, **kwargs):
        return self.client.run("FlexReg", args=args or {}, files=files, output_dir=self.out, **kwargs)

    def tools(self):
        return [call[0] for call in self.real.calls]

    def no_scratch_left(self):
        self.assertEqual(len(glob.glob(os.path.join(tempfile.gettempdir(), "FlexReg_run_*"))), self.leftovers)


class SchemaTest(Case):
    def test_the_package_describes_its_own_form(self):
        built = schema.panel_schema(self.engine)
        arguments = built["arguments"]
        self.assertNotIn("output_dir", arguments)
        self.assertEqual(arguments["surfaces"]["type"], "path")
        self.assertTrue(arguments["surfaces"]["required"])
        self.assertEqual(arguments["mode"]["type"], "choice")
        self.assertEqual(arguments["mode"]["choices"],
                         {"Patch": False, "Register": False, "Patch and register": True, "Curve": False})
        self.assertEqual(arguments["mode"]["description"], "What to do, on two lines.")
        self.assertEqual(arguments["anterior_right"]["type"], "vec2")
        self.assertEqual(arguments["anterior_right"]["initial"], [0.5, 0.0])
        self.assertEqual(arguments["anterior_right"]["ui"], "joystick")
        self.assertEqual(arguments["anterior_right"]["y_range"], [-5.0, 5.0])
        self.assertEqual(arguments["anterior_right"]["section"], "Patch")
        self.assertTrue(arguments["patch_index"]["hidden"])
        self.assertEqual(arguments["tooth_anterior_right"]["initial"], 6)
        self.assertEqual(arguments["output_suffix"]["section"], "Options")
        self.assertEqual(built["output_kind"], "files")

    def test_a_package_without_what_the_panel_drives_is_not_usable(self):
        self.assertFalse(schema.is_usable({"arguments": {"surfaces": {}}}))
        self.assertFalse(schema.is_usable(None))

    def test_the_clients_schema_is_used_when_it_has_every_argument(self):
        mine = {"name": "FlexReg", "arguments": {name: {} for name in schema.REQUIRED_ARGUMENTS}}
        self.real.schema = mine
        self.assertIs(self.client.get_tool_schema("FlexReg"), mine)

    def test_without_one_or_with_an_older_one_the_package_describes_the_form(self):
        self.assertIn("anterior_right", self.client.get_tool_schema("FlexReg")["arguments"])
        self.real.schema = {"name": "FlexReg", "arguments": {"surfaces": {}}}
        self.assertIn("patch_index", schema.panel_schema(self.engine)["arguments"])
        self.assertEqual(self.client.get_tool_schema("FlexReg")["arguments"]["mode"]["type"], "choice")


class DelegationTest(Case):
    def test_everything_else_is_the_real_clients(self):
        self.assertEqual(self.client.other_attribute(), "from the real client")
        self.assertTrue(self.client.is_local)
        self.assertTrue(self.client.has_tool("FlexReg"))
        self.assertFalse(self.client.has_tool("Missing"))

    def test_the_real_client_is_read_at_every_use(self):
        replaced = FakeClient()
        replaced.marker = "new"
        flex_client.extension_client = lambda: replaced
        self.addCleanup(delattr, flex_client, "extension_client")
        live = flex_client.FlexRegClient(engine=self.engine)
        self.assertEqual(live.marker, "new")
        replaced.marker = "newer"
        self.assertEqual(live.marker, "newer")

    def test_another_tool_goes_to_the_real_client(self):
        self.client.run("ALI", args={"a": 1}, files={"input": "x"}, output_dir=self.out, run_id="r")
        self.assertEqual(self.tools(), ["ALI"])

    def test_cancel_reaches_the_network_step_under_way(self):
        self.client._subruns["r1"] = "sub"
        self.client.cancel_run("r1")
        self.assertEqual(self.real.cancelled, "sub")
        self.client.cancel_run("other")
        self.assertEqual(self.real.cancelled, "other")


class RunTest(Case):
    def test_an_arch_without_labels_is_segmented_through_the_client_and_flexreg_is_not(self):
        moving, reference = self.arch("T2.vtk"), self.arch("T1.vtk")
        before = {path: open(path, "rb").read() for path in (moving, reference)}
        result = self.run_it({"mode": "Patch and register"}, {"surfaces": moving, "reference": reference})
        self.assertEqual(self.tools(), ["Crown_Seg", "Crown_Seg"])
        self.assertTrue(all(call[1] == {"array_name": "Universal_ID", "numbering": "Universal",
                                        "skip_segmented": False} and list(call[2]) == ["meshes"]
                            for call in self.real.calls))
        self.assertNotIn("FlexReg", self.tools())
        # The user's files are read, never written.
        self.assertEqual(before, {path: open(path, "rb").read() for path in (moving, reference)})
        # What the tool got were the copies, which carry the labels; the reference
        # was patched first because the tool requires it to carry one.
        calls = self.engine.CALLS
        self.assertEqual([c["mode"] for c in calls], ["Patch", "Patch and register"])
        self.assertIn("Universal_ID", calls[1]["arrays"])
        self.assertIn("Butterfly", calls[1]["reference_arrays"])
        self.assertNotEqual(calls[1]["surfaces"], moving)
        self.assertEqual(os.path.basename(calls[1]["surfaces"]), "T2.vtk")
        # Only what the tool wrote is in the output folder, and it is the result.
        self.assertEqual(sorted(os.listdir(self.out)),
                         ["FlexReg_report.json", "T2_Reg.tfm", "T2_Reg.vtk"])
        self.assertEqual(sorted(os.path.basename(p) for p in result.extracted),
                         ["FlexReg_report.json", "T2_Reg.tfm", "T2_Reg.vtk"])
        self.assertTrue(result.path.startswith(self.out))
        self.no_scratch_left()

    def test_an_arch_with_its_labels_calls_nothing(self):
        moving = self.arch("T2.vtk", labelled=8)
        reference = self.arch("T1.vtk", labelled=8, patch=True)
        self.run_it({"mode": "Patch and register"}, {"surfaces": moving, "reference": reference})
        self.assertEqual(self.tools(), [])
        self.assertEqual([c["mode"] for c in self.engine.CALLS], ["Patch and register"])
        # Nothing was changed on it, so the tool reads the user's own files.
        self.assertEqual(self.engine.CALLS[0]["surfaces"], moving)
        self.assertEqual(self.engine.CALLS[0]["reference"], reference)

    def test_the_second_run_does_not_segment_again(self):
        moving, reference = self.arch("T2.vtk"), self.arch("T1.vtk")
        for _ in range(2):
            self.run_it({"mode": "Patch and register"}, {"surfaces": moving, "reference": reference})
        self.assertEqual(self.tools(), ["Crown_Seg", "Crown_Seg"])
        self.assertEqual(len(self.engine.CALLS), 4)

    def test_an_arch_edited_since_is_segmented_again(self):
        moving = self.arch("T2.vtk")
        reference = self.arch("T1.vtk", labelled=8, patch=True)
        self.run_it({"mode": "Patch and register"}, {"surfaces": moving, "reference": reference})
        make_surface(moving, points=80)
        self.run_it({"mode": "Patch and register"}, {"surfaces": moving, "reference": reference})
        self.assertEqual(self.tools(), ["Crown_Seg", "Crown_Seg"])

    def test_the_cache_is_closed_with_the_panel(self):
        moving = self.arch("T2.vtk")
        self.run_it({"mode": "Patch"}, {"surfaces": moving})
        folder = self.client.cache._folder
        self.assertTrue(os.path.isdir(folder))
        self.client.cache.close()
        self.assertFalse(os.path.exists(folder))

    def test_register_alone_builds_nothing_and_calls_nothing(self):
        moving, reference = self.arch("T2.vtk"), self.arch("T1.vtk")
        self.run_it({"mode": "Register"}, {"surfaces": moving, "reference": reference})
        self.assertEqual(self.tools(), [])
        self.assertEqual(self.engine.CALLS[0]["mode"], "Register")

    def test_the_curve_mode_needs_no_labels(self):
        moving = self.arch("T2.vtk")
        self.run_it({"mode": "Curve", "curve": "[[0,0,0]]", "middle_point": "1,2,3", "patch_index": 2},
                    {"surfaces": moving})
        self.assertEqual(self.tools(), [])
        self.assertEqual(self.engine.CALLS[0]["patch_index"], 2)

    def test_the_opposing_arch_is_passed_on_untouched(self):
        moving, reference = self.arch("T2.vtk", labelled=8), self.arch("T1.vtk", labelled=8, patch=True)
        lower = self.arch("lower.vtk")
        self.run_it({"mode": "Patch and register"},
                    {"surfaces": moving, "reference": reference, "also_move": lower})
        self.assertEqual(self.engine.CALLS[0]["also_move"], lower)
        self.assertEqual(self.tools(), [])

    def test_an_stl_is_converted_for_the_run(self):
        sphere = vtk.vtkSphereSource()
        sphere.Update()
        path = os.path.join(self.root, "in", "scan.stl")
        os.makedirs(os.path.dirname(path))
        writer = vtk.vtkSTLWriter()
        writer.SetFileName(path)
        writer.SetInputData(sphere.GetOutput())
        writer.Write()
        self.run_it({"mode": "Curve", "curve": "[[0,0,0]]", "middle_point": "1,2,3"}, {"surfaces": path})
        used = self.engine.CALLS[0]["surfaces"]
        self.assertTrue(used.endswith("scan.vtk"))
        self.assertNotEqual(used, path)

    def test_the_log_never_names_a_file(self):
        moving, reference = self.arch("Doe_Jane.vtk"), self.arch("Doe_ref.vtk")
        with self.assertLogs("FlexRegVisor.client", level="DEBUG") as logs:
            self.run_it({"mode": "Patch and register"}, {"surfaces": moving, "reference": reference})
        self.assertNotIn("Doe", "\n".join(logs.output))


class RefusalTest(Case):
    def test_two_arches_with_the_same_file_name_are_refused_before_anything_runs(self):
        moving = self.arch("T2.vtk")
        twin = self.arch(os.path.join("other", "t2.vtk"))
        reference = self.arch("T1.vtk")
        with self.assertRaisesRegex(ServerToolError, "same file name"):
            self.run_it({"mode": "Patch and register"},
                        {"surfaces": moving, "reference": reference, "also_move": twin})
        self.assertEqual(self.tools(), [])
        self.assertEqual(self.engine.CALLS, [])
        self.assertFalse(os.path.exists(self.out))

    def test_a_folder_is_refused_with_the_reason(self):
        folder = os.path.join(self.root, "in")
        os.makedirs(folder)
        with self.assertRaisesRegex(ServerToolError, "one arch file"):
            self.run_it({"mode": "Patch"}, {"surfaces": folder})
        self.assertEqual(self.engine.CALLS, [])

    def test_registering_without_a_reference_is_refused(self):
        with self.assertRaisesRegex(ServerToolError, "reference"):
            self.run_it({"mode": "Register"}, {"surfaces": self.arch("T2.vtk")})

    def test_the_wrong_arch_is_refused(self):
        lower = self.arch("lower.vtk", labelled=25)
        with self.assertRaisesRegex(ServerToolError, "lower arch but the patch asked for is on the upper"):
            self.run_it({"mode": "Patch"}, {"surfaces": lower})
        self.assertEqual(self.engine.CALLS, [])

    def test_a_cancel_stops_before_the_first_network_step(self):
        stop = threading.Event()
        stop.set()
        with self.assertRaises(RunCancelled):
            self.run_it({"mode": "Patch"}, {"surfaces": self.arch("T2.vtk")}, cancel_event=stop)
        self.assertEqual(self.tools(), [])
        self.assertEqual(self.engine.CALLS, [])
        self.no_scratch_left()

    def test_the_tools_own_refusal_reaches_the_user_as_its_message(self):
        class ToolInputError(Exception):
            pass

        def refuse(**_):
            raise ToolInputError("'output_suffix' must be a name fragment.")

        self.engine.run = refuse
        with self.assertRaisesRegex(ServerToolError, "^'output_suffix' must be a name fragment.$"):
            self.run_it({"mode": "Curve"}, {"surfaces": self.arch("T2.vtk")})
        self.no_scratch_left()


class ProgressTest(Case):
    def test_the_events_move_forward_and_name_no_file(self):
        events = []
        moving, reference = self.arch("Doe_T2.vtk"), self.arch("Doe_T1.vtk")
        self.run_it({"mode": "Patch and register"}, {"surfaces": moving, "reference": reference},
                    event_cb=events.append)
        fractions = [e["fraction"] for e in events]
        self.assertEqual(fractions, sorted(fractions))
        self.assertLess(fractions[-1], 1.0)
        self.assertTrue(all(e["state"] == "running" and e["depth"] == 0 for e in events))
        self.assertTrue(all("Doe" not in e["message"] for e in events))
        self.assertEqual([e["seq"] for e in events], list(range(1, len(events) + 1)))


class MucogingivalTest(Case):
    def setUp(self):
        super().setUp()
        self.bands = []
        self.original = flex_client.add_mgl_patch

        def band(copy, landmarks, up, down):
            self.bands.append((copy, len(landmarks), up, down))
            array = numpy_to_vtk(np.ones(read_polydata(copy).GetNumberOfPoints(), dtype=np.float32))
            array.SetName("Bottom_MGL")
            poly = read_polydata(copy)
            poly.GetPointData().AddArray(array)
            write_polydata(poly, copy)
            return 1

        flex_client.add_mgl_patch = band
        self.addCleanup(setattr, flex_client, "add_mgl_patch", self.original)
        self.real.label = 25  # a lower arch
        original = self.real.run

        def spy(tool, **kwargs):
            if tool == "ALI_IOS":
                self.ali_input_labelled = steps.has_array(kwargs["files"]["input"], "Universal_ID")
            return original(tool, **kwargs)

        self.real.run = spy

    def test_the_landmarks_come_from_ali_and_the_band_is_built_on_a_copy(self):
        moving = self.arch("lower.vtk")
        before = open(moving, "rb").read()
        self.run_it({"mode": "Patch", "patch": "Mucogingival line", "mgl_height_up": 1.5,
                     "mgl_height_down": 3.0}, {"surfaces": moving})
        self.assertEqual(self.tools(), ["Crown_Seg", "ALI_IOS"])
        ali = self.real.calls[1]
        self.assertEqual(ali[1], {"networks": ["Mucogingival"], "landmarks": list(flex_client.MGL_ORDER)})
        self.assertEqual(list(ali[2]), ["input"])
        self.assertTrue(self.ali_input_labelled)
        self.assertEqual(self.bands[0][1:], (13, 1.5, 3.0))
        self.assertEqual(open(moving, "rb").read(), before)
        # The heights are the panel's, not the tool's: they never reach it.
        self.assertNotIn("mgl_height_up", self.engine.CALLS[0])
        self.assertIn("Bottom_MGL", self.engine.CALLS[0]["arrays"])

    def test_the_landmarks_are_kept_for_the_next_run(self):
        moving = self.arch("lower.vtk")
        for _ in range(2):
            self.run_it({"mode": "Patch", "patch": "Mucogingival line"}, {"surfaces": moving})
        self.assertEqual(self.tools(), ["Crown_Seg", "ALI_IOS"])
        self.assertEqual(len(self.bands), 2)

    def test_a_band_already_there_is_kept(self):
        moving = self.arch("lower.vtk", labelled=25)
        steps_array = numpy_to_vtk(np.ones(60, dtype=np.float32))
        steps_array.SetName("Bottom_MGL")
        poly = read_polydata(moving)
        poly.GetPointData().AddArray(steps_array)
        write_polydata(poly, moving)
        self.run_it({"mode": "Patch", "patch": "Mucogingival line"}, {"surfaces": moving})
        self.assertEqual(self.tools(), [])

    def test_missing_landmarks_are_reported_with_the_result(self):
        moving = self.arch("lower.vtk", labelled=25)
        original = self.real.run

        def few(tool, **kwargs):
            result = original(tool, **kwargs)
            if tool == "ALI_IOS":
                path = os.path.join(kwargs["output_dir"], "scan_lm.mrk.json")
                data = json.load(open(path))
                data["markups"][0]["controlPoints"] = data["markups"][0]["controlPoints"][:9]
                json.dump(data, open(path, "w"))
            return result

        self.real.run = few
        result = self.run_it({"mode": "Patch", "patch": "Mucogingival line"}, {"surfaces": moving})
        self.assertEqual(len(result.notes), 1)
        self.assertIn("placed 9 of the 13", result.notes[0])


def corners(ratio=0.5):
    return {name: [ratio, 0.0] for name in ("anterior_right", "anterior_left", "posterior_right", "posterior_left")}


def palate(index=1, ratio=0.5, shift=(0.0, 0.0), **extra):
    return dict({"method": "palate", "patch_index": index, "corners": corners(ratio),
                 "shift": list(shift)}, **extra)


class UpdateTest(Case):
    """One arch at a time: its patch on a working copy, kept for the session."""

    def update(self, role, path, settings, **kwargs):
        return self.client.update(role, path, settings, **kwargs)

    def test_update_segments_builds_the_patch_on_a_copy_and_leaves_the_file_alone(self):
        moving = self.arch("T2.vtk")
        before = open(moving, "rb").read()
        result = self.update("surfaces", moving, palate())
        self.assertEqual(self.tools(), ["Crown_Seg"])
        self.assertEqual([c["mode"] for c in self.engine.CALLS], ["Patch"])
        self.assertIn("Universal_ID", self.engine.CALLS[0]["arrays"])
        self.assertNotEqual(result.path, moving)
        self.assertEqual(os.path.basename(result.path), "T2.vtk")
        self.assertTrue(steps.has_patch(result.path, "Butterfly"))
        self.assertTrue(steps.has_array(result.path, "Universal_ID"))
        self.assertEqual(open(moving, "rb").read(), before)
        self.no_scratch_left()
        self.assertFalse(os.path.exists(self.out))

    def test_the_same_settings_build_nothing_and_new_ones_do_not_segment_again(self):
        moving = self.arch("T2.vtk")
        self.update("surfaces", moving, palate())
        self.update("surfaces", moving, palate())
        self.assertEqual(len(self.engine.CALLS), 1)
        self.assertTrue(self.client.is_current("surfaces", moving, palate()))
        self.assertFalse(self.client.is_current("surfaces", moving, palate(ratio=0.7)))
        self.update("surfaces", moving, palate(ratio=0.7))
        self.assertEqual(len(self.engine.CALLS), 2)
        self.assertEqual(self.tools(), ["Crown_Seg"])

    def test_a_second_patch_is_added_to_the_first(self):
        moving = self.arch("T2.vtk")
        self.update("surfaces", moving, palate(1))
        self.update("surfaces", moving, palate(2, ratio=0.6))
        entry = self.client.cache.patched("surfaces", self.client.cache.key(moving))
        self.assertEqual(sorted(entry["patches"]), ["palate:1", "palate:2"])
        self.assertTrue(self.client.is_current("surfaces", moving, palate(1)))
        self.assertEqual(self.tools(), ["Crown_Seg"])

    def test_a_curve_needs_no_labels(self):
        moving = self.arch("T2.vtk")
        settings = {"method": "curve", "patch_index": 1, "curve": "[[0,0,0]]", "middle_point": "1,2,3"}
        self.update("surfaces", moving, settings)
        self.assertEqual(self.tools(), [])
        self.assertEqual(self.engine.CALLS[0]["mode"], "Curve")
        self.assertEqual(self.engine.CALLS[0]["patch_index"], 1)

    def test_a_scene_model_is_the_same_arch_whatever_file_it_is_exported_to(self):
        first, second = self.arch("a/T2.vtk"), self.arch("b/T2.vtk")
        settings = dict(palate(), identity=["scene", "vtkMRMLModelNode1", 7])
        self.update("surfaces", first, settings)
        self.update("surfaces", second, settings)
        self.assertEqual(self.tools(), ["Crown_Seg"])

    def test_the_wrong_arch_and_a_folder_are_refused_before_the_tool(self):
        lower = self.arch("lower.vtk", labelled=25)
        with self.assertRaisesRegex(ServerToolError, "lower arch but the patch asked for is on the upper"):
            self.update("surfaces", lower, palate())
        with self.assertRaisesRegex(ServerToolError, "one arch file"):
            self.update("surfaces", os.path.dirname(lower), palate())
        self.assertEqual(self.engine.CALLS, [])

    def test_a_cancel_stops_it_and_leaves_no_scratch(self):
        stop = threading.Event()
        stop.set()
        with self.assertRaises(RunCancelled):
            self.update("surfaces", self.arch("T2.vtk"), palate(), cancel_event=stop)
        self.assertEqual(self.tools(), [])
        self.no_scratch_left()

    def test_the_tools_own_refusal_names_the_arch(self):
        class ToolInputError(Exception):
            pass

        def refuse(**_):
            raise ToolInputError("the curve fills 100% of the surface")

        self.engine.run = refuse
        with self.assertRaisesRegex(ServerToolError, "^The moving arch: the curve fills"):
            self.update("surfaces", self.arch("T2.vtk"), {"method": "curve", "patch_index": 1,
                                                          "curve": "[]", "middle_point": "0,0,0"})

    def test_the_log_names_no_file(self):
        moving = self.arch("Doe_Jane.vtk")
        with self.assertLogs("FlexRegVisor.client", level="DEBUG") as logs:
            self.update("surfaces", moving, palate())
        self.assertNotIn("Doe", "\n".join(logs.output))


class RegisterOnPatchesTest(Case):
    def register(self, scans, files, args=None):
        arguments = dict(args or {}, mode="Register", scan_settings=scans)
        return self.client.run("FlexReg", args=arguments, files=files, output_dir=self.out)

    def pair(self):
        return self.arch("T2.vtk"), self.arch("T1.vtk")

    def test_apply_alone_builds_both_patches_then_registers_on_them(self):
        moving, reference = self.pair()
        result = self.register({"surfaces": palate(), "reference": palate(ratio=0.4)},
                               {"surfaces": moving, "reference": reference})
        self.assertEqual([c["mode"] for c in self.engine.CALLS], ["Patch", "Patch", "Register"])
        last = self.engine.CALLS[-1]
        self.assertIn("Butterfly", last["reference_arrays"])
        self.assertIn("Butterfly", last["arrays"])
        self.assertNotIn(last["surfaces"], (moving, reference))
        self.assertEqual(sorted(os.listdir(self.out)), ["FlexReg_report.json", "T2_Reg.tfm", "T2_Reg.vtk"])
        self.assertEqual(sorted(os.path.basename(p) for p in result.extracted),
                         ["FlexReg_report.json", "T2_Reg.tfm", "T2_Reg.vtk"])
        self.assertEqual(self.tools(), ["Crown_Seg", "Crown_Seg"])
        self.assertNotIn("scan_settings", last)
        self.no_scratch_left()

    def test_what_update_built_is_not_built_again(self):
        moving, reference = self.pair()
        self.client.update("surfaces", moving, palate())
        self.client.update("reference", reference, palate())
        built = len(self.engine.CALLS)
        self.register({"surfaces": palate(), "reference": palate()}, {"surfaces": moving, "reference": reference})
        self.assertEqual([c["mode"] for c in self.engine.CALLS[built:]], ["Register"])
        self.assertEqual(self.tools(), ["Crown_Seg", "Crown_Seg"])

    def test_a_patch_gone_stale_is_rebuilt_alone(self):
        moving, reference = self.pair()
        self.client.update("surfaces", moving, palate())
        self.client.update("reference", reference, palate())
        built = len(self.engine.CALLS)
        self.register({"surfaces": palate(ratio=0.8), "reference": palate()},
                      {"surfaces": moving, "reference": reference})
        self.assertEqual([c["mode"] for c in self.engine.CALLS[built:]], ["Patch", "Register"])
        self.assertEqual(self.tools(), ["Crown_Seg", "Crown_Seg"])

    def test_the_opposing_arch_and_the_suffix_go_through(self):
        moving, reference = self.pair()
        lower = self.arch("lower.vtk")
        self.register({"surfaces": palate(), "reference": palate()},
                      {"surfaces": moving, "reference": reference, "also_move": lower},
                      {"output_suffix": "_X", "patch": "Palate (butterfly)"})
        last = self.engine.CALLS[-1]
        self.assertEqual((last["also_move"], last["output_suffix"]), (lower, "_X"))

    def test_same_name_folder_and_missing_output_are_refused_first(self):
        moving, reference = self.pair()
        twin = self.arch(os.path.join("other", "t2.vtk"))
        scans = {"surfaces": palate(), "reference": palate()}
        with self.assertRaisesRegex(ServerToolError, "same file name"):
            self.register(scans, {"surfaces": moving, "reference": reference, "also_move": twin})
        with self.assertRaisesRegex(ServerToolError, "one arch file"):
            self.register(scans, {"surfaces": moving, "reference": os.path.dirname(reference)})
        with self.assertRaisesRegex(ServerToolError, "output folder"):
            self.client.run("FlexReg", args={"mode": "Register", "scan_settings": scans},
                            files={"surfaces": moving, "reference": reference}, output_dir="")
        self.assertEqual((self.engine.CALLS, self.tools()), ([], []))
        self.no_scratch_left()

    def test_progress_moves_forward_and_names_no_file(self):
        events = []
        moving, reference = self.arch("Doe_T2.vtk"), self.arch("Doe_T1.vtk")
        self.client.run("FlexReg", args={"mode": "Register", "scan_settings": {
            "surfaces": palate(), "reference": palate()}}, files={"surfaces": moving, "reference": reference},
                        output_dir=self.out, event_cb=events.append)
        fractions = [e["fraction"] for e in events]
        self.assertEqual(fractions, sorted(fractions))
        self.assertTrue(all("Doe" not in e["message"] for e in events))
        self.assertLess(fractions[-1], 1.0)


class MucogingivalUpdateTest(MucogingivalTest):
    def test_the_band_is_rebuilt_when_its_heights_change_without_new_landmarks(self):
        moving = self.arch("lower.vtk")
        settings = {"method": "mgl", "patch_index": 1, "mgl_up": 1.0, "mgl_down": 1.0}
        self.client.update("surfaces", moving, settings)
        self.client.update("surfaces", moving, dict(settings, mgl_up=2.5))
        self.assertEqual(self.tools(), ["Crown_Seg", "ALI_IOS"])
        self.assertEqual([b[2:] for b in self.bands], [(1.0, 1.0), (2.5, 1.0)])
        self.assertEqual(self.engine.CALLS, [])


class StepsTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def test_the_arch_is_read_off_the_labels(self):
        upper = read_polydata(make_surface(os.path.join(self.root, "u.vtk"), labelled=8))
        lower = read_polydata(make_surface(os.path.join(self.root, "l.vtk"), labelled=25))
        bare = read_polydata(make_surface(os.path.join(self.root, "b.vtk")))
        self.assertEqual(steps.arch_of(upper), "upper")
        self.assertEqual(steps.arch_of(lower), "lower")
        self.assertIsNone(steps.arch_of(bare))
        self.assertEqual(steps.refuse_wrong_arch(upper, False), "")
        self.assertEqual(steps.refuse_wrong_arch(bare, True), "")
        self.assertIn("upper arch but", steps.refuse_wrong_arch(upper, True))

    def test_landmarks_in_lps_are_flipped_to_the_ras_the_surface_is_shown_in(self):
        path = os.path.join(self.root, "lm.json")
        for system, expected in (("LPS", [-1.0, -2.0, 3.0]), ("RAS", [1.0, 2.0, 3.0])):
            with open(path, "w") as handle:
                json.dump({"markups": [{"coordinateSystem": system, "controlPoints": [
                    {"label": name, "position": [1.0, 2.0, 3.0], "description": ""}
                    for name in flex_client.MGL_ORDER]}]}, handle)
            landmarks = steps.read_landmarks(path)
            self.assertEqual(list(landmarks["L0MG"]), expected)

    def test_the_doubtful_landmarks_are_left_out(self):
        path = os.path.join(self.root, "lm.json")
        points = [{"label": name, "position": [float(i), 0.0, 0.0], "description": "confidence 0.95"}
                  for i, name in enumerate(flex_client.MGL_ORDER)]
        points[0]["description"] = "forced out of the top pixels"
        with open(path, "w") as handle:
            json.dump({"markups": [{"coordinateSystem": "LPS", "controlPoints": points}]}, handle)
        self.assertNotIn(flex_client.MGL_ORDER[0], steps.read_landmarks(path))

    def test_a_copy_keeps_the_name_and_converts_an_stl(self):
        source = make_surface(os.path.join(self.root, "in", "scan.vtk"))
        copy = steps.writable_copy(source, os.path.join(self.root, "work"))
        self.assertEqual(os.path.basename(copy), "scan.vtk")
        self.assertNotEqual(copy, source)

    def test_a_patch_that_marks_nothing_is_not_a_patch(self):
        path = make_surface(os.path.join(self.root, "p.vtk"), patch=True)
        self.assertTrue(steps.has_patch(path, "Butterfly"))
        poly = read_polydata(path)
        poly.GetPointData().GetArray("Butterfly").Fill(0)
        write_polydata(poly, path)
        self.assertFalse(steps.has_patch(path, "Butterfly"))
        self.assertFalse(steps.has_patch(path, "Bottom_MGL"))

    def test_the_produced_files_are_found_in_any_depth(self):
        put(os.path.join(self.root, "a", "b", "x.vtk"), "")
        put(os.path.join(self.root, "a", "run_report.json"), "{}")
        put(os.path.join(self.root, "a", "lm.json"), "{}")
        self.assertEqual(len(steps.produced_surfaces(self.root)), 1)
        self.assertEqual([os.path.basename(p) for p in steps.produced_landmarks(self.root)], ["lm.json"])


if __name__ == "__main__":
    unittest.main()
