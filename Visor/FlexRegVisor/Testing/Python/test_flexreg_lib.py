"""FlexRegVisor's library, without Slicer: loading the FlexReg code, reading a
run's report, and adding the segmentation labels to a scan.

    python3 -m unittest test_flexreg_lib

Needs numpy and vtk for the last group (Slicer's PythonSlicer has both); that
group is skipped where they are missing.
"""

import json
import os
import shutil
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, MODULE)

from FlexRegLib import engine, loading, results  # noqa: E402

try:
    import vtk
    from FlexRegLib import surfaces
except ImportError:  # pragma: no cover -- a Python without numpy and vtk
    surfaces = None


def put(path, text=""):
    with open(path, "w") as handle:
        handle.write(text)


def get(path, mode="r"):
    with open(path, mode) as handle:
        return handle.read()


def make_package(root, body="def run(patch_index=1):\n    return 1\n"):
    package = os.path.join(root, "sadt_flexreg")
    os.makedirs(package)
    with open(os.path.join(package, "__init__.py"), "w") as handle:
        handle.write(body)
    return root


class TempCase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.addCleanup(self.forget)
        self.forget()

    @staticmethod
    def forget():
        for name in [n for n in sys.modules if n == "sadt_flexreg" or n.startswith("sadt_flexreg.")]:
            del sys.modules[name]


class LoadingTest(TempCase):
    def folder(self, name, **kwargs):
        return make_package(os.path.join(self.root, name), **kwargs)

    def test_a_package_is_imported_from_its_folder(self):
        module = loading.import_engine(self.folder("a"), None, "update it")
        self.assertTrue(module.__file__.startswith(os.path.join(self.root, "a")))

    def test_another_extensions_version_is_refused_not_replaced(self):
        first = loading.import_engine(self.folder("a"), None, "update it")
        with self.assertRaisesRegex(loading.EngineUnavailable, "same tools version"):
            loading.import_engine(self.folder("b"), None, "update it")
        self.assertIs(sys.modules["sadt_flexreg"], first)

    def test_the_same_folder_loaded_by_the_other_extension_is_reused(self):
        folder = self.folder("a")
        first = loading.import_engine(folder, None, "update it")
        self.assertIs(loading.import_engine(folder, None, "update it"), first)

    def test_an_extension_may_replace_its_own_earlier_folder(self):
        folder_a = self.folder("a")
        loading.import_engine(folder_a, None, "update it")
        module = loading.import_engine(self.folder("b"), folder_a, "update it")
        self.assertTrue(module.__file__.startswith(os.path.join(self.root, "b")))

    def test_a_package_that_does_not_import_is_unavailable(self):
        folder = self.folder("a", body="import not_a_real_module_xyz\n")
        with self.assertRaisesRegex(loading.EngineUnavailable, "cannot run in Slicer"):
            loading.import_engine(folder, None, "update it")

    def test_a_package_without_patch_index_is_unavailable(self):
        folder = self.folder("a", body="def run(surfaces):\n    pass\n")
        with self.assertRaisesRegex(loading.EngineUnavailable, "predates this panel"):
            loading.import_engine(folder, None, "update it")


class EngineSourceTest(unittest.TestCase):
    """Whatever goes wrong fetching the code reaches the panel as EngineUnavailable."""

    def setUp(self):
        self.saved = sys.modules.get("SADTCoreLib")
        self.releases = types.ModuleType("SADTCoreLib.releases")
        self.tools_store = types.ModuleType("SADTCoreLib.tools_store")
        self.tools_store._source_tool_dir = lambda source, tool: None
        core = types.ModuleType("SADTCoreLib")
        core.releases, core.tools_store = self.releases, self.tools_store
        core.tool_store = lambda: types.SimpleNamespace(
            source="/nowhere", from_release=True, root="/root", version="1")
        sys.modules["SADTCoreLib"] = core
        sys.modules["SADTCoreLib.releases"] = self.releases
        sys.modules["SADTCoreLib.tools_store"] = self.tools_store

    def tearDown(self):
        for name in ("SADTCoreLib", "SADTCoreLib.releases", "SADTCoreLib.tools_store"):
            sys.modules.pop(name, None)
        if self.saved is not None:
            sys.modules["SADTCoreLib"] = self.saved

    def test_a_failed_release_download_is_an_engine_error(self):
        class ReleaseError(RuntimeError):
            pass

        def fetch(root, version):
            raise ReleaseError("offline")

        self.releases.fetch_source = fetch
        with self.assertRaisesRegex(engine.EngineUnavailable, "offline"):
            engine.flexreg_source()

    def test_an_os_error_while_unpacking_is_an_engine_error(self):
        def fetch(root, version):
            raise OSError("disk full")

        self.releases.fetch_source = fetch
        with self.assertRaisesRegex(engine.EngineUnavailable, "disk full"):
            engine.flexreg_source()

    def plan(self, source):
        return {"source": source, "from_release": False, "root": "/root", "version": "1"}

    def test_the_plan_is_all_a_worker_needs_and_no_qt_state_is_read_again(self):
        def forbidden():
            raise AssertionError("tool_store() read off the main thread")

        sys.modules["SADTCoreLib"].tool_store = forbidden
        self.tools_store._source_tool_dir = lambda source, tool: os.path.join(source, "tools", tool)
        self.assertEqual(engine.flexreg_source(self.plan("/src")),
                         os.path.join("/src", "tools", "FlexReg", "src"))

    def test_the_plan_is_made_from_the_store(self):
        self.assertEqual(engine.plan_source(), {"source": "/nowhere", "from_release": True,
                                                "root": "/root", "version": "1"})

    def test_a_store_that_cannot_be_read_is_an_engine_error(self):
        def broken():
            raise RuntimeError("no settings")

        sys.modules["SADTCoreLib"].tool_store = broken
        with self.assertRaisesRegex(engine.EngineUnavailable, "no settings"):
            engine.plan_source()

    def test_a_module_the_other_extension_replaced_is_not_served_from_the_cache(self):
        base = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, base, ignore_errors=True)
        make_package(os.path.join(base, "tools", "FlexReg", "src"))
        self.tools_store._source_tool_dir = lambda source, tool: os.path.join(source, "tools", tool)
        engine._ENGINE.update(module=None, folder=None)
        self.addCleanup(engine._ENGINE.update, module=None, folder=None)
        self.addCleanup(TempCase.forget)
        TempCase.forget()
        plan = self.plan(base)
        first = engine.flexreg_engine(plan)
        self.assertIs(engine.flexreg_engine(plan), first)
        other = types.ModuleType("sadt_flexreg")
        other.__file__ = os.path.join(tempfile.gettempdir(), "other", "sadt_flexreg", "__init__.py")
        sys.modules["sadt_flexreg"] = other
        self.assertFalse(engine.engine_loaded())
        with self.assertRaisesRegex(engine.EngineUnavailable, "same tools version"):
            engine.flexreg_engine(plan)

    def test_tools_without_flexreg_are_an_engine_error(self):
        self.releases.fetch_source = lambda root, version: "/fetched"
        with self.assertRaisesRegex(engine.EngineUnavailable, "not found"):
            engine.flexreg_source()


class ResultsTest(TempCase):
    def test_the_arches_names_that_collide(self):
        self.assertTrue(results.same_file_name("/a/Lower.vtk", "/b/lower.VTK"))
        self.assertFalse(results.same_file_name("/a/lower.vtk", "/a/upper.vtk"))
        self.assertTrue(results.same_file_name("/a/lower.vtk", "/a/lower.stl"))

    def test_the_log_gets_keys_and_numbers_never_paths(self):
        logged = results.loggable({
            "surfaces": "/data/Patient Doe/scan.vtk", "reference": "/data/Doe/ref.vtk",
            "also_move": "/data/Doe/lower.vtk", "mode": "Register", "patch": "Palate (butterfly)",
            "patch_index": 2, "shift": [0.5, 1], "curve": "[[0,0,0]]", "output_suffix": "_Doe"})
        self.assertNotIn("Doe", json.dumps(logged))
        self.assertNotIn("curve", logged)
        self.assertEqual(logged["patch_index"], 2)
        self.assertEqual(logged["mode"], "Register")
        self.assertIn("surfaces", logged)


@unittest.skipIf(surfaces is None, "numpy and vtk are needed")
class PointArrayTest(TempCase):
    def write(self, name, points, array=None):
        poly = vtk.vtkPolyData()
        vpoints = vtk.vtkPoints()
        for point in points:
            vpoints.InsertNextPoint(*point)
        poly.SetPoints(vpoints)
        if array is not None:
            labels = vtk.vtkIntArray()
            labels.SetName(array)
            for value in range(len(points)):
                labels.InsertNextValue(value + 1)
            poly.GetPointData().AddArray(labels)
        path = os.path.join(self.root, name)
        writer = vtk.vtkPolyDataWriter()
        writer.SetFileName(path)
        writer.SetInputData(poly)
        writer.Write()
        return path

    POINTS = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]

    def test_the_labels_are_added_on_the_same_points(self):
        segmented = self.write("seg.vtk", self.POINTS, "Universal_ID")
        scan = self.write("scan.vtk", self.POINTS)
        surfaces.add_point_array(segmented, scan, "Universal_ID")
        array = surfaces.read_polydata(scan).GetPointData().GetArray("Universal_ID")
        self.assertEqual([array.GetValue(i) for i in range(3)], [1, 2, 3])

    def test_other_points_are_refused_and_the_scan_is_untouched(self):
        segmented = self.write("seg.vtk", [(0, 0, 0), (1, 0, 0), (0, 5, 0)], "Universal_ID")
        scan = self.write("scan.vtk", self.POINTS)
        before = get(scan, "rb")
        with self.assertRaisesRegex(ValueError, "not the scan's"):
            surfaces.add_point_array(segmented, scan, "Universal_ID")
        self.assertEqual(get(scan, "rb"), before)

    def test_another_number_of_points_is_refused(self):
        segmented = self.write("seg.vtk", self.POINTS[:2], "Universal_ID")
        scan = self.write("scan.vtk", self.POINTS)
        with self.assertRaisesRegex(ValueError, "cannot be matched"):
            surfaces.add_point_array(segmented, scan, "Universal_ID")

    def test_a_segmentation_without_the_array_is_refused(self):
        segmented = self.write("seg.vtk", self.POINTS)
        scan = self.write("scan.vtk", self.POINTS)
        with self.assertRaisesRegex(ValueError, "no 'Universal_ID' array"):
            surfaces.add_point_array(segmented, scan, "Universal_ID")


if __name__ == "__main__":
    unittest.main()
