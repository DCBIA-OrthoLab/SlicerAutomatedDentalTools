# Closing AMASSS removes its own temporary folder and no other.
#
# `AMASSSWidget.cleanup` ran `shutil.rmtree(os.path.join("..", "temp"))`: a
# path relative to whatever the working directory was when Slicer closed, not
# the folder AMASSS works in (`<Documents>/<app>_temp_AMASSS`). Any folder
# named `temp` beside the working directory went with it, whoever it was to.
#
# Slicer and Qt are stood in for: what is pinned is which folders are left on
# disk once the widget is closed, and that a running CLI is cancelled before
# the folder it works in is removed.
import contextlib
import importlib.util
import os
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

_ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                      "..", "..", ".."))
if os.path.join(_ROOT, "ADT") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "ADT"))


@contextlib.contextmanager
def _stand_ins(modules):
    """Put `modules` in sys.modules, then put back those names and no other."""
    absent = object()
    before = {name: sys.modules.get(name, absent) for name in modules}
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name, module in before.items():
            if module is absent:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _load_module():
    scripted = types.ModuleType("slicer.ScriptedLoadableModule")
    for suffix in ("", "Widget", "Logic", "Test"):
        name = "ScriptedLoadableModule" + suffix
        setattr(scripted, name, type(name, (), {}))
    util = types.ModuleType("slicer.util")
    util.VTKObservationMixin = type("VTKObservationMixin", (), {})
    util.pip_install = mock.MagicMock()
    slicer = mock.MagicMock()
    slicer.ScriptedLoadableModule = scripted
    slicer.util = util
    with _stand_ins({"slicer": slicer, "slicer.ScriptedLoadableModule": scripted,
                     "slicer.util": util, "qt": mock.MagicMock(),
                     "vtk": mock.MagicMock()}):
        spec = importlib.util.spec_from_file_location(
            "amasss_close", os.path.join(_ROOT, "AMASSS", "AMASSS.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class _CliNode:
    """Records the moment it is cancelled, and what was on disk then."""

    Running = 2

    def __init__(self, watched):
        self.watched = watched
        self.folder_there_when_cancelled = None

    def GetStatus(self):
        return self.Running

    def Cancel(self):
        self.folder_there_when_cancelled = os.path.isdir(self.watched)


class CloseTest(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.cleanup = staticmethod(_load_module().AMASSSWidget.cleanup)

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="amasss_close_")
        self.addCleanup(shutil.rmtree, self.root, True)
        self.work = os.path.join(self.root, "work")
        self.foreign = os.path.join(self.root, "temp")
        self.own = os.path.join(self.root, "Documents", "Slicer_temp_AMASSS")
        for folder in (self.work, self.foreign, self.own):
            os.makedirs(folder)
            with open(os.path.join(folder, "kept.txt"), "w") as handle:
                handle.write("x")
        here = os.getcwd()
        os.chdir(self.work)
        self.addCleanup(os.chdir, here)

    def widget(self, temp_dir=None, cli_node=None):
        return types.SimpleNamespace(
            logic=types.SimpleNamespace(cliNode=cli_node),
            removeObservers=lambda: None,
            temp_dir=temp_dir,
        )

    def test_a_temp_folder_beside_the_working_directory_survives(self):
        self.cleanup(self.widget(temp_dir=self.own))  # removed ../temp
        self.assertTrue(os.path.isfile(os.path.join(self.foreign, "kept.txt")))

    def test_the_module_own_temp_folder_is_removed(self):
        self.cleanup(self.widget(temp_dir=self.own))
        self.assertFalse(os.path.exists(self.own))

    def test_without_a_run_nothing_is_removed(self):
        self.cleanup(self.widget(temp_dir=None))
        for folder in (self.work, self.foreign, self.own):
            self.assertTrue(os.path.isfile(os.path.join(folder, "kept.txt")), folder)

    def test_a_running_cli_is_cancelled_before_its_folder_goes(self):
        node = _CliNode(self.own)
        self.cleanup(self.widget(temp_dir=self.own, cli_node=node))
        self.assertTrue(node.folder_there_when_cancelled)
        self.assertFalse(os.path.exists(self.own))


if __name__ == "__main__":
    unittest.main()
