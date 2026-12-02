"""
FlexReg (VISOR local): build a registration patch on two intraoral arches, and
register one onto the other on it.

The panel is the classic FlexReg module's, and works the same way: the arch
selector, the fixed and the moving scan each in its own 3D view, the four corner
pads and the shift pad with the outline they draw live, the patch drawn as a
curve, the mucogingival band of the lower arch, Update, Delete, See and Apply.
What changed is what runs behind it, and it is the same whether the tools run
on this computer or on a server:

* the butterfly patch, the curve patch and the registration run in Slicer,
  through the FlexReg tool's own code (`sadt_flexreg`, imported from the
  tools' sources). They are numpy and vtk, about a second on an arch; sent to
  a server, each Update would upload the scan and download the whole mesh
  back for one 0/1 array, ten times the computation;
* the tooth labels of a scan that has none: the `Crown_Seg` tool;
* the mucogingival landmarks of the Compute button: the `ALI_IOS` tool.

Those two are networks, need torch, and run once per scan, through the
extension's client: on this computer or on the server it is set to.

The live preview, the mucogingival band and the deletion of a patch stay in
Slicer, as they did in the classic module.

Authors (classic module): Raphael Barret, Alexandre Buisson, Jules Grivot
Pelisson, Lucie Dole.
"""

import json
from pathlib import Path
import logging
import os
import re
import shutil
import tempfile
import threading
import time
from functools import partial

import qt
from qt import (
    QGridLayout,
    QHBoxLayout,
    QVBoxLayout,
    QCheckBox,
    QLabel,
    QLineEdit,
    QStackedWidget,
    QComboBox,
    QPushButton,
    QSlider,
    QFileDialog,
    QSpinBox,
    QWidget,
    QTimer,
    QDialog,
    QSizePolicy,
    QSpacerItem,
    Qt,
    QStandardPaths
)

import slicer
from slicer.i18n import tr as _
from slicer.ScriptedLoadableModule import ScriptedLoadableModule

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk

from SADTCoreLib.base_widget import ServerToolWidgetBase
from SADTCoreLib.mode_switch import legacy_icon

from FlexRegLib.engine import EngineUnavailable, engine_loaded, flexreg_engine, plan_source
from FlexRegLib.results import ReportError, keep_outputs, loggable, read_outputs, same_file_name
from FlexRegLib.surfaces import SEGMENTATION_ARRAY, add_point_array
from FlexRegLib.util import ToothNoExist, NoSegmentationSurf
from FlexRegLib.orientation import orientation_f
from FlexRegLib.butterfly_preview import ButterflyPreview, ADJUST_SIGN
from FlexRegLib.mgl_patch import (
    MGLPatchBuilder, MGL_ARRAY_NAME, MGL_PREVIEW_ARRAY_NAME, MGL_ORDER,
    DEFAULT_HEIGHT, MIN_HEIGHT, MAX_HEIGHT, ReadLandmarks, WriteLandmarks,
    DoubtfulLandmarks,
)

logger = logging.getLogger("FlexRegVisor")

# The SADT-VISOR tools this panel runs.
TOOL = "FlexReg"
SEGMENTATION_TOOL = "Crown_Seg"
LANDMARK_TOOL = "ALI_IOS"

# The installed test files: DATA/FlexReg/testfiles/TestFiles/T<n>_test_file.vtk.
TEST_FILES = "TestFiles"

# The folder, under the Slicer downloads, where the test set is copied to be
# worked on, and the one the button offers as output when the output is empty.
TEST_FILES_DIRECTORY = "FlexReg_TestFiles"
TEST_OUTPUT_DIRECTORY = "FlexReg_TestFiles_output"

# The patch the registration is computed on, as the FlexReg tool names it.
PATCH_PALATE = "Palate (butterfly)"
PATCH_MGL = "Mucogingival line"

# What the FlexReg tool appends when no suffix is given.
DEFAULT_SUFFIX = "_Reg"

# Travel of the joystick pads along the antero-posterior axis, in mm. Typing a
# larger value in the line edit still works, the knob just saturates.
ADJUST_RANGE = 5.0

# Travel of the translation pad, in mm, on both axes. It moves the four
# centroids together, so it is a rigid shift of the whole patch.
SHIFT_RANGE = 15.0

# Travel of the MGL joystick, in mm on both axes. It moves the checked
# landmarks off the line ALI drew, sideways towards the cheek or the tongue and
# up or down towards the crown or the vestibule.
MGL_OFFSET_RANGE = 6.0

# Side of the joystick pads, in pixels. The whole 0-1 ratio range is spread
# across the pad, so this is what sets how much a single pixel of mouse travel
# is worth : roughly 0.016 of ratio at 96 px, 0.009 at 128, 0.006 at 192.
# Ctrl while dragging is the finer tool -- it divides the sensitivity by five
# without costing a pixel.
PAD_SIZE = 128

# The translation pad drives one patch instead of one corner, and sits on a row
# of its own, so it does not need to be as large.
SHIFT_PAD_SIZE = 128


def format_elapsed(seconds):
    """Seconds as HH:MM:SS."""
    seconds = int(max(seconds, 0))
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


# --------------------------------------------------------------------------
# Running the SADT-VISOR tools
# --------------------------------------------------------------------------


def tool_client():
    """The extension's client of the moment (it changes when the tools move)."""
    from SADTCoreLib import get_client

    return get_client()


def ensureTools(*tools):
    """Whether every tool an action runs can run.

    FlexReg runs in Slicer, so it only needs its code (flexreg_engine). The
    others are offered for installation when the tools run here, and the
    action is pressed again once they are there: an install takes minutes and
    the panel must not wait on it. A server says itself what it lacks.
    """
    if TOOL in tools:
        if load_engine() is None:
            return False
        tools = tuple(tool for tool in tools if tool != TOOL)
    client = tool_client()
    if not hasattr(client, "has_tool"):
        return True
    missing = [tool for tool in tools if not client.has_tool(tool)]
    if not missing:
        return True
    from SADTCoreLib import tools_ui

    for tool in missing:
        tools_ui.confirm_and_install(slicer.util.mainWindow(), tool)
    return False


# One tool run at a time from this panel: a second Update pressed while the
# first one writes into the same scan would race it on the file.
_RUNNING = {"tool": None}


def is_running():
    """Whether a tool run (or the FlexReg code's first download) is under way."""
    return _RUNNING["tool"] is not None


def warn_running():
    qt.QMessageBox.warning(
        slicer.util.mainWindow(), "FlexReg",
        f"{_RUNNING['tool']} is still running. Wait for it to finish.")


def busy():
    """True, after saying so, while a run is under way.

    A run pumps the event loop, so every button stays live: whatever writes the
    scan file or reloads the scan (delete a patch, apply the MG patch, view,
    change the scan or the arch) would race the run, which reads the scan and
    then writes its own copy over it.
    """
    if is_running():
        warn_running()
        return True
    return False


def wait_for(thread, start, label=None, message="", status=None):
    """Pump the event loop until `thread` is over, showing the elapsed time.

    `status` is a dict whose "text", when set, replaces `message` (the worker
    says what it is doing: a download is not a computation). It also goes to
    Slicer's status bar, for the callers that have no label.
    """
    shown = 0.0
    while thread.is_alive():
        slicer.app.processEvents()
        time.sleep(0.02)
        elapsed = time.time() - start
        if elapsed - shown >= 0.3:
            shown = elapsed
            text = (status or {}).get("text") or message
            if label is not None:
                label.setVisible(True)
                label.setText(f"{text}, time : {elapsed:.1f}s")
            elif text:
                slicer.util.showStatusMessage(f"{text}, time : {elapsed:.1f}s")
    thread.join()
    if label is None and status:
        slicer.util.showStatusMessage("")


def load_engine(label=None):
    """FlexReg's code, imported into Slicer: the module, or None once the user was told why.

    The first use downloads it (a Remote install, or tools not yet fetched):
    up to a minute, so it runs on a worker thread while the event loop is
    pumped, like a run, and the run guard is held meanwhile.
    """
    if is_running():
        warn_running()
        return None
    outcome = {}
    status = {"text": "" if engine_loaded() else "Downloading FlexReg code (first use only)"}
    try:
        # Qt state (Slicer's settings, its cache path) is read here, on the
        # main thread: the worker only gets plain paths.
        plan = plan_source()
    except EngineUnavailable as error:
        qt.QMessageBox.warning(slicer.util.mainWindow(), "FlexReg", str(error))
        return None

    def target():
        try:
            outcome["engine"] = flexreg_engine(plan)
        except Exception as error:  # noqa: BLE001 -- reported on the main thread
            outcome["error"] = error

    _RUNNING["tool"] = "FlexReg code download"
    try:
        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        wait_for(thread, time.time(), label, "", status)
    finally:
        _RUNNING["tool"] = None
    error = outcome.get("error")
    if error is not None:
        logger.error("FlexReg code unavailable: %s", error)
        qt.QMessageBox.warning(slicer.util.mainWindow(), "FlexReg", str(error))
        return None
    return outcome["engine"]


def run_tool(tool, args, output_dir, label=None, message="", files=None):
    """Run `tool` and wait for it, keeping Slicer responsive.

    FlexReg runs in this process, through its own code (flexreg_engine).
    Crown_Seg and ALI_IOS go through the extension's client, here or on a
    server: `files` are the arguments that are files, uploaded to a server
    (a local client reads them in place), and a result that comes back as an
    archive is unpacked into `output_dir`, so the caller finds the same files
    in both modes.

    The run happens on a worker thread while this loop pumps the event loop,
    the way the classic module waited for its conda commands: what follows a
    run in this panel reads the files it wrote, so the caller needs it over.
    `time.sleep` hands the interpreter to the worker between two passes (see
    SADTCoreLib.worker for why a worker thread barely runs otherwise).

    Returns `(ok, elapsed seconds)`. A failure is shown to the user here.
    """
    if is_running():
        warn_running()
        return False, 0.0

    outcome = {}
    status = {"text": ""}
    if tool == TOOL:
        try:
            plan = plan_source()  # Qt state, read on the main thread
        except EngineUnavailable as error:
            qt.QMessageBox.warning(slicer.util.mainWindow(), "FlexReg", str(error))
            return False, 0.0

        def target():
            try:
                # Here, off the main thread: the first call may download the code.
                if not engine_loaded():
                    status["text"] = "Downloading FlexReg code (first use only)"
                engine = flexreg_engine(plan)
                status["text"] = ""
                outcome["result"] = engine.run(**dict(args, **(files or {})), output_dir=output_dir)
            except Exception as error:  # noqa: BLE001 -- reported on the main thread
                outcome["error"] = error
    else:
        client = tool_client()

        def target():
            try:
                result = client.run(tool, args=args, files=files, output_dir=output_dir)
                path = getattr(result, "path", None)
                if (getattr(result, "extracted", None) is None and path
                        and os.path.isfile(path)):
                    from SADTCoreLib import slicer_io

                    if slicer_io.is_extractable_archive(path):
                        slicer_io.unzip_folder(path, output_dir)
                        os.remove(path)
                outcome["result"] = result
            except Exception as error:  # noqa: BLE001 -- reported on the main thread
                outcome["error"] = error

    _RUNNING["tool"] = tool
    start = time.time()
    # Keys and numbers only: the paths name patients, and the log is kept.
    logger.info("Running %s with %s", tool, loggable(args))
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    try:
        wait_for(thread, start, label, message, status)
    finally:
        _RUNNING["tool"] = None

    elapsed = time.time() - start
    error = outcome.get("error")
    if error is not None:
        # The type only: a tool's message may name the patient's file.
        logger.error("%s failed after %.1fs (%s)", tool, elapsed, type(error).__name__)
        if label is not None:
            label.setVisible(True)
            label.setText(f"{tool} failed, time : {elapsed:.1f}s")
        # The code itself missing already says everything: no "failed" around it.
        qt.QMessageBox.warning(slicer.util.mainWindow(), "FlexReg",
                               str(error) if isinstance(error, EngineUnavailable)
                               else f"{tool} failed:\n\n{error}")
        return False, elapsed
    logger.info("%s done in %.1fs", tool, elapsed)
    return True, elapsed


def fetch_test_files(dataset, label=None):
    """Put the FlexReg test set (`TestFiles/`) into `dataset`.

    From the tools installed here when they are, copied file by file; from the
    client otherwise, which serves the folder as a .zip: a local client builds
    it from DATA, a server sends it. Downloaded on a worker thread, as a tool
    run is: on a server the set is about 20 MB.
    """
    client = tool_client()
    os.makedirs(dataset, exist_ok=True)
    installed = None
    if hasattr(client, "local_testfile_path"):
        installed = client.local_testfile_path(TOOL, TEST_FILES)
    if installed and os.path.isdir(installed):
        for entry in os.listdir(installed):
            source = os.path.join(installed, entry)
            if os.path.isfile(source) and not os.path.exists(os.path.join(dataset, entry)):
                shutil.copyfile(source, os.path.join(dataset, entry))
        return

    archive = os.path.join(os.path.dirname(dataset), TEST_FILES + ".zip")
    outcome = {}

    def target():
        try:
            client.download_testfile(TOOL, TEST_FILES, archive)
        except Exception as error:  # noqa: BLE001 -- raised on the main thread
            outcome["error"] = error

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    start = time.time()
    while thread.is_alive():
        slicer.app.processEvents()
        time.sleep(0.02)
        if label is not None:
            label.setVisible(True)
            label.setText(f"Downloading the test files, time : {time.time() - start:.1f}s")
    if "error" in outcome:
        raise outcome["error"]
    from SADTCoreLib import slicer_io

    try:
        extracted = slicer_io.unzip_folder(archive, dataset)
    finally:
        if os.path.exists(archive):
            os.remove(archive)
    # A server may keep the folder's own name inside the archive.
    for path in extracted or []:
        if os.path.isfile(path) and os.path.dirname(path) != dataset:
            target_path = os.path.join(dataset, os.path.basename(path))
            if not os.path.exists(target_path):
                shutil.move(path, target_path)
    if label is not None:
        label.setText("Test files downloaded")


def produced_surfaces(folder):
    """The surfaces a tool wrote into `folder`, sorted."""
    found = []
    for root, _dirs, files in os.walk(folder):
        for name in files:
            if name.lower().endswith((".vtk", ".vtp", ".stl")):
                found.append(os.path.join(root, name))
    return sorted(found)


def delete_patch_in_file(path, index):
    """Remove `Butterfly<index>` from the scan file and renumber the ones after it.

    The classic module's `delete` CLI type, done here as it was there: array
    bookkeeping, then `Butterfly` rebuilt as the union of what is left, which
    is what the registration reads.
    """
    reader = vtk.vtkPolyDataReader()
    reader.SetFileName(path)
    reader.Update()
    polydata = reader.GetOutput()
    point_data = polydata.GetPointData()

    current = index + 1
    while point_data.HasArray(f"Butterfly{current}"):
        array = point_data.GetArray(f"Butterfly{current}")
        array.SetName(f"Butterfly{current - 1}")
        point_data.AddArray(array)
        current += 1
    point_data.RemoveArray(f"Butterfly{current - 1}")

    merged = np.zeros(polydata.GetNumberOfPoints(), dtype=np.float32)
    patch = 1
    while point_data.HasArray(f"Butterfly{patch}"):
        merged = np.logical_or(merged, vtk_to_numpy(point_data.GetArray(f"Butterfly{patch}"))).astype(np.float32)
        patch += 1
    union = numpy_to_vtk(merged, deep=True)
    union.SetName("Butterfly")
    point_data.AddArray(union)

    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(path)
    writer.SetInputData(polydata)
    writer.Write()


#
# FlexRegVisor
#


class FlexRegVisor(ScriptedLoadableModule):
    """Uses ScriptedLoadableModule base class, available at:
    https://github.com/Slicer/Slicer/blob/main/Base/Python/slicer/ScriptedLoadableModule.py
    """

    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = _("FlexReg (VISOR local)")
        self.parent.categories = ["Automated Dental Tools.VISOR local"]
        self.parent.icon = legacy_icon(__file__, "FlexReg.png")
        self.parent.dependencies = ["SADTCore"]
        self.parent.contributors = ["Raphael Barret (UoM), Alexandre Buisson (UoM), Jules Grivot Pelisson (UoM), Lucie Dole (UoNC)"]
        self.parent.helpText = _(
            "Build a registration patch on two intraoral arches and register one "
            "onto the other on it. The panel is the classic FlexReg one. The patch, "
            "the curve and the registration run in Slicer with the FlexReg tool's "
            "code; the segmentation (Crown_Seg) and the landmarks (ALI_IOS) run in "
            "the SADT-VISOR tools, on this computer or on a server. "
            'See more information in <a href="https://github.com/DCBIA-OrthoLab/'
            'SlicerAutomatedDentalTools#FlexReg">module documentation</a>.'
        )


#
# FlexRegVisorWidget
#


class FlexRegVisorWidget(ServerToolWidgetBase):
    """The classic FlexReg panel, on the shared base of the tool panels.

    The base gives it what every such panel has: the connection to the tools,
    here or on a server. Its own Apply and result options are hidden: this
    panel has the classic See and Apply, and writes its results where the
    classic one did.
    """

    TOOL_NAME = "FlexReg"
    AUTO_UI = False

    def __init__(self, parent=None):
        super().__init__(parent)
        self.reg = Reg()  # Creation of an object reg for the registration
        self.number_widget_scan = 0
        self.list_widget_scan = []
        self.ui = None
        self.flexRegWidget = None

    def buildCustomUI(self, layout):
        """The classic panel, or the install card while FlexReg is missing.

        Called again by the base after an install, so everything is built anew.
        """
        self.reg = Reg()
        self.number_widget_scan = 0
        self.list_widget_scan = []

        # No install card: FlexReg runs in Slicer from the tool's own code
        # (flexreg_engine), here and with a server alike. Only the segmentation
        # and the MG landmarks need a tool, and ask for it when pressed.
        self._notInstalled = False

        # Load widget from .ui file (created by Qt Designer).
        ui_widget = slicer.util.loadUI(self.resourcePath('UI/FlexRegVisor.ui'))
        layout.addWidget(ui_widget)
        self.flexRegWidget = ui_widget
        self.ui = slicer.util.childWidgetVariables(ui_widget)
        self._hideBaseRunControls()
        ui_widget.setMRMLScene(slicer.mrmlScene)

        self.ui.spinBoxnumberscan.valueChanged.connect(self.manageNumberWidgetScan)
        self.ui.spinBoxnumberscan.setVisible(False)
        self.ui.label.setVisible(False)

        # One arch for the whole registration : both scans are the same jaw,
        # so the choice is made once here instead of once per scan.
        row_arch = QHBoxLayout()
        row_arch.addWidget(QLabel('Arch :'))
        self.combobox_arch = QComboBox()
        self.combobox_arch.addItems(['Upper arch (palate)', 'Lower arch (MGL)'])
        self.combobox_arch.activated.connect(self.onArchChanged)
        row_arch.addWidget(self.combobox_arch)
        self.ui.verticalLayout_2.insertLayout(0, row_arch)

        self.number_widget_scan = 0
        self.list_widget_scan = []
        self.manageNumberWidgetScan(2)
        self.ui.applyButton.enabled = True
        self.ui.seeButton.enabled = True
        self.ui.buttonSelectOutput.connect("clicked(bool)",partial(self.openFinder,"Output"))
        self.ui.ButtonLowerArch.connect("clicked(bool)",partial(self.openFinder,"LowerArch"))
        self.ui.applyButton.connect("clicked(bool)",self.on_apply_button_clicked)
        self.ui.seeButton.connect("clicked(bool)",self.on_see_button_clicked)
        

# Creation of the custom layout with 3 windows
        custom_layout = """
<layout type="horizontal">
  <item>
    <view class="vtkMRMLViewNode" singletontag="1">
      <property name="viewlabel" action="default">1</property>
    </view>
  </item>
  <item>
    <view class="vtkMRMLViewNode" singletontag="2">
      <property name="viewlabel" action="default">2</property>
    </view>
  </item>
  <item>
    <view class="vtkMRMLViewNode" singletontag="3">
      <property name="viewlabel" action="default">3</property>
    </view>
  </item>
</layout>
"""

        custom_layout_id=501

        layout_manager = slicer.app.layoutManager()
        if layout_manager is None:
            # No main window (e.g. a --no-main-window test run): there is no layout to set.
            return
        layout_manager.layoutLogic().GetLayoutNode().AddLayoutDescription(custom_layout_id, custom_layout)

        # Switch to the new custom layout
        layout_manager.setLayout(custom_layout_id)

    def _hideBaseRunControls(self):
        """The base's Apply and its result options stay hidden: See and Apply are the panel's own."""
        for widget in (getattr(self, "applyButton", None),
                       getattr(self, "_loadResultsCheckBox", None)):
            if widget is not None:
                widget.setVisible(False)

    # The base builds its own Apply AFTER this panel (setup) and shows it again
    # whenever a run starts or ends (_syncRunControls, _showRunControls). That
    # Apply sends a FlexReg job to the server, which this panel never does: the
    # patch and the registration run here. So it is hidden after each of them.

    def setup(self):
        super().setup()
        self._hideBaseRunControls()

    def _syncRunControls(self):
        super()._syncRunControls()
        self._hideBaseRunControls()

    def _showRunControls(self):
        parent = getattr(super(), "_showRunControls", None)
        if parent is not None:
            parent()
        self._hideBaseRunControls()

    def on_apply_button_clicked(self)->None:
        '''
        Launch the registration
        '''
        output_text = self.ui.lineEditOutput.text
        suffix_text = self.ui.lineEditSuffix.text
        lower_arch = self.ui.lineEditLowerArch.text
        
        if Path(lower_arch).is_file():
            self.reg.run(output_text, suffix_text, lower_arch)
        else :
            self.reg.run(output_text, suffix_text, "None")

    def on_see_button_clicked(self)->None:
        '''
        Same registration, shown in the third view, but nothing is kept : the
        tool writes into a temporary folder that is removed once the result has
        been loaded into the scene.
        '''
        self.reg.run(None, self.ui.lineEditSuffix.text, "None", preview=True)

    def manageNumberWidgetScan(self,number)->None:
        '''
        Manage the number of widgets, all the widgets are the same and they're stock in list_widget_scan
        '''
        for i in  self.list_widget_scan:
            if i.getName()=="WidgetGo":
                self.removeWidgetScan()

        while self.number_widget_scan != number :
            if number >= self.number_widget_scan :
                self.addWidgetScan(self.number_widget_scan+1)
                self.number_widget_scan += 1
            elif number <= self.number_widget_scan :
                self.removeWidgetScan()
                self.number_widget_scan -= 1

        self.reg.setT1T2(self.list_widget_scan[0],self.list_widget_scan[1])

    def isLowerArch(self):
        return self.combobox_arch.currentIndex == 1

    def onArchChanged(self, _index=None):
        '''The arch selector at the top drives every scan panel at once.'''
        if busy():
            # Put the selector back: the panels keep the arch the run started with.
            self.combobox_arch.blockSignals(True)
            self.combobox_arch.setCurrentIndex(
                0 if self.list_widget_scan and not self.list_widget_scan[0].isLowerArch() else 1)
            self.combobox_arch.blockSignals(False)
            return
        for widget in self.list_widget_scan:
            widget.setArch(self.isLowerArch())


    def removeWidgetScan(self):
        '''
        remove one widget of list_widget_scan
        '''
        mainwidgetscan = self.list_widget_scan.pop(-1).getMainWidget()
        mainwidgetscan.deleteLater()
        mainwidgetscan = None

        

    def addWidgetScan(self,title:int):
        '''
        add one widget of list_widget_scan
        '''
        self.list_widget_scan.append(
            WidgetParameter(self.ui.verticalLayout_2,self.parent,title,self.list_widget_scan,
                            self.ui.lineEditOutput))
        self.list_widget_scan[-1].setArch(self.isLowerArch())

    def openFinder(self,nom : str,_) -> None :
        """
         Open finder to let the user choose is folder
        """


        if nom=="Output":
            surface_folder = QFileDialog.getExistingDirectory(self.parent, "Select a scan folder")
            self.ui.lineEditOutput.setText(surface_folder)

        if nom=="LowerArch":
            path_file = QFileDialog.getOpenFileName(self.parent,'Open a file','', 'Surfaces (*.vtk *.stl)')
            self.ui.lineEditLowerArch.setText(path_file)


# Class that create a pop up which display the time since the begenning
class TimerDialog(QDialog):
    def __init__(self, parent=None):
        super(TimerDialog, self).__init__(parent)
        
        self.setLayout(QVBoxLayout())
        self.setWindowTitle("Registration")
        
        self.timeLabel = QLabel("Starting timer...", self)
        self.layout().addWidget(self.timeLabel)

        self.closeButton = QPushButton("Close", self)
        self.closeButton.setEnabled(False)  # Disable it initially
        self.closeButton.clicked.connect(lambda _: self.accept())
        self.layout().addWidget(self.closeButton)

        self.start_time = None
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.updateTime)
        
    def startTimer(self):
        self.start_time = time.time()
        self.timer.start(1000)  # Update every second

    def updateTime(self):
        elapsed_time = time.time() - self.start_time
        self.timeLabel.setText(f"Registration in process \n time : {round(float(elapsed_time), 2)}s")
        
    def endTimer(self):
        elapsed_time = time.time() - self.start_time
        self.timer.stop()
        self.timeLabel.setText(f"End of the registration ! \n time : {round(float(elapsed_time), 2)}s")
        self.closeButton.setEnabled(True)


# Class doing the registration
class Reg:
    def __init__(self,T1=None,T2=None) -> None:
        self.T1 = T1
        self.T2 = T2
        self.surfT1=None
        self.surfT2=None
        self.start_time=0
        self.timer = QTimer()

    def run(self,output_folder:str,suffix:str, lower_arch:str, preview:bool=False)->None:
        '''
        Register the moving scan onto the fixed one with the FlexReg tool, on the
        patch of the current arch, then show the result in the third view.

        preview : run exactly the same registration but into a throwaway
        folder, removed as soon as the result is in the scene. Looking at a
        result then no longer leaves a .vtk and a .tfm behind every time.
        '''
        # Before touching anything: a second click while a run (or the first
        # download of the code) is under way must change nothing the first one
        # still reads, and must not delete a folder it still writes to.
        if is_running():
            warn_running()
            return
        if self.T1.getSurf()!=None and  self.T2.getSurf()!=None :
            array_name = self.patchArrayName()
            if (self.isButterflyPatchAvailable(self.T1.getSurf(), array_name)
                    and self.isButterflyPatchAvailable(self.T2.getSurf(), array_name)):
                if not preview and not output_folder:
                    slicer.util.infoDisplay("Choose the output folder of the registration.")
                    return
                if (not preview and lower_arch and lower_arch != "None"
                        and same_file_name(lower_arch, self.T2.getPath())):
                    # The tool writes both results as <name><suffix>.vtk in one
                    # folder: two arches called alike would give one file.
                    slicer.util.infoDisplay(
                        "The scan to register and the arch to move have the same file name "
                        f"({os.path.basename(lower_arch)}): their results would overwrite each other. "
                        "Rename one of them.")
                    return
                if not ensureTools(TOOL):
                    return
                if preview:
                    lower_arch = "None"
                # What the end of the run needs is taken now: the user may
                # change the panels while it runs, and the result must be shown
                # against the scans it was computed from.
                t1_path, t2_path = self.T1.getPath(), self.T2.getPath()
                t1_matrix = vtk.vtkMatrix4x4()
                if self.T1.getMatrix() is not None:
                    t1_matrix.DeepCopy(self.T1.getMatrix())
                # A blank suffix is the tool's own default.
                suffix = suffix or DEFAULT_SUFFIX

                arguments = {
                    "surfaces": t2_path,
                    "reference": t1_path,
                    "mode": "Register",
                    "patch": PATCH_MGL if self.isLowerArch() else PATCH_PALATE,
                    "output_suffix": suffix,
                }
                if lower_arch and lower_arch != "None":
                    arguments["also_move"] = lower_arch

                # The tool always writes into a throwaway folder: it also writes
                # its report there, and the output folder must receive the result
                # only (the registered scan, the moved one, the .tfm).
                work_folder = tempfile.mkdtemp(prefix="FlexReg_reg_")
                # Parented to the main window so it stays on top of Slicer and is
                # repainted with it, instead of floating as a separate window.
                timer_dialog = TimerDialog(slicer.util.mainWindow())
                timer_dialog.show()
                timer_dialog.startTimer()
                try:
                    ok, _elapsed = run_tool(TOOL, arguments, work_folder)
                    if ok:
                        try:
                            # The names come from the tool's report, not from the
                            # input's name: a folder called "out .vtk dir" or an
                            # uppercase .VTK must not change what is read.
                            outputs = read_outputs(work_folder)
                            if not preview:
                                outputs = keep_outputs(outputs, output_folder)
                        except (ReportError, OSError) as error:
                            ok = False
                            self.warning(f"The registration result could not be collected:\n\n{error}")
                    if ok:
                        timer_dialog.endTimer()
                        self.endProcess(outputs["registered"], preview, t1_path, t2_path, t1_matrix)
                    else:
                        timer_dialog.close()
                finally:
                    # endProcess has already read the meshes into the scene.
                    shutil.rmtree(work_folder, ignore_errors=True)

            else:
                slicer.util.infoDisplay(
                    f"Create the {array_name} patch on T1 and T2 before registration")
        else :
            slicer.util.infoDisplay(f"Load a vtk file in window number : 1 and 2 \nTo do this, enter the path to a vtk file and click on view.")

    def isButterflyPatchAvailable(self, model_node, array_name="Butterfly")->bool:
        """
        Check if the patch of the current arch is available for the model node.
        """
        poly_data = model_node.GetPolyData()
        if poly_data:
            scalars = (poly_data.GetPointData().GetScalars(array_name)
                       or poly_data.GetPointData().GetArray(array_name))
            return scalars is not None
        return False

    def isLowerArch(self)->bool:
        """True when both scans are set to the lower arch."""
        return self.T1.isLowerArch() and self.T2.isLowerArch()

    def patchArrayName(self)->str:
        return MGL_ARRAY_NAME if self.isLowerArch() else "Butterfly"


    def warning(self, text):
        qt.QMessageBox.warning(slicer.util.mainWindow(), "FlexReg", text)

    def endProcess(self, path_new_t2, preview, t1_path, t2_path, t1_matrix)->None:
        '''
        Display the registration in the third windows with 2 different color for T1 and T2

        path_new_t2 : the registered scan, as the tool's report names it.
        t1_path, t2_path, t1_matrix : the scans and T1's centering matrix as they
        were when the run started, not as the panels hold them now.
        '''
        self.cleanView()
        # Load the result of the registration and T1 model
        self.surfT1 = slicer.util.loadModel(t1_path)
        self.surfT2 = slicer.util.loadModel(path_new_t2)

        if preview:
            # The file behind this node is about to disappear, so keep the node
            # out of any scene save and say plainly that nothing was written.
            self.surfT2.SetName(f"{os.path.basename(t2_path)} registered (preview, not saved)")
            self.surfT2.SetSaveWithScene(False)
            storage = self.surfT2.GetStorageNode()
            if storage:
                storage.SetSaveWithScene(False)

        # Get data model
        display_node_t1 = self.surfT1.GetDisplayNode()
        display_node_t2 = self.surfT2.GetDisplayNode()
        
        # Get all vtkMRMLViewNodes of the scene
        view_nodes = slicer.mrmlScene.GetNodesByClass('vtkMRMLViewNode')
        view_nodes.UnRegister(None) # De-register to avoid memory leaks
        
        # Access to our custom layout
        custom_layout_id=501
        layout_manager = slicer.app.layoutManager()
        layout_manager.setLayout(custom_layout_id)

        # Access layout 2
        view_node = view_nodes.GetItemAsObject(2) if view_nodes.GetNumberOfItems() >= 2 else None

        # Set colors of the model
        colors = [[255/256,51/256,200/256], [102/256,102/256,255/256]]
        display_node_t1.SetColor(colors[0])
        display_node_t2.SetColor(colors[1])
        
        if view_node:
            # Display model in windows
            display_node_t1.SetViewNodeIDs([view_node.GetID()])
            display_node_t2.SetViewNodeIDs([view_node.GetID()])

        else:
            slicer.util.errorDisplay(f"There is 3D windows available with the index : {2}.")

        # T1 model was not modify during the register process. Get his matrix to center and apply to the oth
        matrix = t1_matrix

        transform_node = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLTransformNode')
        transform_node.SetMatrixTransformToParent(matrix)
        model = self.surfT1
        model.SetAndObserveTransformNodeID(transform_node.GetID())
        model.HardenTransform()

        model = self.surfT2
        model.SetAndObserveTransformNodeID(transform_node.GetID())
        model.HardenTransform()

  

    def cleanView(self)->None:
        '''
        Delete all model load in windows 2
        '''
        view_node1 = slicer.mrmlScene.GetSingletonNode("3", "vtkMRMLViewNode")
        model_nodes = slicer.mrmlScene.GetNodesByClass("vtkMRMLModelNode")
        model_nodes.InitTraversal()
        models_to_delete = []
        for i in range(model_nodes.GetNumberOfItems()):
            modelNode = model_nodes.GetNextItemAsObject()
            model_display_node = modelNode.GetDisplayNode()

            if model_display_node and model_display_node.GetViewNodeIDs() and view_node1.GetID() in model_display_node.GetViewNodeIDs():
                models_to_delete.append(modelNode)
        
        for model in models_to_delete:
            slicer.mrmlScene.RemoveNode(model)


    
    def getName(self)->str:
        '''
        Return the name of the class
        '''
        return "Reg"
    
    def setT1T2(self,T1,T2)->None:
        '''
        Set the widget using for T1 and T2
        '''
        self.T1 = T1
        self.T2 = T2


def _eventPosition(event):
    '''
    Read a mouse position out of a Qt event. PythonQt exposes some getters as
    plain attributes and others as methods depending on the build, so try both
    rather than betting on one.
    '''
    position = event.pos
    if callable(position):
        position = position()
    x = position.x() if callable(position.x) else position.x
    y = position.y() if callable(position.y) else position.y
    return float(x), float(y)


def _wheelSteps(event):
    '''Number of notches scrolled, positive upwards.'''
    try:
        delta = event.angleDelta
        delta = delta() if callable(delta) else delta
        value = delta.y() if callable(delta.y) else delta.y
    except AttributeError:
        value = event.delta
        if callable(value):
            value = value()
    return float(value) / 120.0


class JoystickPad(QWidget):
    '''
    Absolute 2D pad driving one corner of the butterfly patch. The knob
    position *is* the state : horizontal is the medio-lateral ratio, vertical
    the antero-posterior adjust in mm.

    Both axes are read spatially rather than numerically, so the knob always
    sits where the point sits. A ratio of 1 lands on the tooth itself, at the
    outer edge of the arch, and 0 at mid-arch, so the horizontal axis is
    mirrored for the corners on the other side (outward_right). The CLI negates
    the adjust of the posterior corners, so their vertical axis is mirrored too
    (adjust_sign) -- push up on any of the four pads and the point moves
    anteriorly.

    The same pad also drives the whole-patch translation, with ratio_range
    turning the horizontal axis into millimetres instead of a 0-1 ratio and
    side_labels naming both ends of it. Either way the two values are called
    ratio and adjust here : what they mean is the caller's business.

    Dragging, the wheel, the arrow keys and the line edits all funnel into
    setValues(), and any change calls onChanged.
    '''

    GUTTER = 11      # room above and below the pad, for the ANT / POST labels
    OUT_GUTTER = 15  # room for the OUT marker, on the outward side only
    KNOB = 7
    FINE = 0.2       # sensitivity multiplier while Ctrl is held

    def __init__(self, outward_right=True, adjust_range=5.0, size=None, adjust_sign=1.0,
                 ratio_range=(0.0, 1.0), side_labels=None, spring_back=False, parent=None):
        QWidget.__init__(self, parent)
        # A spring_back pad is relative : each drag deals out a displacement
        # and the knob returns to the centre on release, so repeated pushes
        # never saturate against the ends of the travel.
        self.spring_back = bool(spring_back)
        self.onReleased = None
        self.outward_right = outward_right
        self.adjust_range = adjust_range
        self.adjust_sign = float(adjust_sign)
        self.ratio_min = float(ratio_range[0])
        self.ratio_max = float(ratio_range[1])
        # One notch of the wheel, or one arrow key, walks a hundredth of the
        # horizontal range -- 0.01 of ratio on a corner pad, 0.1 mm on a range
        # of 10 mm.
        self.ratio_step = (self.ratio_max - self.ratio_min) / 100.0
        self.side_labels = side_labels
        self.SIDE = int(size or PAD_SIZE)
        self.ratio = 0.0
        self.adjust = 0.0
        self.default_ratio = 0.0
        self.default_adjust = 0.0
        self.onWheel = None
        self.onChanged = None
        self.enabled_preview = True
        self._dragging = False
        self._anchor = None

        self.setFixedSize(self.SIDE, self.SIDE)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setToolTip(
            'Drag to move this corner of the patch.\n'
            'Horizontal : ratio (outwards / inwards on the arch)\n'
            'Vertical : adjust (anterior / posterior, in mm)\n'
            'Ctrl+drag : five times finer\n'
            'Wheel : fine adjust step, Shift+wheel : fine ratio step\n'
            'Arrow keys : one fine step, double-click : back to the default'
        )

    # ---- values ---------------------------------------------------------

    def setValues(self, ratio, adjust, notify=False):
        ratio = min(max(float(ratio), self.ratio_min), self.ratio_max)
        adjust = min(max(float(adjust), -self.adjust_range), self.adjust_range)
        if ratio == self.ratio and adjust == self.adjust:
            return
        self.ratio = ratio
        self.adjust = adjust
        self.update()
        if notify and self.onChanged:
            self.onChanged(self)

    def setOutwardRight(self, outward_right):
        if bool(outward_right) != self.outward_right:
            self.outward_right = bool(outward_right)
            self.update()

    def setPreviewEnabled(self, enabled):
        '''Greys the pad out when the scan cannot be previewed.'''
        self.enabled_preview = bool(enabled)
        self.update()

    # ---- geometry -------------------------------------------------------

    def _box(self):
        '''The pad itself. Labels sit outside it, the knob never leaves it.'''
        if self.side_labels:
            # Both ends of the axis are named, so both gutters are taken.
            return (self.OUT_GUTTER, self.GUTTER,
                    self.SIDE - 2 * self.OUT_GUTTER, self.SIDE - 2 * self.GUTTER)
        left = 0 if self.outward_right else self.OUT_GUTTER
        return left, self.GUTTER, self.SIDE - self.OUT_GUTTER, self.SIDE - 2 * self.GUTTER

    def _area(self):
        '''Where the centre of the knob is allowed to travel.'''
        left, top, width, height = self._box()
        inset = self.KNOB + 2
        return left + inset, top + inset, width - 2 * inset, height - 2 * inset

    def _knobPosition(self):
        left, top, width, height = self._area()
        # ratio 1 is the outer edge, so the knob walks towards OUT as it grows
        span = self.ratio_max - self.ratio_min
        fraction = (self.ratio - self.ratio_min) / span
        if not self.outward_right:
            fraction = 1.0 - fraction
        anterior = self.adjust * self.adjust_sign
        x = left + fraction * width
        y = top + (1.0 - (anterior + self.adjust_range) / (2 * self.adjust_range)) * height
        return x, y

    def _valuesAt(self, x, y):
        left, top, width, height = self._area()
        fraction = min(max((x - left) / float(width), 0.0), 1.0)
        if not self.outward_right:
            fraction = 1.0 - fraction
        ratio = self.ratio_min + fraction * (self.ratio_max - self.ratio_min)
        vertical = min(max((y - top) / float(height), 0.0), 1.0)
        anterior = (1.0 - vertical) * 2 * self.adjust_range - self.adjust_range
        return ratio, anterior * self.adjust_sign

    # ---- interaction ----------------------------------------------------

    def _isFine(self):
        return bool(slicer.app.keyboardModifiers() & Qt.ControlModifier)

    def mousePressEvent(self, event):
        self._dragging = True
        self._anchor = None
        x, y = _eventPosition(event)
        if self.spring_back or self._isFine():
            # Relative drag : hold the knob where it is and move from there,
            # rather than jumping it under the cursor.
            self._anchor = ((x, y), self._knobPosition())
            return
        self.setValues(*self._valuesAt(x, y), notify=True)

    def mouseMoveEvent(self, event):
        if not self._dragging:
            return
        x, y = _eventPosition(event)
        if self.spring_back or self._isFine():
            if self._anchor is None:
                # Ctrl pressed mid-drag : rebase so the knob does not jump.
                self._anchor = ((x, y), self._knobPosition())
        else:
            self._anchor = None
        if self._anchor is not None:
            (anchor_x, anchor_y), (knob_x, knob_y) = self._anchor
            scale = self.FINE if self._isFine() else 1.0
            x = knob_x + (x - anchor_x) * scale
            y = knob_y + (y - anchor_y) * scale
        self.setValues(*self._valuesAt(x, y), notify=True)

    def mouseReleaseEvent(self, event):
        self._dragging = False
        self._anchor = None
        if self.spring_back:
            # The displacement has been dealt out : back to the centre,
            # silently, ready for the next push.
            self.setValues(self.default_ratio, self.default_adjust)
            if self.onReleased:
                self.onReleased(self)

    def setDefaults(self, ratio, adjust):
        '''Where a double-click sends the knob back to.'''
        self.default_ratio = float(ratio)
        self.default_adjust = float(adjust)

    def mouseDoubleClickEvent(self, event):
        self.setValues(self.default_ratio, self.default_adjust, notify=True)

    def wheelEvent(self, event):
        '''
        The wheel is a vertical gesture, so it drives the vertical axis :
        scrolling up walks the knob up, towards anterior. Shift swaps it onto
        the other axis, where up means outwards.
        '''
        steps = _wheelSteps(event)
        if self.onWheel is not None:
            # Both axes drive the movement in MGL, so the wheel is free for
            # whatever the caller wants to put on it.
            self.onWheel(self, steps)
            return
        if slicer.app.keyboardModifiers() & Qt.ShiftModifier:
            # scrolling up walks the point outwards, which is the ratio going up
            self.setValues(self.ratio + self.ratio_step * steps, self.adjust, notify=True)
        else:
            self.setValues(self.ratio, self.adjust + 0.1 * steps * self.adjust_sign, notify=True)

    def keyPressEvent(self, event):
        key = event.key
        if callable(key):
            key = key()
        # arrows are screen-directional : Right always walks the knob right
        horizontal = 1.0 if self.outward_right else -1.0
        if key == Qt.Key_Left:
            self.setValues(self.ratio - self.ratio_step * horizontal, self.adjust, notify=True)
        elif key == Qt.Key_Right:
            self.setValues(self.ratio + self.ratio_step * horizontal, self.adjust, notify=True)
        elif key == Qt.Key_Up:
            self.setValues(self.ratio, self.adjust + 0.1 * self.adjust_sign, notify=True)
        elif key == Qt.Key_Down:
            self.setValues(self.ratio, self.adjust - 0.1 * self.adjust_sign, notify=True)
        if self.spring_back:
            # each key press is one nudge, dealt out then sprung back
            self.setValues(self.default_ratio, self.default_adjust)
            if self.onReleased:
                self.onReleased(self)

    # ---- painting -------------------------------------------------------

    def _palette(self):
        # Same test applyDarkModeStyles uses, so the pad follows the rest of
        # the panel : the stylesheets it applies do not touch the palette.
        window = qt.QApplication.instance().palette().color(qt.QPalette.Window)
        if window.lightness() < 128:
            return {
                'background': qt.QColor('#2b3138'),
                'border': qt.QColor('#4a5560'),
                'grid': qt.QColor('#3d454e'),
                'text': qt.QColor('#8b97a3'),
                'label': qt.QColor('#b6c2ce'),
                'knob': qt.QColor('#4ba3ff'),
                'trail': qt.QColor('#3f5871'),
            }
        return {
            'background': qt.QColor('#f4f7fa'),
            'border': qt.QColor('#d3dce5'),
            'grid': qt.QColor('#e3eaf1'),
            'text': qt.QColor('#93a2b1'),
            'label': qt.QColor('#6b7c8d'),
            'knob': qt.QColor('#3498db'),
            'trail': qt.QColor('#bcd7ef'),
        }

    def paintEvent(self, event):
        colors = self._palette()
        box_left, box_top, box_width, box_height = self._box()
        centre_x = box_left + box_width / 2.0
        centre_y = box_top + box_height / 2.0

        painter = qt.QPainter(self)
        painter.setRenderHint(qt.QPainter.Antialiasing)

        painter.setPen(qt.QPen(colors['border'], 1))
        painter.setBrush(qt.QBrush(colors['background']))
        painter.drawRoundedRect(box_left, box_top, box_width - 1, box_height - 1, 6, 6)

        painter.setPen(qt.QPen(colors['grid'], 1))
        painter.drawLine(int(box_left + 4), int(centre_y), int(box_left + box_width - 4), int(centre_y))
        painter.drawLine(int(centre_x), int(box_top + 4), int(centre_x), int(box_top + box_height - 4))

        painter.setFont(qt.QFont('', 6))
        painter.setPen(qt.QPen(colors['text'], 1))
        painter.drawText(qt.QRect(box_left, 0, box_width, self.GUTTER), Qt.AlignCenter, 'ANT')
        painter.drawText(qt.QRect(box_left, self.SIDE - self.GUTTER, box_width, self.GUTTER),
                         Qt.AlignCenter, 'POST')

        # Which way the arch faces outwards. A ratio of 0 sits on the tooth
        # itself, so the knob travels towards OUT as the value goes down.
        painter.setPen(qt.QPen(colors['label'], 1))
        left_gutter = qt.QRect(0, 0, self.OUT_GUTTER, self.SIDE)
        right_gutter = qt.QRect(self.SIDE - self.OUT_GUTTER, 0, self.OUT_GUTTER, self.SIDE)
        if self.side_labels:
            painter.drawText(left_gutter, Qt.AlignCenter, '\n'.join(self.side_labels[0]))
            painter.drawText(right_gutter, Qt.AlignCenter, '\n'.join(self.side_labels[1]))
        else:
            painter.drawText(right_gutter if self.outward_right else left_gutter,
                             Qt.AlignCenter, 'O\nU\nT')

        if not self.enabled_preview:
            painter.setPen(qt.QPen(colors['text'], 1))
            painter.drawText(qt.QRect(box_left, box_top, box_width, box_height), Qt.AlignCenter, 'n/a')
            painter.end()
            return

        knob_x, knob_y = self._knobPosition()
        painter.setPen(qt.QPen(colors['trail'], 2))
        painter.drawLine(int(centre_x), int(centre_y), int(knob_x), int(knob_y))

        painter.setPen(qt.QPen(colors['knob'].darker(120), 1))
        painter.setBrush(qt.QBrush(colors['knob']))
        painter.drawEllipse(int(knob_x - self.KNOB), int(knob_y - self.KNOB), 2 * self.KNOB, 2 * self.KNOB)
        painter.end()


# Class with widget
class WidgetParameter:
    def __init__(self,layout,parent,title,scans=None,output_line_edit=None) -> None:
        self.parent_layout = layout
        self.parent = parent
        # The output field of the module, a single one for both panels. The
        # panel never reads it: it fills it in when the user has chosen
        # nothing and the TestFile button is pressed.
        self.output_line_edit = output_line_edit
        self.surf = None
        self.curve = None
        self.glue = False
        self.middle_point = None
        self.matrix = None
        self.title=title
        self.camera = True
        # Which arch is registered; set from the module-level arch selector.
        self.lower_arch = False
        # The live list of scan widgets, shared by all of them, so the Copy
        # button can read the values of the one above. It is still being filled
        # while this one is built, hence the lookup at click time.
        self.scans = scans if scans is not None else []

        # Live preview of the butterfly patch. The contour and an approximate
        # fill are recomputed on every joystick move (a few ms); the real patch
        # still comes from the CLI when Update is pressed.
        self.pads = {}
        self.fields = {}
        self.preview = ButterflyPreview()
        self.preview_node = None
        # Touched by handleStackedWidgetChange, which fires as soon as the
        # first page is inserted -- before setupMGL has run.
        self.mgl_markups_node = None
        self.mgl_names = []
        self.preview_dirty = False
        self._syncing = False
        self.preview_timer = QTimer()
        self.preview_timer.setSingleShot(True)
        self.preview_timer.timeout.connect(self.refreshPreview)

        self.main_widget = QWidget()
        layout.addWidget(self.main_widget)
        self.maint_layout = QVBoxLayout(self.main_widget)
        self.setup(self.maint_layout,title)
        self.timer = QTimer()
        self.start_time = None
        self.documentsLocation = QStandardPaths.DocumentsLocation
        self.documents = QStandardPaths.writableLocation(self.documentsLocation)
        self.SlicerDownloadPath = os.path.join(
                self.documents,
                slicer.app.applicationName + "Downloads",
            )

    def setup(self,layout,title):
        '''
        Create the widget with all the qt design and the connection of the button
        '''

        self.layout_file = QHBoxLayout()
        layout.addLayout(self.layout_file)
        if title==2:
            self.label_1 = QLabel(f'Moving scan : ')
        else :
            self.label_1 = QLabel(f'Fix scan : ')
        self.lineedit = QLineEdit()
        self.button_select_scan = QPushButton('Select')
        self.button_select_scan.pressed.connect(self.selectFile)

        self.button_scene = QPushButton('Scene')
        self.button_scene.setToolTip(
            'Use a model already loaded in the scene instead of browsing for '
            'its file. Its own file is used when it has one; otherwise a .vtk '
            'copy is written. The original model is hidden while FlexReg '
            'shows its own centered copy of it.')
        self.button_scene.pressed.connect(self.selectSceneModel)

        self.button_test_file = QPushButton('TestFile')
        self.button_test_file.pressed.connect(self.testFile)


        self.layout_file.addWidget(self.label_1)
        self.layout_file.addWidget(self.lineedit)
        self.layout_file.addWidget(self.button_select_scan)
        self.layout_file.addWidget(self.button_scene)
        self.layout_file.addWidget(self.button_test_file)

        widget_view = QWidget()
        self.layoutView = QGridLayout(widget_view)
        self.button_view = QPushButton('View')
        self.button_view.pressed.connect(self.viewScan)
        self.layoutView.addWidget(self.button_view)
        layout.addWidget(widget_view)
        

        self.combobox_choice_method = QComboBox()
        self.combobox_choice_method.addItems(['Parameter','Landmark'])
        self.combobox_choice_method.activated.connect(self.changeMode)
        layout.addWidget(self.combobox_choice_method)



        self.stackedWidget = QStackedWidget()
        layout.addWidget(self.stackedWidget)
        self.stackedWidget.currentChanged.connect(self.handleStackedWidgetChange)


        #widget paramater
        widget_full_paramater = QWidget()
        self.stackedWidget.insertWidget(0,widget_full_paramater)
        self.layout_widget = QGridLayout(widget_full_paramater)

        self.layout_left_top = QGridLayout()
        self.layout_right_top = QGridLayout()
        self.layout_left_bot = QGridLayout()
        self. layout_right_bot = QGridLayout()

        self.layout_widget.addLayout(self.layout_left_top,0,0)
        self.layout_widget.addLayout(self.layout_right_top,0,1)
        self.layout_widget.addLayout(self.layout_left_bot,1,0)
        self.layout_widget.addLayout(self.layout_right_bot,1,1)


        # The 2x2 grid mirrors the arch : left column is the side of teeth 5/3,
        # right column the side of teeth 12/14, top row anterior.
        # Base values come from 'FIX: Fix base values for FlexReg' and go with
        # the (1 - ratio) / 2 mapping in make_butterfly.
        (self.lineedit_teeth_left_top ,
         self.lineedit_ratio_left_top ,
            self.lineedit_adjust_left_top) = self.displayParamater(self.layout_left_top,1,[5,0.345,-0.1],'anterior_left',False)

        (self.lineedit_teeth_right_top ,
         self.lineedit_ratio_right_top ,
            self.lineedit_adjust_right_top) = self.displayParamater(self.layout_right_top,2,[12,0.345,-0.1],'anterior_right',True)

        (self.lineedit_teeth_left_bot ,
         self.lineedit_ratio_left_bot ,
            self.lineedit_adjust_left_bot) = self.displayParamater(self.layout_left_bot,3,[3,0.32,-2],'posterior_left',False)

        (self.lineedit_teeth_right_bot ,
         self.lineedit_ratio_right_bot ,
            self.lineedit_adjust_right_bot) = self.displayParamater(self.layout_right_bot,4,[14,0.32,-2],'posterior_right',True)

        # Translation of the whole patch, on top of the four corners.
        self.layout_shift = QGridLayout()
        self.layout_widget.addLayout(self.layout_shift,2,0,1,2)
        self.lineedit_shift_lr, self.lineedit_shift_ap = self.displayShift(self.layout_shift)

        self.label_preview = QLabel('')
        self.label_preview.setVisible(False)
        self.layout_widget.addWidget(self.label_preview,3,0,1,2)

        self.button_update = QPushButton('Update')
        self.button_update.pressed.connect(self.processPatch)
        self.layout_widget.addWidget(self.button_update,4,0,1,2)

       


        

        #widget outline
        widget_outline = QWidget()
        self.stackedWidget.insertWidget(1,widget_outline)

        self.layout_outline = QGridLayout(widget_outline)
        self.button_loadmarkups = QPushButton('Load Landmarks')
        self.button_loadmarkups.pressed.connect(self.loadLandamrk)
        self.layout_outline.addWidget(self.button_loadmarkups,0,0,1,2)

        self.button_curvepoint = QPushButton('Point Curve')
        self.button_curvepoint.pressed.connect(self.curvePoint)
        self.layout_outline.addWidget(self.button_curvepoint,1,0,1,2)

        self.add_points = QPushButton('Resample points')
        self.add_points.pressed.connect(self.addPoints)
        self.layout_outline.addWidget(self.add_points,2,0)

        self.spin_add_points = QSpinBox()
        self.spin_add_points.setMinimum(4)
        self.spin_add_points.setValue(4)
        self.layout_outline.addWidget(self.spin_add_points,2,1)

        self.button_placepoint = QPushButton('Middle point')
        self.button_placepoint.pressed.connect(self.placeMiddlePoint)
        self.layout_outline.addWidget(self.button_placepoint,3,0,1,2)

        self.button_draw = QPushButton('Draw')
        self.button_draw.pressed.connect(self.draw)
        self.layout_outline.addWidget(self.button_draw,4,0,1,2)

        

        

        # page 2 : the mucogingival patch of the lower arch
        widget_mgl = QWidget()
        self.stackedWidget.insertWidget(2, widget_mgl)
        self.setupMGL(QVBoxLayout(widget_mgl))

        self.layout_file2 = QHBoxLayout()
        layout.addLayout(self.layout_file2)

        self.combobox_patch = QComboBox()
        self.combobox_patch.addItems(['1'])
        self.label_patch = QLabel("Patch : ")
        self.label_patch.setVisible(False)
        self.combobox_patch.setVisible(False)

        self.layout_file2.addWidget(self.label_patch)
        self.layout_file2.addWidget(self.combobox_patch)

        self.layout_file3 = QHBoxLayout()
        layout.addLayout(self.layout_file3)

        self.add_patch = QCheckBox()
        self.add_patch.stateChanged.connect(self.onCheckboxStateChanged)
        self.add_patch.setVisible(False)

        self.label_addpatch = QLabel("Create new patch : ")
        self.label_addpatch.setVisible(False)
        
        self.delete_patch = QPushButton(f'Delete patch')
        self.delete_patch.pressed.connect(self.deletPatch)
        self.delete_patch.setVisible(False)

        
        
        self.layout_file3.addWidget(self.label_addpatch)
        self.layout_file3.addWidget(self.add_patch)
        spacer = QSpacerItem(1, 1, QSizePolicy.Expanding, QSizePolicy.Minimum)
        self.layout_file3.addSpacerItem(spacer)
        self.layout_file3.addWidget(self.delete_patch)
        

        
        self.layout_file2.setStretchFactor(self.combobox_patch, 1)

        self.layout_label_display = QGridLayout()
        layout.addLayout(self.layout_label_display)
        self.label_time = QLabel(f'time')
        self.layout_label_display.addWidget(self.label_time)
        self.label_time.setVisible(False)

        self.label_sep = QLabel('_'*100)
        self.layout_label_display.addWidget(self.label_sep)
        self.label_sep.setVisible(True)

        

    # ---------------- lower arch : the mucogingival patch ----------------

    def setupMGL(self, layout):
        '''
        Build the lower-arch page : where the landmarks come from, which ones
        the joystick acts on, and the joystick itself.
        '''
        self.mgl_builder = MGLPatchBuilder()
        self.mgl_landmarks = None
        self.mgl_names = []
        # Horizontal pad axis : slide along the mucogingival line (towards
        # LL6 or LR6). Vertical : towards the crown or the vestibule.
        self.mgl_tangent = np.zeros(len(MGL_ORDER))
        self.mgl_apical = np.zeros(len(MGL_ORDER))
        self.mgl_heights_up = np.full(len(MGL_ORDER), DEFAULT_HEIGHT)
        self.mgl_heights_down = np.full(len(MGL_ORDER), DEFAULT_HEIGHT)
        self.mgl_checkboxes = {}
        self.mgl_preview_node = None
        self.mgl_markups_node = None
        self._mgl_pad_origin = (0.0, 0.0)

        # --- landmarks ---
        row_landmarks = QHBoxLayout()
        row_landmarks.addWidget(QLabel('Landmarks :'))
        self.lineedit_mgl_landmarks = QLineEdit()
        self.lineedit_mgl_landmarks.setPlaceholderText('MG landmarks json, or press Compute')
        row_landmarks.addWidget(self.lineedit_mgl_landmarks)
        self.button_mgl_browse = QPushButton('Select')
        self.button_mgl_browse.pressed.connect(self.selectMGLLandmarks)
        row_landmarks.addWidget(self.button_mgl_browse)
        self.button_mgl_compute = QPushButton('Compute')
        self.button_mgl_compute.setToolTip('Predict the MG landmarks of this scan with ALI')
        self.button_mgl_compute.pressed.connect(self.computeMGLLandmarks)
        row_landmarks.addWidget(self.button_mgl_compute)
        layout.addLayout(row_landmarks)

        # --- which landmarks the pad moves ---
        row_select = QHBoxLayout()
        row_select.addWidget(QLabel('Selection :'))
        for text, action in (('All', self.selectAllMGL), ('None', self.selectNoMGL),
                             ('R side', self.selectRightMGL), ('L side', self.selectLeftMGL)):
            button = QPushButton(text)
            button.pressed.connect(action)
            row_select.addWidget(button)
        layout.addLayout(row_select)

        # Toggle buttons over three rows : the R side, the midline point on
        # its own, then the L side -- distal to mesial reading left to right.
        point_rows = (
            [name for name in reversed(MGL_ORDER) if name.startswith('LR')],
            ['L0MG'],
            list(reversed([name for name in MGL_ORDER if name.startswith('LL')])),
        )
        for row_names in point_rows:
            row_points = QHBoxLayout()
            row_points.setSpacing(8)
            row_points.addStretch()
            for name in row_names:
                button = QPushButton(self.shortMGLName(name))
                button.setCheckable(True)
                button.setChecked(True)
                button.setToolTip(f'{name} : include in what the joystick moves')
                button.setFixedWidth(34)
                # An explicit checked state : the module stylesheet leaves
                # checked and unchecked buttons looking the same.
                button.setStyleSheet(
                    'QPushButton { background-color: #555555; color: #dddddd; '
                    'border: 1px solid #777777; border-radius: 4px; padding: 3px 0px; }'
                    'QPushButton:checked { background-color: #2e7dd1; color: white; '
                    'border: 1px solid #5dade2; font-weight: bold; }'
                    'QPushButton:disabled { background-color: #3a3a3a; color: #666666; }'
                )
                button.toggled.connect(self.onMGLSelectionChanged)
                self.mgl_checkboxes[name] = button
                row_points.addWidget(button)
            row_points.addStretch()
            layout.addLayout(row_points)

        # --- the joystick and the height it carries ---
        row_pad = QHBoxLayout()
        # The clinician faces the patient : dragging left pushes towards the
        # patient's right (LR), and dragging up pushes towards the crowns.
        # adjust_sign flips the vertical axis accordingly; the horizontal one
        # is flipped where the delta is applied, in onMGLPadMoved.
        self.mgl_pad = JoystickPad(
            outward_right=True,
            adjust_range=MGL_OFFSET_RANGE,
            adjust_sign=-1.0,
            ratio_range=(-MGL_OFFSET_RANGE, MGL_OFFSET_RANGE),
            side_labels=('LR', 'LL'),
            spring_back=True,
            # Twice the default pad : the whole travel is only 12 mm, so
            # every extra pixel is precision under the finger.
            size=2 * PAD_SIZE,
        )
        self.mgl_pad.setValues(0.0, 0.0)
        self.mgl_pad.setDefaults(0.0, 0.0)
        self.mgl_pad.onChanged = self.onMGLPadMoved
        self.mgl_pad.onReleased = self.onMGLPadReleased
        self.mgl_pad.onWheel = self.onMGLPadWheel
        self.mgl_pad.setToolTip(
            'Drag to push the checked landmarks ALONG the mucogingival line : '
            'left towards the LR6 end, right towards the LL6 end, exactly as '
            'the arch faces you. Up pushes towards the crowns, down towards '
            'the vestibule. The knob springs back to the centre : each drag '
            'is one push, they add up. The wheel changes the heights.'
        )
        row_pad.addWidget(self.mgl_pad)

        column_values = QVBoxLayout()
        # Slider to rough out the height, field to type it exactly : both
        # drive the checked landmarks and mirror each other, 0.1 mm per step.
        self.slider_mgl_height_up, self.lineedit_mgl_height_up = self.mglHeightControls(
            column_values, 'up', 'Upper extension (mm)',
            'How far the band climbs from the line towards the teeth, '
            'for the checked landmarks. Both extensions at 0 leave the '
            'landmarks alone, with no surface around them : the registration '
            'then runs on those points only, which is the control case.')
        self.slider_mgl_height_down, self.lineedit_mgl_height_down = self.mglHeightControls(
            column_values, 'down', 'Lower extension (mm)',
            'How far the band descends from the line towards the vestibule, '
            'for the checked landmarks. Both extensions at 0 leave the '
            'landmarks alone, with no surface around them : the registration '
            'then runs on those points only, which is the control case.')
        self.label_mgl_state = QLabel('')
        column_values.addWidget(self.label_mgl_state)
        column_values.addStretch()
        row_pad.addLayout(column_values)
        layout.addLayout(row_pad)

        row_buttons = QHBoxLayout()
        self.button_mgl_copy = QPushButton('Copy the patch of the fix scan')
        self.button_mgl_copy.setToolTip('Apply the offsets and heights of the scan above to this '
                                        'one. The landmarks are not copied : each scan keeps its own.')
        self.button_mgl_copy.pressed.connect(self.copyMGLParameters)
        # The fix scan is the one being copied from, so it has nothing to copy.
        self.button_mgl_copy.setVisible(self.title != 1)
        row_buttons.addWidget(self.button_mgl_copy)
        self.button_mgl_reset = QPushButton('Reset')
        self.button_mgl_reset.setToolTip('Put the checked landmarks back where ALI placed them')
        self.button_mgl_reset.pressed.connect(self.resetMGL)
        row_buttons.addWidget(self.button_mgl_reset)
        self.button_mgl_update = QPushButton('Update')
        self.button_mgl_update.pressed.connect(self.applyMGLPatch)
        row_buttons.addWidget(self.button_mgl_update)
        layout.addLayout(row_buttons)

        self.selectAllMGL()

    # --- selection ---

    @staticmethod
    def shortMGLName(name):
        '''R6..R1, 0, L1..L6 : what fits on a one-row button.'''
        base = name.replace('MG', '')
        if base == 'L0':
            return '0'
        return base.replace('LL', 'L').replace('LR', 'R')

    def selectedMGL(self):
        '''Indices, in MGL_ORDER, of the landmarks the pad acts on.'''
        return [index for index, name in enumerate(MGL_ORDER)
                if self.mgl_checkboxes[name].isChecked()]

    def mglIndices(self):
        '''Row, in the MGL_ORDER-indexed arrays, of each loaded landmark.

        The builder compacts the loaded landmarks while the offset and height
        arrays keep one row per possible name : indexing by name is what keeps
        the L0 checkbox driving the L0 point when a tooth is missing in the
        middle of the arch.
        '''
        return [MGL_ORDER.index(name) for name in self.mgl_names]

    def setMGLSelection(self, names):
        self._syncing = True
        try:
            for name, checkbox in self.mgl_checkboxes.items():
                checkbox.setChecked(name in names)
        finally:
            self._syncing = False
        self.onMGLSelectionChanged()

    def selectAllMGL(self):
        self.setMGLSelection(set(MGL_ORDER))

    def selectNoMGL(self):
        self.setMGLSelection(set())

    def selectLeftMGL(self):
        self.setMGLSelection({name for name in MGL_ORDER if name.startswith('LL')})

    def selectRightMGL(self):
        self.setMGLSelection({name for name in MGL_ORDER if name.startswith('LR')})

    def onMGLSelectionChanged(self, _state=None):
        '''
        The pad and the height field show the average of the selection, so the
        knob always sits where the checked points sit.
        '''
        if self._syncing:
            return
        selected = self.selectedMGL()
        self._syncing = True
        try:
            if selected:
                for side in ('up', 'down'):
                    heights, slider, lineedit = self.mglHeightWidgets(side)
                    mean = float(np.mean(heights[selected]))
                    lineedit.setText(f'{mean:.1f}')
                    slider.setValue(int(round(mean * 10)))
            # The pad is relative and rests at the centre : only the origin
            # follows it, the knob is never parked at a mean that could
            # saturate the travel.
            self._mgl_pad_origin = (self.mgl_pad.ratio, self.mgl_pad.adjust)
            self.label_mgl_state.setText(f'{len(selected)} / {len(MGL_ORDER)} selected')
        finally:
            self._syncing = False

    # --- edition ---

    def onMGLPadMoved(self, pad):
        '''
        The joystick moved : every checked landmark takes the same step, so the
        differences the user already dialled in are kept.
        '''
        if self._syncing:
            return
        selected = self.selectedMGL()
        if not selected:
            # Say why nothing moves instead of silently doing nothing.
            self.label_mgl_state.setText('0 selected : check a point below to move it')
            return
        delta_tangent = pad.ratio - self._mgl_pad_origin[0]
        delta_apical = pad.adjust - self._mgl_pad_origin[1]
        self._mgl_pad_origin = (pad.ratio, pad.adjust)
        # Dragging left must push towards the patient's right, i.e. towards
        # LR6, which is the POSITIVE end of the tangent axis : flip the sign.
        self.mgl_tangent[selected] -= delta_tangent
        self.mgl_apical[selected] += delta_apical
        self.markPreviewDirty()

    def onMGLPadReleased(self, pad):
        '''The knob sprang back to the centre : follow it, without a delta.'''
        self._mgl_pad_origin = (pad.ratio, pad.adjust)

    def mglHeightControls(self, layout, side, title, tooltip):
        '''One height : a label, a slider and a field mirroring each other.'''
        layout.addWidget(QLabel(title))
        row = QHBoxLayout()
        slider = QSlider(Qt.Horizontal)
        slider.setRange(int(MIN_HEIGHT * 10), int(MAX_HEIGHT * 10))
        slider.setValue(int(DEFAULT_HEIGHT * 10))
        slider.setToolTip(tooltip)
        slider.valueChanged.connect(partial(self.onMGLHeightSlid, side))
        row.addWidget(slider)
        lineedit = QLineEdit(f'{DEFAULT_HEIGHT:.1f}')
        lineedit.setMaximumWidth(56)
        lineedit.setToolTip(tooltip)
        lineedit.textEdited.connect(partial(self.onMGLHeightEdited, side))
        row.addWidget(lineedit)
        layout.addLayout(row)
        return slider, lineedit

    def mglHeightWidgets(self, side):
        '''The array, slider and field of one side of the band.'''
        if side == 'up':
            return self.mgl_heights_up, self.slider_mgl_height_up, self.lineedit_mgl_height_up
        return self.mgl_heights_down, self.slider_mgl_height_down, self.lineedit_mgl_height_down

    def onMGLHeightSlid(self, side, value):
        '''A height slider moved : a tenth of a millimetre per step.'''
        if self._syncing:
            return
        selected = self.selectedMGL()
        if not selected:
            return
        heights, _slider, lineedit = self.mglHeightWidgets(side)
        height = value / 10.0
        heights[selected] = height
        self._syncing = True
        try:
            lineedit.setText(f'{height:.1f}')
        finally:
            self._syncing = False
        self.markPreviewDirty()

    def onMGLPadWheel(self, _pad, steps):
        '''The wheel raises or lowers both heights of the checked landmarks;
        the two fields are there for setting each side on its own.'''
        selected = self.selectedMGL()
        if not selected:
            return
        for heights in (self.mgl_heights_up, self.mgl_heights_down):
            heights[selected] = np.clip(
                heights[selected] + 0.5 * steps, MIN_HEIGHT, MAX_HEIGHT)
        self._syncing = True
        try:
            for side in ('up', 'down'):
                heights, slider, lineedit = self.mglHeightWidgets(side)
                mean = float(np.mean(heights[selected]))
                lineedit.setText(f'{mean:.1f}')
                slider.setValue(int(round(mean * 10)))
        finally:
            self._syncing = False
        self.markPreviewDirty()

    def onMGLHeightEdited(self, side, _text=None):
        '''A height typed in applies to every checked landmark, on one side of
        the line only : towards the crown or towards the vestibule.'''
        if self._syncing:
            return
        selected = self.selectedMGL()
        heights, slider, lineedit = self.mglHeightWidgets(side)
        height = self.readFloat(lineedit)
        if height is None or not selected:
            return  # half-typed number, wait for the rest
        clamped = min(max(height, MIN_HEIGHT), MAX_HEIGHT)
        heights[selected] = clamped
        self._syncing = True
        try:
            slider.setValue(int(round(clamped * 10)))
        finally:
            self._syncing = False
        self.markPreviewDirty()

    def resetMGL(self):
        '''Undo every offset and height on the checked landmarks.'''
        selected = self.selectedMGL()
        if not selected:
            return
        self.mgl_tangent[selected] = 0.0
        self.mgl_apical[selected] = 0.0
        self.mgl_heights_up[selected] = DEFAULT_HEIGHT
        self.mgl_heights_down[selected] = DEFAULT_HEIGHT
        self.onMGLSelectionChanged()
        self.markPreviewDirty()

    # --- landmarks ---

    def selectMGLLandmarks(self):
        path = QFileDialog.getOpenFileName(slicer.util.mainWindow(), 'Open the MG landmarks', '', 'Markups (*.json *.mrk.json)')
        if path:
            self.lineedit_mgl_landmarks.setText(path)
            self.loadMGLLandmarks()

    def loadMGLLandmarks(self):
        '''Read the landmark file and hand it to the patch builder.'''
        path = self.lineedit_mgl_landmarks.text.strip()
        if not path or not os.path.isfile(path):
            return False
        if self.surf is None:
            self.viewScan()
        if self.surf is None:
            return False

        try:
            self.mgl_landmarks = ReadLandmarks(path)
        except Exception as error:
            logger.error("Could not read the MG landmarks (%s)", type(error).__name__)
            self.warning(f'This landmark file cannot be read.\n{error}')
            return False

        # The displayed mesh is in RAS : Slicer converts model files on load
        # (a .vtk with no metadata is assumed LPS), while ReadLandmarks reads
        # the raw positions of the json. Flip LPS landmarks the way Slicer's
        # own markups loader would, or the curve is a mirror of the arch.
        with open(path) as handle:
            system = json.load(handle)['markups'][0].get('coordinateSystem', 'LPS')
        if system.upper() == 'LPS':
            for name, position in self.mgl_landmarks.items():
                self.mgl_landmarks[name] = position * np.array([-1.0, -1.0, 1.0])

        # The mesh was then centered by viewScan (the matrix is kept) : bring
        # the landmarks along, or the curve is built beside the scan.
        matrix = self.getMatrix()
        if matrix is not None and self.camera:
            for name, position in self.mgl_landmarks.items():
                moved = matrix.MultiplyPoint((*position, 1.0))
                self.mgl_landmarks[name] = np.array(moved[:3])

        if not self.mgl_builder.prepare(self.surf.GetPolyData(), self.mgl_landmarks):
            self.warning(self.mgl_builder.error or 'The MG landmarks do not fit this scan.')
            return False

        self.mgl_names = self.mgl_builder.names()
        for name, checkbox in self.mgl_checkboxes.items():
            checkbox.setEnabled(name in self.mgl_names)
            if name not in self.mgl_names:
                checkbox.setChecked(False)
        self.showMGLLandmarks()
        self.markPreviewDirty()

        # Say which points ALI doubted rather than dropping them silently: the
        # curve is then drawn on fewer landmarks than the file holds, and the
        # user is the one who knows whether that stretch matters.
        doubtful = DoubtfulLandmarks(path)
        if doubtful:
            self.label_mgl_state.setText(
                f'{len(doubtful)} landmark(s) left out : {", ".join(sorted(doubtful))}')
            logger.info(f"MG landmarks left out of the curve: {doubtful}")
        return True

    def showMGLLandmarks(self):
        '''Show the MG points on the scan, at their joystick-moved positions.

        They are displayed as soon as the landmarks are loaded, follow the
        offsets the user dials in, and are locked : the joystick is what moves
        them, a mouse drag would be invisible to the patch engine.

        The positions shown are the moved points snapped back onto the mesh:
        the raw offsets leave the surface, and a point floating in the air or
        buried in the scan says nothing about where the band will be.
        '''
        if not self.mgl_builder.ready:
            return
        rows = self.mglIndices()
        positions = self.mgl_builder.snappedLandmarks(
            np.zeros(len(rows)), self.mgl_apical[rows],
            tangent_offsets=self.mgl_tangent[rows])

        node = self.mgl_markups_node
        if node is None or node.GetScene() is None:
            node = slicer.mrmlScene.AddNewNodeByClass(
                'vtkMRMLMarkupsFiducialNode', f'MG landmarks {self.title}')
            node.SetSaveWithScene(False)
            node.SetLocked(True)
            node.CreateDefaultDisplayNodes()
            display = node.GetDisplayNode()
            display.SetTextScale(2.5)
            display.SetGlyphScale(1.5)
            display.SetSelectedColor(1.0, 0.85, 0.0)
            display.SetPointLabelsVisibility(True)
            # A point on the far side of the arch stays faintly visible
            # instead of vanishing behind the scan.
            display.SetOccludedVisibility(True)
            display.SetOccludedOpacity(0.4)
            view = self.previewViewNode()
            if view:
                display.SetViewNodeIDs([view.GetID()])
            self.mgl_markups_node = node

        if node.GetNumberOfControlPoints() == len(positions):
            for index, position in enumerate(positions):
                node.SetNthControlPointPosition(index, *position)
        else:
            node.RemoveAllControlPoints()
            for name, position in zip(self.mgl_names, positions):
                node.AddControlPoint(vtk.vtkVector3d(*position), name.replace('MG', ''))
        node.SetDisplayVisibility(1)

    def computeMGLLandmarks(self):
        '''Predict the MG landmarks of this scan with the ALI_IOS tool.'''
        if busy():
            return
        path = str(self.lineedit.text)
        if not os.path.isfile(path):
            self.warning('Select the scan first.')
            return

        if not ensureTools(LANDMARK_TOOL):
            return

        # Patient landmarks: the folder is removed as soon as the file is read,
        # whatever happens, not left in the temp folder.
        output = tempfile.mkdtemp(prefix='FlexReg_MGL_landmarks_')
        try:
            arguments = {'networks': ['Mucogingival'], 'landmarks': list(MGL_ORDER)}
            ok, _elapsed = run_tool(LANDMARK_TOOL, arguments, output, self.label_time,
                                    'Predicting the MG landmarks with ALI_IOS',
                                    files={'input': path})
            if not ok:
                return

            produced = sorted(
                os.path.join(root, name)
                for root, _dirs, files in os.walk(output) for name in files
                if name.endswith('.json') and name != 'run_report.json')
            if not produced:
                self.warning('ALI_IOS did not produce any landmark file, see the log for details.')
                return

            self.label_time.setText('MG landmarks predicted')
            self.lineedit_mgl_landmarks.setText(produced[0])
            loaded = self.loadMGLLandmarks()
        finally:
            shutil.rmtree(output, ignore_errors=True)
        # The landmarks live in memory now: the path of a file that is gone
        # would only be a dead entry in the box.
        self.lineedit_mgl_landmarks.setText('')
        if loaded and len(self.mgl_names) < len(MGL_ORDER):
            missing = [name for name in MGL_ORDER if name not in self.mgl_names]
            self.warning(
                f'ALI only placed {len(self.mgl_names)} of the {len(MGL_ORDER)} MG landmarks.\n'
                f'Missing : {", ".join(missing)}.\n\n'
                'A landmark is only placed when its tooth has a label in the '
                'segmentation of the scan (Universal_ID / PredictedID). Check '
                'that the scan is segmented tooth by tooth with universal '
                'numbering, and see the ALI log for details.'
            )

    def refreshMGLPreview(self):
        '''Repaint the band for the current offsets and heights.'''
        if not self.mgl_builder.ready:
            return
        rows = self.mglIndices()
        labels, _samples = self.mgl_builder.compute(
            np.zeros(len(rows)), self.mgl_apical[rows],
            self.mgl_heights_up[rows], self.mgl_heights_down[rows],
            tangent_offsets=self.mgl_tangent[rows],
        )
        self.showMGLPreview(labels)
        self.showMGLLandmarks()

    def showMGLPreview(self, labels):
        polydata = self.surf.GetPolyData()
        array = self.mgl_builder.toArray(labels, MGL_PREVIEW_ARRAY_NAME)
        polydata.GetPointData().AddArray(array)
        polydata.GetPointData().SetActiveScalars(MGL_PREVIEW_ARRAY_NAME)
        display = self.surf.GetDisplayNode()
        if display is not None:
            display.SetActiveScalarName(MGL_PREVIEW_ARRAY_NAME)
            display.SetScalarVisibility(True)
        polydata.Modified()

    def clearMGLPreview(self):
        if (self.mgl_markups_node is not None
                and self.mgl_markups_node.GetScene() is not None):
            self.mgl_markups_node.SetDisplayVisibility(0)
        if self.surf is None:
            return
        polydata = self.surf.GetPolyData()
        if polydata.GetPointData().GetArray(MGL_PREVIEW_ARRAY_NAME):
            polydata.GetPointData().RemoveArray(MGL_PREVIEW_ARRAY_NAME)
            polydata.Modified()

    def applyMGLPatch(self):
        '''
        Write the patch into the scan. The band is computed here rather than by
        the CLI: it needs no GPU, so what the user sees is exactly what is
        written.
        '''
        if busy():
            return
        if not self.checkArchMatchesScan():
            return
        if not self.mgl_builder.ready:
            self.warning('Load or compute the MG landmarks first.')
            return

        rows = self.mglIndices()
        labels, _samples = self.mgl_builder.compute(
            np.zeros(len(rows)), self.mgl_apical[rows],
            self.mgl_heights_up[rows], self.mgl_heights_down[rows],
            tangent_offsets=self.mgl_tangent[rows],
        )
        if labels.sum() == 0:
            self.warning('The patch is empty, raise the height or move the '
                         'landmarks off the crowns.')
            return

        path = str(self.lineedit.text)
        reader = vtk.vtkPolyDataReader()
        reader.SetFileName(path)
        reader.Update()
        polydata = reader.GetOutput()

        if polydata.GetNumberOfPoints() != len(labels):
            self.warning('The scan on disk no longer matches the one displayed.')
            return

        polydata.GetPointData().AddArray(self.mgl_builder.toArray(labels, MGL_ARRAY_NAME))

        # For a future training set : keep the refined line itself, not only
        # its band. Vertex ids are coordinate-free, so everything is stored
        # against the file's own geometry, inside the file.
        ids = self.mgl_builder.snappedLandmarkIds(
            np.zeros(len(rows)), self.mgl_apical[rows],
            tangent_offsets=self.mgl_tangent[rows])
        field = polydata.GetFieldData()
        for name, values, dtype in (
                ('MGL_landmark_ids', ids, np.int64),
                ('MGL_landmark_slots', rows, np.int64),
                ('MGL_offsets_tangent', self.mgl_tangent[rows], np.float64),
                ('MGL_offsets_apical', self.mgl_apical[rows], np.float64),
                ('MGL_heights_crown', self.mgl_heights_up[rows], np.float64),
                ('MGL_heights_vestibule', self.mgl_heights_down[rows], np.float64)):
            array = numpy_to_vtk(np.asarray(values, dtype=dtype), deep=True)
            array.SetName(name)
            field.AddArray(array)

        writer = vtk.vtkPolyDataWriter()
        writer.SetFileName(path)
        writer.SetInputData(polydata)
        writer.Write()

        # The same points as a markups file, in the naming and coordinates of
        # the training annotations : ready to join the corpus.
        markups_path = path.rsplit('.vtk', 1)[0] + '_MG_edited.mrk.json'
        WriteLandmarks(markups_path, self.mgl_names,
                       [polydata.GetPoint(point_id) for point_id in ids])
        logger.info("Refined MGL line saved for training")

        # The scene node carries it too: that is what the registration reads to
        # know the patch exists, and what the user is left looking at.
        displayed = self.surf.GetPolyData()
        displayed.GetPointData().AddArray(self.mgl_builder.toArray(labels, MGL_ARRAY_NAME))
        displayed.GetPointData().SetActiveScalars(MGL_ARRAY_NAME)
        display = self.surf.GetDisplayNode()
        if display is not None:
            display.SetActiveScalarName(MGL_ARRAY_NAME)
            display.SetScalarVisibility(True)
        displayed.Modified()

        self.preview_dirty = False
        self.button_mgl_update.setText('Update')
        logger.info(f"Wrote the {MGL_ARRAY_NAME} patch of {int(labels.sum())} points")

    def warning(self, text):
        qt.QMessageBox.warning(slicer.util.mainWindow(), 'Warning', text)

    def handleStackedWidgetChange(self, index):
        # When stackedWidget change of page, this is called.
        # Check if the new page is page 0 (index 0) and called hideLandmark if its the case.
        if index == 0:
            self.clearMGLPreview()
            self.hideLandmark()
            self.schedulePreview()
        elif index == 2:
            self.clearPreview()
            self.hideLandmark()
            self.schedulePreview()
        else :
            # The joystick preview has no meaning in the drawn-curve mode.
            self.clearPreview()
            self.clearMGLPreview()
            self.viewLandmark()

    def onCheckboxStateChanged(self):
        ''''
        Change state when checkbox is True
        '''
        if self.add_patch.isChecked():
            self.combobox_patch.setDisabled(True)
            self.delete_patch.setDisabled(True)
        else:
            self.combobox_patch.setDisabled(False)
            self.delete_patch.setDisabled(False)

    def getMainWidget(self):
        return self.main_widget
    
    def getName(self):
        return "WidgetParameter"
    
    def getSurf(self):
        return self.surf
    
    def changeMode(self,index):
        self.stackedWidget.setCurrentIndex(index)

    def isLowerArch(self):
        return self.lower_arch

    def scanIsLower(self):
        '''Which arch the loaded scan actually is, read from its segmentation.

        The lower teeth carry Universal_ID 18 to 31 and the upper ones 2 to 15,
        so the labels say it without trusting the file name.
        '''
        if self.surf is None:
            return None
        point_data = self.surf.GetPolyData().GetPointData()
        for name in ("Universal_ID", "PredictedID", "UniversalID"):
            scalars = point_data.GetScalars(name) or point_data.GetArray(name)
            if scalars is not None:
                labels = vtk_to_numpy(scalars)
                lower = int(np.isin(labels, range(18, 32)).sum())
                upper = int(np.isin(labels, range(2, 16)).sum())
                if lower == upper:
                    return None
                return lower > upper
        return None

    def checkArchMatchesScan(self):
        '''Warn when the scan is not the arch the panel is set to.

        The two patches are not interchangeable: the palate does not exist on a
        mandible, and the mucogingival model was only trained on one.
        '''
        is_lower = self.scanIsLower()
        if is_lower is None:
            return True
        if is_lower == self.isLowerArch():
            return True

        scan_arch = "lower" if is_lower else "upper"
        chosen = "lower" if self.isLowerArch() else "upper"
        self.warning(f'This scan is a {scan_arch} arch but the module is set to the '
                     f'{chosen} arch.\nSwitch the arch selector at the top before going on.')
        return False

    def setArch(self, lower):
        '''
        Applied from the module-level arch selector, to every scan at once.
        Upper keeps the two ways of drawing the palatal patch; lower has a
        single one, built from the landmarks, so the method selector goes away.
        '''
        self.lower_arch = lower
        self.combobox_choice_method.setVisible(not lower)
        if self.surf is not None:
            self.checkArchMatchesScan()
        self.stackedWidget.setCurrentIndex(2 if lower else self.combobox_choice_method.currentIndex)
        for widget in (self.label_patch, self.combobox_patch,
                       self.add_patch, self.label_addpatch, self.delete_patch):
            widget.setVisible(False if lower else widget.isVisible())

    def getPath(self):
        return self.lineedit.text
    
    def getTitle(self):
        return self.title
    
    def getCurve(self):
        return self.curve
    
    def getMiddle(self):
        return self.middle_point
    
    def getMatrix(self):
        return self.matrix
    
    def setCamera(self,b:bool):
        self.camera=b

    def deletPatch(self):
        '''
        Delete the selected patch from the scan file and renumber the ones after it.
        '''
        if busy():
            return
        index = int(self.combobox_patch.currentText)
        start_time = time.time()
        delete_patch_in_file(str(self.lineedit.text), index)
        elapsed_time = time.time() - start_time
        self.label_time.setVisible(True)
        self.label_time.setText(f"Patch deleted, time : {round(float(elapsed_time),2)}s")
        self.viewScan()
        index_c = self.combobox_patch.findText(str(int(self.addItemsCombobox())-1))
        if index_c!=0:
            self.combobox_patch.removeItem(index_c)
        self.displaySegmentation(self.surf)

    def testFile(self):
        '''
        Fill this scan panel -- and the output folder, when it is still empty
        -- with the FlexReg test files, then show the scan.

        The panel number picks the file: T1 for the fixed scan, T2 for the
        moving one. The arch selector does not, and cannot: the test set holds
        a single pair of surfaces, so both arches are served the same pair.

        The files are put once into the Slicer downloads and worked on there:
        Update writes the patch into the scan file, and the installed test
        files are shared by every Slicer on this computer. They come from the
        tools installed here, or from the server the tools run on.
        '''
        if busy():
            return
        name = f"T{self.title}_test_file.vtk"
        dataset = os.path.join(self.SlicerDownloadPath, TEST_FILES_DIRECTORY, TEST_FILES)
        path_file = os.path.join(dataset, name)
        if not os.path.isfile(path_file):
            try:
                fetch_test_files(dataset, self.label_time)
            except Exception as error:  # noqa: BLE001 -- shown to the user
                self.warning(f"The FlexReg test files could not be fetched:\n\n{error}\n\n"
                             "With the tools on this computer, install FlexReg with its "
                             "test files from the SADT Tools Manager.")
                return
            if not os.path.isfile(path_file):
                self.warning(f"The FlexReg test files hold no {name}.")
                return
        self.lineedit.setText(path_file)

        # The output was never filled in, and the registration asks for it.
        if self.output_line_edit is not None and not self.output_line_edit.text:
            destination = os.path.join(self.SlicerDownloadPath, TEST_OUTPUT_DIRECTORY)
            os.makedirs(destination, exist_ok=True)
            self.output_line_edit.setText(destination)

        self.viewScan()

    def displayParamater(self,layout,number,parameter,corner,outward_right):
        '''
        One corner of the patch : a joystick pad plus the values it drives.
        The pad and the line edits stay in sync in both directions, so the
        numbers remain readable and typeable.
        '''
        label_teeth= QLabel(f'Teeth {number}')
        lineedit_teeth= QLineEdit(str(parameter[0]))
        label_ratio= QLabel('Ratio (R-L)')
        lineedit_ratio= QLineEdit(str(parameter[1]))
        label_adjust = QLabel('Adjust (A-P)')
        lineedit_adjust = QLineEdit(str(parameter[2]))

        for lineedit in (lineedit_teeth, lineedit_ratio, lineedit_adjust):
            lineedit.setMaximumWidth(64)

        pad = JoystickPad(outward_right=outward_right, adjust_range=ADJUST_RANGE,
                          adjust_sign=ADJUST_SIGN[corner])
        pad.setValues(float(parameter[1]), float(parameter[2]))
        pad.setDefaults(float(parameter[1]), float(parameter[2]))
        pad.onChanged = partial(self.onPadMoved, corner)

        layout.addWidget(pad,0,0,3,1)
        layout.addWidget(label_teeth,0,1)
        layout.addWidget(lineedit_teeth,0,2)
        layout.addWidget(label_ratio,1,1)
        layout.addWidget(lineedit_ratio,1,2)
        layout.addWidget(label_adjust,2,1)
        layout.addWidget(lineedit_adjust,2,2)

        self.pads[corner] = pad
        self.fields[corner] = (lineedit_teeth, lineedit_ratio, lineedit_adjust)

        lineedit_ratio.textChanged.connect(partial(self.onFieldEdited, corner))
        lineedit_adjust.textChanged.connect(partial(self.onFieldEdited, corner))
        lineedit_teeth.textChanged.connect(partial(self.onTeethEdited, corner))

        return lineedit_teeth, lineedit_ratio, lineedit_adjust

    def displayShift(self,layout):
        '''
        The translation pad : it slides the whole patch without touching its
        shape. Each corner is an affine combination of two tooth centroids
        whose weights sum to 1, so the same vector added to all four centroids
        comes straight back out of the interpolation and every corner moves
        together. Both axes are millimetres in the oriented frame : horizontal
        towards the patient's right or left, vertical anterior or posterior.
        '''
        label_title = QLabel('Move the whole patch')
        label_lr = QLabel('Shift (R-L)')
        lineedit_lr = QLineEdit('0.0')
        label_ap = QLabel('Shift (A-P)')
        lineedit_ap = QLineEdit('0.0')

        for lineedit in (lineedit_lr, lineedit_ap):
            lineedit.setMaximumWidth(64)

        # The horizontal axis is millimetres here, not a ratio, and both of its
        # ends are named : the left column of the panel holds the teeth on the
        # patient's right.
        pad = JoystickPad(outward_right=True, adjust_range=SHIFT_RANGE, size=SHIFT_PAD_SIZE,
                          ratio_range=(-SHIFT_RANGE, SHIFT_RANGE), side_labels=('R', 'L'))
        pad.setToolTip(
            'Drag to slide the whole patch. Its shape and size do not change.\n'
            'Horizontal : towards the patient right or left, in mm\n'
            'Vertical : anterior or posterior, in mm\n'
            'Ctrl+drag : five times finer\n'
            'Wheel : antero-posterior step, Shift+wheel : medio-lateral step\n'
            'Arrow keys : one step, double-click : back to no shift'
        )
        pad.setDefaults(0.0, 0.0)
        pad.onChanged = self.onShiftPadMoved

        self.button_copy = QPushButton('Copy the parameters of the fix scan')
        self.button_copy.setToolTip('Read every teeth, ratio, adjust and shift value of the '
                                    'scan above and apply them here.')
        self.button_copy.pressed.connect(self.copyParameters)
        # The fix scan is the one being copied from, so it has nothing to copy.
        self.button_copy.setVisible(self.title != 1)

        layout.addWidget(pad,0,0,4,1)
        layout.addWidget(label_title,0,1,1,2)
        layout.addWidget(label_lr,1,1)
        layout.addWidget(lineedit_lr,1,2)
        layout.addWidget(label_ap,2,1)
        layout.addWidget(lineedit_ap,2,2)
        layout.addWidget(self.button_copy,3,1,1,2)

        self.shift_pad = pad

        lineedit_lr.textChanged.connect(self.onShiftFieldEdited)
        lineedit_ap.textChanged.connect(self.onShiftFieldEdited)

        return lineedit_lr, lineedit_ap


    # ---- live preview ---------------------------------------------------

    def onPadMoved(self, corner, pad):
        '''A joystick moved : mirror it into the fields and repaint the patch.'''
        if self._syncing:
            return
        self._syncing = True
        try:
            _, lineedit_ratio, lineedit_adjust = self.fields[corner]
            lineedit_ratio.setText(f'{pad.ratio:.3f}')
            lineedit_adjust.setText(f'{pad.adjust:.2f}')
        finally:
            self._syncing = False
        self.markPreviewDirty()

    def onFieldEdited(self, corner, _text=None):
        '''A value was typed : mirror it into the joystick.'''
        if self._syncing:
            return
        _, lineedit_ratio, lineedit_adjust = self.fields[corner]
        ratio = self.readFloat(lineedit_ratio)
        adjust = self.readFloat(lineedit_adjust)
        if ratio is None or adjust is None:
            return  # half-typed number, wait for the rest
        self._syncing = True
        try:
            self.pads[corner].setValues(ratio, adjust)
        finally:
            self._syncing = False
        self.markPreviewDirty()

    def onTeethEdited(self, corner, _text=None):
        '''A different tooth invalidates the cached centroids.'''
        self.preview.clear()
        self.markPreviewDirty()

    def onShiftPadMoved(self, pad):
        '''The translation pad moved : mirror it into the two shift fields.'''
        if self._syncing:
            return
        self._syncing = True
        try:
            self.lineedit_shift_lr.setText(f'{pad.ratio:.2f}')
            self.lineedit_shift_ap.setText(f'{pad.adjust:.2f}')
        finally:
            self._syncing = False
        self.markPreviewDirty()

    def onShiftFieldEdited(self, _text=None):
        '''A shift was typed : mirror it into the translation pad.'''
        if self._syncing:
            return
        shift_lr, shift_ap = self.readFloat(self.lineedit_shift_lr), self.readFloat(self.lineedit_shift_ap)
        if shift_lr is None or shift_ap is None:
            return  # half-typed number, wait for the rest
        self._syncing = True
        try:
            self.shift_pad.setValues(shift_lr, shift_ap)
        finally:
            self._syncing = False
        self.markPreviewDirty()

    def shiftValues(self):
        '''
        Translation of the whole patch, in mm : (medio-lateral,
        antero-posterior). The fields are what counts, so that a value typed
        beyond the travel of the pad is still honoured; the pad only stands in
        while a number is half-typed.
        '''
        shift_lr, shift_ap = self.readFloat(self.lineedit_shift_lr), self.readFloat(self.lineedit_shift_ap)
        return (self.shift_pad.ratio if shift_lr is None else shift_lr,
                self.shift_pad.adjust if shift_ap is None else shift_ap)

    # ---- copying one scan onto another ----------------------------------

    def sourceWidget(self):
        '''The scan the Copy button reads from : the first one that is not us.'''
        for widget in self.scans:
            if widget is not self:
                return widget
        return None

    def parameterValues(self):
        '''Every value of the patch panel, as the text of its field.'''
        values = {corner: tuple(field.text for field in fields)
                  for corner, fields in self.fields.items()}
        values['shift'] = (self.lineedit_shift_lr.text, self.lineedit_shift_ap.text)
        return values

    def setParameterValues(self, values):
        '''
        Write values in through the line edits : their textChanged already
        mirrors them into the pads and schedules the preview. Untouched fields
        are left alone, so copying the same teeth does not throw away the
        cached centroids.
        '''
        for corner, fields in self.fields.items():
            for field, text in zip(fields, values[corner]):
                if field.text != text:
                    field.setText(text)

        for field, text in zip((self.lineedit_shift_lr, self.lineedit_shift_ap), values['shift']):
            if field.text != text:
                field.setText(text)

    def copyParameters(self):
        '''Take every value of the fix scan and apply it to this one.'''
        source = self.sourceWidget()
        if source is None:
            return
        self.setParameterValues(source.parameterValues())

    def mglParameterValues(self):
        '''The hand-set part of the mucogingival patch : offsets and heights.'''
        return (self.mgl_tangent.copy(), self.mgl_apical.copy(),
                self.mgl_heights_up.copy(), self.mgl_heights_down.copy())

    def copyMGLParameters(self):
        '''
        Take the offsets and heights of the fix scan and apply them here. The
        landmarks themselves are not copied : each scan keeps its own, so the
        same adjustments land on this scan's mucogingival line.
        '''
        source = self.sourceWidget()
        if source is None:
            return
        (self.mgl_tangent, self.mgl_apical,
         self.mgl_heights_up, self.mgl_heights_down) = source.mglParameterValues()
        self.onMGLSelectionChanged()
        self.markPreviewDirty()

    def readFloat(self, lineedit):
        try:
            return float(lineedit.text)
        except ValueError:
            return None

    def teethMapping(self):
        '''Corner -> tooth number, in the order butterflyPatch expects.'''
        try:
            return {
                'anterior_left': int(self.lineedit_teeth_left_top.text),
                'anterior_right': int(self.lineedit_teeth_right_top.text),
                'posterior_left': int(self.lineedit_teeth_left_bot.text),
                'posterior_right': int(self.lineedit_teeth_right_bot.text),
            }
        except ValueError:
            return None

    def markPreviewDirty(self):
        self.preview_dirty = True
        button = (self.button_mgl_update if self.stackedWidget.currentIndex == 2
                  else self.button_update)
        button.setText('Update   (preview not applied)')
        self.schedulePreview()

    def schedulePreview(self):
        '''
        Coalesce the redraws : a drag fires far more events than the preview
        needs, and one pending pass is always enough.
        '''
        if not self.preview_timer.isActive():
            self.preview_timer.start(15)

    def refreshPreview(self):
        if self.surf is None:
            return
        try:
            page = self.stackedWidget.currentIndex
        except ValueError:
            # the panel was closed while a redraw was still pending
            return
        if page == 2:
            self.refreshMGLPreview()
            return
        if page != 0:
            return

        teeth = self.teethMapping()
        if teeth is None:
            return

        if not self.preview.matches(teeth):
            if not self.preview.prepare(self.surf.GetPolyData(), teeth):
                self.setPreviewAvailable(False, self.preview.error)
                return
            self.setPreviewAvailable(True)
            self.alignPads()

        ratios = {corner: pad.ratio for corner, pad in self.pads.items()}
        adjusts = {corner: pad.adjust for corner, pad in self.pads.items()}

        try:
            contour, labels, _ = self.preview.compute(ratios, adjusts, self.shiftValues(),
                                                      with_fill=self.preview_dirty)
        except Exception as error:
            logging.warning(f'FlexReg : preview failed ({error})')
            return

        self.showContour(contour)
        if self.preview_dirty:
            self.showPreviewFill(labels)

    def alignPads(self):
        '''
        Point each pad's OUT side at the real exterior of the arch, read from
        the centroids rather than assumed from the grid position -- the teeth
        numbers are editable.
        '''
        for corner, centroid in self.preview.centroids().items():
            if corner in self.pads:
                self.pads[corner].setOutwardRight(centroid[0] > 0)

    def setPreviewAvailable(self, available, message=None):
        for pad in list(self.pads.values()) + [self.shift_pad]:
            pad.setPreviewEnabled(available)
        self.label_preview.setVisible(not available)
        if not available:
            self.label_preview.setText(f'No live preview : {message}')

    def previewViewNode(self):
        view_nodes = slicer.mrmlScene.GetNodesByClass('vtkMRMLViewNode')
        view_nodes.UnRegister(None)
        if view_nodes.GetNumberOfItems() >= self.title:
            return view_nodes.GetItemAsObject(self.title - 1)
        return None

    def showContour(self, polydata):
        if self.preview_node is None:
            node = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLModelNode', f'FlexReg preview {self.title}')
            node.SetSaveWithScene(False)
            node.CreateDefaultDisplayNodes()

            display = node.GetDisplayNode()
            display.SetColor(1.0, 0.78, 0.05)
            display.SetLineWidth(3)
            display.SetScalarVisibility(False)
            display.SetLighting(False)
            display.SetSelectable(False)

            view = self.previewViewNode()
            if view:
                display.SetViewNodeIDs([view.GetID()])

            self.preview_node = node

        self.preview_node.SetAndObservePolyData(polydata)

    def showPreviewFill(self, labels):
        '''
        Paint the approximate patch on the scan itself, under a name of its
        own so the real Butterfly array is left untouched.
        '''
        polydata = self.surf.GetPolyData()
        array = numpy_to_vtk(labels, deep=1)
        array.SetName('ButterflyPreview')
        polydata.GetPointData().AddArray(array)

        display = self.surf.GetModelDisplayNode()
        if display:
            display.SetActiveScalarName('ButterflyPreview')
            display.SetScalarRangeFlag(slicer.vtkMRMLDisplayNode.UseManualScalarRange)
            display.SetScalarRange(0.0, 1.0)
            display.SetScalarVisibility(True)
        polydata.Modified()

    def clearPreviewFill(self):
        '''Hand the display back to the real patch.'''
        if self.surf is None:
            return
        polydata = self.surf.GetPolyData()
        if polydata is None:
            return
        if polydata.GetPointData().GetArray('ButterflyPreview'):
            polydata.GetPointData().RemoveArray('ButterflyPreview')
        display = self.surf.GetModelDisplayNode()
        if display and polydata.GetPointData().GetArray('Butterfly'):
            display.SetActiveScalarName('Butterfly')

    def clearPreview(self):
        self.preview_timer.stop()
        self.clearPreviewFill()
        if self.preview_node is not None:
            slicer.mrmlScene.RemoveNode(self.preview_node)
            self.preview_node = None
        self.preview.clear()
        self.preview_dirty = False
        self.button_update.setText('Update')


    def selectFile(self):
        if busy():
            return
        path_file = QFileDialog.getOpenFileName(self.parent,'Open a file','', 'Surfaces (*.vtk *.stl)')

        self.lineedit.setText(path_file)

    def sceneModels(self):
        '''Models of the scene this scan could use.

        FlexReg's own working copies and previews are pinned to one of its
        views, so a model restricted to specific views is one of ours and is
        left out; a user's model shows everywhere and has no such restriction.
        '''
        models = []
        for node in slicer.util.getNodesByClass('vtkMRMLModelNode'):
            if node.GetHideFromEditors() or node.GetPolyData() is None:
                continue
            display = node.GetDisplayNode()
            if display is not None and display.GetViewNodeIDs():
                continue
            models.append(node)
        return models

    def selectSceneModel(self):
        '''Offer the models already loaded in the scene as this scan.'''
        if busy():
            return
        models = self.sceneModels()
        if not models:
            self.warning('No model is loaded in the scene.')
            return

        menu = qt.QMenu(self.button_scene)
        for node in models:
            storage = node.GetStorageNode()
            path = storage.GetFullNameFromFileName() if storage else None
            if path and os.path.isfile(path) and path.endswith('.vtk'):
                hint = path
            else:
                hint = 'no .vtk file, a copy will be written'
            action = menu.addAction(f'{node.GetName()}   ({hint})')
            action.triggered.connect(partial(self.useSceneModel, node.GetID()))
        menu.exec_(qt.QCursor.pos())

    def useSceneModel(self, node_id, _checked=False):
        '''
        Use a model already loaded in the scene as this scan. The whole
        pipeline works on files, so the node's own file is used when it is a
        readable .vtk; otherwise a .vtk snapshot of the node is written first.
        '''
        if busy():
            return
        node = slicer.mrmlScene.GetNodeByID(node_id)
        if node is None or node.GetPolyData() is None:
            return

        storage = node.GetStorageNode()
        path = storage.GetFullNameFromFileName() if storage else None
        if not path or not os.path.isfile(path) or not path.endswith('.vtk'):
            path = self.exportNodeToVtk(node)
            logger.info("A scene model was written to a .vtk copy")

        # FlexReg displays its own centered copy: the original stays in the
        # scene but is hidden so the scan is not shown twice.
        node.SetDisplayVisibility(0)
        self.lineedit.setText(path)
        self.viewScan()

    def exportNodeToVtk(self, node):
        '''A .vtk snapshot of a scene model, as displayed (world coordinates).'''
        polydata = node.GetPolyData()
        if node.GetParentTransformNode() is not None:
            to_world = vtk.vtkGeneralTransform()
            slicer.vtkMRMLTransformNode.GetTransformBetweenNodes(
                node.GetParentTransformNode(), None, to_world)
            transformer = vtk.vtkTransformPolyDataFilter()
            transformer.SetTransform(to_world)
            transformer.SetInputData(polydata)
            transformer.Update()
            polydata = transformer.GetOutput()

        folder = os.path.join(slicer.app.temporaryPath, 'FlexReg_scene_models')
        os.makedirs(folder, exist_ok=True)
        name = re.sub(r'[^\w-]+', '_', node.GetName()).strip('_') or 'model'
        path = os.path.join(folder, f'{name}.vtk')
        writer = vtk.vtkPolyDataWriter()
        writer.SetFileName(path)
        writer.SetInputData(polydata)
        # Binary rather than the ASCII default: three to five times faster to
        # write, and the reader takes both.
        writer.SetFileTypeToBinary()
        writer.Write()
        return path

    def checkLineEdit(self)->bool:
        '''
        check if input path is a surface this module can work on
        '''
        fname, extension = os.path.splitext(os.path.basename(self.lineedit.text))
        return extension.lower() in ('.vtk', '.stl')

    def ensureVtkInput(self):
        '''Turn a selected .stl into the .vtk everything downstream needs.

        The patch is a point array stored inside the scan file, and the STL
        format holds no arrays at all: the CLIs read and write .vtk. The scan
        is therefore converted once, beside the file the user picked so the
        patch stays with their data, and the panel then works on that copy.
        '''
        path = str(self.lineedit.text)
        if not path.lower().endswith('.stl'):
            return

        converted = os.path.splitext(path)[0] + '.vtk'
        if not os.path.isfile(converted):
            reader = vtk.vtkSTLReader()
            reader.SetFileName(path)
            reader.Update()
            writer = vtk.vtkPolyDataWriter()
            writer.SetFileName(converted)
            writer.SetInputData(reader.GetOutput())
            writer.SetFileTypeToBinary()
            if not writer.Write():
                # Read-only folder: keep going from a copy of our own rather
                # than refusing the scan.
                folder = os.path.join(slicer.app.temporaryPath, 'FlexReg_converted')
                os.makedirs(folder, exist_ok=True)
                converted = os.path.join(folder, os.path.basename(converted))
                writer.SetFileName(converted)
                writer.Write()
            logger.info("A scan was converted to .vtk: "
                        "the patch is stored in the scan file, which .stl cannot do")

        self.lineedit.setText(converted)


    def viewScan(self):
        '''
        Display the scan in the correct window. If scan already loaded, delete it and display the new one
        '''
        if busy():
            return
        # No environment check here: showing a scan is vtk and Slicer, nothing
        # else. The conda probes it used to run cost about 7 s and froze the
        # panel before the scan appeared -- ensureBooted() now runs them from
        # the actions that really need the environment, the first time one of
        # them is used.

        if self.surf == None :
            if self.checkLineEdit():
                self.ensureVtkInput()
                # Load model
                self.surf = slicer.util.loadModel(self.lineedit.text)

                # Get data model
                display_node = self.surf.GetDisplayNode()
                
                # Retrieve all availables vtkMRMLViewNodes in the scene
                view_nodes = slicer.mrmlScene.GetNodesByClass('vtkMRMLViewNode')
                view_nodes.UnRegister(None) # Unregister to avoid memory leakage
                
                custom_layout_id=501
                layout_manager = slicer.app.layoutManager()
                layout_manager.setLayout(custom_layout_id)

                view_node = view_nodes.GetItemAsObject(self.title - 1) if view_nodes.GetNumberOfItems() >= self.title else None
                
                if view_node:
                    # Display model in windows
                    display_node.SetViewNodeIDs([view_node.GetID()])

                else:
                    slicer.util.errorDisplay(f"There is 3D windows available with the index : {self.title - 1}.")

                # Get center of model. One GetPoint() per vertex costs 40 ms on
                # a 100k scan and 70 ms on a 170k one, for a mean numpy reads
                # off the same buffer in under 2 ms.
                points = self.surf.GetPolyData().GetPoints()
                center = list(vtk_to_numpy(points.GetData()).mean(axis=0).astype(float))


                # Get the focal point of the camera
                render_view = slicer.app.layoutManager().threeDWidget(0).threeDView()
                camera = render_view.renderWindow().GetRenderers().GetFirstRenderer().GetActiveCamera()
                focal_point = camera.GetFocalPoint()
                center[0]-=focal_point[0]
                center[1]-=focal_point[1]
                center[2]-=focal_point[2]


                # Create matrix to center the vtk
                matrix = vtk.vtkMatrix4x4()
                matrix.Identity()
                matrix.SetElement(0, 3, -center[0])
                matrix.SetElement(1, 3, -center[1])
                matrix.SetElement(2, 3, -center[2])

                self.matrix = matrix

                transform_node = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLTransformNode')
                transform_node.SetMatrixTransformToParent(matrix)
                model = self.surf

                if self.camera :
                    model.SetAndObserveTransformNodeID(transform_node.GetID())
                    model.HardenTransform()

                self.displaySegmentation(self.surf)
                if not self.combobox_patch.isVisible():
                    self.displayComboBox(self.surf)

                # Outline the patch the current values describe, without
                # touching the colours of the patch already stored in the scan.
                self.preview_dirty = False
                self.schedulePreview()

            else:
                slicer.util.infoDisplay("Enter a path to a .vtk or .stl surface")


        else :
            self.clearPreview()
            view_node1 = slicer.mrmlScene.GetSingletonNode(str(self.title), "vtkMRMLViewNode")
            model_nodes = slicer.mrmlScene.GetNodesByClass("vtkMRMLModelNode")
            model_nodes.InitTraversal()
            models_to_delete = []
            for i in range(model_nodes.GetNumberOfItems()):
                modelNode = model_nodes.GetNextItemAsObject()
                model_display_node = modelNode.GetDisplayNode()
    
                if model_display_node and model_display_node.GetViewNodeIDs() and view_node1.GetID() in model_display_node.GetViewNodeIDs():
                    models_to_delete.append(modelNode)
          
            for model in models_to_delete:
                slicer.mrmlScene.RemoveNode(model)
            
            self.surf = None
            self.viewScan()

        
    def displayComboBox(self,model_node):
        '''
        Display combobox
        Add number of element to match number of patch in the model
        '''
        index = 1
        polydata = model_node.GetPolyData()
        self.combobox_patch.clear()
        self.combobox_patch.addItem("1")
        while True:
            array_name = f"Butterfly{index}"
            
            if self.isButterflyPatchAvailable(polydata,array_name):
                if index==1:
                    self.label_patch.setVisible(True)
                    self.combobox_patch.setVisible(True)
                    self.delete_patch.setVisible(True)
                    self.label_addpatch.setVisible(True)
                    self.add_patch.setVisible(True)
                
                else :
                    self.combobox_patch.addItem(str(index))

                
                index += 1
            else:
                break

        


    def checkSurfExist(self)->bool:
        return not (self.surf==None)
    
    def checkSegmentation(self)->bool:
        '''
        This function is doing the first step of makebutterfly to be sure the segmentation and the tooth are existing.
        If the segmentation is not existing, calling the module crownsegmentation to do it
        '''
        # The scan is read here and segmented in place below, so it has to be
        # the .vtk copy and never the .stl the user selected: handed an .stl to
        # overwrite, the segmentation deletes it (shapeaxi, dental_model_seg.py
        # "if ext == '.stl': os.remove(args.stl)"). viewScan already converted,
        # this is for a path edited afterwards.
        self.ensureVtkInput()

        reader = vtk.vtkPolyDataReader()
        reader.SetFileName(str(self.lineedit.text))
        reader.Update()
        modelNode = reader.GetOutput()

        # Transform the data to read it in coordinate RAS (like slicer)
        transform = vtk.vtkTransform()
        transform.Scale(-1, -1, 1)

        transform_filter = vtk.vtkTransformPolyDataFilter()
        transform_filter.SetInputData(modelNode)
        transform_filter.SetTransform(transform)
        transform_filter.Update()

        modelNode = transform_filter.GetOutput()
        surf_tmp = vtk.vtkPolyData()
        surf_tmp.DeepCopy(modelNode)

        try :
            surf_tmp = orientation_f(surf_tmp,[[-0.5,-0.5,0],[0,0,0],[0.5,-0.5,0]],
                                    ['3','5','12','14'])
            return True

        except ToothNoExist as error :
            slicer.util.infoDisplay(f' Error : {error}')
            return False
        
        except NoSegmentationSurf as error :
            sucess_segmentation = self.shapeaxi_conda()
            if sucess_segmentation:
                self.viewScan()
                # msg_box.hide()
                return True
            return False
        
    def shapeaxi_conda(self):
        '''
        Label the teeth of the scan with the Crown_Seg tool, in place, as the
        classic module's crown segmentation did.
        '''
        slicer.app.processEvents()

        # Segmenting overwrites the file it is given, and an .stl would be
        # deleted rather than written to.
        self.ensureVtkInput()

        if not ensureTools(SEGMENTATION_TOOL):
            return False

        path = str(self.lineedit.text)
        output = tempfile.mkdtemp(prefix='FlexReg_segmentation_')
        try:
            arguments = {'array_name': 'Universal_ID',
                         'numbering': 'Universal', 'skip_segmented': False}
            ok, _elapsed = run_tool(
                SEGMENTATION_TOOL, arguments, output, self.label_time,
                "Your file wasn't segmented.\nSegmentation in process. This task may take a few minutes",
                files={'meshes': path})
            if not ok:
                return False
            produced = produced_surfaces(output)
            if not produced:
                self.warning('Crown_Seg did not write a segmented scan, see the log for details.')
                return False
            try:
                add_point_array(produced[0], path, SEGMENTATION_ARRAY)
            except ValueError as error:
                self.warning(f'The segmentation could not be added to the scan: {error}')
                return False
        finally:
            shutil.rmtree(output, ignore_errors=True)

        self.label_time.setText('Segmentation done')
        self.viewScan()
        return True

    def patchArguments(self, index):
        '''The four corners, their teeth and the shift, as the FlexReg tool takes them.'''
        def pair(ratio, adjust):
            return [float(ratio.text), float(adjust.text)]

        shift_lr, shift_ap = self.shiftValues()
        return {
            "tooth_anterior_left": int(self.lineedit_teeth_left_top.text),
            "tooth_anterior_right": int(self.lineedit_teeth_right_top.text),
            "tooth_posterior_left": int(self.lineedit_teeth_left_bot.text),
            "tooth_posterior_right": int(self.lineedit_teeth_right_bot.text),
            "anterior_left": pair(self.lineedit_ratio_left_top, self.lineedit_adjust_left_top),
            "anterior_right": pair(self.lineedit_ratio_right_top, self.lineedit_adjust_right_top),
            "posterior_left": pair(self.lineedit_ratio_left_bot, self.lineedit_adjust_left_bot),
            "posterior_right": pair(self.lineedit_ratio_right_bot, self.lineedit_adjust_right_bot),
            "shift": [float(shift_lr), float(shift_ap)],
            "patch_index": int(index),
        }

    def runPatchTool(self, arguments):
        '''
        Build a patch with the FlexReg tool and write it back into the scan
        file, where the classic CLI wrote it.
        '''
        path = str(self.lineedit.text)
        output = tempfile.mkdtemp(prefix='FlexReg_patch_')
        try:
            arguments = dict(arguments, surfaces=path)
            ok, elapsed_time = run_tool(TOOL, arguments, output, self.label_time,
                                        "Creation of the patch")
            if not ok:
                return False
            produced = produced_surfaces(output)
            if not produced:
                self.warning('FlexReg did not write the patched scan, see the log for details.')
                return False
            shutil.copyfile(produced[0], path)
        finally:
            shutil.rmtree(output, ignore_errors=True)
        self.label_time.setVisible(True)
        self.label_time.setText(f"Patch created, time : {round(float(elapsed_time),2)}s")
        return True

    def processPatch(self)->None:
        '''
        Build the butterfly patch with the FlexReg tool, then show it.
        '''
        if self.checkSurfExist() :
            if not ensureTools(TOOL):
                return
            seg = self.checkSegmentation()
            if seg:
                if self.add_patch.isChecked():
                    index=int(self.addItemsCombobox())
                else:
                    index=int(self.combobox_patch.currentText)

                try:
                    arguments = self.patchArguments(index)
                except ValueError:
                    self.warning('Every teeth, ratio, adjust and shift field must hold a number.')
                    return
                arguments.update(mode="Patch", patch=PATCH_PALATE)
                if not self.runPatchTool(arguments):
                    return

                self.viewScan()
                self.displaySegmentation(self.surf)
                # The real patch is now on screen : stop overriding it with the
                # approximate fill, and keep the outline as a reference.
                self.preview_dirty = False
                self.button_update.setText('Update')
                self.schedulePreview()
                if self.add_patch.isChecked():
                    number_to_add = self.addItemsCombobox()
                    self.combobox_patch.addItem(number_to_add)
                    self.add_patch.setChecked(False)
                    index = self.combobox_patch.findText(number_to_add)
                    if index >= 0:  # -1 signify that the value hasn't been found
                        self.combobox_patch.setCurrentIndex(index)
                if not self.combobox_patch.isVisible():
                    self.displayComboBox(self.surf)
        else :
            slicer.util.infoDisplay(f"Load a vtk file in window number : {self.title} \nTo do this, enter the path to a vtk file and click on view.")

    def loadLandamrk(self)->None:
        '''
        Load the landmars creating the curve. Center it in the middle of the load model
        '''
        
        bounding_box = [0, 0, 0, 0, 0, 0]
        self.surf.GetRASBounds(bounding_box)
        center = [(bounding_box[1] + bounding_box[0]) / 2, (bounding_box[3] + bounding_box[2]) / 2, (bounding_box[5] + bounding_box[4]) / 2]

        self.curve = slicer.app.mrmlScene().AddNewNodeByClass("vtkMRMLMarkupsClosedCurveNode", f'T{self.title} curve')

        self.curve.AddControlPoint([center[0]+10,center[1]-10,center[2]-5],f'F1')
        self.curve.AddControlPoint([center[0]+10,center[1]+10,center[2]-5],f'F2')
        self.curve.AddControlPoint([center[0]-10,center[1]+10,center[2]-5],f'F3')
        self.curve.AddControlPoint([center[0]-10,center[1]-10,center[2]-5],f'F4')
        
        self.viewLandmark()
        



    def viewLandmark(self)->None:
        '''
        Display the landmarks
        '''
        view_nodes = slicer.mrmlScene.GetNodesByClass('vtkMRMLViewNode')
        view_nodes.UnRegister(None)  # Unregister to avoid memory leakage

        if self.curve!=None:
            display_node = self.curve.GetDisplayNode()
            if display_node is not None:
                display_node.SetVisibility2D(False)
                display_node.SetVisibility3D(True)

                view_ids_to_display = [view_nodes.GetItemAsObject(self.title-1).GetID()]
                display_node.SetViewNodeIDs(view_ids_to_display)

        if self.middle_point!=None:
            display_node = self.middle_point.GetDisplayNode()
            if display_node is not None:
                display_node.SetVisibility2D(False)
                display_node.SetVisibility3D(True)
                view_ids_to_display = [view_nodes.GetItemAsObject(self.title-1).GetID()]
                display_node.SetViewNodeIDs(view_ids_to_display)

    def hideLandmark(self) -> None:
        '''
        Hide the landmarks
        '''
        view_nodes = slicer.mrmlScene.GetNodesByClass('vtkMRMLViewNode')
        view_nodes.UnRegister(None)  # Unregister to avoid memory leakage

        if self.curve!=None :
            display_node = self.curve.GetDisplayNode()
            if display_node is not None:
                display_node.SetVisibility2D(True)  #Restore 2D view
                display_node.SetVisibility3D(False)  # Hide 3D view

                view_ids_to_display = [view_nodes.GetItemAsObject(self.title-1).GetID()]
                display_node.SetViewNodeIDs(view_ids_to_display)

        if self.middle_point!=None :
            display_node = self.middle_point.GetDisplayNode()
            if display_node is not None:
                display_node.SetVisibility2D(True)  #Restore 2D view
                display_node.SetVisibility3D(False)  # Hide 3D view

                view_ids_to_display = [view_nodes.GetItemAsObject(self.title-1).GetID()]
                display_node.SetViewNodeIDs(view_ids_to_display)



    def curvePoint(self)->None:
        '''
        Match the points with the load model
        '''

        self.curve.SetAndObserveSurfaceConstraintNode(self.surf)
        self.glue=True
        

        

    def addPoints(self)->None:
        '''
        Resample the curve with more control points.
        '''
        # Get your curve node
        curve_node = self.curve
        curve_poly_data = curve_node.GetCurveWorld()
        points = curve_poly_data.GetPoints()

        # Create splines to interpolate curve points
        spline_x = vtk.vtkCardinalSpline()
        spline_y = vtk.vtkCardinalSpline()
        spline_z = vtk.vtkCardinalSpline()

        # Add curve points to splines
        for i in range(points.GetNumberOfPoints()):
            p = points.GetPoint(i)
            spline_x.AddPoint(i, p[0])
            spline_y.AddPoint(i, p[1])
            spline_z.AddPoint(i, p[2])

        # Determine the desired number of points
        number_of_points = self.spin_add_points.value
        new_curve_node = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLMarkupsClosedCurveNode',f'T{self.title} curve')

        # Evaluate the splines at regular intervals to obtain the new set of points
        for i in range(number_of_points):
            u = i / (number_of_points - 1.0) * (points.GetNumberOfPoints() - 1)
            if i == number_of_points-1:
                u = u -(points.GetNumberOfPoints() - 1)/(number_of_points*2)
            x = spline_x.Evaluate(u)
            y = spline_y.Evaluate(u)
            z = spline_z.Evaluate(u)
            new_curve_node.AddControlPoint(vtk.vtkVector3d(x, y, z))

        # If you wish, you can now delete the old curve node
        self.curve = new_curve_node
        slicer.mrmlScene.RemoveNode(curve_node)
        self.viewLandmark()
        if self.glue:
            self.curve.SetAndObserveSurfaceConstraintNode(self.surf)


    def placeMiddlePoint(self)->None:
        '''
        Place the middle point for the curve patch
        '''

        bounding_box = [0, 0, 0, 0, 0, 0]
        self.surf.GetRASBounds(bounding_box)
        center = [(bounding_box[1] + bounding_box[0]) / 2, (bounding_box[3] + bounding_box[2]) / 2, (bounding_box[5] + bounding_box[4]) / 2]

        self.middle_point = slicer.app.mrmlScene().AddNewNodeByClass("vtkMRMLMarkupsFiducialNode")

        self.middle_point.AddControlPoint(center,'F1')

        view_nodes = slicer.mrmlScene.GetNodesByClass('vtkMRMLViewNode')
        view_nodes.UnRegister(None)  # Unregister to avoid memory leakage

        display_node = self.middle_point.GetDisplayNode()
        if display_node is not None:
            display_node.SetVisibility2D(False)
            display_node.SetVisibility3D(True)
            view_ids_to_display = [view_nodes.GetItemAsObject(self.title-1).GetID()]
            display_node.SetViewNodeIDs(view_ids_to_display)


    def moveCurve(self,matrix)->None:
        '''
        apply the matrix to the landmarks
        '''
        transform_node = slicer.mrmlScene.AddNewNodeByClass('vtkMRMLTransformNode')
        transform_node.SetMatrixTransformToParent(matrix)

        self.curve.SetAndObserveTransformNodeID(transform_node.GetID())
        self.curve.HardenTransform()
        self.middle_point.SetAndObserveTransformNodeID(transform_node.GetID())
        self.middle_point.HardenTransform()


    def draw(self)->None:
        '''
        Fill the drawn curve with the FlexReg tool, then put the curve and the
        middle point back on the centered scan.
        '''
        if self.checkSurfExist():
            if not ensureTools(TOOL):
                return
            if self.curve is None or self.middle_point is None:
                self.warning('Load the landmarks of the curve and place the middle point first.')
                return

            # Move the curve and the middle point where the original model is located
            inverse_matrix = vtk.vtkMatrix4x4()

            # Calculate invert matrix to reg curve and middle point with model not center in front of the camera
            inverse_matrix.DeepCopy(self.getMatrix())
            inverse_matrix.Invert()

            self.moveCurve(inverse_matrix)
            self.camera=False
            self.viewScan()
            self.curve.SetAndObserveSurfaceConstraintNode(self.surf)

            middle = [0.0, 0.0, 0.0]
            self.middle_point.GetNthControlPointPositionWorld(0, middle)
            outline = vtk_to_numpy(self.curve.GetCurvePointsWorld().GetData()).tolist()

            if self.add_patch.isChecked():
                index=int(self.addItemsCombobox())
            else:
                index=int(self.combobox_patch.currentText)

            ok = self.runPatchTool({
                "mode": "Curve",
                "curve": json.dumps(outline),
                "middle_point": ",".join(str(float(value)) for value in middle),
                "patch_index": index,
            })

            # PLACE BACK THE CURVE AND THE MIDDLE POINT ON THE CENTER MODEL,
            # whether the patch was built or not.
            self.camera=True
            self.viewScan()
            self.moveCurve(self.matrix)
            # Load the new model and display the patch
            self.curve.SetAndObserveSurfaceConstraintNode(self.surf)
            self.displaySegmentation(self.surf)
            if not ok:
                return
            if self.add_patch.isChecked():
                number_to_add = self.addItemsCombobox()
                self.combobox_patch.addItem(number_to_add)
                self.add_patch.setChecked(False)
                index = self.combobox_patch.findText(number_to_add)
                if index >= 0:
                    self.combobox_patch.setCurrentIndex(index)
            if not self.combobox_patch.isVisible():
                self.displayComboBox(self.surf)

        else :
            slicer.util.infoDisplay(f"Load a vtk file in window number : {self.title} \nTo do this, enter the path to a vtk file and click on view.")

    def addItemsCombobox(self):
        '''
        Return the number of the last element of the combo box + 1
        '''
        max_num = -float('inf')

        for index in range(self.combobox_patch.count):
            try:
                num = int(self.combobox_patch.itemText(index))
                
                if num > max_num:
                    max_num = num
            except ValueError:
                pass

        return str(max_num + 1)



    def displaySurf(self,surf)->None:
        '''
        Display the model
        '''
        mesh = slicer.app.mrmlScene().AddNewNodeByClass("vtkMRMLModelNode", 'First data')
        mesh.SetAndObservePolyData(surf)
        mesh.CreateDefaultDisplayNodes()




    def displaySegmentation(self,model_node)->None:
        '''
        Display the patch
        '''

        self.createButterfly(model_node.GetPolyData())
        
        display_node = model_node.GetModelDisplayNode()
        display_node.SetScalarVisibility(False)
        disabled_modify = display_node.StartModify()
        display_node.SetActiveScalarName("Butterfly")
        display_node.SetScalarVisibility(True)
        display_node.EndModify(disabled_modify)


    def isButterflyPatchAvailable(self, model_node,name)->bool:
        """
        Check if the Butterfly patch is available for the provided model node.
        """
        poly_data = model_node
        if poly_data:
            scalars = poly_data.GetPointData().GetScalars(name)
            return scalars is not None
        return False
    
    def  createButterfly(self,polydata):
        '''
        Check if a Butterfly1 exist, if no disable the display of the combobox
        '''
        # Only whether a patch exists is read below, so the merged array this
        # used to build with torch was thrown away every time -- and importing
        # torch for it cost a second the first time a scan was shown.
        has_patch = self.isButterflyPatchAvailable(polydata, "Butterfly1")

        if not has_patch and self.combobox_patch.isVisible():
            self.label_patch.setVisible(False)
            self.combobox_patch.setVisible(False)
            self.delete_patch.setVisible(False)
            self.label_addpatch.setVisible(False)
            self.add_patch.setVisible(False)
        
            self.combobox_patch.addItem(str(1))
