"""
FlexReg (VISOR local): build a registration patch on each of two intraoral
arches, and register one onto the other on those patches.

The frame is the standard one of every VISOR module: the header, the version
bar, the form built from the FlexReg tool's schema, and Apply, the run
controls, the console, Cancel, the output folder, the loading of the results
and the report, all the base widget's (SADTCoreLib.base_widget).

What is this module's own is the working area, as the classic module had it:

* The 3D area is split in three views: T1 (the fixed arch, the reference)
  alone, T2 (the arch to register) alone, and the registration.
* One section per arch holds its file, the four corner joysticks and the
  shift joystick (the same widget the schema form uses), its patch number, the
  curve to draw when the patch is a curve, the height of the mucogingival
  band, and an Update button. Update builds the patch of THAT arch and shows
  it, coloured, in that arch's view; while a joystick moves, the outline of
  the patch follows it in the same view.
* Apply (the standard one) registers T2 onto T1 on the patches Update built,
  building the ones that are missing or no longer match the joysticks.

The computation stays in Slicer. `self.client` is a FlexRegClient
(FlexRegLib/client.py): the extension's client, except that FlexReg is run
with the tool's own package (`sadt_flexreg`, from the tools' sources). The
tooth labels (Crown_Seg) and the mucogingival landmarks (ALI_IOS) go through
the real client, only when an arch lacks them. The user's files are never
written: every patch lives on a working copy.

Authors (classic module): Raphael Barret, Alexandre Buisson, Jules Grivot
Pelisson, Lucie Dole.
"""

import copy
import json
import logging
import math
import os
import threading

import ctk
import numpy as np
import qt
import slicer
import vtk
from slicer.i18n import tr as _
from slicer.ScriptedLoadableModule import ScriptedLoadableModule
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from SADTCoreLib import design, formgen, new_run_id, slicer_io
from SADTCoreLib.base_widget import ServerToolWidgetBase
from SADTCoreLib.errors import RunCancelled, plain_text
from SADTCoreLib.mode_switch import legacy_icon
from SADTCoreLib.worker import BackgroundJob

from FlexRegLib.butterfly_preview import ADJUST_SIGN, ButterflyPreview
from FlexRegLib.client import PATCH_MGL, PATCH_PALATE, SCAN_ROLES, SCAN_SETTINGS, FlexRegClient
from FlexRegLib.engine import EngineUnavailable, plan_source
from FlexRegLib.mgl_patch import DEFAULT_HEIGHT, MAX_HEIGHT, MGL_ARRAY_NAME, MIN_HEIGHT
from FlexRegLib.results import REPORT_NAME, same_file_name
from FlexRegLib.steps import PALATE_ARRAY

logger = logging.getLogger("FlexRegVisor")

# The four corners of the patch, in the tool's own names, and the joystick that moves them all.
# In the order of the classic panel's 2x2: the grid fills row by row, two
# columns, so the left corners sit in the left column and the anterior ones on top.
CORNERS = ("anterior_left", "anterior_right", "posterior_left", "posterior_right")
JOYSTICKS = (*CORNERS, "shift")


def corner_spec(name, spec):
    """The schema's pad for corner `name`, with the axes mirrored the way the classic pads were.

    The schema gives the four corners the same axes (ratio 0 to 1 left to
    right, adjust -5 to 5 bottom to top). The classic JoystickPad mirrored them
    per corner, so that a pad reads like the arch:

    * horizontal: a ratio of 1 lands on the tooth, at the outer edge of the
      arch. On a left corner the outside is on the left, so its axis runs
      from 1 (left end) to 0 (outward_right=False upstream);
    * vertical: the tool negates the adjust of the two posterior corners
      (ADJUST_SIGN), so there a positive value moves the point backwards. Their
      axis runs from +max at the bottom to -max at the top, and pushing up
      moves any of the four points forwards (adjust_sign upstream).

    A pad's range index 0 is its left/bottom end, and its end labels pair with
    the range by index (SADTCoreLib.joystick), so a mirrored axis takes its
    labels reversed.
    """
    spec = copy.deepcopy(spec)
    if name.endswith("_left"):
        spec["x_range"] = list(reversed(spec.get("x_range") or [0.0, 1.0]))
        if spec.get("x_labels"):
            spec["x_labels"] = list(reversed(spec["x_labels"]))
    if name.startswith("posterior_"):
        spec["y_range"] = list(reversed(spec.get("y_range") or [0.0, 1.0]))
    return spec

# What a hosted test folder holds, picked per row: the fixed scan and the
# moving one of the classic panel's TestFile buttons.
TEST_FILES = {"reference": "T1_test_file.vtk", "surfaces": "T2_test_file.vtk"}

# The hosted test folder this panel offers. The tool also hosts `Arches`, a
# cohort with its landmarks for the batch runs, which these one-arch rows cannot take.
TEST_FOLDER = "TestFiles"


def only_test_folder(data):
    """A `list_tool_data` payload whose test files are reduced to TEST_FOLDER."""

    def keep(section):
        section = dict(section)
        section["testfiles"] = [name for name in section.get("testfiles") or [] if name == TEST_FOLDER]
        entries = section.get("entries")
        if isinstance(entries, dict) and entries.get("testfiles"):
            entries = dict(entries)
            entries["testfiles"] = [entry for entry in entries["testfiles"]
                                    if isinstance(entry, dict) and entry.get("name") == TEST_FOLDER]
            section["entries"] = entries
        return section

    out = keep(data or {})
    scoped = (data or {}).get("scoped")
    if isinstance(scoped, dict):
        out["scoped"] = {scope: keep(section) if isinstance(section, dict) else section
                         for scope, section in scoped.items()}
    return out

# The curve drawn in the 3D view is sampled by the tool every millimetre, and
# a request past this many points is refused there: thin it out here.
MAX_CURVE_POINTS = 2000

# Where the curve starts, around the middle of the arch, in mm.
CURVE_HALF_SIDE = 6.0

# The classic module's layout: three 3D views side by side. View 1 shows T1,
# view 2 T2 and view 3 the registration, as the classic panel did.
LAYOUT_ID = 501
LAYOUT_XML = """
<layout type="horizontal">
  <item>
    <view class="vtkMRMLViewNode" singletontag="1">
      <property name="viewlabel" action="default">T1</property>
    </view>
  </item>
  <item>
    <view class="vtkMRMLViewNode" singletontag="2">
      <property name="viewlabel" action="default">T2</property>
    </view>
  </item>
  <item>
    <view class="vtkMRMLViewNode" singletontag="3">
      <property name="viewlabel" action="default">T1 + T2</property>
    </view>
  </item>
</layout>
"""
VIEW_TAGS = {"reference": "1", "surfaces": "2", "also_move": "2"}
RESULT_TAG = "3"
# The colours of the classic panel: T1 pink, T2 blue, in the view of the registration.
COLORS = {"reference": (255 / 256, 51 / 256, 200 / 256), "surfaces": (102 / 256, 102 / 256, 255 / 256)}


def view_ids(tag):
    """The id of the 3D view `tag` as a list, [] when the layout is not on (no window, other layout)."""
    node = slicer.mrmlScene.GetSingletonNode(tag, "vtkMRMLViewNode")
    return [node.GetID()] if node is not None else []


def show_only_in(node, tag):
    """Limit `node` (and every display node of it) to the view `tag`; every view when it is None."""
    if node is None or node.GetScene() is None:
        return
    ids = view_ids(tag) if tag else []
    for index in range(node.GetNumberOfDisplayNodes()):
        display = node.GetNthDisplayNode(index)
        display.RemoveAllViewNodeIDs()
        for view in ids:
            display.AddViewNodeID(view)


def view_camera(tag):
    """The camera node of the 3D view `tag`, None when that view is not on screen."""
    view = slicer.mrmlScene.GetSingletonNode(tag, "vtkMRMLViewNode")
    if view is None or not hasattr(slicer.modules, "cameras"):
        return None
    return slicer.modules.cameras.logic().GetViewActiveCameraNode(view)


def screen_axes(camera):
    """(right, up) of the screen of `camera`, as unit vectors of the scene."""
    projection = np.asarray(camera.GetDirectionOfProjection(), dtype=float)
    up = np.asarray(camera.GetViewUp(), dtype=float)
    right = np.cross(projection, up)
    norm = np.linalg.norm(right)
    return (right / norm if norm else np.array([1.0, 0.0, 0.0])), up


# The facing corner of each, the one a corner's ratio interpolates towards.
FACING = {"anterior_left": "anterior_right", "anterior_right": "anterior_left",
          "posterior_left": "posterior_right", "posterior_right": "posterior_left"}


def set_pad_axes(pad, x_range, y_range, x_labels, y_labels):
    """Re-point a JoystickPad's axes in place: the values stay, the knob follows its point."""
    changed = ((pad.x_start, pad.x_end) != tuple(x_range) or (pad.y_start, pad.y_end) != tuple(y_range)
               or pad.x_labels != tuple(x_labels) or pad.y_labels != tuple(y_labels))
    if not changed:
        return
    pad.x_start, pad.x_end = float(x_range[0]), float(x_range[1])
    pad.y_start, pad.y_end = float(y_range[0]), float(y_range[1])
    pad._x_dir = 1.0 if pad.x_end >= pad.x_start else -1.0
    pad._y_dir = 1.0 if pad.y_end >= pad.y_start else -1.0
    pad.x_labels = tuple(x_labels)
    pad.y_labels = tuple(y_labels)
    pad.update()


def remove_node(node):
    if node is not None and node.GetScene() is not None:
        slicer.mrmlScene.RemoveNode(node)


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
            "Build a registration patch on each of two arches (Update), then register the "
            "second onto the first on those patches (Apply). The patches and the registration "
            "run in Slicer with the FlexReg tool's code; the tooth labels (Crown_Seg) and the "
            "mucogingival landmarks (ALI_IOS) come from the SADT-VISOR tools when an arch has "
            "none. Nothing is written into your files: the results go to the output folder. "
            'See more information in <a href="https://github.com/DCBIA-OrthoLab/'
            'SlicerAutomatedDentalTools#FlexReg">module documentation</a>.'
        )


#
# One arch
#


class ScanPanel:
    """One arch of the registration: its section, its patch controls, its Update, its 3D view.

    The section is the base's own kind (a collapsible box), and its joysticks
    are the widgets `formgen` builds from the tool's schema and layout hints,
    so it reads as every other panel. What is kept here between two builds of
    the form (the form is rebuilt when a server comes back) is the state: the
    nodes drawn in the view, and what the last Update was built from.
    """

    def __init__(self, owner, role, name):
        self.owner = owner
        self.role = role
        self.name = name
        self.tag = VIEW_TAGS[role]
        self.inputNode = None  # what the base loaded from the file picked
        self.workNode = None  # the working copy drawn in the view, patched once Update ran
        self.shownStamp = None  # (path, mtime) of the patched copy the work node shows
        self.builtSignature = None  # what the patch on screen was built from
        self.preview = ButterflyPreview()
        self.previewNodeId = None
        self.timer = None
        self.outline = None
        self.curveNode = None
        self.middleNode = None
        self.button = None
        self.copyButton = None
        self.box = None
        self.joysticks = {}
        self.camera = None  # the camera node of this arch's view, observed to keep the pads aligned
        self.cameraTag = None

    # ---- the section --------------------------------------------------------

    def build(self, arguments, fileRow):
        """The section's widget; `fileRow` is the (label, field) of the picker the base built."""
        box = ctk.ctkCollapsibleButton()
        box.text = self.name
        root = qt.QVBoxLayout(box)
        form = qt.QFormLayout()
        root.addLayout(form)
        label, field = fileRow
        label.setText(_("Arch"))
        form.addRow(label, field)

        self.number = qt.QSpinBox()
        self.number.setRange(1, 20)
        self.number.setValue(1)
        self.number.setToolTip(_(
            "The patch is stored as Butterfly<number>. The patches already on the arch are "
            "kept, and the registration is computed on all of them together."))
        self.numberRow = (design.fit_row_label(design.section_title(_("Patch number"))), self.number)
        form.addRow(*self.numberRow)

        # The joysticks: the schema's own specs, in a section of this arch.
        section = f"{self.name} patch"
        sub = {}
        for name in JOYSTICKS:
            spec = corner_spec(name, arguments[name]) if name in CORNERS else copy.deepcopy(arguments[name])
            spec["section"] = section
            spec.pop("visible_when", None)
            spec.pop("hidden", None)
            sub[name] = spec
        self.grid = qt.QWidget()
        gridLayout = qt.QGridLayout(self.grid)
        gridLayout.setContentsMargins(0, 0, 0, 0)
        self.joysticks = formgen.build(sub, gridLayout, sections={section: gridLayout})
        root.addWidget(self.grid)
        for widget in self.joysticks.values():
            formgen.connect_changed(widget, self.schedulePreview)

        self.curveBox = qt.QGroupBox(_("Curve"))
        curve = qt.QVBoxLayout(self.curveBox)
        curve.addWidget(design.hint_label(_(
            "Place the curve on the arch, drag its points over the 3D view (a click on the "
            "line adds one) to outline the patch, then place the point inside it.")))
        place = design.secondary_button(_("Place the curve"))
        place.clicked.connect(self.placeCurve)
        curve.addWidget(place)
        middle = design.secondary_button(_("Place the point inside the curve"))
        middle.clicked.connect(self.placeMiddle)
        curve.addWidget(middle)
        root.addWidget(self.curveBox)

        self.bandBox = qt.QGroupBox(_("Mucogingival band"))
        band = qt.QFormLayout(self.bandBox)
        self.up = self._height(_("How far the band climbs from the line towards the crowns."))
        self.down = self._height(_("How far the band descends from the line towards the vestibule."))
        band.addRow(_("Towards the crowns (mm)"), self.up)
        band.addRow(_("Towards the vestibule (mm)"), self.down)
        root.addWidget(self.bandBox)

        # T2 only, as in the classic panel: the fix scan is the one copied from.
        self.copyButton = None
        if self.role == "surfaces":
            self.copyButton = design.secondary_button(_("Copy the parameters of the fix scan"))
            self.copyButton.setToolTip(_(
                "Read every ratio, adjust and shift value (or, for the mucogingival band, both "
                "heights) of T1 and apply them to this arch. The teeth and the landmarks stay "
                "this arch's own."))
            self.copyButton.clicked.connect(self.copyFromFixScan)
            root.addWidget(self.copyButton)

        self.note = design.hint_label("")
        self.note.setVisible(False)
        root.addWidget(self.note)
        self.button = design.primary_button(_("Update"))
        self.button.setToolTip(_("Build the patch of this arch and show it in its view."))
        self.button.clicked.connect(lambda *_a: self.owner.onUpdate(self.role))
        root.addWidget(self.button)
        self.status = design.hint_label("")
        self.status.setVisible(False)
        root.addWidget(self.status)
        self.box = box
        return box

    @staticmethod
    def _height(tooltip):
        box = qt.QDoubleSpinBox()
        box.setRange(MIN_HEIGHT, MAX_HEIGHT)
        box.setSingleStep(0.1)
        box.setDecimals(1)
        box.setValue(DEFAULT_HEIGHT)
        box.setToolTip(tooltip)
        return box

    def detach(self):
        """The form was rebuilt: the widgets are gone, the state (nodes, last build) stays."""
        self.button = None
        self.copyButton = None

    def sync(self, method):
        """Show what the way this patch is made asks for."""
        if self.button is None:
            return
        self.grid.setVisible(method == "palate")
        self.curveBox.setVisible(method == "curve")
        self.bandBox.setVisible(method == "mgl")
        for widget in self.numberRow:
            widget.setVisible(method != "mgl")
        if self.copyButton is not None:
            self.copyButton.setVisible(method in ("palate", "mgl"))

    def copyFromFixScan(self):
        """Take the values of the fix scan (T1) and apply them here, as the classic Copy button did."""
        source = self.owner._panels.get("reference")
        if source is None or source is self or source.button is None or self.button is None:
            return
        if self.owner.method() == "mgl":
            self.up.setValue(source.up.value)
            self.down.setValue(source.down.value)
            return
        for name, widget in self.joysticks.items():
            other = source.joysticks.get(name)
            if other is None:
                continue
            x, y = other.value()
            # The boxes drive the pad and the preview (JoystickInput._onBoxEdited).
            widget.xBox.setValue(x)
            widget.yBox.setValue(y)

    def setBusy(self, updating, other_busy):
        """The button is Cancel while this arch updates, and unavailable while anything else runs."""
        if self.button is None:
            return
        self.button.setText(_("Cancel") if updating else _("Update"))
        self.button.setEnabled(updating or not other_busy)

    def setStatus(self, text):
        if self.button is not None:
            self.status.setText(text)
            self.status.setVisible(bool(text))

    # ---- what the patch is built from ---------------------------------------

    def settings(self):
        """The settings of this arch's patch, as the client takes them; ValueError says what is missing."""
        method = self.owner.method()
        out = {"method": method, "patch_index": int(self.number.value)}
        if method == "palate":
            values = formgen.collect(self.joysticks)
            out["corners"] = {name: [float(v) for v in values[name]] for name in CORNERS}
            out["shift"] = [float(v) for v in values["shift"]]
        elif method == "curve":
            out.update(self.curveArguments())
        else:
            out["mgl_up"] = float(self.up.value)
            out["mgl_down"] = float(self.down.value)
        identity = self.owner.identity(self.role)
        if identity:
            out["identity"] = list(identity)
        return out

    # ---- what is drawn --------------------------------------------------------

    def sourceNode(self):
        """The model the user chose: from the scene, or the one the base loaded from the file."""
        return self.owner.chosenNode(self.role, self.inputNode)

    def displayNode(self):
        if self.workNode is not None and self.workNode.GetScene() is not None:
            return self.workNode
        return self.sourceNode()

    def setInput(self, node):
        """A new file was picked: whatever was built on the previous one is gone."""
        self.reset()
        self.inputNode = node
        show_only_in(node, self.tag)
        self.schedulePreview()

    def reset(self):
        self.clearPreview()
        remove_node(self.workNode)
        self.workNode = None
        self.shownStamp = None
        self.builtSignature = None
        remove_node(self.curveNode)
        remove_node(self.middleNode)
        self.curveNode = self.middleNode = None
        node = self.sourceNode()
        if node is not None and node.GetDisplayNode() is not None:
            node.GetDisplayNode().SetVisibility(True)
        self.setStatus("")

    def applyViews(self):
        for node in (self.inputNode, self.workNode, self.outline, self.curveNode, self.middleNode):
            show_only_in(node, self.tag)

    def releaseViews(self):
        for node in (self.inputNode, self.workNode, self.outline, self.curveNode, self.middleNode):
            show_only_in(node, None)

    def showPatched(self, path, settings=None):
        """Show the working copy at `path` (the arch with its patch) in this arch's view, patch coloured."""
        loaded = slicer.util.loadModel(path)
        loaded.SetName(f"{self.name} patch")
        loaded.SetSaveWithScene(False)
        storage = loaded.GetStorageNode()
        if storage:
            storage.SetSaveWithScene(False)
        previous = self.workNode
        self.workNode = loaded
        remove_node(previous)
        show_only_in(loaded, self.tag)
        method = (settings or {}).get("method") or self.owner.method()
        array = MGL_ARRAY_NAME if method == "mgl" else PALATE_ARRAY
        display = loaded.GetModelDisplayNode()
        if display and loaded.GetPolyData().GetPointData().GetArray(array) is not None:
            display.SetActiveScalarName(array)
            display.SetScalarRangeFlag(slicer.vtkMRMLDisplayNode.UseManualScalarRange)
            display.SetScalarRange(0.0, 1.0)
            display.SetScalarVisibility(True)
        source = self.sourceNode()
        if source is not None and source is not loaded and source.GetDisplayNode() is not None:
            source.GetDisplayNode().SetVisibility(False)
        self.shownStamp = (path, os.stat(path).st_mtime_ns)
        if settings is not None:
            self.builtSignature = FlexRegClient.signature(settings)
        self.previewNodeId = None
        self.schedulePreview()

    def ensureWorkNode(self):
        """A copy of the arch of this panel's own, which the preview paints on, never the user's node."""
        if self.workNode is not None and self.workNode.GetScene() is not None:
            return self.workNode
        source = self.sourceNode()
        if source is None or source.GetPolyData() is None:
            return None
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", f"{self.name} working copy")
        node.SetSaveWithScene(False)
        polydata = vtk.vtkPolyData()
        polydata.DeepCopy(source.GetPolyData())
        node.SetAndObservePolyData(polydata)
        node.CreateDefaultDisplayNodes()
        show_only_in(node, self.tag)
        if source.GetDisplayNode() is not None:
            source.GetDisplayNode().SetVisibility(False)
        self.workNode = node
        return node

    def show(self):
        """Back on screen after the base hid the whole scene to show its results."""
        node = self.displayNode()
        if node is not None and node.GetDisplayNode() is not None:
            node.GetDisplayNode().SetVisibility(True)

    # ---- live outline of the patch ---------------------------------------------

    def schedulePreview(self, *_args):
        """Coalesce the redraws: a drag fires far more events than the preview needs."""
        if self.button is None:
            return
        if self.timer is None:
            self.timer = qt.QTimer()
            self.timer.setSingleShot(True)
            self.timer.timeout.connect(self.refreshPreview)
        if not self.timer.isActive():
            self.timer.start(15)

    def refreshPreview(self):
        if self.owner.method() != "palate" or self.button is None:
            self.clearPreview()
            self.setNote("")
            return
        teeth = self.owner.teeth()
        source = self.displayNode()
        if source is None or source.GetPolyData() is None or not teeth:
            self.clearPreview()
            self.setNote("")
            return
        if self.previewNodeId != source.GetID():
            self.preview.clear()
            self.previewNodeId = source.GetID()
        if not self.preview.matches(teeth) and not self.preview.prepare(source.GetPolyData(), teeth):
            self.clearPreview(keep_cache=True)
            self.setNote(_("No live outline: {reason}. The tooth labels are computed when you "
                           "press Update.").format(reason=self.preview.error))
            return
        self.setNote("")
        self.watchCamera()
        self.alignPads()
        values = formgen.collect(self.joysticks)
        ratios = {name: values[name][0] for name in CORNERS}
        adjusts = {name: values[name][1] for name in CORNERS}
        try:
            contour, labels, _corners = self.preview.compute(ratios, adjusts, values["shift"])
        except Exception as error:  # noqa: BLE001 -- a preview must never break the panel
            logger.warning("FlexReg preview failed (%s)", type(error).__name__)
            return
        self.showOutline(contour)
        try:
            current = FlexRegClient.signature(self.settings()) == self.builtSignature
        except ValueError:
            current = False
        if current:
            self.removeFill(source)  # the real patch is on screen: it is the one to read
        else:
            node = self.ensureWorkNode()
            if node is not None:
                self.showFill(node, labels)

    def setNote(self, text):
        if self.button is not None:
            self.note.setText(text)
            self.note.setVisible(bool(text))

    def showOutline(self, polydata):
        if self.outline is None or self.outline.GetScene() is None:
            node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", f"FlexReg outline {self.name}")
            node.SetSaveWithScene(False)
            node.CreateDefaultDisplayNodes()
            display = node.GetDisplayNode()
            display.SetColor(1.0, 0.78, 0.05)
            display.SetLineWidth(3)
            display.SetScalarVisibility(False)
            display.SetLighting(False)
            display.SetSelectable(False)
            show_only_in(node, self.tag)
            self.outline = node
        self.outline.SetAndObservePolyData(polydata)

    @staticmethod
    def showFill(node, labels):
        """Paint the approximate patch on the working copy under a name of its own."""
        polydata = node.GetPolyData()
        array = numpy_to_vtk(labels, deep=1)
        array.SetName("ButterflyPreview")
        polydata.GetPointData().AddArray(array)
        display = node.GetModelDisplayNode()
        if display:
            display.SetActiveScalarName("ButterflyPreview")
            display.SetScalarRangeFlag(slicer.vtkMRMLDisplayNode.UseManualScalarRange)
            display.SetScalarRange(0.0, 1.0)
            display.SetScalarVisibility(True)
        polydata.Modified()

    @staticmethod
    def removeFill(node):
        polydata = node.GetPolyData() if node is not None else None
        if polydata is None or polydata.GetPointData().GetArray("ButterflyPreview") is None:
            return
        polydata.GetPointData().RemoveArray("ButterflyPreview")
        display = node.GetModelDisplayNode()
        if display is not None:
            if polydata.GetPointData().GetArray(PALATE_ARRAY) is not None:
                display.SetActiveScalarName(PALATE_ARRAY)
            else:
                display.SetScalarVisibility(False)
        polydata.Modified()

    def clearPreview(self, keep_cache=False):
        """Take the outline and the painted fill off the scene."""
        if self.timer is not None:
            self.timer.stop()
        self.removeFill(self.workNode if self.workNode is not None and self.workNode.GetScene() else None)
        remove_node(self.outline)
        self.outline = None
        if not keep_cache:
            self.preview.clear()
            self.previewNodeId = None

    # ---- the curve of the Curve patch --------------------------------------------

    def _center(self):
        node = self.displayNode()
        if node is None:
            slicer.util.warningDisplay(_("Choose the {name} arch first: the curve is drawn on it.").format(
                name=self.name))
            return None, None
        bounds = [0.0] * 6
        node.GetRASBounds(bounds)
        return node, [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, (bounds[4] + bounds[5]) / 2]

    @staticmethod
    def _nearest(node, point):
        locator = vtk.vtkPointLocator()
        locator.SetDataSet(node.GetPolyData())
        locator.BuildLocator()
        return list(node.GetPolyData().GetPoints().GetPoint(locator.FindClosestPoint(point)))

    def placeCurve(self):
        """A closed curve on the arch, with four points to drag, glued to its surface."""
        node, center = self._center()
        if node is None:
            return
        remove_node(self.curveNode)
        curve = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsClosedCurveNode", f"FlexReg curve {self.name}")
        # Four points on the arch itself: the tool keeps the mesh vertices within
        # a millimetre of the curve as its outline, so a curve drawn in the air
        # outlines nothing and the fill leaks over the whole surface.
        half = CURVE_HALF_SIDE
        for index, (dx, dy) in enumerate(((half, -half), (half, half), (-half, half), (-half, -half)), 1):
            curve.AddControlPoint(self._nearest(node, [center[0] + dx, center[1] + dy, center[2]]), f"F{index}")
        curve.SetAndObserveSurfaceConstraintNode(node)
        self._markupsDisplay(curve)
        self.curveNode = curve

    def placeMiddle(self):
        """The point inside the curve the fill starts from: at its centre once it is placed."""
        node, center = self._center()
        if node is None:
            return
        if self.curveNode is not None and self.curveNode.GetScene() is not None:
            points = vtk_to_numpy(self.curveNode.GetCurvePointsWorld().GetData())
            if len(points):
                center = [float(value) for value in points.mean(axis=0)]
        remove_node(self.middleNode)
        middle = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", f"FlexReg middle point {self.name}")
        # The tool fills from the vertex nearest to this point: put it on the arch.
        middle.AddControlPoint(self._nearest(node, center), "M")
        display = middle.GetDisplayNode()
        if display is not None:
            display.SetSnapMode(slicer.vtkMRMLMarkupsDisplayNode.SnapModeToVisibleSurface)
        self._markupsDisplay(middle)
        self.middleNode = middle

    def _markupsDisplay(self, node):
        display = node.GetDisplayNode()
        if display is not None:
            display.SetVisibility2D(False)
            display.SetVisibility3D(True)
        show_only_in(node, self.tag)

    def curveArguments(self):
        """`curve` and `middle_point`, read off the nodes in the 3D view; ValueError says what is missing."""
        curve, middle = self.curveNode, self.middleNode
        if curve is None or curve.GetScene() is None:
            raise ValueError(_("Place the curve on the {name} arch and shape it in the 3D view first.").format(
                name=self.name))
        if middle is None or middle.GetScene() is None or not middle.GetNumberOfControlPoints():
            raise ValueError(_("Place the point inside the curve of the {name} arch first.").format(
                name=self.name))
        node = self.displayNode()
        if node is not None and node.GetParentTransformNode() is not None:
            # The tool reads the file, where the curve is drawn on the node as
            # it is displayed: with a transform in between they are two places.
            raise ValueError(_("The {name} arch is moved by a transform. Harden it (Transforms module) "
                               "so the curve and the file agree.").format(name=self.name))
        points = vtk_to_numpy(curve.GetCurvePointsWorld().GetData())
        if len(points) < 3:
            raise ValueError(_("The curve needs at least three points."))
        if len(points) > MAX_CURVE_POINTS:
            points = points[::math.ceil(len(points) / MAX_CURVE_POINTS)]
        position = [0.0, 0.0, 0.0]
        middle.GetNthControlPointPositionWorld(0, position)
        return {"curve": json.dumps(np.asarray(points, dtype=float).tolist()),
                "middle_point": ",".join(str(float(value)) for value in position)}

    # ---- pads that read like the view ---------------------------------------------

    def watchCamera(self):
        """Realign the pads whenever this arch's view turns: which way is out depends on where it is seen from."""
        camera = view_camera(self.tag)
        if camera is self.camera:
            return
        self.unwatchCamera()
        if camera is not None:
            self.camera = camera
            self.cameraTag = camera.AddObserver(vtk.vtkCommand.ModifiedEvent, lambda *_a: self.alignPads())

    def unwatchCamera(self):
        if self.camera is not None and self.cameraTag is not None:
            self.camera.RemoveObserver(self.cameraTag)
        self.camera = self.cameraTag = None

    def alignPads(self):
        """Point each pad's axes the way its point moves on screen, in this arch's view.

        The classic pads assumed one way of looking at the arch; the palate is
        read from inside the mouth, or turned around, and a fixed mirror is
        then wrong on half the pads. Here each axis is the motion it causes,
        projected on the view: the ratio of a corner moves its point towards
        its own tooth (away from the facing corner), its adjust moves it along
        the antero-posterior axis with the tool's sign (ADJUST_SIGN), the
        shift along the arch's own axes. Pushing a knob right moves the point
        right on screen, pushing it up moves the point up, whenever that axis
        projects mostly along that direction.
        """
        if self.button is None or not self.joysticks or not self.preview.ready:
            return
        camera = self.camera.GetCamera() if self.camera is not None else None
        if camera is None:
            return
        right, up = screen_axes(camera)
        centroids = self.preview.centroids()
        origin = np.mean(list(centroids.values()), axis=0)

        def on_screen(direction):
            # canonical direction -> scene -> screen
            moved = self.preview.toScene(np.stack([origin, origin + direction]))
            delta = moved[1] - moved[0]
            return float(delta @ right), float(delta @ up)

        anterior = on_screen(np.array([0.0, 1.0, 0.0]))
        for name, widget in self.joysticks.items():
            pad = getattr(widget, "pad", None)
            if pad is None:
                continue
            if name == "shift":
                x_dx, _ = on_screen(np.array([1.0, 0.0, 0.0]))
                low, high = sorted((pad.x_start, pad.x_end))
                x_range = (low, high) if x_dx >= 0 else (high, low)
                # +x of the arch is its "right" corners' side (teeth 12-14).
                x_labels = ("L", "R") if x_dx >= 0 else ("R", "L")
                y_sign = 1.0
            else:
                outward = np.asarray(centroids[name], dtype=float) - np.asarray(centroids[FACING[name]], dtype=float)
                outward[2] = 0.0
                x_dx, _ = on_screen(outward)
                low, high = sorted((pad.x_start, pad.x_end))
                x_range = (low, high) if x_dx >= 0 else (high, low)
                x_labels = ("mid", "out") if x_dx >= 0 else ("out", "mid")
                y_sign = ADJUST_SIGN[name]
            # A growing value moves the point anteriorly times y_sign: up on screen when that is anterior's way.
            grows_up = (anterior[1] * y_sign) >= 0
            low, high = sorted((pad.y_start, pad.y_end))
            y_range = (low, high) if grows_up else (high, low)
            top_is_anterior = (y_range[1] * y_sign) > 0
            y_labels = ("POST", "ANT") if top_is_anterior else ("ANT", "POST")
            set_pad_axes(pad, x_range, y_range, x_labels, y_labels)

    def cleanup(self):
        self.unwatchCamera()
        self.clearPreview()
        for node in (self.workNode, self.curveNode, self.middleNode):
            remove_node(node)
        self.workNode = self.curveNode = self.middleNode = None


#
# FlexRegVisorWidget
#


class FlexRegVisorWidget(ServerToolWidgetBase):
    """The frame is the base's; the two arches and the three views are this class's. See the module docstring."""

    TOOL_NAME = "FlexReg"
    RUN_REPORT = REPORT_NAME
    LOAD_RESULTS_LABEL = _("Load the registered arches into the scene when done")

    # One arch per run, as the classic panel had: the labels, the landmarks and
    # the live preview are worked out on one scan. A folder is refused by the
    # client with the reason. Two arches, T1 and T2, as the classic panel had:
    # the tool's optional `also_move` (an opposing arch carried along by the
    # registration) is not offered here.
    FILE_INPUTS = {"surfaces": "single_file", "reference": "single_file", "also_move": "none"}

    # The schema declares no extensions, so what can come from the scene is
    # said here: an arch is a model node.
    SCENE_INPUTS = {"surfaces": ("model",), "reference": ("model",)}

    # The registered arch and the opposing arch moved with it are .vtk; the
    # .tfm and the report stay on disk.
    _LOADABLE = (("*.vtk", "model"),)

    # Read by the base while it builds, before __init__ below has run.
    _updating = None
    _panels = None

    def __init__(self, parent=None):
        super().__init__(parent)
        # Set AFTER the base's __init__ (the Remote base assigns its own client there).
        self._flex = FlexRegClient()
        self.client = self._flex
        self._panels = {"reference": ScanPanel(self, "reference", _("T1 (fixed arch)")),
                        "surfaces": ScanPanel(self, "surfaces", _("T2 (arch to register)"))}
        self._updating = None  # the panel whose Update is running
        self._updateJob = None
        self._updateCancel = None
        self._updateRun = None
        self._previousLayout = None
        self._curveCheck = None
        self._resultNodes = []

    # ------------------------------------------------------------------
    # The three views
    # ------------------------------------------------------------------

    def enter(self) -> None:
        super().enter()
        manager = slicer.app.layoutManager()
        if manager is None:
            return  # no main window: there is no layout to set
        if self._previousLayout is None and manager.layout != LAYOUT_ID:
            self._previousLayout = manager.layout
        manager.layoutLogic().GetLayoutNode().AddLayoutDescription(LAYOUT_ID, LAYOUT_XML)
        manager.setLayout(LAYOUT_ID)
        for panel in self._panels.values():
            panel.applyViews()
        for node in self._resultNodes:
            show_only_in(node, RESULT_TAG)

    def exit(self) -> None:
        """Back to the layout the user had; what was drawn in the three views is shown everywhere again."""
        manager = slicer.app.layoutManager()
        if manager is not None and self._previousLayout is not None:
            manager.setLayout(self._previousLayout)
        self._previousLayout = None
        for panel in self._panels.values():
            panel.releaseViews()
        for node in self._resultNodes:
            show_only_in(node, None)
        super().exit()

    # ------------------------------------------------------------------
    # The form
    # ------------------------------------------------------------------

    def _buildAutoUI(self, rootLayout, force_refresh: bool = False) -> None:
        # The widgets of the previous build are about to be destroyed.
        self._curveCheck = None
        for panel in self._panels.values():
            panel.detach()
        super()._buildAutoUI(rootLayout, force_refresh=force_refresh)

    def configureFields(self) -> None:
        """Take the arches out of the schema form and into a section each.

        Runs on every build of the form (the base rebuilds it when a server
        that was down comes back), and the widgets are new each time.
        """
        # Not the client's cached schema: a copy, with the arguments the
        # sections own marked hidden so the base shows and sends none of them.
        arguments = self._schema["arguments"]
        specs = {name: copy.deepcopy(arguments[name]) for name in JOYSTICKS if name in arguments}
        if len(specs) != len(JOYSTICKS):
            return  # a schema without the corners: nothing to lay out
        self._schema = copy.deepcopy(self._schema)
        for name in (*JOYSTICKS, "mode", "patch_index", "curve", "middle_point"):
            if name in self._schema["arguments"]:
                self._schema["arguments"][name]["hidden"] = True

        inputs = self._sectionBoxes.get(formgen.DEFAULT_SECTION)
        parent = inputs.parentWidget().layout() if inputs is not None else None
        position = parent.indexOf(inputs) + 1 if parent is not None else 0
        for role in ("reference", "surfaces"):
            panel = self._panels[role]
            box = panel.build(specs, self._rows[role])
            if parent is not None:
                parent.insertWidget(position, box)
                position += 1
        # One choice for both arches, beside the one the schema gives.
        self._curveCheck = qt.QCheckBox(_("Draw each patch as a curve in the 3D view"))
        self._curveCheck.setToolTip(_("Instead of the four corners: place a closed curve on the arch "
                                      "and the point inside it."))
        self._sectionLayouts[formgen.DEFAULT_SECTION].addRow(self._curveCheck)
        self._curveCheck.toggled.connect(self._applyVisibility)
        for panel in self._panels.values():
            panel.setBusy(False, False)
        self._applyVisibility()
        if slicer.app.layoutManager() is not None and self._previousLayout is not None:
            for panel in self._panels.values():
                panel.applyViews()

    def _patchChoice(self) -> str:
        widget = self._argWidgets.get("patch")
        return formgen.collect({"patch": widget})["patch"] if widget is not None else PATCH_PALATE

    def method(self) -> str:
        """How the patches are made: "palate" (four corners), "curve", or "mgl" (the mucogingival band)."""
        if self._patchChoice() == PATCH_MGL:
            return "mgl"
        return "curve" if self._curveCheck is not None and self._curveCheck.isChecked() else "palate"

    def _applyVisibility(self, *_args) -> None:
        super()._applyVisibility(*_args)
        if self._curveCheck is None:
            return
        method = self.method()
        self._curveCheck.setVisible(self._patchChoice() != PATCH_MGL)
        for panel in self._panels.values():
            panel.sync(method)
            panel.schedulePreview()

    def teeth(self) -> dict:
        """Corner -> tooth number, from the schema's defaults (the form hides them)."""
        arguments = (self._schema or {}).get("arguments", {})
        teeth = {}
        for corner in CORNERS:
            initial = arguments.get(f"tooth_{corner}", {}).get("initial")
            if initial is None:
                return {}
            teeth[corner] = int(initial)
        return teeth

    def identity(self, role):
        """What names the arch when it is a model of the scene: its file is a new export at every run."""
        node = self.chosenNode(role, None, scene_only=True)
        if node is None or node.GetPolyData() is None:
            return None
        return ("scene", node.GetID(), node.GetPolyData().GetMTime())

    def chosenNode(self, role, loaded, scene_only=False):
        widget = self._inputWidgets.get(role)
        volume = getattr(widget, "volume_name", None) if widget is not None else None
        if volume and volume():
            return self._sceneVolumes.get(volume())
        if scene_only or widget is None or not widget.currentPath:
            return None
        return loaded if loaded is not None and loaded.GetScene() is not None else None

    def _fillServerSelectable(self, arg_name: str, kind: str, data: dict) -> list:
        """Offer the T1/T2 test folder only (see TEST_FOLDER)."""
        if kind == "testfile":
            data = only_test_folder(data)
        return super()._fillServerSelectable(arg_name, kind, data)

    def _useTestFile(self, arg_name: str, name: str, path: str) -> None:
        """A hosted folder of test files fills the row with the file that is its part.

        FlexReg's test set is one folder holding the fixed scan (T1) and the
        moving one (T2): picked in either row, it is the file that row wants,
        as the classic panel's TestFile buttons were.
        """
        wanted = TEST_FILES.get(arg_name)
        if wanted and os.path.isdir(path) and os.path.isfile(os.path.join(path, wanted)):
            path = os.path.join(path, wanted)
        super()._useTestFile(arg_name, name, path)

    def _showInScene(self, arg_name: str, path: str, label: str = "") -> bool:
        """Show a picked arch in its own view, and remember the node the base made of it."""
        before = {node.GetID() for node in slicer.util.getNodesByClass("vtkMRMLModelNode")}
        shown = super()._showInScene(arg_name, path, label)
        if not shown or arg_name not in VIEW_TAGS:
            return shown
        new = [node for node in slicer.util.getNodesByClass("vtkMRMLModelNode")
               if node.GetID() not in before]
        node = new[-1] if new else None
        if arg_name in self._panels:
            self._panels[arg_name].setInput(node)
        else:
            show_only_in(node, VIEW_TAGS[arg_name])
        return shown

    # ------------------------------------------------------------------
    # Update: the patch of one arch
    # ------------------------------------------------------------------

    def _busyReason(self) -> str:
        if self._updating is not None:
            return _("The patch of the {name} arch is being updated. Wait for it to finish, or "
                     "cancel it, before starting another.").format(name=self._updating.name)
        return super()._busyReason()

    def _checkCanApply(self, *_args) -> None:
        """Apply's state, and each Update's: both wait for any run or Update that is going."""
        super()._checkCanApply(*_args)
        panels = getattr(self, "_panels", None)
        if not panels:
            return
        busy = bool(super()._busyReason()) or self._updating is not None
        for panel in panels.values():
            panel.setBusy(panel is self._updating, busy)

    def _refreshBusy(self) -> None:
        self._checkCanApply()

    def onUpdate(self, role: str) -> None:
        panel = self._panels[role]
        if self._updating is panel:
            self._cancelUpdate()
            return
        reason = self._busyReason()
        if reason:
            slicer.util.warningDisplay(plain_text(reason))
            return
        try:
            self._flex.plan = plan_source()
        except EngineUnavailable as error:
            slicer.util.errorDisplay(plain_text(str(error)))
            return
        workspace = slicer_io.TempWorkspace()
        workspace.__enter__()
        try:
            settings = panel.settings()
            path = self._prepareOneInputFile(workspace, role, "single_file")
            if not path:
                raise ValueError(_("Choose the {name} arch first.").format(name=panel.name))
        except Exception as error:  # noqa: BLE001 -- shown to the user
            workspace.__exit__(None, None, None)
            slicer.util.errorDisplay(plain_text(str(error)))
            return
        # The outline's fill is painted on the working copy and the file is
        # read from the user's: nothing painted can leave with it.
        panel.clearPreview(keep_cache=True)
        cancel = threading.Event()
        run_id = new_run_id()
        self._updating, self._updateCancel, self._updateRun = panel, cancel, run_id
        panel.setStatus(_("Starting..."))
        self._refreshBusy()

        def task(progress_cb):
            return self._flex.update(role, path, settings, progress_cb=progress_cb, event_cb=progress_cb,
                                     cancel_event=cancel, run_id=run_id)

        def finish():
            workspace.__exit__(None, None, None)
            self._updating = self._updateJob = None
            panel.setStatus("")
            self._refreshBusy()
            panel.schedulePreview()

        def done(result):
            finish()
            try:
                panel.showPatched(result.path, settings)
            except Exception as error:  # noqa: BLE001 -- shown to the user
                slicer.util.errorDisplay(plain_text(str(error)))
                return
            notes = list(getattr(result, "notes", None) or [])
            if notes:
                slicer.util.warningDisplay(plain_text("\n\n".join(notes)))

        def failed(error):
            finish()
            if not isinstance(error, RunCancelled):
                slicer.util.errorDisplay(plain_text(str(error)))

        def progress(message):
            text = message.get("message") if isinstance(message, dict) else str(message)
            panel.setStatus(text)

        self._updateJob = BackgroundJob(task, on_success=done, on_error=failed, on_progress=progress,
                                        cancel_event=cancel)
        self._updateJob.start()

    def _cancelUpdate(self) -> None:
        """Stop the Update under way: the work stops at its next step, the network step at once."""
        if self._updateCancel is not None:
            self._updateCancel.set()
        run_id, flex = self._updateRun, self._flex
        if self._updating is not None:
            self._updating.setStatus(_("Cancelling..."))

        def cancel():
            try:
                flex.cancel_run(run_id)
            except Exception:  # noqa: BLE001 -- nothing to tell the user
                logger.debug("Cancel of the network step failed", exc_info=True)

        threading.Thread(target=cancel, name="flexreg-update-cancel", daemon=True).start()

    # ------------------------------------------------------------------
    # Apply: the registration
    # ------------------------------------------------------------------

    def collectArgs(self) -> dict:
        args = super().collectArgs()
        # Apply registers: what each arch's patch is made from goes with it, so
        # the client builds the ones Update did not (or no longer matches).
        args["mode"] = "Register"
        args[SCAN_SETTINGS] = {role: self._panels[role].settings() for role in SCAN_ROLES}
        return args

    def prepareInputFiles(self, workspace, batch=None) -> dict:
        files = super().prepareInputFiles(workspace, batch) if batch else super().prepareInputFiles(workspace)
        other, moving = files.get("also_move"), files.get("surfaces")
        if other and moving and same_file_name(other, moving):
            # The tool writes both results as <name><suffix> in one folder: two
            # arches called alike would give one file. Said before anything is queued.
            raise ValueError(_(
                "The arch to register and the arch to move have the same file name: their "
                "results would overwrite each other. Rename one of them."))
        return files

    def onApplyButton(self) -> None:
        reason = self._updating is not None
        if reason:
            slicer.util.warningDisplay(plain_text(self._busyReason()))
            return
        try:
            # Qt state (Slicer's settings, its cache path) is read here, on the
            # main thread: the run, on a worker, only gets plain paths.
            self._flex.plan = plan_source()
        except EngineUnavailable as error:
            slicer.util.errorDisplay(plain_text(str(error)))
            return
        for panel in self._panels.values():
            panel.clearPreview(keep_cache=True)
        try:
            super().onApplyButton()
        finally:
            self._refreshBusy()
            for panel in self._panels.values():
                panel.schedulePreview()

    def cleanup(self) -> None:
        if self._updateCancel is not None:
            self._updateCancel.set()
        for panel in self._panels.values():
            panel.cleanup()
        for node in self._resultNodes:
            remove_node(node)
        self._resultNodes = []
        manager = slicer.app.layoutManager()
        if manager is not None and self._previousLayout is not None:
            manager.setLayout(self._previousLayout)
            self._previousLayout = None
        self._flex.cache.close()
        super().cleanup()

    # ------------------------------------------------------------------
    # Result
    # ------------------------------------------------------------------

    def handleResult(self, result) -> None:
        """Unpack and announce (base class), load the arches, show the registration in the third view."""
        super().handleResult(result)
        outputDir = self._outputFolderWidget.currentPath if self._outputFolderWidget else None
        report = self._readRunReport(outputDir) if outputDir else None
        before = {node.GetID() for node in slicer.util.getNodesByClass("vtkMRMLModelNode")}
        self._maybeLoadResults()
        loaded = [node for node in slicer.util.getNodesByClass("vtkMRMLModelNode")
                  if node.GetID() not in before]
        self._showRegistration(loaded)
        notes = list(getattr(result, "notes", None) or [])
        notes.extend(self._reportNotes(report))
        if notes:
            slicer.util.warningDisplay(plain_text("\n\n".join(notes)))

    def _showRegistration(self, loaded) -> None:
        """T1 and the registered T2 together in the third view; the two views of the arches as they were."""
        for node in self._resultNodes:
            remove_node(node)
        self._resultNodes = []
        # The patches Apply built that Update had not: shown in their own views.
        for role, panel in self._panels.items():
            entry = self._flex.cache.latest(role)
            if entry and panel.shownStamp != (entry["path"], os.stat(entry["path"]).st_mtime_ns):
                try:
                    panel.showPatched(entry["path"], None)
                except Exception:  # noqa: BLE001 -- the registration is already done
                    logger.warning("Could not show the patch of the %s arch", role, exc_info=True)
        for node in loaded:
            show_only_in(node, RESULT_TAG)
            self._resultNodes.append(node)
        moving = self._inputWidgets["surfaces"].currentPath
        stem = os.path.splitext(os.path.basename(moving))[0] if moving else None
        registered = next((node for node in loaded if stem and node.GetName().startswith(stem)), None)
        if registered is not None and registered.GetDisplayNode() is not None:
            registered.GetDisplayNode().SetColor(*COLORS["surfaces"])
            registered.GetDisplayNode().SetScalarVisibility(False)
        entry = self._flex.cache.latest("reference")
        if entry is not None:
            fixed = slicer.util.loadModel(entry["path"])
            fixed.SetName("T1 (fixed arch)")
            fixed.SetSaveWithScene(False)
            show_only_in(fixed, RESULT_TAG)
            fixed.GetDisplayNode().SetColor(*COLORS["reference"])
            fixed.GetDisplayNode().SetScalarVisibility(False)
            self._resultNodes.append(fixed)
        for panel in self._panels.values():
            panel.show()
        for node in self._resultNodes:
            if node.GetDisplayNode() is not None:
                node.GetDisplayNode().SetVisibility(True)

    @staticmethod
    def _reportNotes(report) -> list:
        """What the tool's report says that the files do not: what failed, and a poor fit."""
        notes = []
        for entry in ((report or {}).get("surfaces") or {}).values():
            if entry.get("status") == "failed":
                notes.append(_("FlexReg could not process an arch ({step}): {error}").format(
                    step=entry.get("step", "?"), error=entry.get("error", "")))
            residual = entry.get("residual_mm")
            if residual is not None and residual > 1.0:
                notes.append(_(
                    "The registration is loose (RMS residual {residual:.2f} mm): the two patches may "
                    "not cover the same tissue. Check the patch on each arch.").format(residual=residual))
        return notes
