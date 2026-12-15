"""
Automatic multi-anatomical skull structure segmentation (AMASSS) of cone-beam computed tomography scans (CBCT)

Authors :
- Maxime Gillot (UoM)
- Baptiste Baquero (UoM)

"""

import os
import glob
import time
import shutil
import sys

import vtk, qt, slicer
from slicer.ScriptedLoadableModule import *
from slicer.util import VTKObservationMixin, pip_install
try:
    import importlib.metadata as importlib_metadata
except ImportError:
    import importlib_metadata

# ADTLib sits next to the modules in an installed build, in the directory Slicer
# already has on sys.path. A source tree has no such entry -- a module search
# path only gets there once Slicer finds a module in it, and ADT holds none --
# so the entry points walk up to the holder directory and add it themselves.
# This has to run before the first import of anything local, not just before
# the ADTLib ones: ALI reaches ADTLib through ALI_Method.IOS.
_adt_root = os.path.dirname(os.path.realpath(__file__))
while not os.path.isdir(os.path.join(_adt_root, "ADT", "ADTLib")) \
        and _adt_root != os.path.dirname(_adt_root):
    _adt_root = os.path.dirname(_adt_root)
if os.path.join(_adt_root, "ADT") not in sys.path:
    sys.path.append(os.path.join(_adt_root, "ADT"))

from ADTLib.logging_setup import get_logger

from ADTLib.model_registry import AMASSS_CBCT, AMASSS_TEST_SCAN
from ADTLib.testdata import TestDataError, ensure_with_progress
from ADTLib.theming import update_line_edit_and_combo_box
from ADTLib.env.deps import (
    TORCH_FAMILY, check_lib_installed as lib_satisfies, requirement,
    torch_cuda_conflict)
from ADTLib.env.cuda import torch_install_arguments
import platform

# --- LOGGING CONFIGURATION ---
logger = get_logger("AMASSS")

# torch 2.2.0 is compiled against numpy 1.x: numpy>=2 breaks every torch import
# with "_ARRAY_API not found", including in the nnUNet subprocesses.
NUMPY_PINNED_VERSION = "1.26.4"

def _get_installed_version(lib_name):
    try:
        return importlib_metadata.version(lib_name)
    except importlib_metadata.PackageNotFoundError:
        raise importlib_metadata.PackageNotFoundError

def fix_numpy_version():
    '''
    Restore the numpy version torch was built against.
    pip resolves each install independently, so a package installed afterwards
    (nnunetv2 requires numpy>=1.24) can silently pull numpy 2.x and break torch.
    Has to be re-checked once every package is installed.
    '''
    from packaging.version import Version
    try:
        installed_version = _get_installed_version("numpy")
    except importlib_metadata.PackageNotFoundError:
        installed_version = None

    if installed_version is None or Version(installed_version) >= Version("2.0.0"):
        logger.info(f'numpy {installed_version} is incompatible with torch: reinstalling numpy=={NUMPY_PINNED_VERSION}')
        pip_install(f'numpy=={NUMPY_PINNED_VERSION}')
        return True
    return False

def check_lib_installed(lib_name, required_version=None, system=None):
    '''
    Check if the library with the good version (if needed) is already installed in the slicer environment
    input: lib_name (str) : name of the library
            required_version (str) : required version of the library (if None, any version is accepted)
    output: bool : True if the library is installed with the good version, False otherwise

    `system` no longer changes the answer -- it used to gate the CUDA check on
    Windows -- but the call site still passes it and it says which platform the
    install branch will take, so it stays.
    '''
    if lib_name in TORCH_FAMILY and torch_cuda_conflict():
      # Only an EXPLICIT disagreement counts: two members declaring different
      # +cuXXX builds. A mismatch there imports fine and fails much later,
      # inside a model, with an `undefined symbol` nobody can read back to its
      # cause -- and the copy this replaces compared the first pair only, so a
      # torchaudio out of step with the other two answered "agree".
      #
      # The strict `torch_cuda_builds_agree` was wired here first, and it cried
      # wolf: a plain PyPI wheel carries no +cuXXX label at all, so a perfectly
      # matching trio -- torch 2.2.0, torchvision 0.17.0, torchaudio 2.2.0 --
      # was reported non-conforming and the dialog offered to "update torch
      # 2.2.0 -> 2.2.0", which blocked the run for nothing.
      #
      # What is given up: a CPU wheel is no longer force-replaced by a CUDA
      # one. That never happened on Linux anyway, and refusing to run over a
      # label that says nothing is worse than running on a wheel that works.
      return False

    # And the version itself, which string equality could not answer: a `>=`
    # constraint never matched, so dicom2nifti and nnunetv2 were proposed for
    # reinstallation at every run, on every machine; and `2.2.0+cu118` read as
    # "not 2.2.0", so a CUDA wheel always looked wrong.
    return lib_satisfies(lib_name, required_version)

def install_function(self,list_libs:list,system:str):
    '''
    Test the necessary libraries and install them with the specific version if needed
    User is asked if he wants to install/update-by changing his environment- the libraries with a pop-up window
    '''
    libs = list_libs
    libs_to_install = []
    libs_to_update = []
    for lib, version in libs:
        if not check_lib_installed(lib, version,system):
            try:
              # check if the library is already installed
              if _get_installed_version(lib):
                libs_to_update.append((lib, version))
            except Exception:
              libs_to_install.append((lib, version))

    if libs_to_install or libs_to_update:
          message = "The following changes are required for the libraries:\n"

          #Specify which libraries will be updated with a new version
          #and which libraries will be installed for the first time
          if libs_to_update:

              message += "\nLibraries to update (version mismatch):\n"
              message += "\n".join([f"{lib} (current: {_get_installed_version(lib)}) -> {version}" for lib, version in libs_to_update])

          if libs_to_install:
              message += "\nLibraries to install:\n"
              message += "\n".join([requirement(lib, version) for lib, version in libs_to_install])

          message += "\n\nDo you agree to modify these libraries? Doing so could cause conflicts with other installed Extensions."
          message += "\n\n (If you are using other extensions, consider downloading another Slicer to use AutomatedDentalTools exclusively.)"

          user_choice = slicer.util.confirmYesNoDisplay(message)

          if user_choice:
              self.ui.label_installation.setVisible(True)
              self.ui.nb_package.setVisible(True)
              len_libs = len(libs_to_install+libs_to_update)
              self.ui.nb_package.setText(f"Package: 0/{len_libs}")
              nb_installed = 0

              if system == "Windows":
                # Installation specified for Windows system
                already_installed =False
                for lib, version in libs_to_install:
                  if lib == "torch" or lib=="torchvision" or lib== "torchaudio":
                    # The channel used to be read off the CUDA the *installed*
                    # torch was built for, which answers what is there rather
                    # than what this GPU needs, and mapped everything above 12.1
                    # back down to cu121 - the one build an RTX 50 series cannot
                    # run. It is read off the GPU now.
                    if not already_installed:
                      already_installed = True
                      arguments = torch_install_arguments()
                      if arguments is None:
                        logger.info("the installed torch already serves this GPU")
                      else:
                        pip_install(arguments)
                      nb_installed += 3

                  else:
                    pip_install(requirement(lib, version))
                    nb_installed += 1
                  self.ui.nb_package.setText(f"Package: {nb_installed}/{len_libs}")

                fix_numpy_version()
                return True

              else:
                torch_libs = ["torch", "torchvision", "torchaudio"]
                libs_to_pip = libs_to_install + libs_to_update

                if any(lib in torch_libs for lib, version in libs_to_pip):
                  # cu118 was hardcoded here, and its kernels stop at sm_90.
                  arguments = torch_install_arguments()
                  if arguments is None:
                    logger.info("the installed torch already serves this GPU")
                  else:
                    pip_install(arguments)
                  nb_installed += sum(1 for lib, version in libs_to_pip if lib in torch_libs)
                  self.ui.nb_package.setText(f"Package: {nb_installed}/{len_libs}")

                for lib, version in libs_to_pip:
                  if lib in torch_libs:
                    continue
                  pip_install(requirement(lib, version))
                  nb_installed += 1
                  self.ui.nb_package.setText(f"Package: {nb_installed}/{len_libs}")

                fix_numpy_version()
                return True
          else :
            return False
    else:
        return True

#region ========== FUNCTIONS ==========
def GetSegGroup(group_landmark):
  seg_group = {}
  for group,labels in group_landmark.items():
      for label in labels:
          seg_group[label] = group
  return seg_group

def PathFromNode(node):
  storage_node=node.GetStorageNode()
  if storage_node is not None:
    filepath=storage_node.GetFullNameFromFileName()
  else:
    filepath=None
  return filepath

def createProgressDialog(parent=None, value=0, maximum=100, windowTitle="Starting..."):
    # import qt # qt.qVersion()
    progress_indicator = qt.QProgressDialog()  #(parent if parent else self.mainWindow())
    progress_indicator.minimumDuration = 0
    progress_indicator.maximum = maximum
    progress_indicator.value = value
    progress_indicator.windowTitle = windowTitle
    return progress_indicator

#========= GLOBAL VARIABLES =========

# The nnUNet model archive, the same one AREG and VFACE already download. The
# previous link pointed at `releases/tag/...`, the web page of the release:
# GitHub serves it with a 200, and nothing comes out of it but a browser tab.
MODEL_LINK = f"{AMASSS_CBCT}/AMASSS_Models.zip"
SCAN_LINK = AMASSS_TEST_SCAN

GROUPS_FF_SEG = {
  "Bones" : ["Mandible","Maxilla","Cranial base","Cervical vertebra"],
  "Soft tissue" :['Upper airway','Skin',],
  "Masks" : ["Cranial Base (Mask)","Mandible (Mask)","Maxilla (Mask)"],
}

GROUPS_HD_SEG = {
  "Bones" : ["Mandible","Maxilla"],
  "Teeth" : ['Teeth','Root canal'],
  "Nerves" : ['Mandibular canal'],
}

DEFAULT_SELECT = ["Mandible","Maxilla","Cranial base","Cervical vertebra","Upper airway","Root canal"]

UNAVAILABLE_MODELS = ["Teeth","Mandibular canal"]

TRANSLATE ={
  "Mandible" : "MAND",
  "Maxilla" : "MAX",
  "Cranial base" : "CB",
  "Cervical vertebra" : "CV",
  "Root canal" : "RC",
  "Mandibular canal" : "MCAN",
  "Upper airway" : "UAW",
  "Skin" : "SKIN",
  "Teeth" : "TEETH",
  "Cranial Base (Mask)" : "CBMASK",
  "Mandible (Mask)" : "MANDMASK",
  "Maxilla (Mask)" : "MAXMASK",
}

LOADED_VTK_FILES = {}
#
# AMASSS
#
class AMASSS(ScriptedLoadableModule):
  """
  AMASSS (https://github.com/Maxlo24/Slicer_Automatic_Tools/blob/main/AMASSS/AMASSS.py)
  Uses ScriptedLoadableModule base class, available at:
  https://github.com/Slicer/Slicer/blob/master/Base/Python/slicer/ScriptedLoadableModule.py
  """

  def __init__(self, parent):
    ScriptedLoadableModule.__init__(self, parent)
    self.parent.title = "AMASSS"
    self.parent.categories = ["Automated Dental Tools"]  # set categories (folders where the module shows up in the module selector)
    self.parent.dependencies = []
    self.parent.contributors = ["Maxime Gillot (CPE Lyon & UoM), Baptiste Baquero (CPE Lyon & UoM), Lucia Cevidanes (UoM), Juan Carlos Prieto (UoNC)"]
    self.parent.helpText = """
      This is a module that will allow you to automatically perform segmentation of skull structures in your CBCT scans.
      """
    self.parent.acknowledgementText = """
    This file was developed by Maxime Gillot (CPE Lyon & UoM), Baptiste Baquero (CPE Lyon & UoM)
    and was supported by NIDCR R01 024450, AA0F Dewel Memorial Biomedical Research award and by
    Research Enhancement Award Activity 141 from the University of the Pacific, Arthur A. Dugoni School of Dentistry.
    """

#
# AMASSSWidget
#
class AMASSSWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):
  """
  AMASSS (https://github.com/Maxlo24/Slicer_Automatic_Tools/blob/main/AMASSS/AMASSS.py)
  Uses ScriptedLoadableModuleWidget base class, available at:
  https://github.com/Slicer/Slicer/blob/master/Base/Python/slicer/ScriptedLoadableModule.py
  """

  def __init__(self, parent=None):
    """
    Called when the user opens the module the first time and the widget is initialized.
    """
    ScriptedLoadableModuleWidget.__init__(self, parent)
    VTKObservationMixin.__init__(self)  # needed for parameter node observation
    self.logic = None
    self._parameterNode = None
    self._updatingGUIFromParameterNode = False
    self.uiWidget = None  # Store reference to UI widget for styling
    self.MRMLNode_scan = None # MRML node of the selected scan
    self.input_path = None # path to the folder containing the scans
    self.folder_as_input = False # 0 for file, 1 for folder
    self.isSegmentInput = False # Is the input (folder or file) is a Segmentation
    self.isDCMInput = False
    self.output_folder = None # path to the folder where the segmentations will be saved
    self.vtk_output_folder = None
    self.use_small_FOV = False # use high resolution model
    self.save_surface = True # True: save surface .vtk of the segmentation
    self.output_selection = "MERGE" # m: merged, s: separated, ms: both
    self.prediction_ID = "Seg_Pred" # ID to put in the prediction name
    self.save_in_input_folder = True # path to the folder where the results will be saved
    self.center_all = False # True: center all the scan seg and surfaces in the same position
    self.save_adjusted = False # True: save the contrast adjusted scan
    self.smoothing = 5 # Default smoothing value for the generated surface
    self.scan_count = 0 # number of scans in the input folder
    self.seg_cout = 0 # number of segmentations to perform
    self.total_seg_progress = 0 # total number of step to perform
    self.prediction_step = 0 # step of the prediction
    self.progress = 0 # progress of the prediction
    self.startTime = 0 # start time of the prediction
    self.temp_dir = None # the temporary folder of this session's runs, removed on close

  def setup(self):
    """
    Called when the user opens the module the first time and the widget is initialized.
    """
    #===== WIDGET =====
    ScriptedLoadableModuleWidget.setup(self)

    # Load widget from .ui file (created by Qt Designer).
    # Additional widgets can be instantiated manually and added to self.layout.
    ui_widget = slicer.util.loadUI(self.resourcePath('UI/AMASSS.ui'))
    self.uiWidget = ui_widget  # Store reference for styling
    self.layout.addWidget(ui_widget)
    self.ui = slicer.util.childWidgetVariables(ui_widget)
    
    # Apply dark mode styling if needed
    self._applyDarkModeStylesheet(ui_widget)

    # Set scene in MRML widgets. Make sure that in Qt designer the top-level qMRMLWidget's
    # "mrmlSceneChanged(vtkMRMLScene*)" signal in is connected to each MRML widget's.
    # "setMRMLScene(vtkMRMLScene*)" slot.
    ui_widget.setMRMLScene(slicer.mrmlScene)

    # Create logic class. Logic implements all computations that should be possible to run
    # in batch mode, without a graphical user interface.
    self.logic = AMASSSLogic()

    # These connections ensure that we update parameter node when scene is closed
    self.addObserver(slicer.mrmlScene, slicer.mrmlScene.StartCloseEvent, self.onSceneStartClose)
    self.addObserver(slicer.mrmlScene, slicer.mrmlScene.EndCloseEvent, self.onSceneEndClose)
    #endregion


    # Input type
    self.ui.input_type_select.currentIndexChanged.connect(self.SwitchInputType)
    self.SwitchInputType(0)

    # For NIFTI, NRRD, GIPL, DICOM or Segmentation as input
    self.ui.InputTypecomboBox.currentIndexChanged.connect(self.SwitchInputExtension)

    # Input scan
    self.ui.MRMLNodeComboBox_file.setMRMLScene(slicer.mrmlScene)
    self.ui.MRMLNodeComboBox_file.currentNodeChanged.connect(self.onNodeChanged)
    self.MRMLNode_scan = slicer.mrmlScene.GetNodeByID(self.ui.MRMLNodeComboBox_file.currentNodeID)

    self.ui.SearchScanFolder.connect('clicked(bool)',self.onSearchScanButton)

    # model folder
    self.ui.SearchModelFolder.connect('clicked(bool)',self.onSearchModelButton)

    # Download model
    self.ui.DownloadButton.connect('clicked(bool)',self.onDownloadButton)
    self.ui.TestFilesButton.connect('clicked(bool)',self.onTestFilesButton)
    self.UpdateTestFilesButton()

    #endregion

      #region == SEGMENTATION SELECTION ==

    self.ui.smallFOVCheckBox.connect("toggled(bool)",self.onSmallFOVCheckBox)
    self.seg_tab = LMTab()
    # seg_tab_widget,seg_buttons_dic = GenLandmarkTab(Landmarks_group)
    self.ui.OptionVLayout.addWidget(self.seg_tab.widget)
    self.seg_tab.Clear()
    self.seg_tab.FillTab(GROUPS_FF_SEG)

    #endregion

      #region == OUTPUT ==

    # Output type
    self.ui.OutputTypecomboBox.currentIndexChanged.connect(self.SwitchOutputType)

    # Generate vtk file
    self.ui.checkBoxSurfaceSelect.connect("toggled(bool)", self.UpdateSaveSurface)

    # Save in a folder
    self.ui.SavePredictCheckBox.connect("toggled(bool)", self.UpdateSaveFolder)

    # folder selection
    self.ui.SearchSaveFolder.connect('clicked(bool)',self.onSearchSaveButton)
    self.ui.SearchSaveFolder.setHidden(True)
    self.ui.SaveFolderLineEdit.setHidden(True)
    self.ui.PredictFolderLabel.setHidden(True)

    # smoothing
    self.ui.horizontalSliderSmoothing.valueChanged.connect(self.onSmoothingSlider)
    self.ui.spinBoxSmoothing.valueChanged.connect(self.onSmoothingSpinbox)
    self.UpdateSaveSurface(False)

    self.ui.nb_package.setVisible(False)
    self.ui.label_installation.setVisible(False)

    self.ui.PredictionButton.connect('clicked(bool)', self.onPredictButton)

    self.ui.CancelButton.connect('clicked(bool)', self.onCancel)
    self.RunningUI(False)
    self.initializeParameterNode()

  def _updateAllLabelsColor(self, parent, color):
    """
    Recursively update the color of all QLabel widgets in the hierarchy.
    """
    # Update current widget if it's a QLabel
    if isinstance(parent, qt.QLabel):
      try:
        parent.setStyleSheet(f"color: #{color.name().lstrip('#')};")
      except (AttributeError, RuntimeError):
          # A widget without that method, or whose C++ object is already gone.
          pass
    
    # Recursively update all children
    if hasattr(parent, 'children'):
      for child in parent.children():
        self._updateAllLabelsColor(child, color)

  def _updateDynamicWidgetsColor(self, parent):
    """
    Recursively update the color of dynamically created widgets (QCheckBox, QPushButton, etc).
    """
    # Update QCheckBox text color
    if isinstance(parent, qt.QCheckBox):
      try:
        parent.setStyleSheet("color: #ffffff;")
      except (AttributeError, RuntimeError):
          pass
    
    # Update QPushButton text color (for Switch tab selection button in LMTab)
    if isinstance(parent, qt.QPushButton):
      try:
        parent.setStyleSheet("color: #ffffff;")
      except (AttributeError, RuntimeError):
          pass
    
    # Recursively update all children
    if hasattr(parent, 'children'):
      for child in parent.children():
        self._updateDynamicWidgetsColor(child)

  def _updateMRMLNodeComboBoxColor(self, parent):
    """
    Recursively update the color of qMRMLNodeComboBox widgets.
    These widgets need special handling as they don't respond well to standard CSS.
    """
    # Import at function level to handle qMRMLNodeComboBox
    try:
      # Check if widget is qMRMLNodeComboBox
      widget_class_name = parent.__class__.__name__
      if 'qMRMLNodeComboBox' in widget_class_name:
        try:
          # Force dark background and white text
          parent.setStyleSheet("""
            qMRMLNodeComboBox {
              background-color: #3c3c3c;
              color: #ffffff;
              border: 1px solid #555555;
              padding: 4px;
            }
          """)
          # Also try to update any child widgets
          if hasattr(parent, 'children'):
            for child in parent.children():
              try:
                child.setStyleSheet("color: #ffffff; background-color: #3c3c3c;")
              except (AttributeError, RuntimeError):
                  pass
        except (AttributeError, RuntimeError):
            pass
    except (AttributeError, RuntimeError):
        pass
    
    # Recursively update all children
    if hasattr(parent, 'children'):
      for child in parent.children():
        self._updateMRMLNodeComboBoxColor(child)

  def _updateLineEditAndComboBoxDarkMode(self, parent):
    """Shared recursive pass, kept as a method for the existing call sites."""
    update_line_edit_and_combo_box(parent)

  def SwitchInputType(self,index):

    if index == 1:
      self.folder_as_input = True
      self.input_path = None

    else:
      self.folder_as_input = False
      self.onNodeChanged()

    self.ui.label_folder_select.setVisible(self.folder_as_input)
    self.ui.lineEditScanPath.setVisible(self.folder_as_input)
    self.ui.SearchScanFolder.setVisible(self.folder_as_input)

    self.ui.label_node_select.setVisible(not self.folder_as_input)
    self.ui.MRMLNodeComboBox_file.setVisible(not self.folder_as_input)
    self.ui.emptyLabelNodeSelect.setVisible(not self.folder_as_input)

  def SwitchInputExtension(self,index):
    if index == 0: # NIFTI, NRRD, GIPL Files
      self.isSegmentInputFunction(False)
      self.SwitchInputType(0)
      self.isDCMInput = False

      self.ui.label.setVisible(True)
      self.ui.input_type_select.setVisible(True)
    if index == 1: # DICOM Files
      self.isSegmentInputFunction(False)
      self.SwitchInputType(1)
      self.ui.label.setVisible(False)
      self.ui.input_type_select.setVisible(False)
      self.ui.label_folder_select.setText('DICOM\'s Folder')
      self.isDCMInput = True

    if index == 2: # Segmentation Files
      self.isSegmentInputFunction(True)

    # After the three branches: `isDCMInput` is only set at the end of the
    # second one, and the state of the button depends on both flags.
    self.UpdateTestFilesButton()

  def isSegmentInputFunction(self,seg_input):

    # Set the value to True when checked and vice-versa
    # self.isSegmentInput = not self.isSegmentInput

    if seg_input:
      self.isSegmentInput = True
      self.isDCMInput = False
      self.ui.label_folder_select.setText("Segmentation's Folder")
      self.ui.OptionVLayout.removeWidget(self.seg_tab.widget)
      self.ui.PrePredInfo.setText("Number of segmentation to process : 0")

    else:
      self.isSegmentInput = False
      self.ui.label_folder_select.setText("Scan's Folder")
      self.ui.OptionVLayout.addWidget(self.seg_tab.widget)
      self.seg_tab.Clear()
      self.seg_tab.FillTab(GROUPS_FF_SEG)
      self.ui.PrePredInfo.setText("Number of scans to process : 0")
    # Set to invisble all the unnecessary input

    # The "Test Files" button stays visible: disabled and with the reason in a
    # tooltip, it says why this mode has no test set, where hiding it looked
    # like the button had vanished.
    self.ui.DownloadButton.setVisible(not seg_input)
    self.ui.label_model_select.setVisible(not seg_input)
    self.ui.lineEditModelPath.setVisible(not seg_input)
    self.ui.SearchModelFolder.setVisible(not seg_input)

    self.ui.smallFOVCheckBox.setVisible(not seg_input)
    self.ui.label_6.setVisible(not seg_input)

    # OUTPUT
    self.ui.CenterAllCheckBox.setVisible(not seg_input)
    self.ui.SaveAdjustedCheckBox.setVisible(not seg_input)

    self.ui.label_2.setVisible(not seg_input)
    self.ui.OutputTypecomboBox.setVisible(not seg_input)

    self.ui.label_9.setVisible(not seg_input)
    self.ui.SaveId.setVisible(not seg_input)

    self.ui.checkBoxSurfaceSelect.setVisible(not seg_input)

    # ADVANCED
    self.ui.labelSmoothing.setVisible(seg_input)
    self.ui.horizontalSliderSmoothing.setVisible(seg_input)
    self.ui.spinBoxSmoothing.setVisible(seg_input)

    self.ui.saveInFolder.setVisible(not seg_input)

    # self.ui..setVisible(not self.isSegmentInput)

  def onNodeChanged(self):
    selected = False
    self.MRMLNode_scan = slicer.mrmlScene.GetNodeByID(self.ui.MRMLNodeComboBox_file.currentNodeID)
    if self.MRMLNode_scan is not None:
      self.input_path = PathFromNode(self.MRMLNode_scan)
      self.scan_count = 1

      self.ui.PrePredInfo.setText("Number of scans to process : 1")
      selected = True

    return selected

  def onSearchScanButton(self):
    file_explorer = qt.QFileDialog()
    # file_explorer.setFileMode(qt.QFileDialog.AnyFile)
    scan_folder = file_explorer.getExistingDirectory(self.parent, "Select a scan folder")

    if scan_folder != '':
      if self.isSegmentInput:
        nbr_scans = self.logic.CountFileWithExtention(scan_folder, [".nrrd", ".nrrd.gz", ".nii", ".nii.gz", ".gipl", ".gipl.gz"],exception=["scan"])
      elif self.isDCMInput:
        nbr_scans = len(os.listdir(scan_folder))
      else:
        nbr_scans = self.logic.CountFileWithExtention(scan_folder, [".nrrd", ".nrrd.gz", ".nii", ".nii.gz", ".gipl", ".gipl.gz"])
      if nbr_scans == 0:
        qt.QMessageBox.warning(self.parent, 'Warning', 'No scans found in the selected folder')

      else:
        self.input_path = scan_folder
        self.ui.lineEditScanPath.setText(self.input_path)
        self.ui.PrePredInfo.setText("Number of scans to process : " + str(nbr_scans))
        self.scan_count = nbr_scans

  def onSearchModelButton(self):
    model_folder = qt.QFileDialog.getExistingDirectory(self.parent, "Select a model folder")
    if model_folder != '':
      nbr_model = self.logic.CountFileWithExtention(model_folder, [".pth"], [])
      if nbr_model == 0:
        qt.QMessageBox.warning(self.parent, 'Warning', 'No models found in the selected folder\nPlease select a folder containing .pth files\nYou can download the latest models with\n  "Download latest models" button')

      else:
        self.ui.lineEditModelPath.setText(model_folder)
        self.model_ready = True

  def DownloadPath(self):
    """Where AMASSS keeps what it downloads, next to the other modules."""
    documents = qt.QStandardPaths.writableLocation(qt.QStandardPaths.DocumentsLocation)
    return os.path.join(documents, slicer.app.applicationName + "Downloads", "AMASSS")

  def FindModelRoot(self, directory):
    """The folder the CLI expects: the one holding the structure codes.

    `AMASSS_Models.zip` unfolds into an `AMASSS_Models/`, so the extraction
    folder is one level above what `FindModelFolder` looks for
    (`<root>/<CODE>/**/...__nnUNetPlans__3d_fullres/fold_0`). Pointing the
    field at the level above gives "no nnUNet model found".
    """
    codes = set(TRANSLATE.values())
    for root, dirs, _files in os.walk(directory):
      if codes.intersection(dirs):
        return root
    return directory

  def DownloadModels(self):
    """The nnUNet models, downloaded once. None on failure."""
    try:
      bundle = ensure_with_progress(
        MODEL_LINK, os.path.join(self.DownloadPath(), "Models"), "Segmentation",
        parent=self.parent, title="Downloading the AMASSS models (2 GB)...")
    except (TestDataError, OSError) as error:
      qt.QMessageBox.warning(self.parent, 'Warning',
        'The AMASSS models could not be downloaded:\n%s' % error)
      return None

    model_folder = self.FindModelRoot(bundle)
    self.ui.lineEditModelPath.setText(model_folder)
    self.model_ready = True
    return model_folder

  def onDownloadButton(self):
    self.DownloadModels()

  def onTestFilesButton(self):
    """Fetch the published test set for the current mode, and fill the fields.

    The button that used to be here opened firefox on the release link and
    filled in nothing: the user had to find the file again, put it away, then
    browse to three fields by hand.
    """
    if self.isSegmentInput:
      qt.QMessageBox.warning(self.parent, 'Warning',
        'No test set is published for the Segmentation input mode.')
      return
    if self.isDCMInput:
      qt.QMessageBox.warning(self.parent, 'Warning',
        'No DICOM test set is published for AMASSS. Switch the input type to '
        '"NIFTI, GIPL, NRRD" to get the published test scan.')
      return

    download_path = self.DownloadPath()
    try:
      scan_folder = ensure_with_progress(
        SCAN_LINK, os.path.join(download_path, "Test_Files"), "MG_test_scan",
        parent=self.parent, title="Downloading the AMASSS test scan (99 MB)...")
    except (TestDataError, OSError) as error:
      qt.QMessageBox.warning(self.parent, 'Warning',
        'The AMASSS test scan could not be downloaded:\n%s' % error)
      return

    if self.DownloadModels() is None:
      return

    # The test scan is a folder: without this switch to "Folder as input",
    # the required field we have just filled stays invisible, and it is the
    # MRML node, empty, that the prediction would read.
    self.ui.input_type_select.setCurrentIndex(1)
    self.input_path = scan_folder
    self.ui.lineEditScanPath.setText(scan_folder)
    self.scan_count = self.logic.CountFileWithExtention(scan_folder)
    self.ui.PrePredInfo.setText(
      "Number of scans to process : " + str(self.scan_count))

    # An output already chosen is the user's own; we do not touch it.
    if self.ui.SaveFolderLineEdit.text == "":
      output_folder = os.path.join(download_path, "Test_Files", "Segmentations")
      os.makedirs(output_folder, exist_ok=True)
      self.ui.SaveFolderLineEdit.setText(output_folder)

  def UpdateTestFilesButton(self):
    """The button is only offered for the modes whose test set is published."""
    if self.isSegmentInput:
      enabled, reason = False, (
        'AMASSS publishes no test set for the Segmentation input mode.')
    elif self.isDCMInput:
      enabled, reason = False, (
        'AMASSS publishes no DICOM test set. Switch the input type to '
        '"NIFTI, GIPL, NRRD" to use the published test scan.')
    else:
      enabled, reason = True, (
        'Download the published test scan (99 MB) and the segmentation models '
        '(2 GB) once, then fill every required field')
    self.ui.TestFilesButton.setEnabled(enabled)
    self.ui.TestFilesButton.setToolTip(reason)

    #endregion

    #region == SEGMENTATION SELECTION ==
  def onSmallFOVCheckBox(self,checked):
    self.use_small_FOV = checked
    if self.use_small_FOV:
      self.seg_tab.Clear()
      self.seg_tab.FillTab(GROUPS_HD_SEG)
    else:
      self.seg_tab.Clear()
      self.seg_tab.FillTab(GROUPS_FF_SEG)
    #region == OUTPUT ==

  def UpdateSaveFolder(self,checked):

    hide = checked

    self.ui.SearchSaveFolder.setHidden(hide)
    self.ui.SaveFolderLineEdit.setHidden(hide)
    self.ui.PredictFolderLabel.setHidden(hide)

    # Apply styles to SaveFolderLineEdit when shown
    if not hide:
      # Detect dark mode
      app = qt.QApplication.instance()
      palette = app.palette()
      bg_color = palette.color(qt.QPalette.Window)
      bg_brightness = bg_color.lightness()
      
      if bg_brightness < 128:
        # Dark mode
        self.ui.SaveFolderLineEdit.setStyleSheet("""
          QLineEdit {
            background-color: #3c3c3c;
            border: 1px solid #555555;
            border-radius: 4px;
            padding: 6px;
            color: #ffffff;
          }
          QLineEdit:focus {
            border: 2px solid #5dade2;
          }
        """)
      else:
        # Light mode
        self.ui.SaveFolderLineEdit.setStyleSheet("""
          QLineEdit {
            background-color: #ffffff;
            border: 1px solid #e0e6ed;
            border-radius: 4px;
            padding: 6px;
            color: #2c3e50;
          }
          QLineEdit:focus {
            border: 2px solid #3498db;
          }
        """)

    # self.ui.SearchSaveFolder.setEnabled(not caller)
    # self.ui.SaveFolderLineEdit.setEnabled(not caller)

    self.save_in_input_folder = checked

  def UpdateSaveSurface(self,checked):

    self.ui.labelSmoothing.setVisible(checked)
    self.ui.horizontalSliderSmoothing.setVisible(checked)
    self.ui.spinBoxSmoothing.setVisible(checked)

    self.save_surface = checked
    if checked:
      self.ui.saveInFolder.checked = True

  def onSearchSaveButton(self):
    save_folder = qt.QFileDialog.getExistingDirectory(self.parent, "Select a scan folder")
    if save_folder != '':
      self.save_folder = save_folder
      self.ui.SaveFolderLineEdit.setText(self.save_folder)

  def SwitchOutputType(self,index):

    if index == 0:
      self.output_selection = "MERGE"
      self.ui.saveInFolder.checked = False
    elif index == 1:
      self.output_selection = "SEPARATE"
      self.ui.saveInFolder.checked = True

    elif index == 2:
      self.output_selection = "MERGE SEPARATE"
      self.ui.saveInFolder.checked = True
    #endregion

    #region == MORE OPTIONS ==

  def onSmoothingSlider(self):
    self.smoothing = self.ui.horizontalSliderSmoothing.value
    self.ui.spinBoxSmoothing.value = self.smoothing

  def onSmoothingSpinbox(self):
    self.smoothing = self.ui.spinBoxSmoothing.value
    self.ui.horizontalSliderSmoothing.value = self.smoothing
    #region == RUN ==
    #endregion


    #region == RUN ==
  def onPredictButton(self):
    """Start prediction with comprehensive error handling."""
    try:
      logger.info('Prediction button clicked: starting prediction process...')
      
      
      # First, install the required libraries and their version
      try:
        list_libs = [
          # No version against the torch family: which build this machine needs
          # is decided by torch_install_arguments, from the GPU, and a version
          # written here would only make the check flag torch on every press --
          # a 2.2.0 pin flagged the cu128 build an RTX 50 series depends on.
          ('torch',None),('torchvision', None),('torchaudio',None),
          ('itk', None),('blosc2', None),('dicom2nifti', '>=2.6.2'),
          # pydicom is kept on the version Slicer ships: downgrading it to 2.x breaks
          # dicomweb-client and highdicom, hence every DICOM module of Slicer.
          ('pydicom', '3.0.2'),('einops',None),('nibabel',None),('nnunetv2', '>=2.8.0'),
          ('numpy', NUMPY_PINNED_VERSION)
        ]
        logger.info('Checking/installing required libraries...')
        libs_installation = install_function(self, list_libs, platform.system())
        
        if not libs_installation:
          logger.error('User cancelled library installation or installation failed')
          qt.QMessageBox.warning(self.parent, 'Warning',
            'The module will not work properly without the required libraries.\nPlease install them and try again.')
          return
      except Exception as e:
        logger.error(f'Error during library installation: {e}')
        qt.QMessageBox.critical(self.parent, 'Error', f'Failed to check/install libraries:\n{e}')
        return

      self.ui.nb_package.setVisible(False)
      self.ui.label_installation.setVisible(False)

      logger.info('Libraries checked. Validating inputs...')
      ready = True

      # Validate input
      try:
        if self.folder_as_input:
          if self.ui.lineEditScanPath.text == "":
            logger.warning('No scan folder selected')
            qt.QMessageBox.warning(self.parent, 'Warning', 'Please select a scan folder')
            ready = False
        else:
          if not self.onNodeChanged():
            logger.warning('No input file selected')
            qt.QMessageBox.warning(self.parent, 'Warning', 'Please select an input file')
            ready = False

        if self.ui.lineEditModelPath.text == "" and not self.isSegmentInput:
          logger.warning('No model folder selected')
          qt.QMessageBox.warning(self.parent, 'Warning', 'Please select a model folder')
          ready = False

        if not ready:
          return
      except Exception as e:
        logger.error(f'Error validating inputs: {e}')
        qt.QMessageBox.critical(self.parent, 'Error', f'Error validating inputs:\n{e}')
        return

      # Validate segmentation selection
      try:
        selected_seg = []
        for struct in self.seg_tab.GetSelected():
          selected_seg.append(TRANSLATE[struct])

        if len(selected_seg) == 0:
          logger.warning('No segmentation selected')
          qt.QMessageBox.warning(self.parent, 'Warning', 'No segmentation selected')
          return

        self.seg_cout = len(selected_seg)
        logger.info(f'Selected {self.seg_cout} structures for segmentation: {selected_seg}')
      except Exception as e:
        logger.error(f'Error in segmentation selection: {e}')
        qt.QMessageBox.critical(self.parent, 'Error', f'Error in segmentation selection:\n{e}')
        return

      # Build parameters
      try:
        param = {}
        param["inputVolume"] = self.ui.lineEditScanPath.text if self.folder_as_input else self.input_path
        param["modelDirectory"] = '/' if self.isSegmentInput else self.ui.lineEditModelPath.text
        param["highDefinition"] = self.use_small_FOV
        param["skullStructure"] = ",".join(selected_seg)
        param["merge"] = self.output_selection
        param["genVtk"] = self.save_surface
        param["save_in_folder"] = self.ui.saveInFolder.isChecked() or self.ui.checkBoxSurfaceSelect.isChecked()

        # Determine output folder
        if self.save_in_input_folder:
          if os.path.isfile(self.input_path):
            self.output_folder = os.path.dirname(self.input_path)
            self.vtk_output_folder = self.output_folder
          else:
            self.output_folder = self.input_path
            self.vtk_output_folder = None
        else:
          self.output_folder = self.ui.SaveFolderLineEdit.text
          self.vtk_output_folder = None

        if not self.ui.checkBoxSurfaceSelect.isChecked():
          self.vtk_output_folder = None

        param["output_folder"] = self.output_folder
        param["vtk_smooth"] = self.smoothing
        param["prediction_ID"] = self.ui.SaveId.text

        # Create temp directory
        documents_location = qt.QStandardPaths.DocumentsLocation
        documents = qt.QStandardPaths.writableLocation(documents_location)
        temp_dir = os.path.join(documents, slicer.app.applicationName + "_temp_AMASSS")
        
        try:
          os.makedirs(temp_dir, exist_ok=True)
        except Exception as e:
          logger.error(f'Failed to create temp directory: {e}')
          raise

        param["temp_fold"] = temp_dir
        self.temp_dir = temp_dir
        param["SegmentInput"] = self.isSegmentInput
        param["DCMInput"] = self.isDCMInput

        logger.info(f'All parameters set: {param}')
      except Exception as e:
        logger.error(f'Error building parameters: {e}')
        qt.QMessageBox.critical(self.parent, 'Error', f'Error building parameters:\n{e}')
        return

      # Start processing
      try:
        self.logic.process(param)
        logger.info('Logic process initiated')
        self.processObserver = self.logic.cliNode.AddObserver("ModifiedEvent", self.onProcessUpdate)
        self.onProcessStarted()
      except Exception as e:
        logger.error(f'Error starting process: {e}')
        qt.QMessageBox.critical(self.parent, 'Error', f'Error starting process:\n{e}')
        return
        
    except Exception as e:
      logger.error(f'Fatal error in onPredictButton: {e}')
      qt.QMessageBox.critical(self.parent, 'Fatal Error', f'Unexpected error:\n{e}')

  def onProcessStarted(self):

    self.startTime = time.time()
    if not self.isSegmentInput:
      self.ui.PredScanLabel.setText(f"Scan ready for segmentation : 0 / {self.scan_count}")
    else:
      self.ui.PredScanLabel.setText(f"Ouput generated for segmentation : 0 / {self.scan_count}")

    self.total_seg_progress = self.scan_count * self.seg_cout
    self.ui.PredSegLabel.setText(f"Segmented structures : 0 / {self.total_seg_progress}")

    self.prediction_step = 0
    self.progress = 0
    self.RunningUI(True)

    return


  def UpdateRunBtn(self):
    self.ui.PredictionButton.setEnabled(self.scan_ready and self.model_ready)

  def onProcessUpdate(self, caller, event):
      # Update timer
      elapsed = time.time() - self.startTime
      self.ui.TimerLabel.setText(f"Time : {elapsed:.2f}s")

      status = caller.GetStatus()

      # 1) When CLI over:
      if status & caller.Completed:
          if status & caller.ErrorsMask:

              error_text = caller.GetErrorText()
              qt.QMessageBox.critical(
                  slicer.util.mainWindow(),
                  "AMASSS Error",
                  f"An error occurred:\n\n{error_text}"
              )
          else:
              # End process
              self.OnEndProcess()
          return

      #Display progression
      progress = caller.GetProgress()
      if progress > 1:
          progress /= 100.0

      # Number of ready scan
      done_scans = int(round(progress * self.scan_count))
      self.ui.PredScanLabel.setText(
          f"Scan ready for segmentation : {done_scans} / {self.scan_count}"
      )

      # Number of segmented structures
      done_segs = int(round(progress * self.total_seg_progress))

      self.ui.PredSegLabel.setText(
          f"Segmented structures : {done_segs} / {self.total_seg_progress}"
      )


  def onCancel(self):
    """Cancel the process with error handling."""
    try:
      logger.info('User requested process cancellation')
      
      if self.logic.cliNode is not None:
        try:
          logger.info(self.logic.cliNode.GetOutputText())
          self.logic.cliNode.Cancel()
          logger.info('Process cancelled successfully')
        except Exception as e:
          logger.error(f'Error cancelling process: {e}')
      
      self.RunningUI(False)
    except Exception as e:
      logger.error(f'Error in onCancel: {e}')

  def RunningUI(self, run = False):

    self.ui.PredictionButton.setVisible(not run)

    self.ui.CancelButton.setVisible(run)
    self.ui.PredScanLabel.setVisible(False)
    self.ui.PredScanProgressBar.setVisible(False)
    if not self.isSegmentInput:
      self.ui.PredSegLabel.setVisible(run)
      self.ui.PredSegProgressBar.setVisible(False)
    self.ui.TimerLabel.setVisible(run)

    #region == SLICER BASICS ==

  def OnEndProcess(self):
    """Handle process completion with error handling."""
    try:
      logger.info('Process ended. Retrieving output text...')
      
      try:
        output_text = self.logic.cliNode.GetOutputText()
        logger.info(f'Process output: {output_text}')
      except Exception as e:
        logger.warning(f'Could not retrieve process output: {e}')

      stop_time = time.time()
      elapsed_time = stop_time - self.startTime
      logger.info(f'Processing completed in {elapsed_time:.2f} seconds')

      self.RunningUI(False)

      # Load and display VTK files
      try:
        if self.vtk_output_folder is not None:
          logger.info(f'Loading VTK files from {self.vtk_output_folder}')

          files = []
          
          for file in os.listdir(self.vtk_output_folder):
            if file.endswith(".vtk"):
              files.append(os.path.join(self.vtk_output_folder, file))

          logger.info(f'Found {len(files)} VTK files to load')
          
          for models in files:
            try:
              if models not in LOADED_VTK_FILES.keys():
                logger.debug(f'Loading VTK file: {models}')
                model_node = slicer.util.loadModel(models)
                LOADED_VTK_FILES[models] = model_node

                # Edit display properties
                display_node = model_node.GetDisplayNode()
                display_node.SetSliceIntersectionVisibility(True)
                display_node.SetSliceIntersectionThickness(2)
                
                if "Skin" in models or "SKIN" in models:
                  display_node.SetOpacity(0.1)
                  logger.debug(f'Set skin opacity to 0.1 for {models}')
            except Exception as e:
              logger.error(f'Error loading VTK file {models}: {e}')
              continue

          # Adjust opacity for mandible/maxilla when root canal is present
          if True in ["Root-canal" in name for name in LOADED_VTK_FILES.keys()]:
            logger.debug('Root canal model detected, adjusting mandible/maxilla opacity')
            for model, node in LOADED_VTK_FILES.items():
              if True in [x in model for x in ["Mandible", "Maxilla"]]:
                display_node = node.GetDisplayNode()
                display_node.SetOpacity(0.2)
      except Exception as e:
        logger.error(f'Error loading VTK files: {e}')

      self.RunningUI(False)
      logger.info('Process end completed successfully')
    except Exception as e:
      logger.error(f'Error in OnEndProcess: {e}')

  def _applyDarkModeStylesheet(self, uiWidget) -> None:
    """Apply dark mode stylesheet to labels and collapsible buttons if Slicer is in dark mode."""
    # Check if Slicer is using a dark theme
    app = qt.QApplication.instance()
    palette = app.palette()
    
    # Determine if dark mode is active by checking the window background color
    bg_color = palette.color(qt.QPalette.Window)
    is_dark_mode = bg_color.lightness() < 128  # If background is darker than middle gray
    
    if is_dark_mode:
      # Dark mode stylesheet
      dark_stylesheet = """
      /* Labels in dark mode */
      QLabel {
        font-weight: 500;
        color: #e0e0e0 !important;
      }
      
      /* Collapsible buttons in dark mode */
      ctkCollapsibleButton {
        font-weight: 600 !important;
        color: #ffffff !important;
        padding: 8px;
        background-color: #3a3a3a !important;
        border: 1px solid #555555 !important;
        border-radius: 6px;
      }
      
      ctkCollapsibleButton:hover {
        background-color: #454545 !important;
        border: 1px solid #777777 !important;
      }
      
      ctkCollapsibleButton:pressed {
        background-color: #2a2a2a !important;
        border: 1px solid #444444 !important;
      }
      
      /* Push buttons in dark mode */
      QPushButton {
        background-color: #2a6fb8 !important;
        color: #ffffff !important;
        border-radius: 6px;
        padding: 8px;
        font-weight: 600;
        border: 1px solid #1a5fa8 !important;
      }
      
      QPushButton:hover {
        background-color: #3a7fd8 !important;
        border: 1px solid #2a6fb8 !important;
      }
      
      QPushButton:pressed {
        background-color: #1a5fa8 !important;
        border: 1px solid #0a4f98 !important;
      }
      
      /* Radio buttons in dark mode */
      QRadioButton {
        color: #e0e0e0 !important;
        spacing: 5px;
      }
      
      QRadioButton::indicator {
        width: 14px;
        height: 14px;
      }
      
      QRadioButton::indicator:unchecked {
        background-color: #444444;
        border: 1px solid #666666;
        border-radius: 7px;
      }
      
      QRadioButton::indicator:unchecked:hover {
        background-color: #555555;
        border: 1px solid #777777;
      }
      
      QRadioButton::indicator:checked {
        background-color: #2a6fb8;
        border: 1px solid #1a5fa8;
        border-radius: 7px;
      }
      
      /* Line edits and text edits in dark mode */
      QLineEdit, QTextEdit, ctkPathLineEdit {
        color: #e0e0e0 !important;
        background-color: #2a2a2a !important;
        border: 1px solid #444444 !important;
        border-radius: 4px;
      }
      
      QLineEdit:focus, QTextEdit:focus {
        border: 2px solid #3a7fd8 !important;
      }
      
      /* ComboBox in dark mode */
      QComboBox {
        color: #e0e0e0 !important;
        background-color: #2a2a2a !important;
        border: 1px solid #444444 !important;
        border-radius: 4px;
      }
      
      QComboBox:focus {
        border: 2px solid #3a7fd8 !important;
      }
      """
      
      # Apply stylesheet to all widgets
      for widget in uiWidget.findChildren(qt.QWidget):
        widget.setStyleSheet(widget.styleSheet + dark_stylesheet)
    
    else:
      # Light mode stylesheet
      light_stylesheet = """
      /* Labels in light mode */
      QLabel {
        color: #2c3e50;
        font-weight: 500;
      }
      
      /* Collapsible buttons in light mode */
      ctkCollapsibleButton {
        background-color: #ffffff !important;
        border: 1px solid #e0e6ed !important;
        border-radius: 6px;
        margin-bottom: 8px;
        font-weight: 600;
        padding: 6px 10px;
      }
      
      ctkCollapsibleButton:hover {
        background-color: #fbfcfd !important;
        border: 1px solid #3498db !important;
      }
      
      /* Push buttons in light mode */
      QPushButton {
        background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #4ba3ff, stop:1 #3498db) !important;
        color: white !important;
        border: none;
        border-radius: 6px;
        font-weight: 600;
        font-size: 10pt;
        padding: 8px;
        margin-top: 4px;
      }
      
      QPushButton:hover {
        background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #5ab3ff, stop:1 #4aa4dc) !important;
      }
      
      QPushButton:pressed {
        background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #3b93df, stop:1 #2988bb) !important;
      }
      
      /* Line edits and text edits in light mode */
      QLineEdit, QTextEdit, ctkPathLineEdit {
        background-color: #ffffff;
        border: 1px solid #e0e6ed;
        border-radius: 4px;
        padding: 6px;
        selection-background-color: #3498db;
      }
      
      QLineEdit:focus, QTextEdit:focus {
        border: 2px solid #3498db;
      }
      
      /* ComboBox in light mode */
      QComboBox {
        background-color: #ffffff;
        border: 1px solid #e0e6ed;
        border-radius: 4px;
        padding: 4px 6px;
      }
      
      QComboBox:focus {
        border: 2px solid #3498db;
      }
      
      QComboBox::drop-down {
        width: 20px;
        border: none;
      }
      """
      
      # Apply stylesheet to all widgets
      for widget in uiWidget.findChildren(qt.QWidget):
        widget.setStyleSheet(widget.styleSheet + light_stylesheet)

  def cleanup(self):
    """
    Called when the application closes and the module widget is destroyed.
    """
    if self.logic.cliNode is not None:
      if self.logic.cliNode.GetStatus() & self.logic.cliNode.Running:
        self.logic.cliNode.Cancel()

    # Only the folder this module made for its runs, and only once its CLI is
    # stopped. This removed `../temp`, relative to the working directory at
    # close: a folder of somebody else's, never the one AMASSS works in.
    if self.temp_dir:
      shutil.rmtree(self.temp_dir, ignore_errors=True)

    self.removeObservers()


  def enter(self):
    """
    Called each time the user opens this module.
    """
    # Make sure parameter node exists and observed
    self.initializeParameterNode()

  def exit(self):
    """
    Called each time the user opens a different module.
    """
    # Do not react to parameter node changes (GUI wlil be updated when the user enters into the module)
    self.removeObserver(self._parameterNode, vtk.vtkCommand.ModifiedEvent, self.updateGUIFromParameterNode)

  def onSceneStartClose(self, caller, event):
    """
    Called just before the scene is closed.
    """
    # Parameter node will be reset, do not use it anymore
    self.setParameterNode(None)

  def onSceneEndClose(self, caller, event):
    """
    Called just after the scene is closed.
    """
    # If this module is shown while the scene is closed then recreate a new parameter node immediately
    if self.parent.isEntered:
      self.initializeParameterNode()

  def initializeParameterNode(self):
    """
    Ensure parameter node exists and observed.
    """
    # Parameter node stores all user choices in parameter values, node selections, etc.
    # so that when the scene is saved and reloaded, these settings are restored.

    self.setParameterNode(self.logic.getParameterNode())

    # Select default input nodes if nothing is selected yet to save a few clicks for the user
    if not self._parameterNode.GetNodeReference("InputVolume"):
      first_volume_node = slicer.mrmlScene.GetFirstNodeByClass("vtkMRMLScalarVolumeNode")
      if first_volume_node:
        self._parameterNode.SetNodeReferenceID("InputVolume", first_volume_node.GetID())

  def setParameterNode(self, input_parameter_node):
    """
    Set and observe parameter node.
    Observation is needed because when the parameter node is changed then the GUI must be updated immediately.
    """

    # if inputParameterNode:
    #   self.logic.setDefaultParameters(inputParameterNode)

    # Unobserve previously selected parameter node and add an observer to the newly selected.
    # Changes of parameter node are observed so that whenever parameters are changed by a script or any other module
    # those are reflected immediately in the GUI.
    if self._parameterNode is not None:
      self.removeObserver(self._parameterNode, vtk.vtkCommand.ModifiedEvent, self.updateGUIFromParameterNode)
    self._parameterNode = input_parameter_node
    if self._parameterNode is not None:
      self.addObserver(self._parameterNode, vtk.vtkCommand.ModifiedEvent, self.updateGUIFromParameterNode)

    # Initial GUI update
    self.updateGUIFromParameterNode()

  def updateGUIFromParameterNode(self, caller=None, event=None):
    """
    This method is called whenever parameter node is changed.
    The module GUI is updated to show the current state of the parameter node.
    """

    if self._parameterNode is None or self._updatingGUIFromParameterNode:
      return

    # Make sure GUI changes do not call updateParameterNodeFromGUI (it could cause infinite loop)
    self._updatingGUIFromParameterNode = True


    # All the GUI updates are done
    self._updatingGUIFromParameterNode = False

  def updateParameterNodeFromGUI(self, caller=None, event=None):
    """
    This method is called when the user makes any change in the GUI.
    The changes are saved into the parameter node (so that they are restored when the scene is saved and loaded).
    """

    if self._parameterNode is None or self._updatingGUIFromParameterNode:
      return

    was_modified = self._parameterNode.StartModify()  # Modify all properties in a single batch


    self._parameterNode.EndModify(was_modified)

    #endregion

class LMTab:
    def __init__(self) -> None:

      self.default_checkbox_state = True


      self.widget = qt.QWidget()
      layout = qt.QVBoxLayout(self.widget)


      self.seg_tab_widget = qt.QTabWidget()

      self.seg_tab_widget.minimumSize = qt.QSize(100,200)
      self.seg_tab_widget.maximumSize = qt.QSize(800,400)
      self.seg_tab_widget.setMovable(True)

      buttons_wid = qt.QWidget()
      buttons_layout = qt.QHBoxLayout(buttons_wid)
      self.select_all_btn = qt.QPushButton("Select All")
      self.select_all_btn.setEnabled(False)
      self.select_all_btn.connect('clicked(bool)', self.SelectAll)
      self.clear_all_btn = qt.QPushButton("Clear Selection")
      self.clear_all_btn.setEnabled(False)
      self.clear_all_btn.connect('clicked(bool)', self.ClearAll)

      buttons_layout.addWidget(self.select_all_btn)
      buttons_layout.addWidget(self.clear_all_btn)

      layout.addWidget(self.seg_tab_widget)
      layout.addWidget(buttons_wid)
      self.seg_status_dic = {}

    def Clear(self):
      self.seg_tab_widget.clear()

    def FillTab(self,seg_dic):


      self.select_all_btn.setEnabled(True)
      self.clear_all_btn.setEnabled(True)

      self.seg_status_dic = {}
      self.seg_group_dic = {}
      self.seg_group_dic["All"] = []
      for group,seg_lst in seg_dic.items():
        self.seg_group_dic[group] = seg_lst
        for seg in seg_lst:
          self.seg_group_dic["All"].append(seg)
          if seg not in self.seg_status_dic.keys():
            self.seg_status_dic[seg] = seg in DEFAULT_SELECT

      self.check_box_dic = {}



      for group,seg_lst in self.seg_group_dic.items():
        lst_wid = []
        for seg in seg_lst:
          new_cb = qt.QCheckBox(seg)
          new_cb.setChecked(seg in DEFAULT_SELECT)
          if seg in UNAVAILABLE_MODELS:
            new_cb.setEnabled(False)

          self.check_box_dic[new_cb] = seg
          lst_wid.append(new_cb)

        new_seg_tab = self.GenNewTab(lst_wid)
        self.seg_tab_widget.insertTab(-1,new_seg_tab,group)

      self.seg_tab_widget.currentIndex = 0

      self.seg_cb_dic = {}
      for cb,seg in self.check_box_dic.items():
        if seg not in self.seg_cb_dic.keys():
          self.seg_cb_dic[seg] = [cb]
        else:
          self.seg_cb_dic[seg].append(cb)

      for cb in self.check_box_dic.keys():
        cb.connect("toggled(bool)", self.CheckBox)

    def CheckBox(self, caller=None, event=None):
      for cb,seg in self.check_box_dic.items():
        if cb.checkState():
          state = True
        else:
          state = False

        if self.seg_status_dic[seg] != state:
          self.UpdateSegSelect(seg,state)

    def ToggleSelection(self):
      idx = self.seg_tab_widget.currentIndex
      group = self.seg_tab_widget.tabText(idx)
      new_state = not self.seg_status_dic[self.seg_group_dic[group][0]]
      for seg in self.seg_group_dic[group]:
        self.UpdateSegSelect(seg,new_state)


    def GenNewTab(self,widget_lst):
        new_widget = qt.QWidget()
        vb = qt.QVBoxLayout(new_widget)
        scr_box = qt.QScrollArea()
        vb.addWidget(scr_box)
        pb = qt.QPushButton('Switch tab selection')
        pb.connect('clicked(bool)', self.ToggleSelection)
        vb.addWidget(pb)

        wid = qt.QWidget()
        vb2 = qt.QVBoxLayout()
        for widget in widget_lst:
            vb2.addWidget(widget)
        vb2.addStretch()
        wid.setLayout(vb2)

        scr_box.setVerticalScrollBarPolicy(qt.Qt.ScrollBarAlwaysOn)
        scr_box.setHorizontalScrollBarPolicy(qt.Qt.ScrollBarAlwaysOff)
        scr_box.setWidgetResizable(True)
        scr_box.setWidget(wid)

        return new_widget

    def UpdateSegSelect(self,seg_id,state):
      for cb in self.seg_cb_dic[seg_id]:
        cb.setChecked(state)
      self.seg_status_dic[seg_id] = state

    def UpdateAll(self,state):
      for seg_id,cb_lst in self.seg_cb_dic.items():
        for cb in cb_lst:
          cb.setChecked(state)
        self.seg_status_dic[seg_id] = state

    def GetSelected(self):
      selected = []
      for seg,state in self.seg_status_dic.items():
        if state:
          selected.append(seg)
      return selected

    def SelectAll(self):
      self.UpdateAll(True)

    def ClearAll(self):
      self.UpdateAll(False)




#
# AMASSSLogic
#

class AMASSSLogic(ScriptedLoadableModuleLogic):
  """
  Uses ScriptedLoadableModuleLogic base class, available at:
  https://github.com/Slicer/Slicer/blob/master/Base/Python/slicer/ScriptedLoadableModule.py
  """

  def __init__(self):
    """
    Called when the logic class is instantiated. Can be used for initializing member variables.
    """
    ScriptedLoadableModuleLogic.__init__(self)
    self.cliNode = None


  def process(self, parameters, showResult=True):
    """
    Run the processing algorithm with error handling.
    Can be used without GUI widget.
    """
    try:
      logger.info(f'Processing started with parameters:{parameters}')

      try:
        amasss_process = slicer.modules.amasss_cli
        logger.debug('AMASSS CLI module loaded successfully')
      except Exception as e:
        logger.error(f'Failed to load AMASSS CLI module: {e}')
        raise

      try:
        logger.info('Running AMASSS CLI module...')
        self.cliNode = slicer.cli.run(amasss_process, None, parameters)
        logger.info('CLI node created and running')
      except Exception as e:
        logger.error(f'Error running CLI module: {e}')
        raise

      return amasss_process
    except Exception as e:
      logger.error(f'Error in process: {e}')
      raise
  def CountFileWithExtention(self,path,extentions = [".nrrd", ".nrrd.gz", ".nii", ".nii.gz", ".gipl", ".gipl.gz"], exception = ["Seg", "seg", "Pred"]):

    count = 0
    normpath = os.path.normpath("/".join([path, '**', '']))
    for img_fn in sorted(glob.iglob(normpath, recursive=True)):
        basename = os.path.basename(img_fn)

        if True in [ext in basename for ext in extentions]:
            if not True in [ex in basename for ex in exception]:
                count += 1

    return count
