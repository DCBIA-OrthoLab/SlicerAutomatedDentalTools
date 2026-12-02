#-----------------------------------------------------------------------------
# The VISOR local twin of the classic FlexReg module. Same tool name on the SADT-VISOR
# side; the module name carries the suffix so both can live in one extension.
set(MODULE_NAME FlexRegVisor)

#-----------------------------------------------------------------------------
set(MODULE_PYTHON_SCRIPTS
  ${MODULE_NAME}.py
  FlexRegLib/__init__.py
  FlexRegLib/butterfly_preview.py
  FlexRegLib/engine.py
  FlexRegLib/labels.py
  FlexRegLib/loading.py
  FlexRegLib/mgl_patch.py
  FlexRegLib/orientation.py
  FlexRegLib/results.py
  FlexRegLib/surfaces.py
  FlexRegLib/transform.py
  FlexRegLib/util.py
  )

# No icon of its own: the module takes the classic one (mode_switch.legacy_icon).
# The panel is the classic one, loaded from its own copy of FlexReg.ui, renamed
# FlexRegVisor.ui: the classic module installs its own FlexReg.ui at the same
# path under the shared extension.
set(MODULE_PYTHON_RESOURCES
  Resources/UI/FlexRegVisor.ui
  )

#-----------------------------------------------------------------------------
slicerMacroBuildScriptedModule(
  NAME ${MODULE_NAME}
  SCRIPTS ${MODULE_PYTHON_SCRIPTS}
  RESOURCES ${MODULE_PYTHON_RESOURCES}
  WITH_GENERIC_TESTS
  )

#-----------------------------------------------------------------------------
if(BUILD_TESTING)
  add_subdirectory(Testing)
endif()
