#-----------------------------------------------------------------------------
# These tests import FlexRegLib (stdlib, numpy and vtk, no qt or slicer). They
# run in Slicer's own Python, which has vtk: a system Python3 usually has not,
# and the point-array tests would then be skipped without anybody noticing.
slicer_add_python_unittest(SCRIPT test_flexreg_lib.py)
