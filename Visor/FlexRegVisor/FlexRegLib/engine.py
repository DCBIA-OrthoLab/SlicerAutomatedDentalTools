"""Where the FlexReg tool's code comes from, and importing it into Slicer.

The panel runs the patch, the curve and the registration in Slicer with the
FlexReg tool's own package, `sadt_flexreg`: numpy and vtk, about a second on
an arch, and the same on every OS. Only `flexreg_source` differs between the
two extensions; `flexreg_engine` and everything that calls it are the same.

Here (Automated Dental Tools, VISOR local), the code is read where the
extension keeps the tools' sources: a developer's checkout (SADT_VISOR_SOURCE),
or the release the tools are at, downloaded once (code only, no environment)
when it is not there yet.
"""

import os

TOOL = "FlexReg"


class EngineUnavailable(RuntimeError):
    """The FlexReg tool's code cannot be imported into this Slicer."""


_ENGINE = {"module": None, "folder": None}


def flexreg_source():
    """The folder holding the FlexReg tool's `sadt_flexreg` package.

    The same code the SADT-VISOR tool runs, read from where the extension
    already keeps the tools' sources: a developer's checkout
    (SADT_VISOR_SOURCE), or the release the tools are at, whose code is
    downloaded once (a few MB, no environment) when it is not there yet. Both
    exist whether the tools run here or on a server, which is what lets the
    patch and the registration run in Slicer in both modes.
    """
    from SADTCoreLib import tool_store
    from SADTCoreLib import tools_store

    store = tool_store()
    source = store.source
    if getattr(store, "from_release", False) and not os.path.isdir(os.path.join(source, "tools")):
        from SADTCoreLib import releases

        source = releases.fetch_source(store.root, store.version)
    tool_dir = tools_store._source_tool_dir(source, TOOL) if source else None
    if tool_dir is None:
        raise EngineUnavailable(
            f"the FlexReg code was not found in the SADT-VISOR tools ({source or 'no source'}).")
    return os.path.join(tool_dir, "src")


def flexreg_engine():
    """`sadt_flexreg`, the FlexReg tool's own code, imported into Slicer.

    The patch, the curve and the registration are numpy and vtk only, about a
    second on an arch: run here they cost no upload of the scan, no tool
    process and no download of the mesh back, which on a remote server is ten
    times the computation. One source still: this is the package the tool
    runs, not a copy of it.
    """
    import importlib
    import sys

    folder = flexreg_source()
    if _ENGINE["module"] is not None and _ENGINE["folder"] == folder:
        return _ENGINE["module"]
    # Another source (the tools moved to a new release): forget the old one.
    for name in [n for n in sys.modules if n == "sadt_flexreg" or n.startswith("sadt_flexreg.")]:
        del sys.modules[name]
    sys.path.insert(0, folder)
    try:
        module = importlib.import_module("sadt_flexreg")
    except ImportError as error:
        raise EngineUnavailable(
            f"the FlexReg code of these tools cannot run in Slicer ({error}). "
            "It needs a tools release where FlexReg no longer uses torch: "
            "update the tools from the SADT Tools Manager.") from error
    finally:
        sys.path.remove(folder)
    import inspect

    if "patch_index" not in inspect.signature(module.run).parameters:
        raise EngineUnavailable(
            "the FlexReg code of these tools predates this panel (no patch index, "
            "no drawn curve). Update the tools from the SADT Tools Manager.")
    _ENGINE.update(module=module, folder=folder)
    return module
