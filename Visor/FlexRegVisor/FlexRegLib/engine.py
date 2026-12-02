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

from FlexRegLib.loading import EngineUnavailable, import_engine, is_current

TOOL = "FlexReg"

UPDATE_HINT = "update the tools from the SADT Tools Manager"

_ENGINE = {"module": None, "folder": None}


def plan_source():
    """Where the tools' code is, resolved here: call it on the main thread.

    `tool_store()` reads Slicer's settings (a QSettings), which a worker
    thread must not touch. What it returns is plain strings and booleans, which
    `flexreg_source` and `flexreg_engine` can then use from any thread.
    """
    try:
        from SADTCoreLib import tool_store

        store = tool_store()
        return {"source": store.source, "from_release": bool(getattr(store, "from_release", False)),
                "root": store.root, "version": store.version}
    except Exception as error:  # noqa: BLE001 -- said to the user as one message
        raise EngineUnavailable(
            f"the SADT-VISOR tools could not be located ({error}). {UPDATE_HINT[:1].upper()}"
            f"{UPDATE_HINT[1:]}.") from error


def flexreg_source(plan=None):
    """The folder holding the FlexReg tool's `sadt_flexreg` package.

    The same code the SADT-VISOR tool runs, read from where the extension
    already keeps the tools' sources: a developer's checkout
    (SADT_VISOR_SOURCE), or the release the tools are at, whose code is
    downloaded once (a few MB, no environment) when it is not there yet. Both
    exist whether the tools run here or on a server, which is what lets the
    patch and the registration run in Slicer in both modes.

    `plan` is what `plan_source` returned (taken here when not given). Every
    failure is an EngineUnavailable: the callers show that one message to the
    user and nothing else (a ReleaseError, a cut download or a full disk would
    otherwise escape them unseen).
    """
    plan = plan or plan_source()
    source = plan["source"]
    try:
        from SADTCoreLib import tools_store

        if plan["from_release"] and not os.path.isdir(os.path.join(source, "tools")):
            from SADTCoreLib import releases

            source = releases.fetch_source(plan["root"], plan["version"])
        tool_dir = tools_store._source_tool_dir(source, TOOL) if source else None
    except Exception as error:  # noqa: BLE001 -- said to the user as one message
        raise EngineUnavailable(
            f"the FlexReg code of the SADT-VISOR tools could not be fetched ({error}). "
            f"Check the connection, or {UPDATE_HINT}.") from error
    if tool_dir is None:
        raise EngineUnavailable(
            f"the FlexReg code was not found in the SADT-VISOR tools ({source or 'no source'}).")
    return os.path.join(tool_dir, "src")


def flexreg_engine(plan=None):
    """`sadt_flexreg`, the FlexReg tool's own code, imported into Slicer.

    The patch, the curve and the registration are numpy and vtk only, about a
    second on an arch: run here they cost no upload of the scan, no tool
    process and no download of the mesh back, which on a remote server is ten
    times the computation. One source still: this is the package the tool
    runs, not a copy of it.

    May download on first use: call it off the main thread, with the `plan`
    that `plan_source` made on the main thread.
    """
    folder = flexreg_source(plan)
    if _ENGINE["folder"] == folder and is_current(_ENGINE["module"]):
        return _ENGINE["module"]
    module = import_engine(folder, _ENGINE["folder"], UPDATE_HINT)
    _ENGINE.update(module=module, folder=folder)
    return module


def engine_loaded():
    """Whether `flexreg_engine` has already imported the code (no download then)."""
    return is_current(_ENGINE["module"])
