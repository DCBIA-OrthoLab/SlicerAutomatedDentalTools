"""Importing the FlexReg tool's `sadt_flexreg` package into Slicer, safely.

Shared word for word by Automated Dental Tools and its Remote twin: both
import the same package name into the same Python, so the rules about who may
put it in `sys.modules` have to be the same code.
"""

import importlib
import inspect
import os
import sys


class EngineUnavailable(RuntimeError):
    """The FlexReg tool's code cannot be imported into this Slicer."""


PACKAGE = "sadt_flexreg"


def _same(a, b):
    return os.path.realpath(a) == os.path.realpath(b)


def loaded_folder():
    """The folder `sadt_flexreg` was imported from, None when it is not loaded."""
    module = sys.modules.get(PACKAGE)
    if module is None:
        return None
    origin = getattr(module, "__file__", None)
    if not origin:
        return ""
    return os.path.dirname(os.path.dirname(origin))


def import_engine(folder, own_folder, update_hint, finder=None):
    """`sadt_flexreg` imported from `folder`.

    `own_folder` is the folder this extension imported it from before, or None.

    `finder`, when given, is a meta path finder that serves `sadt_flexreg` and
    its submodules itself (the Remote extension's verified one): it is put at
    the head of `sys.meta_path` instead of the folder going on `sys.path`, and
    stays there, since the package imports submodules lazily, long after this
    returns. A finder is marked `sadt_flexreg_finder = True`, so the one of an
    earlier folder can be recognised and dropped when this extension replaces
    its own package.

    Both extensions share `sys.modules["sadt_flexreg"]`, and the package
    imports its own submodules lazily, inside functions: if each purged and
    reimported from its own folder, one panel could silently run the other's
    version. So a package already loaded from a folder that is neither the one
    wanted nor this extension's own earlier one is refused, not replaced.
    """
    loaded = loaded_folder()
    if loaded is not None:
        if loaded and _same(loaded, folder):
            module = sys.modules[PACKAGE]
            _check_signature(module, update_hint)
            return module
        if not (loaded and own_folder and _same(loaded, own_folder)):
            raise EngineUnavailable(
                "another extension already runs the FlexReg code of a different tools "
                f"version in this Slicer ({loaded or 'unknown folder'}, this one wants "
                f"{folder}). Both extensions need the same tools version: {update_hint}, "
                "then restart Slicer.")
        # This extension's own earlier version (the tools moved to a new release).
        for name in [n for n in sys.modules if n == PACKAGE or n.startswith(PACKAGE + ".")]:
            del sys.modules[name]
        sys.meta_path[:] = [f for f in sys.meta_path if not getattr(f, "sadt_flexreg_finder", False)]
    if finder is None:
        sys.path.insert(0, folder)
    else:
        sys.meta_path.insert(0, finder)
    try:
        module = importlib.import_module(PACKAGE)
    except Exception as error:  # noqa: BLE001 -- any failure to import means "cannot run here"
        if finder is not None and finder in sys.meta_path:
            sys.meta_path.remove(finder)
        raise EngineUnavailable(
            f"the FlexReg code of these tools cannot run in Slicer ({error}). "
            f"It needs a tools release where FlexReg no longer uses torch: {update_hint}.") from error
    finally:
        if finder is None:
            sys.path.remove(folder)
    try:
        _check_signature(module, update_hint)
    except EngineUnavailable:
        if finder is not None and finder in sys.meta_path:
            sys.meta_path.remove(finder)
        raise
    return module


def is_current(module):
    """Whether `module` is still the `sadt_flexreg` of this Python.

    The other extension may have replaced it since: a module kept from before
    would then import its lazy submodules from the other's folder.
    """
    return module is not None and sys.modules.get(PACKAGE) is module


def _check_signature(module, update_hint):
    if "patch_index" not in inspect.signature(module.run).parameters:
        raise EngineUnavailable(
            "the FlexReg code of these tools predates this panel (no patch index, "
            f"no drawn curve). {update_hint[:1].upper()}{update_hint[1:]}.")
