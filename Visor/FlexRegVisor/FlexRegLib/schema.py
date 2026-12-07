"""FlexReg's panel schema, built from the imported package instead of asked for.

The form of every VISOR module is built from the tool's schema (the server's
`GET /tools`, or the tools installed here described by `describe.py`). FlexReg
runs in Slicer, from the package `sadt_flexreg`, so the package itself can say
what its form is: that is what this builds, with the same rules `describe.py`
applies to a tool's `run()` (the signature is the single source of truth, the
docstring's `Args:` is the help text, `layout.LAYOUT` is the presentation).

It is the answer when the client has none: a server that does not offer
FlexReg, or an older FlexReg without the arguments this panel drives. The
shape is the one `panel_schema` publishes, so the base widget cannot tell.
"""

import importlib
import inspect
import re
import typing
from pathlib import Path

DEFAULT_SECTION = "Options"

# What the panel needs from `run()`: a package without one of them predates it.
REQUIRED_ARGUMENTS = (
    "surfaces", "mode", "patch", "reference", "anterior_right", "anterior_left", "posterior_right",
    "posterior_left", "shift", "output_suffix", "patch_index", "curve", "middle_point", "also_move")

# The presentation keys a layout may set, as the published entry names them.
_PRESENTATION = ("section", "ui", "groups", "visible_when", "options_when", "label", "hidden",
                 "x_range", "y_range", "x_labels", "y_labels", "section_columns", "cell",
                 "x_label", "y_label", "required_when", "select_all", "option_help")


def is_usable(schema):
    """Whether `schema` (a client's answer) has every argument this panel drives."""
    arguments = (schema or {}).get("arguments") or {}
    return all(name in arguments for name in REQUIRED_ARGUMENTS)


def _docstring_arguments(doc):
    """{argument: text} from the Google-style `Args:` section of a docstring."""
    found, current = {}, None
    inside = False
    for line in (doc or "").splitlines():
        stripped = line.strip()
        if not inside:
            inside = stripped == "Args:"
            continue
        if stripped in ("Returns:", "Raises:", "Yields:"):
            break
        match = re.match(r"^\s{4,}(\w+):\s*(.*)$", line)
        if match and len(line) - len(line.lstrip()) <= 8:
            current = match.group(1)
            found[current] = match.group(2).strip()
        elif current and stripped:
            found[current] = (found[current] + " " + stripped).strip()
    return found


def _label_for(name):
    return name.replace("_", " ").capitalize()


def _layout(engine):
    """`LAYOUT` of the package, {} for one that has none (an older release)."""
    try:
        return dict(importlib.import_module(engine.__name__ + ".layout").LAYOUT)
    except (ImportError, AttributeError):
        return {}


def _kind(annotation):
    """("path"|"str"|"int"|"float"|"bool"|"vec2"|"choice", options) of an annotation."""
    if typing.get_origin(annotation) is typing.Literal:
        return "choice", [str(option) for option in typing.get_args(annotation)]
    if typing.get_origin(annotation) is tuple:
        return "vec2", None
    for kind, python in (("path", Path), ("bool", bool), ("int", int), ("float", float), ("str", str)):
        if annotation is python:
            return kind, None
    raise ValueError(f"FlexReg declares an argument of a type the panel cannot draw ({annotation}).")


def panel_schema(engine):
    """The schema of the FlexReg package `engine`, as a client would publish it.

    Raises ValueError for a signature it cannot represent, like describe.py:
    a wrong form is worse than none.
    """
    signature = inspect.signature(engine.run)
    hints = typing.get_type_hints(engine.run)
    helps = _docstring_arguments(engine.run.__doc__)
    layout = _layout(engine)
    arguments = {}
    for name, parameter in signature.parameters.items():
        if name == "output_dir":
            continue  # where the panel's output folder goes: never a field
        kind, options = _kind(hints[name])
        has_default = parameter.default is not inspect.Parameter.empty
        default = parameter.default if has_default else None
        entry = {
            "type": kind, "types": [kind], "required": not has_default,
            "description": helps.get(name, ""), "server_selectable": None,
            "selectable_scope": None, "choices": None, "initial": None,
            "extensions": {"path": None} if kind == "path" else None,
            "label": _label_for(name), "section": DEFAULT_SECTION, "visible_when": None,
            "options_when": None, "hidden": False, "ui": None, "x_range": None, "y_range": None,
            "x_labels": None, "section_columns": None, "cell": None, "x_label": None,
            "y_label": None, "y_labels": None, "groups": None,
        }
        if kind == "choice":
            chosen = default if default in options else options[0]
            entry["choices"] = {option: option == chosen for option in options}
        elif kind == "vec2":
            entry["initial"] = [float(value) for value in default] if default is not None else None
        elif kind != "path":
            entry["initial"] = default
        for key, value in (layout.get(name) or {}).items():
            if key in _PRESENTATION:
                entry[key] = [float(v) for v in value] if key in ("x_range", "y_range") else value
        arguments[name] = entry
    return {"name": "FlexReg", "arguments": arguments, "output_kind": "files"}
