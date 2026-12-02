"""What a FlexReg run wrote, read from its own report, and what is kept of it.

The tool names every file it writes in `FlexReg_report.json`: the panel reads
the paths from there instead of rebuilding a file name from the input's
(`stem + suffix + extension`, which broke on a folder named `out .vtk dir`
and on an uppercase `.VTK`). Plain Python, so it is tested without Slicer.
"""

import json
import os
import shutil

REPORT_NAME = "FlexReg_report.json"


class ReportError(RuntimeError):
    """The run's report is missing, unreadable or names nothing usable."""


def _inside(path, folder):
    folder = os.path.realpath(folder)
    return os.path.realpath(path).startswith(folder + os.sep)


def read_outputs(folder):
    """The files a registration of ONE surface wrote into `folder`.

    Returns {"registered": path, "transform": path, "also_moved": path}, the
    last two only when the report has them. Every path is checked to exist and
    to lie inside `folder`: the report is a file, not a promise.
    """
    report_path = os.path.join(folder, REPORT_NAME)
    try:
        with open(report_path, encoding="utf-8") as handle:
            report = json.load(handle)
        entries = [entry for entry in report["surfaces"].values() if entry.get("status") == "ok"]
    except (OSError, ValueError, KeyError, AttributeError) as error:
        raise ReportError(f"the FlexReg report cannot be read ({error}).") from error
    if len(entries) != 1:
        raise ReportError(f"the FlexReg report holds {len(entries)} registered surfaces, expected one.")
    entry = entries[0]
    wanted = {"registered": entry.get("output"), "transform": entry.get("transform"),
              "also_moved": entry.get("also_moved")}
    outputs = {}
    for key, path in wanted.items():
        if not path:
            if key == "registered":
                raise ReportError("the FlexReg report names no registered surface.")
            continue
        if not os.path.isfile(path) or not _inside(path, folder):
            raise ReportError(f"the FlexReg report names a file that is not in the run's folder ({key}).")
        outputs[key] = path
    _require_distinct(outputs)
    return outputs


def _require_distinct(outputs):
    """No two outputs may be the same file: the tool names both arches' results
    stem + suffix, so two scans called alike write one file and lose one."""
    seen = {}
    for key, path in outputs.items():
        name = os.path.realpath(path)
        if name in seen:
            raise ReportError(f"the FlexReg report names one file for both '{seen[name]}' and '{key}': "
                              "the two scans have the same file name.")
        seen[name] = key


def same_file_name(first, second):
    """Whether two scans would get the same result name: same stem, case and extension aside."""
    def stem(path):
        return os.path.splitext(os.path.basename(str(path)))[0].lower()

    return stem(first) == stem(second)


def keep_outputs(outputs, destination):
    """Move the files of `outputs` into `destination`, and return their new paths.

    Only these: the report and anything else the run left stay behind, in the
    throwaway folder the caller removes. A file already there is replaced, as
    the tool itself did when it wrote straight into the output folder.

    Everything is checked before anything moves (the files exist, no two are
    the same file, no two get the same name there), and what was just moved is
    never deleted: a refusal costs nothing, a half move would lose a result.
    """
    _require_distinct(outputs)
    targets = {}
    for key, path in outputs.items():
        if not os.path.isfile(path):
            raise ReportError(f"the result '{key}' is no longer there.")
        name = os.path.basename(path)
        if name.lower() in targets:
            raise ReportError(f"'{key}' and '{targets[name.lower()]}' would be written to the same name.")
        targets[name.lower()] = key
    os.makedirs(destination, exist_ok=True)
    kept = {}
    for key, path in outputs.items():
        target = os.path.join(destination, os.path.basename(path))
        if os.path.lexists(target):
            os.remove(target)
        shutil.move(path, target)
        kept[key] = target
    return kept


# Arguments whose value is shown in the log: numbers, and the two enumerations
# the tool takes. Every other value (surface, reference and also_move paths,
# which name patients; the suffix, which the user types) stays out of it.
_LOGGED_TEXT = ("mode", "patch")


def loggable(arguments):
    """The arguments of a run as the Slicer log may carry them: keys, and safe values."""
    def plain(value):
        if isinstance(value, bool) or isinstance(value, (int, float)):
            return True
        return isinstance(value, (list, tuple)) and all(plain(item) for item in value)

    return {key: (value if plain(value) or key in _LOGGED_TEXT else "...")
            for key, value in arguments.items() if key != "curve"}
