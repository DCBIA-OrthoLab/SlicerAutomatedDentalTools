"""Replay only the cases a reader sent back, for a run on THIS machine.

The server does this in `execution/dispatch.py` (`narrow_to_cases`) and
`execution/reports.py`; this is the same behaviour for `LocalToolClient`. A
reader who marked three patients of forty, or corrected a file of three of
them, wants those three done again and the other thirty-seven left alone. That
means handing the tool fewer inputs, and which argument to narrow is the
tool's to say (`case_input` in its description).

**Everything here fails towards doing more work.** Whatever is not certain (no
declaration, an input that is not a folder, a case that is not in it, a name
that leaves the folder, several inputs with no pairing in the report) narrows
nothing, and the caller replays the whole cohort: slower, never wrong.
Narrowing on a guess would silently drop patients from a clinician's run.

No slicer, no qt: the pure helpers are tested without either.
"""

import json
import logging
import os
import shutil
from typing import Optional

logger = logging.getLogger("SADTCore")

# Where narrowed inputs live, under the run's pause directory: beside the
# steps, never over the cohort the reader gave.
REPLAY_DIRNAME = "replay"

# The run report a step writes beside its results, and its vocabulary. Pinned
# to the server's `execution/reports.py`.
_PREFERRED_REPORT = "run_report.json"
_REPORT_SUFFIX = "_report.json"
CASES = "cases"
INPUT = "input"
INPUTS = "inputs"
PRODUCED = "produced"


def find_report(directory: str) -> Optional[str]:
    """The report a step wrote at the top of `directory`, or None."""
    if not directory or not os.path.isdir(directory):
        return None
    try:
        names = sorted(os.listdir(directory))
    except OSError:
        return None
    if _PREFERRED_REPORT in names:
        return os.path.join(directory, _PREFERRED_REPORT)
    for name in names:
        if name.endswith(_REPORT_SUFFIX):
            return os.path.join(directory, name)
    return None


def read_report(directory: str, not_before: float = 0.0) -> dict:
    """The report as a dict, or `{}` when there is nothing readable.

    `not_before` rejects a report older than that time: a user's output folder
    may hold the report of an earlier run, which says nothing about this one.
    """
    path = find_report(directory)
    if path is None:
        return {}
    try:
        if not_before and os.path.getmtime(path) < not_before:
            return {}
        with open(path, encoding="utf-8") as handle:
            loaded = json.load(handle)
    except (OSError, ValueError) as error:
        logger.warning("Could not read %s: %s", os.path.basename(path), error)
        return {}
    return loaded if isinstance(loaded, dict) else {}


def report_cases(report: dict) -> dict:
    """`{case id: entry}`, or `{}` for a report that does not say."""
    found = (report or {}).get(CASES)
    if not isinstance(found, dict):
        return {}
    return {name: entry for name, entry in found.items() if isinstance(entry, dict)}


def inputs_per_argument(report: dict, wanted) -> dict:
    """`{case: {argument: path relative to that argument}}` for the cases that state it."""
    keep = set(wanted or ())
    paired = {}
    for name, entry in report_cases(report).items():
        if name not in keep or not isinstance(entry.get(INPUTS), dict):
            continue
        stated = {argument: path for argument, path in entry[INPUTS].items()
                  if isinstance(argument, str) and isinstance(path, str)}
        if stated:
            paired[name] = stated
    return paired


def case_of(report: dict, path: str) -> str:
    """Which case a file belongs to, or "" if the report does not say.

    `path` is relative to the step's output folder. A report may name a file
    relative to it or absolute under it, so an entry matches when it equals the
    path or ends with it. Failing that the bare file NAME is tried, but only
    when exactly one case claims it: two cases that each hold `seg.nii.gz`
    leave a bare name unattributed, which refuses the narrowing.
    """
    wanted = os.path.normpath(path or "")
    if not path or wanted == ".":
        return ""
    base = os.path.basename(wanted)
    exact, named = set(), set()
    for name, entry in report_cases(report).items():
        claimed = [item for item in (entry.get(PRODUCED) or ()) if isinstance(item, str)]
        if isinstance(entry.get(INPUT), str):
            claimed.append(entry[INPUT])
        for item in claimed:
            item = os.path.normpath(item)
            if item == wanted or item.endswith(os.sep + wanted):
                exact.add(name)
            if os.path.basename(item) == base:
                named.add(name)
    for found in (exact, named):
        if found:
            return next(iter(found)) if len(found) == 1 else ""
    return ""


def cases_of(report: dict, paths) -> list:
    """The distinct cases a set of files belongs to, in first-seen order."""
    found = []
    for path in paths or ():
        name = case_of(report, path)
        if name and name not in found:
            found.append(name)
    return found


def inside(folder: str, path: str) -> bool:
    """Whether `path` really sits under `folder`, symlinks resolved.

    `os.path.join` builds `<cohort>/../../etc/passwd` happily and `isfile`
    confirms it; `commonpath` rather than `startswith` because `/data/cohort2`
    starts with `/data/cohort` and is another folder.
    """
    try:
        folder = os.path.realpath(folder)
        resolved = os.path.realpath(path)
        return folder == resolved or os.path.commonpath([folder, resolved]) == folder
    except (OSError, ValueError):
        return False


def _link_or_copy(origin: str, landing: str) -> None:
    # The real file: a relative symlink linked as it is would dangle here.
    origin = os.path.realpath(origin)
    try:
        os.link(origin, landing)
    except OSError:
        shutil.copy2(origin, landing)


def narrowed_arguments(case_input, wanted) -> list:
    """The arguments a tool declares as holding its cases, as a list."""
    declared = [case_input] if isinstance(case_input, str) else list(case_input or ())
    return [name for name in declared if isinstance(name, str) and name]


def _files_of(folder: str) -> list:
    """Every file under `folder`, as a path relative to it."""
    found = []
    for root, _directories, names in os.walk(folder):
        found.extend(os.path.normpath(os.path.relpath(os.path.join(root, name), folder))
                     for name in names)
    return sorted(found)


def others_are_complete(params: dict, case_input, wanted, report: dict, output_dir: str) -> str:
    """"" when every patient NOT in `wanted` already has its final output, else why not.

    The supervisor forgets, after a corrected step, every later step for every
    patient. A replay narrowed to the flagged ones then leaves the others with
    nothing from those steps, so narrowing is only safe when the others are
    already finished: each of them is a case of the run report (the tool's own
    statement of what it produced) and every file the report lists for it is in
    `output_dir`. Anything less cannot be proved, and the caller replays the
    whole cohort.
    """
    arguments = narrowed_arguments(case_input, wanted)
    cases = report_cases(report)
    if not arguments or not cases:
        return "the output folder holds no report of finished cases"
    keep = set(wanted or ())
    for argument in arguments:
        source = (params or {}).get(argument)
        if not isinstance(source, str) or not os.path.isdir(source):
            return f"{argument} is not a folder"
        if len(arguments) == 1:
            ids = _files_of(source)
        else:
            # Several inputs: a case is whatever the report pairs, and every
            # file of this folder must belong to one.
            claimed = {os.path.normpath(entry[INPUTS][argument]): name
                       for name, entry in cases.items()
                       if isinstance(entry.get(INPUTS), dict)
                       and isinstance(entry[INPUTS].get(argument), str)}
            ids = _files_of(source)
            for path in ids:
                if path not in claimed:
                    return f"{path} is not paired by the report"
            ids = [claimed[path] for path in ids]
        for case in ids:
            if case in keep:
                continue
            produced = [item for item in ((cases.get(case) or {}).get(PRODUCED) or ())
                        if isinstance(item, str)]
            if not produced:
                return f"{case} has no final output in the report"
            for item in produced:
                if not os.path.isfile(os.path.join(output_dir, item)):
                    return f"{case} lacks {item} in the output folder"
    return ""


def narrow_to_cases(params: dict, case_input, wanted, replay_dir: str,
                    report: Optional[dict] = None, tool: str = "?") -> Optional[dict]:
    """`params` with each case input replaced by a folder of only `wanted`, or None.

    None whenever anything is not certain; the caller then replays everything.
    The narrowed folders are `replay_dir/<argument>/`, holding hard links to
    the wanted cases' files (a copy when the disk does not allow it): a cohort
    is gigabytes and a link costs a directory entry.

    `report` is the run report that states, for a tool with SEVERAL case
    inputs, which file each case has under each of them. A tool with ONE
    narrows by case name (the case id is the file name).
    """
    shutil.rmtree(replay_dir, ignore_errors=True)
    arguments = narrowed_arguments(case_input, wanted)
    names = []
    for name in wanted or ():
        if isinstance(name, str) and name and name not in names:
            names.append(name)
    if not arguments or not names:
        return None
    stated = inputs_per_argument(report or {}, names)
    if len(arguments) > 1 and not stated:
        logger.info("Not narrowing %s: it names %d inputs and its report pairs none of them",
                    tool, len(arguments))
        return None

    narrowed = {}
    for argument in arguments:
        source = (params or {}).get(argument)
        if not isinstance(source, str) or not os.path.isdir(source):
            logger.info("Not narrowing %s: %s is not a folder", tool, argument)
            shutil.rmtree(replay_dir, ignore_errors=True)
            return None
        destination = os.path.join(replay_dir, argument)
        for case in names:
            relative = os.path.normpath((stated.get(case) or {}).get(argument, case))
            origin = os.path.join(source, relative)
            landing = os.path.join(destination, relative)
            if not inside(source, origin) or not inside(destination, landing):
                # A name is untrusted: `../secret` is a path that exists.
                # The whole narrowing is refused rather than the entry skipped.
                logger.warning("Not narrowing %s: %r leaves %s", tool, relative, argument)
                shutil.rmtree(replay_dir, ignore_errors=True)
                return None
            if not os.path.isfile(origin):
                logger.info("Not narrowing %s: %r is not under %s", tool, relative, argument)
                shutil.rmtree(replay_dir, ignore_errors=True)
                return None
            os.makedirs(os.path.dirname(landing), exist_ok=True)
            _link_or_copy(origin, landing)
        narrowed[argument] = destination
    logger.info("Replaying %s over %d of its cases", tool, len(names))
    return dict(params, **narrowed)
