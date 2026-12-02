"""The client the panels use when SADT-VISOR's tools run on THIS machine.

Same interface as `ToolServerClient` -- the members `base_widget.py` calls --
so every panel built on `ServerToolWidgetBase` works unchanged. Where the
remote client speaks HTTP to a VISOR server, this one:

- reads a tool's schema from SADT-VISOR's `scripts/describe.py`, run with the
  tool's own interpreter, and translates it into the schema the server would
  publish (`local_schema`);
- runs the tool through SADT-VISOR's own supervisor, `scripts/run_tool.py`, in
  the tool's own venv, so chaining, progress, errors and cancellation behave
  exactly as from a terminal;
- answers the "hosted data" questions from a local DATA folder laid out as the
  server's: `DATA/<tool>/models/<name>` and `DATA/<tool>/testfiles/<name>`.

Where things are, until the extension downloads them itself:

    SADT_VISOR_SCRIPTS  the folder holding run_tool.py and describe.py
    SADT_TOOLS_DIR      the folder of tools, each with its built .venv
    SADT_DATA_DIR       the DATA root

Like client.py, this module imports neither slicer nor qt: the environment a
tool starts from is handed in by whoever builds the client.
"""

import importlib.util
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import atexit
import zipfile
from typing import Callable, Optional

from . import local_replay, local_schema

# The tools running in THIS Slicer, by engine name: what the Manager must not
# remove or replace under a run. Module-level, because every panel has a client.
_RUNNING = {}
_RUNNING_LOCK = threading.Lock()


# Sizes of test-file and model folders, measured once per process: they are
# immutable once installed, and AREG's take 0.7 s to walk on every panel visit.
_FOLDER_BYTES = {}


def _folder_bytes(path: str) -> int:
    try:
        key = (path, os.stat(path).st_mtime_ns)
    except OSError:
        return 0
    if key not in _FOLDER_BYTES:
        size = 0
        for root, _, files in os.walk(path):
            for name in files:
                try:
                    size += os.path.getsize(os.path.join(root, name))
                except OSError:
                    pass
        _FOLDER_BYTES[key] = size
    return _FOLDER_BYTES[key]


def running_tools() -> list:
    with _RUNNING_LOCK:
        return sorted(_RUNNING)
from .tools_store import no_window
from .client import RunCheckpoint, ToolResult
from .errors import RunCancelled, ServerToolError

logger = logging.getLogger(__name__)

SCRIPTS_VARIABLE = "SADT_VISOR_SCRIPTS"
TOOLS_VARIABLE = "SADT_TOOLS_DIR"
DATA_VARIABLE = "SADT_DATA_DIR"

# How often a running tool's progress file and the cancel flag are looked at.
POLL_SECONDS = 0.25
# A run report written a moment before the clock the pause recorded is still this run's.
REPORT_TOLERANCE_SECONDS = 5.0

# What a describe.py run may take: it imports the tool's package, which must
# not import anything heavy at module level (SADT-VISOR's own rule).
DESCRIBE_TIMEOUT_SECONDS = 120


def _normalised(name: str) -> str:
    """The name lookup the remote client uses: case and separators ignored."""
    return "".join(ch for ch in name.lower() if ch.isalnum())


def _load_supervisor(scripts_dir: str):
    """SADT-VISOR's `run_tool` module of one tools version, under a private name.

    One module per scripts folder: two tools versions installed side by side
    each run under their own supervisor, with their own TOOLS_DIR.
    """
    key = "sadt_run_tool_" + "".join(ch if ch.isalnum() else "_" for ch in os.path.abspath(scripts_dir))
    loaded = sys.modules.get(key)
    if loaded is not None:
        return loaded
    path = os.path.join(scripts_dir, "run_tool.py")
    if not os.path.isfile(path):
        raise ServerToolError(f"There is no run_tool.py in {scripts_dir}.")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    spec = importlib.util.spec_from_file_location(key, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(key, None)
        raise
    return module


class LocalToolClient:
    """Runs SADT-VISOR tools in their own venvs, behind the remote client's interface."""

    is_local = True

    def __init__(self, scripts_dir=None, tools_dir=None, data_dir=None,
                 environment: Optional[Callable[[], dict]] = None, store=None):
        # The installed tools (tools_store): where they are unless a developer
        # points the three variables at a checkout instead.
        self.store = store
        self._runtime_checked = False  # see run(): the C++ runtime on Windows
        self._scripts_dir = (scripts_dir or os.environ.get(SCRIPTS_VARIABLE, "")
                             or (store.scripts_dir if store else ""))
        self._tools_dir = (tools_dir or os.environ.get(TOOLS_VARIABLE, "")
                           or (store.tools_dir if store else ""))
        self._data_dir = (data_dir or os.environ.get(DATA_VARIABLE, "")
                          or (store.data_dir if store else ""))
        # Folders named explicitly (a developer's checkout): no versions to choose from.
        self._fixed = bool(scripts_dir or tools_dir or os.environ.get(SCRIPTS_VARIABLE)
                           or os.environ.get(TOOLS_VARIABLE))
        # The environment a tool starts from. Inside Slicer: the one Slicer was
        # launched with, from before it pointed Python at its own library.
        self._environment = environment or (lambda: dict(os.environ))
        self._tools_cache = None
        self._raw_cache = {}
        self._jobs = {}
        self._jobs_lock = threading.Lock()
        # Runs stopped at a checkpoint and waiting for their reader, by run id:
        # where their steps are kept, and what it takes to carry them on.
        self._pauses = {}
        atexit.register(self.discard_pauses)
        # Read by the settings panel, which this extension does not ship.
        self.server_url = "local"
        self.token = ""
        self.timeout = None

    # ---- configuration -----------------------------------------------------

    def configure(self, server_url=None, token=None, timeout=None):
        """Called at startup with the remote client's saved settings: nothing to use here."""
        self._tools_cache = None
        self._raw_cache = {}

    def _require(self, path: str, variable: str, what: str) -> str:
        if not path or not os.path.isdir(path):
            if self.store is not None and not os.environ.get(variable):
                # The clinician's case: nothing installed yet, not a setup error.
                raise ServerToolError("This tool is not installed on this computer yet.")
            raise ServerToolError(
                f"{what} not found. Set {variable} to its folder before starting Slicer.")
        return path

    def _dirs(self, tool=None) -> tuple:
        """`(scripts, tools)` of the tools version `tool` runs at.

        This extension's version when the tool is installed there; otherwise
        the newest version it is installed at, so a tool keeps running until
        its update is installed.
        """
        if self.store is None or self._fixed:
            return self._scripts_dir, self._tools_dir
        version = None
        if tool:
            engines = local_schema.facade_targets(tool) or [tool]
            version = self.store.installed_version(engines[0])
        folder = os.path.join(self.store.root, f"tools-{version or self.store.version}")
        return os.path.join(folder, "scripts"), os.path.join(folder, "tools")

    def tool_version(self, tool_name: str):
        """The tools version `tool_name` runs at here, or None when not installed."""
        if self.store is None or self._fixed:
            return None
        engines = local_schema.facade_targets(tool_name) or [tool_name]
        versions = {self.store.installed_version(engine) for engine in engines}
        if None in versions:
            return None
        from .tools_store import version_key

        return max(versions, key=version_key)

    def update_available(self, tool_name: str) -> bool:
        """Installed, but at an older tools version than this extension's."""
        if self.store is None or self._fixed:
            return False
        engines = local_schema.facade_targets(tool_name) or [tool_name]
        return any(self.store.update_available(engine) for engine in engines)

    def _supervisor(self, tool=None):
        scripts, tools = self._dirs(tool)
        module = _load_supervisor(
            self._require(scripts, SCRIPTS_VARIABLE, "The SADT-VISOR supervisor"))
        module.TOOLS_DIR = module.Path(
            self._require(tools, TOOLS_VARIABLE, "The SADT-VISOR tools folder"))
        return module

    def has_tool(self, tool_name: str) -> bool:
        """Whether `tool_name` (or, for a facade, one of its engines) is installed here."""
        try:
            folders = self._tool_folders(tool_name)
        except ServerToolError:
            return False
        # A facade is installed only when ALL its engines are: otherwise its panel
        # would offer only some modes (ALI without IOS) and say nothing.
        targets = local_schema.facade_targets(tool_name) or [tool_name]
        if not all(self._resolve_name_quiet(target, folders) for target in targets):
            return False
        # A model removed in the Manager: the panel offers Install, which
        # fetches it again, rather than a form whose run would fail.
        # The tools they call count too: their runs fail the same way.
        if self.store is not None and not self._fixed:
            return not any(self.store.chain_models_missing(target) for target in targets)
        return True

    def _resolve_name_quiet(self, name, known):
        try:
            return self._resolve_name(name, known)
        except ServerToolError:
            return None

    def health(self) -> bool:
        return all(os.path.isdir(path) for path in self._dirs())

    def batch_policy(self):
        # One cohort is one run here: nothing is split, so nothing to schedule.
        return None

    # ---- tools and schemas -------------------------------------------------

    def _tool_folders(self, tool=None) -> dict:
        """`{name: folder}` for every built tool: `tools/<name>` or `tools/<group>/<name>`.

        A tool is a folder whose pyproject.toml declares `[tool.sadt] tool = true`
        and that has a venv; `_template` and shared libraries are not tools.
        """
        root = self._require(self._dirs(tool)[1], TOOLS_VARIABLE, "The SADT-VISOR tools folder")
        found = {}
        candidates = []
        for entry in sorted(os.listdir(root)):
            folder = os.path.join(root, entry)
            if not os.path.isdir(folder) or entry.startswith((".", "_")):
                continue
            candidates.append(folder)
            for sub in sorted(os.listdir(folder)):
                if os.path.isdir(os.path.join(folder, sub)) and not sub.startswith((".", "_")):
                    candidates.append(os.path.join(folder, sub))
        for folder in candidates:
            pyproject = os.path.join(folder, "pyproject.toml")
            if not os.path.isfile(pyproject) or self._python_of(folder) is None:
                continue
            # In the tools folder, a tool is installed once its install record
            # is written, the very last step: one whose models never arrived,
            # or whose removal was cut short, is not a tool to run.
            if (self.store is not None and not self._fixed
                    and not os.path.isfile(os.path.join(folder, ".sadt-install.json"))):
                continue
            with open(pyproject, encoding="utf-8") as handle:
                text = handle.read()
            if "[tool.sadt]" not in text or "tool = true" not in text:
                continue
            found[os.path.basename(folder)] = folder
        return found

    @staticmethod
    def _python_of(folder: str):
        for relative in (("bin", "python"), ("Scripts", "python.exe")):
            candidate = os.path.join(folder, ".venv", *relative)
            if os.path.isfile(candidate):
                return candidate
        return None

    def _scratch(self, prefix: str) -> str:
        """A temporary folder in the tools folder; the system's without a store."""
        if self.store is not None:
            return self.store.scratch(prefix)
        return tempfile.mkdtemp(prefix=prefix)

    def scratch_dir(self):
        """Where this client's temporary files go, for the panel's own; None: the system's."""
        return self.store.scratch_dir if self.store is not None else None

    def _clean_environment(self) -> dict:
        environment = dict(self._environment())
        for variable in ("PYTHONHOME", "PYTHONPATH", "PYTHONSTARTUP", "PYTHONEXECUTABLE"):
            environment.pop(variable, None)
        return environment

    def _describe(self, name: str, folder: str) -> dict:
        """describe.py's raw schema for one tool, run with the tool's own interpreter."""
        scripts = self._require(self._dirs(name)[0], SCRIPTS_VARIABLE, "The SADT-VISOR supervisor")
        try:
            completed = subprocess.run(
                [self._python_of(folder), os.path.join(scripts, "describe.py"), folder],
                capture_output=True, text=True, timeout=DESCRIBE_TIMEOUT_SECONDS,
                env=self._clean_environment(), cwd=folder, encoding="utf-8", errors="replace",
                **no_window(),
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise ServerToolError(f"Could not read the description of {name}: {error}")
        if completed.returncode != 0:
            raise ServerToolError(
                f"Could not read the description of {name}: {completed.stderr.strip()[-500:]}")
        return json.loads(completed.stdout)

    def _raw(self, name: str, folders: dict, force_refresh: bool) -> dict:
        # Keyed by folder: the same tool at two versions is two schemas.
        key = folders[name]
        if force_refresh or key not in self._raw_cache:
            self._raw_cache[key] = self._describe(name, folders[name])
        return self._raw_cache[key]

    def _schema_for(self, name: str, folders: dict, force_refresh: bool) -> dict:
        # The panel only catches ServerToolError: a schema that cannot be
        # translated must reach it as one, with its reason.
        try:
            return self._translated(name, folders, force_refresh)
        except local_schema.LocalSchemaError as error:
            raise ServerToolError(f"{name}: {error}")

    def _translated(self, name: str, folders: dict, force_refresh: bool) -> dict:
        targets = local_schema.facade_targets(name)
        if targets:
            absent = [target for target in targets if target not in folders]
            if absent:
                raise ServerToolError(
                    f"{name} is not fully installed on this computer: {', '.join(absent)} "
                    + ("are" if len(absent) > 1 else "is") + " missing.")
            raws = {target: self._raw(target, folders, force_refresh) for target in targets}
            registry = (self._registry(targets, folders, force_refresh)
                        if self._can_pause(targets[0]) else None)
            return local_schema.facade_schema(name, raws, registry)
        registry = (self._registry([name], folders, force_refresh)
                    if self._can_pause(name) else None)
        return local_schema.panel_schema(name, self._raw(name, folders, force_refresh), registry)

    def _can_pause(self, tool: str) -> bool:
        """Whether this tools version's supervisor can stop at a checkpoint and
        carry on (SUPERVISOR_API 3). Older tools are published as tools that
        cannot, so a new extension never offers a pause the tools cannot honour."""
        try:
            return int(getattr(self._supervisor(tool), "SUPERVISOR_API", 1)) >= 3
        except (ServerToolError, TypeError, ValueError):
            return False

    def _registry(self, names, folders: dict, force_refresh: bool) -> dict:
        """The raw schemas of `names` and of every installed tool they call, at any
        depth: what composing the points a run can be stopped at takes."""
        raws, pending = {}, list(names)
        while pending:
            name = pending.pop()
            if name in raws or name not in folders:
                continue
            raws[name] = self._raw(name, folders, force_refresh)
            pending.extend(raws[name].get("calls") or ())
        return raws

    def list_tools(self, force_refresh: bool = False) -> dict:
        if self._tools_cache is not None and not force_refresh:
            return self._tools_cache
        folders = self._tool_folders()
        names = list(folders) + [facade for facade in local_schema.FACADES
                                 if any(t in folders for t in local_schema.facade_targets(facade))]
        tools = {}
        for name in names:
            try:
                tools[name] = self._schema_for(name, folders, force_refresh)
            except ServerToolError as error:
                logger.warning("%s", error)
        self._tools_cache = tools
        return tools

    def _resolve_name(self, tool_name: str, known) -> str:
        if tool_name in known:
            return tool_name
        wanted = _normalised(tool_name)
        for name in known:
            if _normalised(name) == wanted:
                return name
        raise ServerToolError(f"{tool_name} is not installed on this computer yet.")

    def get_tool_schema(self, tool_name: str, force_refresh: bool = False) -> dict:
        """One tool's schema, described on demand rather than every tool at once."""
        folders = self._tool_folders(tool_name)
        known = list(folders) + list(local_schema.FACADES)
        name = self._resolve_name(tool_name, known)
        return self._schema_for(name, folders, force_refresh)

    # ---- hosted data: the local DATA folder --------------------------------

    def _data_root_of(self, tool_name: str) -> str:
        data = self._require(self._data_dir, DATA_VARIABLE, "The SADT-VISOR data folder (DATA)")
        return os.path.join(data, local_schema.data_slug(tool_name, data))

    @staticmethod
    def _entries(folder: str) -> list:
        entries = []
        if not os.path.isdir(folder):
            return entries
        for name in sorted(os.listdir(folder)):
            if name.startswith("."):
                continue
            path = os.path.join(folder, name)
            if os.path.isdir(path):
                entries.append({"name": name, "kind": "folder", "size": _folder_bytes(path)})
            else:
                entries.append({"name": name, "kind": "file", "size": os.path.getsize(path)})
        return entries

    def _listing(self, base: str) -> dict:
        models = self._entries(os.path.join(base, "models"))
        testfiles = self._entries(os.path.join(base, "testfiles"))
        return {
            "models": [entry["name"] for entry in models],
            "testfiles": [entry["name"] for entry in testfiles],
            "entries": {"models": models, "testfiles": testfiles},
        }

    def list_tool_data(self, tool_name: str) -> dict:
        root = self._data_root_of(tool_name)
        data = self._listing(root)
        scopes = set()
        try:
            schema = self.get_tool_schema(tool_name)
            for argument in (schema.get("arguments") or {}).values():
                scopes.add(argument.get("selectable_scope"))
                for per_mode in (argument.get("selectable_scope_when") or {}).values():
                    scopes.update(per_mode.values())
            scopes.discard(None)
        except ServerToolError:
            pass
        data["scoped"] = {}
        for scope in sorted(scopes):
            scoped = {"models": [], "testfiles": [], "entries": {"models": [], "testfiles": []}}
            for kind in ("models", "testfiles"):
                entries = self._entries(os.path.join(root, kind, scope))
                scoped[kind] = [entry["name"] for entry in entries]
                scoped["entries"][kind] = entries
            data["scoped"][scope] = scoped
        return data

    def local_testfile_path(self, tool_name, filename, scope=""):
        """Where an installed test file already is, to be used in place; None if absent."""
        try:
            path = os.path.join(self._data_root_of(tool_name), "testfiles", scope or "", filename)
        except ServerToolError:
            return None
        return path if os.path.exists(path) else None

    def download_testfile(self, tool_name, filename, destination, progress_cb=None, scope=""):
        """Copy a test file from DATA; a folder is handed over as the .zip the panel unpacks."""
        source = os.path.join(self._data_root_of(tool_name), "testfiles", scope or "", filename)
        if not os.path.exists(source):
            raise ServerToolError(f"There is no test file {filename!r} for {tool_name}.")
        os.makedirs(os.path.dirname(destination) or ".", exist_ok=True)
        if progress_cb:
            progress_cb(f"Copying the test file {filename}...")
        if os.path.isdir(source):
            with zipfile.ZipFile(destination, "w", zipfile.ZIP_STORED) as archive:
                for root, _, files in os.walk(source):
                    for name in files:
                        path = os.path.join(root, name)
                        archive.write(path, os.path.relpath(path, source))
        else:
            shutil.copyfile(source, destination)
        return destination

    # ---- running -----------------------------------------------------------

    def run(self, tool_name, args=None, files=None, output_dir=None, progress_cb=None,
            run_id=None, event_cb=None, cancel_event=None, batch=None, **_):
        """Run the tool and wait for it, on the caller's (worker) thread."""
        if self.store is not None and not self._runtime_checked:
            # Windows without the C++ runtime: tools installed before the store
            # put Slicer's copy beside their Python get it now, once a session.
            self.store.ensure_vc_runtime()
            self._runtime_checked = True
        run_tool = self._supervisor(tool_name)
        schema = self.get_tool_schema(tool_name)
        name = self._resolve_name(tool_name, list(self._tool_folders(tool_name)) + list(local_schema.FACADES))
        values = dict(args or {})
        values.update(files or {})
        if not output_dir:
            output_dir = self._scratch(f"sadt_{name}_")
        try:
            os.makedirs(output_dir, exist_ok=True)
            probe = tempfile.NamedTemporaryFile(dir=output_dir, prefix=".sadt-write-test-")
            probe.close()
        except OSError as error:
            raise ServerToolError(
                f"The results cannot be written to {output_dir}: "
                f"{error.strerror or error}. Choose another output folder.")
        data_dir = self._require(self._data_dir, DATA_VARIABLE, "The SADT-VISOR data folder (DATA)")

        try:
            target, values = local_schema.resolve_facade(name, values)
            params = local_schema.wire_arguments(schema, values, data_dir, target)
        except local_schema.LocalSchemaError as error:
            raise ServerToolError(str(error))
        params["output_dir"] = output_dir

        pause = None
        if params.get(local_schema.STOP_AFTER_ARGUMENT):
            # Something is armed, so the run keeps its steps where a resume can
            # find them: its own folder, outliving the process that makes them.
            pause = {"dir": self._scratch(f"pause_{target}_"), "tool": name,
                     "target": target, "params": params, "output_dir": output_dir,
                     "started": time.time(), "replay": None}
        return self._execute(run_tool, name, target, params, output_dir, data_dir, progress_cb,
                             run_id, event_cb, cancel_event, pause, resume=False)

    def _execute(self, run_tool, name, target, params, output_dir, data_dir, progress_cb,
                 run_id, event_cb, cancel_event, pause, resume):
        """One attempt of a run: the first, or the one after a review.

        Ends in a result, a failure, a cancel -- or a checkpoint, when something
        was armed and the run reached it. A pause outlives the attempt; anything
        else removes it.
        """
        before = self._snapshot(output_dir)
        job_dir = self._scratch(f"sadt_job_{target}_")
        # The tool and every tool it calls write their temporary files -- the
        # supervisor's scratch, where a callee's outputs land, nnUNet's and
        # elastix's -- wherever TMPDIR/TEMP/TMP say: the tools folder, so a
        # run uses the disk the user chose for the tools, not the system one.
        run_scratch = self._scratch(f"run_{target}_")
        environment = self._environment()
        environment.update(TMPDIR=run_scratch, TEMP=run_scratch, TMP=run_scratch)
        if pause is not None:
            environment[run_tool.PAUSE_DIR_VARIABLE] = pause["dir"]
            if resume:
                environment[run_tool.RESUME_VARIABLE] = "1"
        if progress_cb:
            progress_cb(f"Starting {target} on this machine..." if not resume
                        else f"Carrying {target} on...")
        try:
            job = run_tool.start(target, params, job_dir, env=environment, data_dir=data_dir)
        except BaseException:
            shutil.rmtree(run_scratch, ignore_errors=True)
            self._discard_pause(run_id, pause)
            raise
        with _RUNNING_LOCK:
            _RUNNING[target] = _RUNNING.get(target, 0) + 1
        if run_id:
            with self._jobs_lock:
                self._jobs[run_id] = job
        logger.info("%s started, log in %s", target, job.log_file)
        sequence = 0
        stopped = None
        try:
            while True:
                for event in job.new_progress():
                    sequence += 1
                    if event_cb:
                        event_cb({"seq": sequence, "state": "running", "phase": "running",
                                  "fraction": event.get("fraction"),
                                  "message": event.get("message", ""), "depth": 0})
                if job.poll() is not None:
                    break
                if cancel_event is not None and cancel_event.is_set():
                    job.cancel()
                    raise RunCancelled("The run was cancelled.", 499)
                time.sleep(POLL_SECONDS)
            for event in job.new_progress():
                sequence += 1
                if event_cb:
                    event_cb({"seq": sequence, "state": "running", "phase": "running",
                              "fraction": event.get("fraction"),
                              "message": event.get("message", ""), "depth": 0})
            if cancel_event is not None and cancel_event.is_set():
                raise RunCancelled("The run was cancelled.", 499)
            try:
                job.result()
            except getattr(run_tool, "ToolStopped", ()) as reached:
                # A supervisor older than SUPERVISOR_API 3 has no such class and
                # never stops: the empty tuple catches nothing.
                stopped = reached
            except run_tool.ToolFailed as error:
                raise ServerToolError(f"{type(error).__name__}: {error}")
        except BaseException:
            self._discard_pause(run_id, pause)
            raise
        finally:
            shutil.rmtree(run_scratch, ignore_errors=True)
            with _RUNNING_LOCK:
                _RUNNING[target] -= 1
                if not _RUNNING[target]:
                    del _RUNNING[target]
            if run_id:
                with self._jobs_lock:
                    self._jobs.pop(run_id, None)

        if stopped is not None and pause is not None:
            return self._checkpoint(run_id, pause, stopped, before)
        self._discard_pause(run_id, pause)
        produced = self._produced(output_dir, before)
        # `path` is never opened: its folder is where the panel looks for the
        # results, and not ending in .zip tells it there is nothing to unpack.
        return ToolResult(kind="file", path=os.path.join(output_dir, f"{name}_result"),
                          extracted=produced)

    # ---- pauses ------------------------------------------------------------

    def _checkpoint(self, run_id, pause, stopped, before) -> ToolResult:
        """The answer of a run that stopped where it was asked to.

        Nothing is packed: the steps are where the supervisor kept them, and the
        panel links them into the folder the reader reviews them in. Only what
        THIS attempt wrote of the tool's own output goes with them (the output
        folder is the user's and may hold anything), the review folders of
        earlier stops excepted.
        """
        key = run_id or pause["dir"]
        pause["run_id"] = key
        with self._jobs_lock:
            self._pauses[key] = pause
        sources = {}
        for slot in stopped.produced:
            steps = os.path.join(pause["dir"], "sup", slot, "output")
            if os.path.isdir(steps):
                sources[f"intermediate/{slot}"] = steps
            # A stop INSIDE a callee (`ASO/ALI_CBCT`): what the callee's own steps
            # wrote is under `intermediate/` of the callee's step, which is where
            # the panel looks for it (base_widget._focusFolder).
            self._nested_sources(sources, f"intermediate/{slot}",
                                 os.path.join(pause["dir"], "sup", slot))
        output_dir = pause["output_dir"]
        own = os.path.basename(os.path.normpath(output_dir))
        reviews = os.path.join(output_dir, "quality_control")
        for path in self._produced(output_dir, before):
            if path.startswith(reviews + os.sep):
                continue
            sources[os.path.join(own, os.path.relpath(path, output_dir))] = path
        return ToolResult(kind="checkpoint", checkpoint=RunCheckpoint(
            run_id=key, stopped_after=stopped.stopped_after,
            produced=tuple(stopped.produced), path=None, sources=sources or None))

    @staticmethod
    def _nested_sources(sources: dict, prefix: str, slot_dir: str) -> None:
        """Add the steps a callee ran before it stopped, at any depth.

        The callee that stopped wrote a `quality_control` record naming them in
        its own folder; one that finished wrote none and adds nothing.
        """
        try:
            with open(os.path.join(slot_dir, "result.json"), encoding="utf-8") as handle:
                record = json.load(handle)
        except (OSError, ValueError):
            return
        if record.get("kind") != "quality_control":
            return
        for slot in record.get("produced") or ():
            inner = os.path.join(slot_dir, "sup", slot)
            output = os.path.join(inner, "output")
            if os.path.isdir(output):
                key = f"{prefix}/intermediate/{slot}"
                sources[key] = output
                LocalToolClient._nested_sources(sources, key, inner)

    def _stage_correction(self, source: str, slot_dir: str, resume_dir: str) -> None:
        """Lay a reader's correction where the supervisor that re-runs the step reads it.

        The review shows a callee's own steps under `intermediate/<NN>_<tool>/` of
        the step (see `_checkpoint`), so a file edited there is sent back inside
        that step's correction. It belongs to the CALLEE's step, whose supervisor
        looks in `<slot>/resume/<NN>_<tool>/` -- not laid over the outer output,
        where nothing would ever read it.
        """
        nested = os.path.join(source, "intermediate")
        if os.path.isdir(nested):
            for name in sorted(os.listdir(nested)):
                inner = os.path.join(slot_dir, "sup", name)
                if os.path.isdir(inner) and os.path.isdir(os.path.join(nested, name)):
                    self._stage_correction(os.path.join(nested, name), inner,
                                           os.path.join(slot_dir, "resume", name))
                    shutil.rmtree(os.path.join(nested, name), ignore_errors=True)
        if os.path.isdir(source):
            for root, _directories, names in os.walk(source):
                for name in names:
                    target = os.path.join(resume_dir, os.path.relpath(root, source), name)
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    shutil.move(os.path.join(root, name), target)

    def resume_run(self, tool_name, run_id, corrections=None, output_dir=None,
                   progress_cb=None, rewind_to=None, event_cb=None, cancel_event=None, cases=None, **_):
        """Carry a paused run on, or send it back to a step it already passed.

        `cases` (rewind only) names the cases the reader flagged. With the cases
        of the corrected files they are all that is replayed, when the tool
        declares which argument holds its cases; the other cases keep what they
        have. Anything uncertain replays the whole cohort.

        `corrections` is `{step: zip of the files the reader changed}` (a folder
        is accepted too): laid over what the step produced, file by file, before
        the chain is entered again. The chain re-enters from the top and every
        call that already ran answers from what it recorded, so only what is
        left is computed.
        """
        with self._jobs_lock:
            pause = self._pauses.get(run_id)
        if pause is None:
            raise ServerToolError(
                "This run is no longer paused here: it was cancelled, or the "
                "tools were restarted.")
        run_tool = self._supervisor(pause["target"])
        resume_dir = os.path.join(pause["dir"], run_tool.RESUME_DIRNAME)
        corrected = []
        for step, path in (corrections or {}).items():
            unpacked = tempfile.mkdtemp(prefix="correction_", dir=pause["dir"])
            if os.path.isdir(path):
                shutil.copytree(path, unpacked, dirs_exist_ok=True)
            else:
                with zipfile.ZipFile(path) as archive:
                    archive.extractall(unpacked)
            step_dir = os.path.join(pause["dir"], run_tool.SUP_DIRNAME, step)
            corrected.extend(self._corrected_files(unpacked, step_dir,
                                                   os.path.join(step_dir, "output")))
            self._stage_correction(unpacked, step_dir, os.path.join(resume_dir, step))
            shutil.rmtree(unpacked, ignore_errors=True)
        if rewind_to:
            name = self._stop_named(run_tool, pause["dir"], rewind_to)
            if not name or not run_tool.rewind_to(pause["dir"], name):
                raise ServerToolError(
                    f"This run never stopped at '{rewind_to}', so there is nothing to go back to.")
            self._replay_params(pause, cases, corrected)
        with self._jobs_lock:
            self._pauses.pop(run_id, None)
        data_dir = self._require(self._data_dir, DATA_VARIABLE, "The SADT-VISOR data folder (DATA)")
        # The narrowing serves the rewound attempt only, up to the stop it reaches:
        # popped here, the next plain resume runs on the whole request, so the
        # patients nobody flagged still get every step that has not run for them.
        replay = pause.pop("replay", None)
        return self._execute(
            run_tool, pause["tool"], pause["target"], replay or pause["params"],
            pause["output_dir"], data_dir, progress_cb, run_id, event_cb, cancel_event,
            pause, resume=True)

    # ---- replaying only some cases -----------------------------------------

    def _case_input_of(self, target: str):
        """The argument(s) the tool says hold its cases, or "" (cannot be narrowed).

        Read from describe.py's own `case_input`, which the published schema
        does not carry. Any failure to read it is "not declared": the replay is
        then the whole cohort.
        """
        try:
            raw = self._raw(target, self._tool_folders(target), False)
        except Exception as error:  # noqa: BLE001 -- narrowing is optional
            logger.info("Not narrowing %s: its description is unreadable (%s)", target, error)
            return ""
        return raw.get("case_input") or ""

    @staticmethod
    def _corrected_files(source: str, step_dir: str, step_output: str) -> list:
        """`[(report folder, path relative to the step output)]` for every file a correction carries.

        Mirrors `_stage_correction`: what sits under `intermediate/<NN>_<tool>/`
        belongs to that callee's step, whose own report names its cases.
        """
        found = []
        nested = os.path.join(source, "intermediate")
        handled = []
        if os.path.isdir(nested):
            for name in sorted(os.listdir(nested)):
                inner = os.path.join(step_dir, "sup", name)
                if os.path.isdir(inner) and os.path.isdir(os.path.join(nested, name)):
                    handled.append(os.path.join(nested, name) + os.sep)
                    found.extend(LocalToolClient._corrected_files(
                        os.path.join(nested, name), inner, os.path.join(inner, "output")))
        for root, _directories, names in os.walk(source):
            for name in names:
                path = os.path.join(root, name)
                if not path.startswith(tuple(handled)):
                    found.append((step_output, os.path.relpath(path, source)))
        return found

    def _replay_params(self, pause, wanted, corrected) -> None:
        """Narrow the rewound attempt to the cases the reader sent back, or leave it whole.

        The cases are those marked UNION those of the corrected files, the
        latter read from the report of the step the file was corrected in. A
        corrected file the report cannot attribute to a case makes the whole
        narrowing uncertain (the server would drop it silently; here the
        replay is everything). So is a correction while some patient nobody
        flagged has no final output yet: the supervisor forgets the later steps
        of everyone, and only the flagged ones would be computed again. `pause["params"]` stays the request: the
        narrowed ones are `pause["replay"]`, which the rewound attempt takes and no
        later resume sees.
        """
        # Reset first: whatever happens below, a rewind never keeps an earlier narrowing.
        pause["replay"] = None
        replay_dir = os.path.join(pause["dir"], local_replay.REPLAY_DIRNAME)
        shutil.rmtree(replay_dir, ignore_errors=True)
        cases = [name for name in (wanted or ()) if isinstance(name, str) and name]
        if not cases and not corrected:
            return  # the reader said nothing about cases: the whole cohort
        try:
            unattributed = False
            reports = {}
            for report_dir, name in corrected:
                if report_dir not in reports:
                    reports[report_dir] = local_replay.read_report(report_dir)
                owner = local_replay.case_of(reports[report_dir], name)
                if not owner:
                    unattributed = True
                elif owner not in cases:
                    cases.append(owner)
            if unattributed:
                logger.info("Not narrowing %s: a corrected file belongs to no case in its report",
                            pause["target"])
                return
            case_input = self._case_input_of(pause["target"])
            report = local_replay.read_report(
                pause["output_dir"], not_before=pause.get("started", 0.0) - REPORT_TOLERANCE_SECONDS)
            if corrected:
                # A correction makes the supervisor forget every later step for
                # EVERY patient; narrowing then costs the others those steps.
                lost = local_replay.others_are_complete(
                    pause["params"], case_input, cases, report, pause["output_dir"])
                if lost:
                    logger.info("Not narrowing %s: patients nobody flagged would lose their "
                                "later steps (%s)", pause["target"], lost)
                    return
            pause["replay"] = local_replay.narrow_to_cases(
                pause["params"], case_input, cases, replay_dir, report, pause["target"])
        except OSError as error:
            logger.warning("Not narrowing %s: %s", pause["target"], error)
            pause["replay"] = None
            shutil.rmtree(replay_dir, ignore_errors=True)

    @staticmethod
    def _stop_named(run_tool, pause_dir, wanted):
        """The checkpoint a reader asked to go back to, as the run recorded it.

        The panel names a step by its folder (`01_ALI_CBCT`); the run records the
        checkpoint as armed (`ALI_CBCT`, or `ASO/ALI_CBCT`). The nearest one
        behind the run whose last segment is that step's tool.
        """
        passed = run_tool.passed_stops(pause_dir)
        if wanted in passed:
            return wanted
        number, _separator, tool = wanted.partition("_")
        tool = tool if number.isdigit() else wanted
        matching = [stop for stop in passed if stop.rsplit("/", 1)[-1] == tool]
        return matching[-1] if matching else None

    def _discard_pause(self, run_id, pause) -> None:
        if pause is None:
            return
        with self._jobs_lock:
            self._pauses.pop(run_id or pause["dir"], None)
        shutil.rmtree(pause["dir"], ignore_errors=True)

    def discard_pauses(self) -> None:
        """Remove every paused run's steps: they hold a patient's data and cannot
        be resumed once this client is gone."""
        with self._jobs_lock:
            paused, self._pauses = list(self._pauses.values()), {}
        for pause in paused:
            shutil.rmtree(pause["dir"], ignore_errors=True)

    @staticmethod
    def _snapshot(folder: str) -> dict:
        seen = {}
        for root, _, files in os.walk(folder):
            for name in files:
                path = os.path.join(root, name)
                try:
                    seen[path] = os.path.getmtime(path)
                except OSError:
                    pass
        return seen

    def _produced(self, folder: str, before: dict) -> list:
        """The files this run wrote or rewrote: earlier runs may share the folder."""
        after = self._snapshot(folder)
        return sorted(path for path, mtime in after.items() if before.get(path) != mtime)

    def cancel_run(self, run_id: str) -> bool:
        with self._jobs_lock:
            job = self._jobs.get(run_id)
            paused = self._pauses.pop(run_id, None) if job is None else None
        if paused is not None:
            # Waiting for its reader: nothing is running, there is only the
            # patient's data to remove.
            shutil.rmtree(paused["dir"], ignore_errors=True)
            return True
        if job is None:
            return False
        try:
            job.cancel()
        except Exception:  # noqa: BLE001 -- a cancel must never raise
            return False
        return True
