"""The client of this module: the extension's own, except that FlexReg runs here.

Every VISOR module hands its run to `self.client.run(tool, ...)` and the base
widget does the rest (output folder, progress, cancel, the report, loading the
results). FlexReg is the one tool that must not leave Slicer: the patch, the
curve and the registration are numpy and vtk, about a second on an arch, and
sent to a tool process or a server each Apply would upload the scan and bring
the whole mesh back for one 0/1 array. So this wraps the extension's client:

* everything is delegated to the client of the moment (`get_client()`, read at
  every use: the SADT Tools Manager replaces it when the tools move), except
* `run("FlexReg", ...)`, which executes the `sadt_flexreg` package imported
  from the tools' sources (engine.py) and returns what `client.run` returns,
  a `ToolResult` whose `extracted` lists what was written, and
* `get_tool_schema("FlexReg")`, which falls back on the schema the imported
  package describes (schema.py) when the client has none or an older one.

What the tool does not do for itself is done here first, through the REAL
client, only when the arch needs it (a run that has what it needs calls
nothing):

* tooth labels (`Universal_ID`): Crown_Seg, and only that array is added, to a
  COPY of the arch (surfaces.add_point_array);
* the mucogingival landmarks of the "Mucogingival line" patch: ALI_IOS, then
  the `Bottom_MGL` band built from them (steps.add_mgl_patch);
* the patch of the reference, which the tool requires to exist already when it
  registers: built with the same settings, on a copy.

The user's files are NEVER written: unlike the classic panel (which wrote the
labels and the patch into the scan it was given), everything is done on copies
in a folder of the run's own, removed at the end, and only what the tool writes
(the registered arch, the moved opposing arch, the .tfm, its report) lands in
the output folder. The labelled copies and the landmarks are kept for the
session (steps.WorkCache), so a second Apply with other joystick values does
not segment again.
"""

import json
import logging
import os
import shutil
import tempfile

from FlexRegLib import schema as schema_module
from FlexRegLib.engine import EngineUnavailable, engine_loaded, flexreg_engine, plan_source
from FlexRegLib.mgl_patch import DEFAULT_HEIGHT, MGL_ARRAY_NAME, MGL_ORDER
from FlexRegLib.results import loggable, same_file_name
from FlexRegLib.steps import (
    PALATE_ARRAY, WorkCache, add_mgl_patch, has_array, has_patch, produced_landmarks,
    produced_surfaces, read_landmarks, refuse_wrong_arch, writable_copy)
from FlexRegLib.surfaces import SEGMENTATION_ARRAY, add_point_array, read_polydata
from SADTCoreLib.client import ToolResult
from SADTCoreLib.errors import RunCancelled, ServerToolError

logger = logging.getLogger("FlexRegVisor.client")

_NAMES = {"reference": "reference", "surfaces": "moving"}

TOOL = "FlexReg"
SEGMENTATION_TOOL = "Crown_Seg"
LANDMARK_TOOL = "ALI_IOS"

PATCH_PALATE = "Palate (butterfly)"
PATCH_MGL = "Mucogingival line"

# What the form cannot say to the tool and the panel passes to this client in
# the arguments: how far the mucogingival band climbs and descends, in mm.
MGL_HEIGHT_UP = "mgl_height_up"
MGL_HEIGHT_DOWN = "mgl_height_down"

# The arguments that shape a palate patch: what building the reference's
# patch takes from the run.
PATCH_ARGUMENTS = ("tooth_anterior_right", "anterior_right", "tooth_anterior_left", "anterior_left",
                   "tooth_posterior_right", "posterior_right", "tooth_posterior_left",
                   "posterior_left", "shift", "patch_index")

# The two arches of a registration, in the order the panel shows them: the
# reference (T1, fixed) and the surface registered onto it (T2, moving). These
# are the names of the tool's own arguments.
SCAN_ROLES = ("reference", "surfaces")
SCAN_SETTINGS = "scan_settings"

BUILDING_MODES = ("Patch", "Patch and register")
REGISTERING_MODES = ("Register", "Patch and register")


def extension_client():
    """The extension's client of the moment."""
    from SADTCoreLib import get_client

    return get_client()


def _snapshot(folder):
    seen = {}
    for root, _dirs, names in os.walk(folder):
        for name in names:
            path = os.path.join(root, name)
            try:
                stat = os.stat(path)
            except OSError:
                continue
            seen[path] = (stat.st_mtime_ns, stat.st_size)
    return seen


class _Run:
    """What one local run shares between its steps: where it is, and how it says so."""

    def __init__(self, scratch, progress_cb, event_cb, cancel_event, run_id, total):
        self.scratch = scratch
        self.progress_cb = progress_cb
        self.event_cb = event_cb
        self.cancel_event = cancel_event
        self.run_id = run_id
        self.total = max(total, 1)
        self.done = 0
        self.sequence = 0
        self.notes = []

    def check(self):
        if self.cancel_event is not None and self.cancel_event.is_set():
            raise RunCancelled("The run was cancelled.", 499)

    def step(self, message):
        """Start a step: a cancel is honoured here, and the bar and the line move.

        The message never names a file: it is shown and kept, and a name is
        patient metadata. Position in the run is progress.
        """
        self.check()
        if self.event_cb is not None:
            self.sequence += 1
            self.event_cb({"seq": self.sequence, "state": "running", "phase": "running",
                           "fraction": min(self.done / self.total, 1.0), "message": message,
                           "depth": 0})
        elif self.progress_cb is not None:
            self.progress_cb(message)
        self.done += 1

    def folder(self, name):
        path = os.path.join(self.scratch, name)
        os.makedirs(path, exist_ok=True)
        return path


class FlexRegClient:
    """The extension's client, with FlexReg run in this process. See the module docstring."""

    def __init__(self, real=None, engine=None, cache=None):
        # `real` and `engine` are for the tests: a client, and an imported
        # package. None means "the extension's, read when needed".
        self._real = real
        self._engine = engine
        self.cache = cache if cache is not None else WorkCache()
        # Where the code comes from (engine.plan_source), resolved on the MAIN
        # thread by the panel before a run: a worker must not read Qt state.
        self.plan = None
        self._subruns = {}
        self._local_schema = None

    # ---- the extension's client, as it is now -------------------------------

    def _client(self):
        return self._real if self._real is not None else extension_client()

    def __getattr__(self, name):
        # Only reached for what this class does not define. A dunder is never
        # the client's (copy, pickle and the like probe for them).
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._client(), name)

    def has_tool(self, tool_name):
        """FlexReg is always there: it is code this module imports, not a tool to install."""
        if tool_name == TOOL:
            return True
        real = self._client()
        return real.has_tool(tool_name) if hasattr(real, "has_tool") else True

    def cancel_run(self, run_id):
        """Cancel the network step under way (Crown_Seg, ALI_IOS) of this run, if any."""
        return self._client().cancel_run(self._subruns.get(run_id, run_id))

    # ---- the form ----------------------------------------------------------

    def get_tool_schema(self, tool_name, force_refresh=False):
        """The client's schema when it is the one this panel drives, else the package's own.

        A server may not offer FlexReg, or offer one that predates the
        arguments of this panel (a drawn curve, the patch number, the opposing
        arch): then the form is described by the code that will run.
        """
        if tool_name != TOOL:
            return self._client().get_tool_schema(tool_name, force_refresh=force_refresh)
        try:
            published = self._client().get_tool_schema(tool_name, force_refresh=force_refresh)
        except ServerToolError as error:
            logger.info("No FlexReg schema from the client (%s): described by the package", error)
            published = None
        if schema_module.is_usable(published):
            return published
        if self._local_schema is None or force_refresh:
            self._local_schema = self._described()
        return self._local_schema

    def _described(self):
        try:
            engine = self._engine or flexreg_engine(self.plan or plan_source())
            return schema_module.panel_schema(engine)
        except (EngineUnavailable, ValueError) as error:
            raise ServerToolError(str(error)) from error

    # ---- runs --------------------------------------------------------------

    def run(self, tool_name, args=None, files=None, output_dir=None, progress_cb=None,
            run_id=None, event_cb=None, cancel_event=None, batch=None, **extra):
        if tool_name != TOOL:
            return self._client().run(tool_name, args=args, files=files, output_dir=output_dir,
                                      progress_cb=progress_cb, run_id=run_id, event_cb=event_cb,
                                      cancel_event=cancel_event, batch=batch, **extra)
        args = dict(args or {})
        if args.get(SCAN_SETTINGS):
            return self._register_scans(args, dict(files or {}), output_dir, progress_cb,
                                        event_cb, cancel_event, run_id)
        return self._run_here(args, dict(files or {}), output_dir, progress_cb,
                              event_cb, cancel_event, run_id)

    def _engine_module(self, run):
        if self._engine is not None:
            return self._engine
        if not engine_loaded() and run is not None:
            run.step("Downloading the FlexReg code (first use only)")
        try:
            # May download: this is a worker thread, with the plan the panel made.
            return flexreg_engine(self.plan or plan_source())
        except EngineUnavailable as error:
            raise ServerToolError(str(error)) from error

    @staticmethod
    def _refuse(args, files):
        """The refusals that need nothing read: said before anything runs."""
        surfaces = files.get("surfaces")
        if not surfaces or not os.path.isfile(str(surfaces)):
            raise ServerToolError(
                "FlexReg here takes one arch file at a time: choose a .vtk, .vtp or .stl file, "
                "not a folder.")
        mode = args.get("mode", "Patch and register")
        if mode in REGISTERING_MODES:
            reference = files.get("reference")
            if not reference or not os.path.isfile(str(reference)):
                raise ServerToolError(f"'{mode}' registers onto a reference arch: choose one file.")
            other = files.get("also_move")
            if other and same_file_name(other, surfaces):
                # The tool writes both results as <name><suffix> in one folder.
                raise ServerToolError(
                    "The arch to register and the arch to move have the same file name: "
                    "their results would overwrite each other. Rename one of them.")

    def _run_here(self, args, files, output_dir, progress_cb, event_cb, cancel_event, run_id):
        self._refuse(args, files)
        if not output_dir:
            raise ServerToolError("Choose the output folder of the registration.")
        height_up = float(args.pop(MGL_HEIGHT_UP, DEFAULT_HEIGHT))
        height_down = float(args.pop(MGL_HEIGHT_DOWN, DEFAULT_HEIGHT))
        mode = args.get("mode", "Patch and register")
        is_mgl = args.get("patch", PATCH_PALATE) == PATCH_MGL
        array = MGL_ARRAY_NAME if is_mgl else PALATE_ARRAY
        builds = mode in BUILDING_MODES
        registering = mode in REGISTERING_MODES
        moving = str(files["surfaces"])
        reference = str(files["reference"]) if registering else ""
        # What a file is called is what the cache knows it by: the arch as the
        # user has it, never the copy made of it for this run.
        keys = {"arch": self.cache.key(moving),
                "reference": self.cache.key(reference) if reference else None}
        # Keys and numbers only: the paths name patients, and the log is kept.
        logger.info("Running FlexReg here with %s", loggable(args))

        scratch = tempfile.mkdtemp(prefix="FlexReg_run_")
        try:
            # The patch is a point array stored in the file, which .stl cannot
            # hold: it is converted once, in the run's own folder.
            moving = self._as_vtk(moving, scratch, "arch")
            reference = self._as_vtk(reference, scratch, "reference") if reference else ""
            # What the run will ask of the networks, counted before it starts so
            # the bar means something: each is minutes, the engine about a second.
            wanted = [self._needs(moving, builds, is_mgl)]
            ref_needs_patch = (registering and mode == "Patch and register"
                               and not has_patch(reference, array))
            if ref_needs_patch:
                wanted.append(self._needs(reference, True, is_mgl))
            total = sum(wanted) + (1 if ref_needs_patch and not is_mgl else 0) + 1
            run = _Run(scratch, progress_cb, event_cb, cancel_event, run_id, total)

            engine = self._engine_module(run)
            if builds:
                moving = self._prepared(run, moving, keys["arch"], "arch", is_mgl,
                                        height_up, height_down)
            if ref_needs_patch:
                reference = self._prepared(run, reference, keys["reference"], "reference", is_mgl,
                                           height_up, height_down)
                if not is_mgl:
                    run.step("Building the patch of the reference arch")
                    reference = self._reference_patch(engine, reference, args, run)

            arguments = dict(args)
            arguments.update(surfaces=moving)
            if registering:
                arguments["reference"] = reference
                if files.get("also_move"):
                    arguments["also_move"] = str(files["also_move"])
            run.step("Computing in Slicer")
            return self._register(engine, run, arguments, output_dir)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    # ---- one arch at a time: Update, and the registration on what it built --

    @staticmethod
    def signature(settings):
        """What a patch was built FROM, as text: equal settings, equal patch.

        The identity of the source is not in it (it says where the arch came
        from, the cache key says which arch it is).
        """
        return json.dumps({key: value for key, value in settings.items() if key != "identity"},
                          sort_keys=True)

    def is_current(self, role, source, settings):
        """Whether the patch last built for `role` is the one `settings` ask for."""
        try:
            key = self._source_key(source, settings)
        except OSError:
            return False
        entry = self.cache.patched(role, key)
        return bool(entry) and entry["patches"].get(self._patch_id(settings)) == self.signature(settings)

    def patched_path(self, role, source, settings):
        """The working copy that carries `role`'s patches, or None. Never a user's file."""
        try:
            entry = self.cache.patched(role, self._source_key(source, settings))
        except OSError:
            return None
        return entry["path"] if entry else None

    def _source_key(self, source, settings):
        # A model taken from the scene is exported to a new file at every run:
        # the file says nothing, the node does (the panel passes its identity).
        identity = settings.get("identity")
        return tuple(identity) if identity else self.cache.key(source)

    @staticmethod
    def _patch_id(settings):
        if settings.get("method") == "mgl":
            return "mgl:0"
        return "palate:{}".format(int(settings.get("patch_index", 1)))

    def update(self, role, source, settings, progress_cb=None, event_cb=None, cancel_event=None,
               run_id=None):
        """Build the patch of ONE arch on its working copy. Returns a ToolResult whose `path` is that copy.

        Crown_Seg (and ALI_IOS for the mucogingival line) go through the real
        client when the arch lacks what they add, and are kept for the session.
        Nothing is written next to the user's file.
        """
        self._refuse_scan(role, source)
        key = self._source_key(source, settings)
        logger.info("Updating the %s patch (%s)", role, loggable(
            {name: value for name, value in settings.items() if name != "identity"}))
        scratch = tempfile.mkdtemp(prefix="FlexReg_run_")
        try:
            total = self._scan_steps(role, source, key, settings, scratch)
            run = _Run(scratch, progress_cb, event_cb, cancel_event, run_id, total)
            engine = self._engine_module(run) if settings.get("method") != "mgl" else None
            path = self._scan_patch(run, engine, role, source, key, settings)
            result = ToolResult(kind="file", path=path, extracted=[])
            result.notes = list(run.notes)
            return result
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    @staticmethod
    def _refuse_scan(role, source):
        if not source or not os.path.isfile(str(source)):
            raise ServerToolError(
                "FlexReg here takes one arch file at a time: choose a .vtk, .vtp or .stl file, "
                "not a folder.")

    def _scan_steps(self, role, source, key, settings, scratch):
        """How many steps an Update of `role` will take, so the bar means something."""
        if self.is_current(role, source, settings):
            return 1
        mgl = settings.get("method") == "mgl"
        steps = 1
        if settings.get("method") != "curve":
            path = self._as_vtk(str(source), scratch, role)
            entry = self.cache.patched(role, key)
            known = entry["path"] if entry else path
            steps += self._needs(known, True, mgl)
        return steps

    def _scan_patch(self, run, engine, role, source, key, settings):
        """The working copy of `role` carrying the patch `settings` describe; built only if it is not current."""
        method = settings.get("method", "palate")
        mgl = method == "mgl"
        array = MGL_ARRAY_NAME if mgl else PALATE_ARRAY
        patch_id = self._patch_id(settings)
        signature = self.signature(settings)
        entry = self.cache.patched(role, key)
        if entry and entry["patches"].get(patch_id) == signature and has_patch(entry["path"], array):
            return entry["path"]
        up = float(settings.get("mgl_up", DEFAULT_HEIGHT))
        down = float(settings.get("mgl_down", DEFAULT_HEIGHT))
        base = self._as_vtk(str(source), run.scratch, role)
        if entry and (method == "curve" or has_array(entry["path"], SEGMENTATION_ARRAY)):
            # The patches already on this arch are kept: a second one is added to them.
            base = entry["path"]
        else:
            entry = None
        work = writable_copy(base, run.folder(role + "_work"))
        if method != "curve":
            had_band = mgl and has_patch(work, MGL_ARRAY_NAME)
            work = self._prepared(run, work, key, role, mgl, up, down)
            if had_band and entry["patches"].get(patch_id) != signature:
                work = self._with_band(run, work, key, role, up, down)
        if mgl:
            built = work
        else:
            folder = run.folder(role + "_patch")
            run.step("Building the patch of the {} arch".format(_NAMES[role]))
            arguments = {"mode": "Curve" if method == "curve" else "Patch", "patch": PATCH_PALATE,
                         "output_suffix": "_patch", "patch_index": int(settings.get("patch_index", 1))}
            if method == "curve":
                arguments.update(curve=settings.get("curve", ""),
                                 middle_point=settings.get("middle_point", ""))
            else:
                arguments.update(settings.get("corners", {}))
                arguments["shift"] = settings.get("shift", (0.0, 0.0))
            self._call_engine(engine, "The {} arch".format(_NAMES[role]), surfaces=work,
                              output_dir=folder, **arguments)
            made = produced_surfaces(folder)
            if not made:
                raise ServerToolError("FlexReg did not write the patch of the {} arch.".format(_NAMES[role]))
            built = made[0]
        return self.cache.keep_patched(role, key, patch_id, signature, built, os.path.basename(work))

    @staticmethod
    def _call_engine(engine, who, **arguments):
        try:
            engine.run(**arguments)
        except RunCancelled:
            raise
        except Exception as error:  # noqa: BLE001 -- shown to the user, as a tool error
            logger.error("FlexReg failed (%s)", type(error).__name__)
            if type(error).__name__ == "ToolInputError":
                raise ServerToolError(f"{who}: {error}") from error
            raise ServerToolError(f"FlexReg failed on {who.lower()}: {error}") from error

    def _register_scans(self, args, files, output_dir, progress_cb, event_cb, cancel_event, run_id):
        """Register `surfaces` onto `reference` on the patches built for each, building the stale ones now."""
        scans = args.pop(SCAN_SETTINGS)
        for role in SCAN_ROLES:
            self._refuse_scan(role, files.get(role))
        other = files.get("also_move")
        if other and same_file_name(other, files["surfaces"]):
            raise ServerToolError(
                "The arch to register and the arch to move have the same file name: "
                "their results would overwrite each other. Rename one of them.")
        if not output_dir:
            raise ServerToolError("Choose the output folder of the registration.")
        logger.info("Registering on the patches of both arches (%s)", loggable(args))
        scratch = tempfile.mkdtemp(prefix="FlexReg_run_")
        try:
            keys = {role: self._source_key(files[role], scans[role]) for role in SCAN_ROLES}
            total = 1 + sum(
                0 if self.is_current(role, files[role], scans[role])
                else self._scan_steps(role, files[role], keys[role], scans[role], scratch)
                for role in SCAN_ROLES)
            run = _Run(scratch, progress_cb, event_cb, cancel_event, run_id, total)
            engine = self._engine_module(run)
            patched = {role: self._scan_patch(run, engine, role, files[role], keys[role], scans[role])
                       for role in SCAN_ROLES}
            arguments = {name: value for name, value in args.items() if name != "mode"}
            arguments.update(mode="Register", surfaces=patched["surfaces"],
                             reference=patched["reference"])
            if other:
                arguments["also_move"] = str(other)
            run.step("Computing in Slicer")
            return self._register(engine, run, arguments, output_dir)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

    def _register(self, engine, run, arguments, output_dir):
        """The tool's own run, and what it wrote as the result of this one."""
        before = _snapshot(output_dir) if os.path.isdir(output_dir) else {}
        try:
            engine.run(**arguments, output_dir=output_dir)
        except RunCancelled:
            raise
        except Exception as error:  # noqa: BLE001 -- shown to the user, as a tool error
            logger.error("FlexReg failed (%s)", type(error).__name__)
            # The tool's own refusals are written for the user: no class name around them.
            if type(error).__name__ == "ToolInputError":
                raise ServerToolError(str(error)) from error
            raise ServerToolError(f"FlexReg failed: {error}") from error
        after = _snapshot(output_dir)
        produced = sorted(path for path, state in after.items() if before.get(path) != state)
        result = ToolResult(kind="file", path=os.path.join(output_dir, "FlexReg_result"),
                            extracted=produced)
        # Said by the panel once the run is over: a value the form cannot hold.
        result.notes = list(run.notes)
        return result

    @staticmethod
    def _as_vtk(path, scratch, role):
        if os.path.splitext(path)[1].lower() != ".stl":
            return path
        return writable_copy(path, os.path.join(scratch, role + "_vtk"))

    @staticmethod
    def _needs(path, builds, is_mgl):
        """How many network steps an arch asks for, read off the file."""
        steps = 0
        if builds and not has_array(path, SEGMENTATION_ARRAY):
            steps += 1
        if builds and is_mgl and not has_patch(path, MGL_ARRAY_NAME):
            steps += 1
        return steps

    # ---- the steps before the tool ------------------------------------------

    def _prepared(self, run, source, key, role, is_mgl, height_up, height_down):
        """`source`, or a copy of it with what the patch needs: labels, and the band for the MGL.

        Returns `source` itself when it has what is needed, so nothing is
        copied for an arch that is ready.
        """
        path = source
        if not has_array(path, SEGMENTATION_ARRAY):
            path = self._labelled(run, source, key, role)
        refusal = refuse_wrong_arch(read_polydata(path), is_mgl)
        if refusal:
            raise ServerToolError(refusal)
        if is_mgl and not has_patch(path, MGL_ARRAY_NAME):
            path = self._with_band(run, path, key, role, height_up, height_down)
        return path

    def _labelled(self, run, source, key, role):
        """A copy of `source` carrying Universal_ID: from the session's cache, or Crown_Seg's."""
        folder = run.folder(role)
        kept = self.cache.labelled(key)
        if kept:
            return writable_copy(kept, folder)
        copy = writable_copy(source, folder)
        run.step(f"Segmenting the {role} arch (Crown_Seg)")
        produced = self._network(
            run, SEGMENTATION_TOOL,
            {"array_name": SEGMENTATION_ARRAY, "numbering": "Universal", "skip_segmented": False},
            "meshes", copy, run.folder(role + "_segmentation"), produced_surfaces,
            "Crown_Seg did not write a segmented scan, see the log for details.")
        try:
            add_point_array(produced, copy, SEGMENTATION_ARRAY)
        except ValueError as error:
            raise ServerToolError(f"The segmentation could not be added to the scan: {error}") from error
        self.cache.keep_labelled(key, copy)
        return copy

    def _with_band(self, run, labelled, key, role, height_up, height_down):
        """A copy of `labelled` carrying the Bottom_MGL band, from ALI_IOS's landmarks."""
        landmarks = self.cache.landmarks(key)
        if landmarks is None:
            run.step(f"Placing the mucogingival landmarks on the {role} arch (ALI_IOS)")
            produced = self._network(
                run, LANDMARK_TOOL,
                {"networks": ["Mucogingival"], "landmarks": list(MGL_ORDER)},
                "input", labelled, run.folder(role + "_landmarks"), produced_landmarks,
                "ALI_IOS did not produce any landmark file, see the log for details.")
            landmarks = read_landmarks(produced)
            self.cache.keep_landmarks(key, landmarks)
        if len(landmarks) < len(MGL_ORDER):
            missing = [name for name in MGL_ORDER if name not in landmarks]
            run.notes.append(
                f"ALI only placed {len(landmarks)} of the {len(MGL_ORDER)} mucogingival landmarks "
                f"on the {role} arch. Missing: {', '.join(missing)}. A landmark is only placed when "
                "its tooth has a label in the segmentation.")
        copy = (labelled if os.path.dirname(labelled).startswith(run.scratch)
                else writable_copy(labelled, run.folder(role)))
        try:
            add_mgl_patch(copy, landmarks, height_up, height_down)
        except ValueError as error:
            raise ServerToolError(f"The mucogingival band could not be built: {error}") from error
        return copy

    def _reference_patch(self, engine, reference, args, run):
        """The reference with a palate patch of the same settings, which the tool requires."""
        folder = run.folder("reference_patch")
        settings = {key: args[key] for key in PATCH_ARGUMENTS if key in args}
        try:
            engine.run(surfaces=reference, mode="Patch", patch=PATCH_PALATE, output_suffix="_patch",
                       output_dir=folder, **settings)
        except Exception as error:  # noqa: BLE001 -- shown to the user
            if type(error).__name__ == "ToolInputError":
                raise ServerToolError(f"The reference arch: {error}") from error
            raise ServerToolError(f"FlexReg failed on the reference arch: {error}") from error
        built = produced_surfaces(folder)
        if not built:
            raise ServerToolError("FlexReg did not write the patch of the reference arch.")
        return built[0]

    def _network(self, run, tool, arguments, file_argument, path, folder, collect, empty_message):
        """One tool of the extension on one file, through the REAL client; what `collect` finds.

        Here or on a server, as the client is set to: `files` are uploaded to a
        server (a local client reads them in place), and a result that comes
        back as an archive is unpacked into `folder`, so the caller finds the
        same files in both cases.
        """
        from SADTCoreLib import new_run_id, slicer_io

        run.check()
        sub = new_run_id()
        if run.run_id:
            self._subruns[run.run_id] = sub
        try:
            result = self._client().run(
                tool, args=arguments, files={file_argument: path}, output_dir=folder,
                progress_cb=run.progress_cb, run_id=sub, cancel_event=run.cancel_event)
        finally:
            self._subruns.pop(run.run_id, None)
        run.check()
        archive = getattr(result, "path", None)
        if (getattr(result, "extracted", None) is None and archive and os.path.isfile(archive)
                and slicer_io.is_extractable_archive(archive)):
            slicer_io.unzip_folder(archive, folder)
            os.remove(archive)
        found = collect(folder)
        if not found:
            raise ServerToolError(empty_message)
        return found[0]
