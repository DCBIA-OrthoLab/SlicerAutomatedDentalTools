"""Small rules about what a FlexReg run writes and what is said about it.

Plain Python, so it is tested without Slicer.
"""

import os

REPORT_NAME = "FlexReg_report.json"


def same_file_name(first, second):
    """Whether two scans would get the same result name: same stem, case and extension aside.

    The tool writes the registered scan and the moved opposing arch as
    <name><suffix> in one folder: two arches called alike would give one file.
    """
    def stem(path):
        return os.path.splitext(os.path.basename(str(path)))[0].lower()

    return stem(first) == stem(second)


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
