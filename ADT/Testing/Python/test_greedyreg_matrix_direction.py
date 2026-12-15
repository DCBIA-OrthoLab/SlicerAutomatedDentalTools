# Which way Greedy's matrices point, and which way GreedyReg's transform node does.
#
# Greedy's .mat maps a FIXED point to the MOVING point it is read from (RAS, mm):
# checked against the greedy binary, content moved 6 mm towards patient-left in
# the moving image comes back as a -6 mm RAS x translation. The transform node
# on the moving volume goes the other way. GreedyReg passed the node's matrix to
# Greedy as it was, and after an automatic run never put Greedy's result on the
# moving volume at all, so Export Registration Transform wrote the identity.
#
# Pinned here with a matrix built by hand, no greedy binary needed: the result
# carries a moving point back onto the fixed point it came from, and the start
# handed to Greedy is the inverse of the node's matrix.
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.normpath(os.path.join(_HERE, "..", "..", ".."))
for _path in (os.path.join(_ROOT, "ADT"), os.path.join(_ROOT, "GreedyReg")):
    if os.path.isdir(_path) and _path not in sys.path:
        sys.path.insert(0, _path)

import math  # noqa: E402

# greedy_matrix, not Logic: Logic imports slicer, and the CI runs these in plain Python.
from GreedyReg_Method.greedy_matrix import (  # noqa: E402
    greedy_init_from_transform_to_parent,
    transform_to_parent_from_greedy_matrix,
)


def greedy_matrix():
    """Fixed -> moving: 15 degrees about z, then (3, -4, -2) mm, as Greedy writes it."""
    a = math.radians(15)
    return [[math.cos(a), -math.sin(a), 0, 3.0],
            [math.sin(a), math.cos(a), 0, -4.0],
            [0, 0, 1, -2.0],
            [0, 0, 0, 1]]


def apply(rows, p):
    return [sum(rows[i][j] * v for j, v in enumerate(list(p) + [1])) for i in range(3)]


class GreedyMatrixDirectionTest(unittest.TestCase):

    def setUp(self):
        fd, self.path = tempfile.mkstemp(suffix=".mat")
        with os.fdopen(fd, "w") as f:
            for row in greedy_matrix():
                f.write(" ".join(str(v) for v in row) + "\n")

    def tearDown(self):
        os.remove(self.path)

    def test_result_puts_the_moving_point_back_on_the_fixed_one(self):
        to_parent = transform_to_parent_from_greedy_matrix(self.path)
        fixed_point = [10.0, -20.0, 30.0]
        moving_point = apply(greedy_matrix(), fixed_point)  # where Greedy reads it from
        placed = to_parent.MultiplyPoint(moving_point + [1])[:3]
        for a, b in zip(placed, fixed_point):
            self.assertAlmostEqual(a, b, places=9)

    def test_start_given_to_greedy_is_the_inverse_of_the_node(self):
        to_parent = transform_to_parent_from_greedy_matrix(self.path)
        init = greedy_init_from_transform_to_parent(to_parent)
        for i, row in enumerate(greedy_matrix()):
            for j, v in enumerate(row):
                self.assertAlmostEqual(init.GetElement(i, j), v, places=9)

    def test_a_file_that_is_not_4x4_is_refused(self):
        with open(self.path, "w") as f:
            f.write("1 0 0\n0 1 0\n")
        with self.assertRaises(ValueError):
            transform_to_parent_from_greedy_matrix(self.path)


if __name__ == "__main__":
    unittest.main()
