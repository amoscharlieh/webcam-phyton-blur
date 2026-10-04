import math
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import webcam_blur as app


def point(x, y):
    return SimpleNamespace(x=x, y=y)


def blank_hand():
    return [point(0.5, 0.8) for _ in range(21)]


def as_hand(points):
    return SimpleNamespace(landmark=points)


def place_straight_finger(points, mcp, pip, dip, tip, origin, direction, length):
    dx, dy = direction
    norm = math.hypot(dx, dy) or 1.0
    ux, uy = dx / norm, dy / norm
    points[mcp] = point(origin[0], origin[1])
    points[pip] = point(origin[0] + ux * length * 0.34, origin[1] + uy * length * 0.34)
    points[dip] = point(origin[0] + ux * length * 0.67, origin[1] + uy * length * 0.67)
    points[tip] = point(origin[0] + ux * length, origin[1] + uy * length)


class GestureTests(unittest.TestCase):
    def test_hold_seconds_defaults_to_immediate_blur(self):
        with patch.object(sys, "argv", ["webcam_blur.py"]):
            args = app.parse_args()
        self.assertEqual(args.hold_seconds, 0.0)
        self.assertEqual(args.lost_grace, 0.0)

    def test_peace_sign_is_detected(self):
        points = blank_hand()
        points[app.WRIST] = point(0.50, 0.82)
        points[app.MIDDLE_MCP] = point(0.50, 0.52)

        place_straight_finger(
            points,
            app.INDEX_MCP,
            app.INDEX_PIP,
            app.INDEX_DIP,
            app.INDEX_TIP,
            (0.40, 0.52),
            (-0.45, -1.0),
            0.36,
        )
        place_straight_finger(
            points,
            app.MIDDLE_MCP,
            app.MIDDLE_PIP,
            app.MIDDLE_DIP,
            app.MIDDLE_TIP,
            (0.50, 0.52),
            (0.15, -1.0),
            0.38,
        )
        place_straight_finger(
            points,
            app.RING_MCP,
            app.RING_PIP,
            app.RING_DIP,
            app.RING_TIP,
            (0.60, 0.54),
            (0.2, 0.15),
            0.08,
        )
        points[app.RING_DIP] = point(0.66, 0.62)
        points[app.RING_TIP] = point(0.58, 0.70)
        place_straight_finger(
            points,
            app.PINKY_MCP,
            app.PINKY_PIP,
            app.PINKY_DIP,
            app.PINKY_TIP,
            (0.68, 0.58),
            (0.2, 0.2),
            0.07,
        )
        points[app.PINKY_DIP] = point(0.74, 0.66)
        points[app.PINKY_TIP] = point(0.66, 0.74)

        points[app.THUMB_CMC] = point(0.42, 0.74)
        points[app.THUMB_MCP] = point(0.40, 0.70)
        points[app.THUMB_IP] = point(0.44, 0.68)
        points[app.THUMB_TIP] = point(0.48, 0.64)

        self.assertTrue(app.is_peace_sign(as_hand(points)))

    def test_open_palm_is_not_a_peace_sign(self):
        points = blank_hand()
        points[app.WRIST] = point(0.50, 0.82)
        points[app.MIDDLE_MCP] = point(0.50, 0.52)
        for mcp, pip, dip, tip, origin, direction in (
            (app.INDEX_MCP, app.INDEX_PIP, app.INDEX_DIP, app.INDEX_TIP, (0.38, 0.52), (-0.2, -1)),
            (app.MIDDLE_MCP, app.MIDDLE_PIP, app.MIDDLE_DIP, app.MIDDLE_TIP, (0.50, 0.52), (0.0, -1)),
            (app.RING_MCP, app.RING_PIP, app.RING_DIP, app.RING_TIP, (0.60, 0.54), (0.15, -1)),
            (app.PINKY_MCP, app.PINKY_PIP, app.PINKY_DIP, app.PINKY_TIP, (0.70, 0.58), (0.25, -1)),
        ):
            place_straight_finger(points, mcp, pip, dip, tip, origin, direction, 0.34)

        points[app.THUMB_CMC] = point(0.36, 0.70)
        points[app.THUMB_MCP] = point(0.28, 0.62)
        points[app.THUMB_IP] = point(0.22, 0.54)
        points[app.THUMB_TIP] = point(0.16, 0.46)

        self.assertFalse(app.is_peace_sign(as_hand(points)))

    def test_flat_frame_detection(self):
        import numpy as np

        flat = np.zeros((8, 8, 3), dtype=np.uint8)
        varied = np.zeros((8, 8, 3), dtype=np.uint8)
        varied[0, 0] = (255, 255, 255)
        self.assertTrue(app.is_flat_camera_frame(flat, 3.0))
        self.assertFalse(app.is_flat_camera_frame(varied, 3.0))


if __name__ == "__main__":
    unittest.main()
