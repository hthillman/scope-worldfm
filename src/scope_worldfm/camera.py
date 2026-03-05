"""Camera pose management for WorldFM novel view synthesis.

Tracks camera position and orientation, accumulating controller input
across frames. Generates 4x4 camera-to-world (c2w) matrices and 3x3
intrinsic (K) matrices for the WorldFM renderer.

Coordinate convention (OpenCV / WorldFM):
    X = right, Y = down, Z = forward (into screen)
"""

from __future__ import annotations

import math

import numpy as np

from scope.core.pipelines.controller import CtrlInput


class CameraState:
    """Mutable camera state that persists across frames."""

    def __init__(self, image_size: int = 512) -> None:
        # Orientation (radians)
        self.yaw: float = 0.0
        self.pitch: float = 0.0

        # Position in world space
        self.pos_x: float = 0.0
        self.pos_y: float = 0.0
        self.pos_z: float = 0.0

        # Intrinsics (sensible defaults matching WorldFM demo)
        self.fx: float = 320.0
        self.fy: float = 320.0
        self.cx: float = image_size / 2.0
        self.cy: float = image_size / 2.0

    def reset(self) -> None:
        """Reset camera to origin."""
        self.yaw = 0.0
        self.pitch = 0.0
        self.pos_x = 0.0
        self.pos_y = 0.0
        self.pos_z = 0.0

    def update_from_controller(
        self,
        ctrl_input: CtrlInput,
        move_speed: float = 0.05,
        look_sensitivity: float = 0.003,
        vertical_speed: float = 0.05,
    ) -> None:
        """Apply controller input to update camera state.

        WASD: translate in camera-local frame
        Mouse: rotate (yaw/pitch)
        Space/Shift: move up/down
        """
        # Mouse rotation
        mouse_dx, mouse_dy = ctrl_input.mouse
        self.yaw -= mouse_dx * look_sensitivity
        self.pitch -= mouse_dy * look_sensitivity
        # Clamp pitch to avoid gimbal lock
        self.pitch = max(
            -math.pi / 2 + 0.01,
            min(math.pi / 2 - 0.01, self.pitch),
        )

        # Forward and right vectors from current yaw (XZ plane)
        fwd_x = math.sin(self.yaw)
        fwd_z = math.cos(self.yaw)
        right_x = math.cos(self.yaw)
        right_z = -math.sin(self.yaw)

        buttons = ctrl_input.button

        # WASD translation
        if "KeyW" in buttons:
            self.pos_x += fwd_x * move_speed
            self.pos_z += fwd_z * move_speed
        if "KeyS" in buttons:
            self.pos_x -= fwd_x * move_speed
            self.pos_z -= fwd_z * move_speed
        if "KeyA" in buttons:
            self.pos_x -= right_x * move_speed
            self.pos_z -= right_z * move_speed
        if "KeyD" in buttons:
            self.pos_x += right_x * move_speed
            self.pos_z += right_z * move_speed

        # Vertical movement (Y is down in OpenCV convention)
        if "Space" in buttons:
            self.pos_y -= vertical_speed
        if "ShiftLeft" in buttons or "ShiftRight" in buttons:
            self.pos_y += vertical_speed

    def get_c2w(
        self,
        yaw_offset_deg: float = 0.0,
        pitch_offset_deg: float = 0.0,
        distance_offset: float = 0.0,
    ) -> np.ndarray:
        """Compute 4x4 camera-to-world matrix.

        Combines accumulated controller state with slider offsets.
        """
        yaw = self.yaw + math.radians(yaw_offset_deg)
        pitch = self.pitch + math.radians(pitch_offset_deg)

        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)

        # Rotation: yaw around Y then pitch around X
        rotation = np.array(
            [
                [cy, sy * sp, sy * cp],
                [0, cp, -sp],
                [-sy, cy * sp, cy * cp],
            ],
            dtype=np.float64,
        )

        # Translation: position + distance offset along forward direction
        translation = np.array(
            [
                self.pos_x + distance_offset * math.sin(yaw),
                self.pos_y,
                self.pos_z + distance_offset * math.cos(yaw),
            ],
            dtype=np.float64,
        )

        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, :3] = rotation
        c2w[:3, 3] = translation
        return c2w

    def get_K(self) -> np.ndarray:
        """Get 3x3 camera intrinsic matrix."""
        return np.array(
            [
                [self.fx, 0, self.cx],
                [0, self.fy, self.cy],
                [0, 0, 1.0],
            ],
            dtype=np.float64,
        )
