"""Camera controls, view/projection matrices, and journal rendering presets for MoleculeViewer."""

import math
from typing import Any, Dict, Tuple

import numpy as np
from PyQt6 import QtGui


class ViewerCameraMixin:
    """Mixin providing 3D camera navigation, projection/view matrices, and journal presets."""

    def fit_camera(self):
        """Fit camera zoom and pan to the current coordinates WITHOUT modifying self.coords."""
        if len(self.coords) == 0:
            self.pan_x = 0.0
            self.pan_y = 0.0
            self.zoom = 12.0
            return

        center = np.mean(self.coords, axis=0)
        max_dist = (
            np.max(np.linalg.norm(self.coords - center, axis=1)) if len(self.coords) > 0 else 5.0
        )
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.zoom = max(max_dist * 3.2, 5.0)

    def get_camera_state(self) -> Dict[str, Any]:
        """Return a JSON-serializable snapshot of the current camera orientation, pan, zoom, and projection."""
        q = self.rot_quat
        return {
            "rot_x": float(self.rot_x),
            "rot_y": float(self.rot_y),
            "rot_quat": [float(q.scalar()), float(q.x()), float(q.y()), float(q.z())],
            "pan_x": float(self.pan_x),
            "pan_y": float(self.pan_y),
            "zoom": float(self.zoom),
            "is_orthographic": bool(getattr(self, "is_orthographic", False)),
        }

    def set_camera_state(self, state: Dict[str, Any]) -> bool:
        """Restore camera orientation, pan, zoom, and projection from a saved snapshot."""
        if not isinstance(state, dict) or "rot_quat" not in state:
            return False
        q_vals = state.get("rot_quat")
        if not isinstance(q_vals, (list, tuple)) or len(q_vals) != 4:
            return False
        try:
            self.rot_x = float(state.get("rot_x", self.rot_x))
            self.rot_y = float(state.get("rot_y", self.rot_y))
            q = QtGui.QQuaternion(
                float(q_vals[0]), float(q_vals[1]), float(q_vals[2]), float(q_vals[3])
            )
            if not q.isNull():
                self.rot_quat = q.normalized()
            self.pan_x = float(state.get("pan_x", 0.0))
            self.pan_y = float(state.get("pan_y", 0.0))
            self.zoom = max(0.5, float(state.get("zoom", 15.0)))
            self.is_orthographic = bool(state.get("is_orthographic", False))
            self.update()
            return True
        except (TypeError, ValueError):
            return False

    def auto_center(self):
        """Reset camera pan and zoom to perfectly frame and center the molecule in the canvas."""
        self.fit_camera()
        self.update()

    def focus_on_selection(self):
        """Center the camera pan on the selected atoms, or fall back to auto_center()."""
        if self.coords is None or len(self.coords) == 0:
            return
        sel_raw = list(getattr(self, "multi_selected", None) or getattr(self, "selected_atoms", None) or [])
        if not sel_raw and getattr(self, "selected_atom_idx", -1) >= 0:
            sel_raw = [self.selected_atom_idx]
        sel = [i for i in sel_raw if 0 <= i < len(self.coords)]
        if not sel:
            self.auto_center()
            return
        mol_center = np.mean(self.coords, axis=0)
        sel_center = np.mean(self.coords[sel], axis=0)
        delta = sel_center - mol_center
        # Project world-space offset into view space using current rotation
        rot_mat = self.rot_quat.toRotationMatrix()
        vx = rot_mat[0, 0] * delta[0] + rot_mat[0, 1] * delta[1] + rot_mat[0, 2] * delta[2]
        vy = rot_mat[1, 0] * delta[0] + rot_mat[1, 1] * delta[1] + rot_mat[1, 2] * delta[2]
        self.pan_x = -float(vx)
        self.pan_y = -float(vy)
        self.update()

    def align_camera_standard(self):
        """
        Set camera orientation to standard viewing position:
        rot_x = -90.0, rot_y = 0.0, so the Z axis points vertically upwards on screen,
        the X axis points horizontally to the right on screen, and the Y axis points into the screen.
        The XZ plane (where standard-aligned molecules lie) is directly coplanar with the screen.
        """
        self.rot_x = -90.0
        self.rot_y = 0.0
        self.rot_quat = QtGui.QQuaternion.fromAxisAndAngle(1.0, 0.0, 0.0, -90.0)
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.update()

    def set_camera_plane_view(self, plane: str):
        """Snap camera orientation to view directly onto the XY, XZ, or YZ Cartesian plane or along Principal Inertial Axes."""
        p = plane.upper()
        if p == "XY":
            self.rot_x = 0.0
            self.rot_y = 0.0
            self.rot_quat = QtGui.QQuaternion()
        elif p == "XZ":
            self.rot_x = -90.0
            self.rot_y = 0.0
            self.rot_quat = QtGui.QQuaternion.fromAxisAndAngle(1.0, 0.0, 0.0, -90.0)
        elif p == "YZ":
            self.rot_x = 0.0
            self.rot_y = -90.0
            self.rot_quat = QtGui.QQuaternion.fromAxisAndAngle(0.0, 1.0, 0.0, -90.0)
        elif p in ("INERTIA", "INERTIAL", "AXES"):
            self.align_to_principal_axes()
            return
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.update()

    def flip_camera_180(self):
        """Flip the camera view 180 degrees horizontally (Chemcraft style) to view opposite face."""
        flip_q = QtGui.QQuaternion.fromAxisAndAngle(0.0, 1.0, 0.0, 180.0)
        self.rot_quat = flip_q * self.rot_quat
        self.update()

    def align_to_principal_axes(self):
        """Align camera view to look along the molecule's principal axes of inertia (Chemcraft/VMD style)."""
        if len(self.coords) < 2:
            return
        # Compute principal axes of inertia
        from .elements import get_mass

        masses = np.array([get_mass(s) for s in self.symbols], dtype=np.float64)
        c = self.coords - np.average(self.coords, axis=0, weights=masses)
        I = np.zeros((3, 3), dtype=np.float64)
        for i, m in enumerate(masses):
            x, y, z = c[i]
            I[0, 0] += m * (y * y + z * z)
            I[1, 1] += m * (x * x + z * z)
            I[2, 2] += m * (x * x + y * y)
            I[0, 1] -= m * x * y
            I[0, 2] -= m * x * z
            I[1, 2] -= m * y * z
        I[1, 0] = I[0, 1]
        I[2, 0] = I[0, 2]
        I[2, 1] = I[1, 2]
        evals, evecs = np.linalg.eigh(I)
        # evecs columns are principal axes. Ensure right-handed coordinate system:
        R = evecs.copy()
        if np.linalg.det(R) < 0:
            R[:, 2] *= -1.0
        # QQuaternion from orthonormal principal axes (X=axis 0, Y=axis 1, Z=axis 2)
        self.rot_quat = QtGui.QQuaternion.fromAxes(
            QtGui.QVector3D(float(R[0, 0]), float(R[1, 0]), float(R[2, 0])),
            QtGui.QVector3D(float(R[0, 1]), float(R[1, 1]), float(R[2, 1])),
            QtGui.QVector3D(float(R[0, 2]), float(R[1, 2]), float(R[2, 2])),
        )
        self.rot_x = 0.0
        self.rot_y = 0.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.update()

    def toggle_orthographic(self) -> bool:
        """Toggle between Perspective and Orthographic projection."""
        self.is_orthographic = not self.is_orthographic
        self.update()
        return self.is_orthographic

    def set_bg_color_mode(self, mode: str):
        """Set background color mode ('dark', 'white', or 'transparent') and request repaint."""
        self.bg_color_mode = "white" if mode.lower() == "white" else "dark"
        self.update()

    def apply_journal_preset(self, preset_name: str) -> str:
        """
        Apply publication-grade visual preset for journal figures and presentations.
        Supported presets:
          - 'jacs': JACS Pastel (white background, crisp publication outlines ON)
          - 'nature': Nature / Wiley Glossy (crisp white background, high-contrast specular Phong, outlines OFF)
          - 'angewandte': Angewandte Bold (white background, bold silhouette outlines ON)
          - 'monochrome': Monochrome Print (white background, crisp ink outlines, high contrast)
          - 'dark': Dark Presentation Mode (dark slate background, vibrant colors, outlines OFF)
        """
        p = preset_name.lower()
        if "jacs" in p:
            self.set_bg_color_mode("white")
            self.show_publication_outlines = True
            label = "JACS Pastel"
        elif "nature" in p:
            self.set_bg_color_mode("white")
            self.show_publication_outlines = False
            label = "Nature Glossy"
        elif "angewandte" in p:
            self.set_bg_color_mode("white")
            self.show_publication_outlines = True
            label = "Angewandte Bold"
        elif "mono" in p or "print" in p or "gray" in p:
            self.set_bg_color_mode("white")
            self.show_publication_outlines = True
            label = "Monochrome Print"
        else:  # "dark"
            self.set_bg_color_mode("dark")
            self.show_publication_outlines = False
            label = "Dark Presentation"
        self.update()
        return label

    def _get_projection_matrix(self) -> QtGui.QMatrix4x4:
        mat = QtGui.QMatrix4x4()
        aspect = self.width() / max(1, self.height())
        if getattr(self, "is_orthographic", False):
            # Orthographic box matched to current zoom level and aspect ratio
            # At 45 deg FOV, visible half-height at distance self.zoom is zoom * tan(22.5 deg) ~ zoom * 0.4142
            ortho_h = max(1.0, self.zoom * 0.4142)
            ortho_w = ortho_h * aspect
            mat.ortho(-ortho_w, ortho_w, -ortho_h, ortho_h, 0.1, 300.0)
        else:
            mat.perspective(45.0, aspect, 0.5, 300.0)
        return mat

    def _get_view_matrix(self) -> QtGui.QMatrix4x4:
        mat = QtGui.QMatrix4x4()
        mat.translate(self.pan_x, self.pan_y, -self.zoom)
        if hasattr(self, "rot_quat") and not self.rot_quat.isNull():
            mat.rotate(self.rot_quat)
        else:
            mat.rotate(self.rot_x, 1.0, 0.0, 0.0)
            mat.rotate(self.rot_y, 0.0, 1.0, 0.0)
        if len(self.coords) > 0:
            c = np.mean(self.coords, axis=0)
            mat.translate(-float(c[0]), -float(c[1]), -float(c[2]))
        return mat

    def _get_camera_axes(self) -> Tuple[np.ndarray, np.ndarray]:
        """Returns the world-space unit vectors for screen right and screen up."""
        if hasattr(self, "rot_quat") and not self.rot_quat.isNull():
            inv_q = self.rot_quat.inverted()
            rw = inv_q.rotatedVector(QtGui.QVector3D(1.0, 0.0, 0.0))
            uw = inv_q.rotatedVector(QtGui.QVector3D(0.0, 1.0, 0.0))
            right_w = np.array([rw.x(), rw.y(), rw.z()], dtype=np.float64)
            up_w = np.array([uw.x(), uw.y(), uw.z()], dtype=np.float64)
            r_norm = np.linalg.norm(right_w)
            u_norm = np.linalg.norm(up_w)
            if r_norm > 1e-6:
                right_w /= r_norm
            if u_norm > 1e-6:
                up_w /= u_norm
            return right_w, up_w

        rad_x = math.radians(self.rot_x)
        rad_y = math.radians(self.rot_y)
        # Rotation matrices Rx and Ry
        rx = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, math.cos(rad_x), -math.sin(rad_x)],
                [0.0, math.sin(rad_x), math.cos(rad_x)],
            ]
        )
        ry = np.array(
            [
                [math.cos(rad_y), 0.0, math.sin(rad_y)],
                [0.0, 1.0, 0.0],
                [-math.sin(rad_y), 0.0, math.cos(rad_y)],
            ]
        )
        # Camera rotation transpose maps camera directions back to world
        r_cam_to_world = (rx @ ry).T
        right_w = r_cam_to_world @ np.array([1.0, 0.0, 0.0])
        up_w = r_cam_to_world @ np.array([0.0, 1.0, 0.0])
        return right_w, up_w

    def screen_displacement_to_world(self, dx: float, dy: float) -> np.ndarray:
        """Convert a 2D screen mouse delta (dx, dy) into a normalized 3D world direction vector."""
        right_w, up_w = self._get_camera_axes()
        # In screen coords, positive dy is downwards, so -dy is upwards
        dir_w = dx * right_w - dy * up_w
        norm = np.linalg.norm(dir_w)
        if norm < 1e-6:
            return right_w
        return dir_w / norm
