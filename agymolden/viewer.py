"""Modern OpenGL 3D Molecule Viewport using PyQt6 QtOpenGLWidgets and modern shaders."""

import ctypes
import logging
import math
import os
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets
from PyQt6.QtOpenGLWidgets import QOpenGLWidget

from .aromatic import find_delocalized_bonds
from .elements import get_color, get_cov_radius, get_vdw_radius
from .viewer_camera import ViewerCameraMixin
from .viewer_interaction import ViewerInteractionMixin
from .viewer_meshes import (
    FRAGMENT_SHADER_SRC,
    IMPOSTOR_CYLINDER_FRAG,
    IMPOSTOR_CYLINDER_VERT,
    IMPOSTOR_SPHERE_FRAG,
    IMPOSTOR_SPHERE_VERT,
    SSAO_FRAGMENT_SHADER,
    SSAO_VERTEX_SHADER,
    SURFACE_FRAGMENT_SHADER,
    SURFACE_VERTEX_SHADER,
    VERTEX_SHADER_SRC,
    create_billboard_quad_mesh,
    create_cone_mesh,
    create_cylinder_mesh,
    create_fullscreen_quad_mesh,
    create_sphere_mesh,
)
from .viewer_overlays import ViewerOverlaysMixin

log = logging.getLogger(__name__)

_GL_LOADED = False
glViewport: Any = None

_GL_NAMES = (
    "GL_ALWAYS",
    "GL_ARRAY_BUFFER",
    "GL_BACK",
    "GL_BLEND",
    "GL_CLAMP_TO_EDGE",
    "GL_COLOR_ATTACHMENT0",
    "GL_COLOR_BUFFER_BIT",
    "GL_COMPILE_STATUS",
    "GL_CULL_FACE",
    "GL_DEPTH_ATTACHMENT",
    "GL_DEPTH_BUFFER_BIT",
    "GL_DEPTH_COMPONENT",
    "GL_DEPTH_COMPONENT24",
    "GL_DEPTH_TEST",
    "GL_DYNAMIC_DRAW",
    "GL_ELEMENT_ARRAY_BUFFER",
    "GL_FALSE",
    "GL_FILL",
    "GL_FLOAT",
    "GL_FRAGMENT_SHADER",
    "GL_FRAMEBUFFER",
    "GL_FRAMEBUFFER_BINDING",
    "GL_FRAMEBUFFER_COMPLETE",
    "GL_FRONT",
    "GL_FRONT_AND_BACK",
    "GL_LESS",
    "GL_LINE",
    "GL_LINEAR",
    "GL_LINK_STATUS",
    "GL_MULTISAMPLE",
    "GL_NEAREST",
    "GL_ONE",
    "GL_ONE_MINUS_SRC_ALPHA",
    "GL_RENDERER",
    "GL_RGBA",
    "GL_RGBA8",
    "GL_SCISSOR_TEST",
    "GL_SRC_ALPHA",
    "GL_STATIC_DRAW",
    "GL_STENCIL_TEST",
    "GL_TEXTURE0",
    "GL_TEXTURE1",
    "GL_TEXTURE_2D",
    "GL_TEXTURE_MAG_FILTER",
    "GL_TEXTURE_MIN_FILTER",
    "GL_TEXTURE_WRAP_S",
    "GL_TEXTURE_WRAP_T",
    "GL_TRIANGLES",
    "GL_TRUE",
    "GL_UNSIGNED_BYTE",
    "GL_UNSIGNED_INT",
    "GL_VERTEX_SHADER",
    "GL_ZERO",
    "glActiveTexture",
    "glAttachShader",
    "glBindBuffer",
    "glBindFramebuffer",
    "glBindTexture",
    "glBindVertexArray",
    "glBlendFunc",
    "glBlendFuncSeparate",
    "glBufferData",
    "glCheckFramebufferStatus",
    "glClear",
    "glClearColor",
    "glCompileShader",
    "glCreateProgram",
    "glCreateShader",
    "glCullFace",
    "glDeleteBuffers",
    "glDeleteFramebuffers",
    "glDeleteShader",
    "glDeleteTextures",
    "glDeleteVertexArrays",
    "glDepthFunc",
    "glDepthMask",
    "glDisable",
    "glDrawElements",
    "glDrawElementsInstanced",
    "glEnable",
    "glEnableVertexAttribArray",
    "glFramebufferTexture2D",
    "glGenBuffers",
    "glGenFramebuffers",
    "glGenTextures",
    "glGenVertexArrays",
    "glGetIntegerv",
    "glGetProgramInfoLog",
    "glGetProgramiv",
    "glGetShaderInfoLog",
    "glGetShaderiv",
    "glGetString",
    "glGetUniformLocation",
    "glLinkProgram",
    "glPolygonMode",
    "glShaderSource",
    "glTexImage2D",
    "glTexParameteri",
    "glUniform1f",
    "glUniform1i",
    "glUniform2f",
    "glUniform3f",
    "glUniformMatrix3fv",
    "glUniformMatrix4fv",
    "glUseProgram",
    "glVertexAttribDivisor",
    "glVertexAttribPointer",
    "glViewport",
)


def _ensure_gl() -> None:
    """Lazy-import OpenGL.GL symbols on first GL context initialization/paint."""
    global _GL_LOADED
    if _GL_LOADED:
        return
    import OpenGL.GL as _gl

    g = globals()
    for n in _GL_NAMES:
        g[n] = getattr(_gl, n)
    _GL_LOADED = True


def __getattr__(name: str) -> Any:
    if name in _GL_NAMES:
        _ensure_gl()
        g = globals()
        if name not in g:
            import OpenGL.GL as _gl

            g[name] = getattr(_gl, name)
        return g[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class MoleculeViewer(ViewerInteractionMixin, ViewerCameraMixin, ViewerOverlaysMixin, QOpenGLWidget):
    atom_clicked = QtCore.pyqtSignal(int, QtCore.Qt.MouseButton)  # atom_index, mouse_button
    atom_right_clicked = QtCore.pyqtSignal(int, QtCore.QPoint)  # atom_index, global_screen_pos
    bond_right_clicked = QtCore.pyqtSignal(
        int, int, QtCore.QPoint
    )  # atom1, atom2, global_screen_pos
    canvas_right_clicked = QtCore.pyqtSignal(QtCore.QPoint)  # global_screen_pos
    atom_right_clicked_delete = QtCore.pyqtSignal(int)  # atom_index to delete (legacy/direct)
    atom_picked_for_connectivity = QtCore.pyqtSignal(int)
    atom_picked_for_reorder = QtCore.pyqtSignal(int)
    atom_picked_for_partial_reorder = QtCore.pyqtSignal(
        int
    )  # clicked atom during 'b', 'a', or 'd' mode
    quick_add_atom_dragged = QtCore.pyqtSignal(
        int, float, float
    )  # anchor_atom_idx, screen_dx, screen_dy
    cross_bond_drawn = QtCore.pyqtSignal(
        int, int
    )  # (atom1_idx, atom2_idx) when dragging from atom1 and dropping on atom2
    atom_drag_started = QtCore.pyqtSignal(int)  # atom_idx when starting to drag an atom
    atom_moved_by_drag = QtCore.pyqtSignal(
        int, float, float, float
    )  # atom_idx, new_x, new_y, new_z
    atom_drag_finished = QtCore.pyqtSignal(int)  # atom_idx after drag completes
    region_rotation_finished = (
        QtCore.pyqtSignal()
    )  # emitted when rotating a selected region finishes
    atom_double_clicked = QtCore.pyqtSignal(int)  # atom_index double-clicked
    atom_middle_clicked = QtCore.pyqtSignal(int)  # atom_index middle-clicked
    bond_clicked = QtCore.pyqtSignal(int, int)  # (atom1_idx, atom2_idx) clicked
    bond_double_clicked = QtCore.pyqtSignal(int, int)  # (atom1_idx, atom2_idx) double-clicked
    bond_torsion_dragged = QtCore.pyqtSignal(int, int, float)  # (atom_u, atom_v, delta_deg)
    canvas_double_clicked = QtCore.pyqtSignal(
        QtCore.QPoint
    )  # screen pos where empty canvas was double-clicked
    canvas_dragged_or_clicked = QtCore.pyqtSignal(
        QtCore.QPoint, QtCore.QPoint, int
    )  # start_pos, end_pos, drag_distance
    surface_cleared = (
        QtCore.pyqtSignal()
    )  # emitted when user clicks the in-viewport Clear Surface pill
    measurement_updated = QtCore.pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAcceptDrops(True)
        self.setUpdateBehavior(QOpenGLWidget.UpdateBehavior.PartialUpdate)

        # Molecule Data
        self.symbols: List[str] = []
        self.coords: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self.bonds: List[Tuple[int, int]] = []
        self.bond_orders: Dict[Tuple[int, int], int] = {}
        self.strict_bonds: bool = False
        self._deloc_key = None
        self._deloc_cache: Dict = {}
        self.show_dipole: bool = False
        self.show_charges: bool = False
        self.show_hbonds: bool = False
        self.show_forces: bool = False
        self.nuclear_forces: Optional[np.ndarray] = (
            None  # shape: (n_atoms, 3) in Ha/Bohr or eV/Angstrom
        )
        self.force_scale: float = 2.5
        self.qtaim_critical_points: List[
            Any
        ] = []  # List of CriticalPoint objects from Multiwfn/QTAIM
        self.show_qtaim_cps: bool = False
        self.qtaim_bond_paths: List[Any] = []  # List of 3D gradient bond path trajectories
        self.show_qtaim_bond_paths: bool = False
        self.unit_cell: Optional[Any] = None  # UnitCell object (Periodic Boundary Conditions)
        self.show_unit_cell: bool = True
        self.show_ghost_atoms: bool = (
            False  # Translucent periodic boundary ghost atoms (VESTA / Mercury style)
        )
        self.transparent_bg: bool = False
        self.bg_color_mode: str = "white"  # "dark" or "white" (default: white)
        self.mouse_mode: str = "standard"  # "standard", "gaussview", or "chemcraft"
        self._charge_key = None
        self._charge_cache = (np.empty(0), np.zeros(3), 0.0)
        self.custom_charges: Optional[np.ndarray] = None
        self.is_orthographic: bool = (
            False  # False = Perspective, True = Orthographic (VMD/GaussView style)
        )
        # Rubber-band (Shift/Ctrl + drag on empty canvas) selection state
        self.band_active: bool = False
        self.band_additive: bool = False
        self.band_start: Optional[QtCore.QPoint] = None
        self.band_current: Optional[QtCore.QPoint] = None
        # Track whether selected region was rotated during current mouse drag
        self.region_rotated_in_drag: bool = False
        # When True, bonds are exactly user_bonds (no distance-based detection)
        self.strict_bonds: bool = False
        self.user_bonds: Optional[List[Tuple[int, int]]] = None

        # Selection & Picking
        self.selected_atom_idx: Optional[int] = None
        self.multi_selected: List[int] = []  # For distance / angle / dihedral measurement
        self.pinned_measurements: List[
            List[int]
        ] = []  # Pinned persistent measurements [[idx1, idx2], [idx1, idx2, idx3], ...] for publication figures
        self.frozen_atoms: set = (
            set()
        )  # Constrained / frozen atom indices (Chemcraft/GaussView style)
        self.show_publication_outlines: bool = (
            False  # IboView/QuteMol style silhouette outlines & hemisphere lighting
        )
        self.show_manipulator_gizmo: bool = (
            False  # 3D translation & rotation manipulator gizmo on selected atoms (off by default)
        )
        self.active_gizmo_axis: Optional[str] = None  # 'x', 'y', 'z' or None
        self.gizmo_hover_axis: Optional[str] = None
        self.gizmo_screen_rects: Dict[str, QtCore.QRect] = {}
        self.clear_surface_rect: Optional[QtCore.QRect] = None
        self.selected_bond: Optional[Tuple[int, int]] = (
            None  # Currently clicked bond (u, v) for bond order hotkeys (1, 2, 3)
        )
        # Highlight atoms involved in currently selected Z-matrix feature:
        # dict mapping atom_idx -> role ("target", "bond", "angle", "dihedral")
        self.highlighted_feature_atoms: Dict[int, str] = {}

        # Molden interactive connectivity picking state
        self.picking_active: bool = False
        self.picking_banner: str = ""
        self.picked_references: List[int] = []

        # Molden interactive reorder Z-matrix state (ZMEORD)
        self.reordering_active: bool = False
        self.reorder_list: List[int] = []

        # Interactive partial Z-matrix adjustment mode ('b' for bond, 'a' for angle, 'd' for dihedral)
        self.partial_reorder_mode: Optional[str] = None  # 'bond', 'angle', 'dihedral' or None
        self.partial_reorder_picks: List[int] = []
        self.partial_reorder_needed: int = 0
        self.partial_reorder_banner: str = ""

        # Left-Click Drag from atom state (Avogadro style create new atom + drag)
        self.atom_add_drag_active: bool = False
        self.atom_add_drag_anchor_idx: Optional[int] = None
        self.atom_add_drag_start_pos = QtCore.QPoint()
        self.atom_add_drag_current_pos = QtCore.QPoint()
        self.active_drag_label: str = ""

        # Ctrl + Left-Click Drag to translate/move existing atom or multi-selected atoms in 3D camera plane
        self.atom_move_drag_active: bool = False
        self.atom_move_drag_idx: Optional[int] = None
        self.atom_move_drag_indices: List[int] = []
        self.atom_move_drag_start_screen = QtCore.QPoint()
        self.atom_move_drag_start_coord = np.zeros(3, dtype=np.float64)
        self.atom_move_drag_start_coords: Dict[int, np.ndarray] = {}

        # Right-Click Press tracking for atom deletion vs view panning
        self.right_press_pos = QtCore.QPoint()
        self.right_press_atom_idx: Optional[int] = None
        self.right_dragged: bool = False

        # Active Element Brush (e.g. C, H, O, N, S, P, F, Cl)
        self.brush_element: str = "C"
        # Interaction Mode: "build" (click+drag atom sprouts bond/atom) vs "inspect" (click selects/measures, drag orbits camera)
        self.interaction_mode: str = "build"
        self._ctrl_press_atom: Optional[int] = None
        self._ctrl_press_was_selected: bool = False
        self._ctrl_drag_started_emitted: bool = False

        # Display Options
        self.show_labels: bool = True
        self.show_indices: bool = True
        self.show_measurements: bool = True
        self.show_bond_lengths: bool = False
        self.show_axis_triad: bool = True
        self.show_scale_bar: bool = False
        self.sphere_scale: float = 0.35
        self.cylinder_radius: float = 0.08
        self.style_mode: str = "Ball & Stick"  # Ball & Stick, Spacefill, Wireframe
        self.use_modern_shaders: bool = True
        self.use_depth_cueing: bool = True
        self.enable_impostors: bool = True
        self.auto_impostor_threshold: int = 2000
        self.enable_ssao: bool = True
        self.show_publication_outlines: bool = False
        self.steric_overlay: Optional[Dict[str, Any]] = None
        self.show_steric_overlay: bool = False
        self.symmetry_overlay: Optional[Any] = None
        self.show_symmetry_elements: bool = False

        # Camera state
        self.rot_x: float = 15.0
        self.rot_y: float = -20.0
        self.rot_quat: QtGui.QQuaternion = QtGui.QQuaternion.fromAxisAndAngle(
            1.0, 0.0, 0.0, 15.0
        ) * QtGui.QQuaternion.fromAxisAndAngle(0.0, 1.0, 0.0, -20.0)
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0
        self.zoom: float = 15.0

        # Mouse interaction
        self.last_mouse_pos = QtCore.QPoint()

        # OpenGL objects
        self.shader_program = 0
        self.sphere_vao = 0
        self.sphere_vbo = 0
        self.sphere_ebo = 0
        self.sphere_indices_count = 0
        self.sphere_inst_vbo = 0

        self.cyl_vao = 0
        self.cyl_vbo = 0
        self.cyl_ebo = 0
        self.cyl_indices_count = 0
        self.cyl_inst_vbo = 0

        self.cone_vao = 0
        self.cone_vbo = 0
        self.cone_ebo = 0
        self.cone_indices_count = 0

        # GL 3.3+ Billboard Impostor & SSAO FBO resources
        self.impostor_sphere_program = 0
        self.impostor_cyl_program = 0
        self.quad_vao = 0
        self.quad_vbo = 0
        self.quad_ebo = 0
        self.quad_indices_count = 6
        self.impostor_sphere_vao = 0
        self.impostor_cyl_vao = 0

        self.ssao_program = 0
        self.ssao_quad_vao = 0
        self.ssao_quad_vbo = 0
        self.ssao_quad_ebo = 0
        self._ssao_fbo = 0
        self._ssao_color_tex = 0
        self._ssao_depth_tex = 0
        self._ssao_fbo_size: Tuple[int, int] = (0, 0)
        self._ssao_fbo_supported: bool = True

        # Vibrational mode animation state
        self._active_isosurfaces: List[Any] = []
        self._retired_surface_gl_caches: List[Tuple[int, int, int, int]] = []
        self.vibrating: bool = False
        self.vib_mode_idx: Optional[int] = None
        self.vib_frequency: float = 0.0
        self.vib_displacements: Optional[np.ndarray] = None  # shape: (n_atoms, 3)
        self.vib_amplitude: float = 0.5
        self.vib_vector_scale: float = 1.0
        self.vib_show_vectors: bool = True
        self.vib_phase: float = 0.0

        # Animation timer (approx 50-60 FPS)
        self.vib_timer = QtCore.QTimer(self)
        self.vib_timer.setInterval(20)  # 20 ms
        self.vib_timer.timeout.connect(self._on_vib_timer_tick)

    def _on_vib_timer_tick(self):
        if self.vibrating:
            # Advance phase smoothly
            self.vib_phase = (self.vib_phase + 0.15) % (2.0 * math.pi)
            self.update()

    def set_vibration_mode(
        self,
        mode_idx: int,
        freq: float,
        displacements: np.ndarray,
        amplitude: Optional[float] = None,
    ):
        """Set the active vibrational mode displacements and frequency without necessarily animating."""
        self.vib_mode_idx = mode_idx
        self.vib_frequency = freq
        self.vib_displacements = np.array(displacements, dtype=np.float64)
        if amplitude is not None:
            self.vib_amplitude = amplitude
        self.update()

    def start_vibration(
        self, mode_idx: int, freq: float, displacements: np.ndarray, amplitude: float = 0.5
    ):
        """Start animated simulation of a vibrational normal mode."""
        self.vib_mode_idx = mode_idx
        self.vib_frequency = freq
        self.vib_displacements = np.array(displacements, dtype=np.float64)
        self.vib_amplitude = amplitude
        self.vibrating = True
        self.vib_phase = 0.0
        self.vib_timer.start()
        self.update()

    def stop_vibration(self, clear_mode: bool = False):
        """Stop vibrational simulation and return to equilibrium geometry."""
        self.vibrating = False
        self.vib_timer.stop()
        self.vib_phase = 0.0
        if clear_mode:
            self.vib_mode_idx = None
            self.vib_displacements = None
        self.update()

    def set_vibration_amplitude(self, amp: float):
        self.vib_amplitude = max(0.01, min(5.0, amp))
        self.update()

    def set_vibration_vector_scale(self, scale: float):
        self.vib_vector_scale = max(0.1, min(5.0, scale))
        self.update()

    def set_vibration_show_vectors(self, show: bool):
        self.vib_show_vectors = show
        self.update()

    @property
    def active_isosurfaces(self) -> List[Any]:
        return getattr(self, "_active_isosurfaces", [])

    @active_isosurfaces.setter
    def active_isosurfaces(self, value: List[Any]):
        new_list = list(value) if value else []
        new_ids = {id(m) for m in new_list}
        old_list = getattr(self, "_active_isosurfaces", [])
        retired = getattr(self, "_retired_surface_gl_caches", [])
        for old_m in old_list:
            if id(old_m) not in new_ids:
                gl_cache = getattr(old_m, "_gl_cache", None)
                if gl_cache is not None:
                    retired.append(gl_cache)
                    try:
                        old_m._gl_cache = None
                    except Exception as e:
                        log.debug("Failed to clear _gl_cache on surface: %s", e)
        self._retired_surface_gl_caches = retired
        self._active_isosurfaces = new_list

    def get_render_coords(self) -> np.ndarray:
        """Return instantaneous atom coordinates considering active vibrational mode displacement."""
        if (
            self.vibrating
            and self.vib_displacements is not None
            and len(self.vib_displacements) == len(self.coords)
        ):
            disp = math.sin(self.vib_phase) * self.vib_amplitude * self.vib_displacements
            return self.coords + disp
        return self.coords

    def _charges_and_dipole(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """Return (charges_in_e, dipole_vector_in_Debye, dipole_norm_in_Debye), cached."""
        n = len(self.symbols)
        if n == 0 or len(self.coords) != n:
            return np.zeros(0), np.zeros(3), 0.0

        # If user/file provided custom quantum charges (e.g. CHELPG / Mulliken from .out or .molden)
        if self.custom_charges is not None and len(self.custom_charges) == n:
            q = np.array(self.custom_charges, dtype=np.float64)
            center = np.mean(self.coords, axis=0)
            mu_vec = 4.8032047 * np.sum(q[:, None] * (self.coords - center), axis=0)
            mu_mag = float(np.linalg.norm(mu_vec))
            return (q, mu_vec, mu_mag)

        try:
            key = (
                tuple(self.symbols),
                tuple(sorted(self.bonds)),
                np.round(self.coords, 2).tobytes(),
            )
        except Exception:
            key = None
        if key is not None and key == self._charge_key:
            return self._charge_cache
        try:
            from .forcefield import compute_gasteiger_charges

            adj = {i: [] for i in range(n)}
            for u, w in self.bonds:
                if 0 <= u < n and 0 <= w < n:
                    adj[u].append(w)
                    adj[w].append(u)
            hyb = {}
            for i, s in enumerate(self.symbols):
                deg = len(adj[i])
                if s == "C":
                    hyb[i] = "sp" if deg <= 2 else ("sp2" if deg == 3 else "sp3")
                elif s in ("N", "B"):
                    hyb[i] = "sp2" if deg <= 2 else "sp3"
                elif s == "O":
                    hyb[i] = "sp2" if deg == 1 else "sp3"
                else:
                    hyb[i] = "sp3"
            q = compute_gasteiger_charges(self.symbols, self.bonds, hyb)
            # 1 e * Angstrom = 4.8032047 Debye (pointing from negative to positive charge center: sum q_i r_i)
            center = np.mean(self.coords, axis=0)
            mu_vec = 4.8032047 * np.sum(q[:, None] * (self.coords - center), axis=0)
            mu_mag = float(np.linalg.norm(mu_vec))
            res = (q, mu_vec, mu_mag)
        except Exception as e:
            log.debug(f"Failed to compute Gasteiger charges: {e}", exc_info=True)
            res = (np.zeros(n), np.zeros(3), 0.0)
        self._charge_key, self._charge_cache = key, res
        return res

    @staticmethod
    def _charge_to_rgb(q_val: float) -> Tuple[float, float, float]:
        """Map partial charge in [-0.45, +0.45] e to Red (delta-) -> White (0) -> Blue (delta+)."""
        t = max(-1.0, min(1.0, float(q_val) / 0.40))
        if t < 0.0:
            # Red (0.95, 0.22, 0.22) to White (0.94, 0.94, 0.96)
            a = -t
            return (0.94 + 0.01 * a, 0.94 * (1.0 - 0.76 * a), 0.96 * (1.0 - 0.77 * a))
        else:
            # White (0.94, 0.94, 0.96) to Blue (0.20, 0.48, 0.98)
            a = t
            return (0.94 * (1.0 - 0.78 * a), 0.94 * (1.0 - 0.49 * a), 0.96 + 0.02 * a)

    def _delocalized_bonds(self):
        """Delocalized (aromatic / resonance) bonds for the current structure, cached."""
        if len(self.symbols) > 2500:
            return {}
        try:
            key = (
                tuple(self.symbols),
                tuple(sorted(self.bonds)),
                tuple(sorted(self.bond_orders.items())),
                np.round(self.coords, 1).tobytes(),
            )
        except Exception:
            key = None
        if key is not None and key == getattr(self, "_deloc_key", None):
            return self._deloc_cache
        try:
            result = find_delocalized_bonds(self.symbols, self.coords, self.bonds, self.bond_orders)
        except Exception as e:
            log.debug(f"Failed to find delocalized bonds: {e}", exc_info=True)
            result = {}
        self._deloc_key, self._deloc_cache = key, result
        return result

    def _detect_hydrogen_bonds(self, coords: np.ndarray) -> List[Tuple[int, int, int]]:
        """
        Detect classic hydrogen bonds: D-H ... A
        where D and A are electronegative atoms (O, N, F, Cl, S),
        distance(H, A) is between 1.45 and 2.70 Angstroms,
        and angle(D-H...A) >= 110 degrees.
        Returns list of (idx_donor, idx_hydrogen, idx_acceptor).
        """
        hbonds = []
        n = len(self.symbols)
        if n < 3:
            return hbonds

        electronegative = {"O", "N", "F", "CL", "Cl", "S"}

        # Find covalent D-H bonds
        dh_pairs = []
        for u, v in self.bonds:
            if 0 <= u < n and 0 <= v < n:
                if self.symbols[u].upper() == "H" and self.symbols[v].upper() in electronegative:
                    dh_pairs.append((v, u))  # (D, H)
                elif self.symbols[v].upper() == "H" and self.symbols[u].upper() in electronegative:
                    dh_pairs.append((u, v))  # (D, H)

        for idx_d, idx_h in dh_pairs:
            ph = coords[idx_h]
            pd = coords[idx_d]
            v_dh = pd - ph
            len_dh = np.linalg.norm(v_dh)
            if len_dh < 1e-4:
                continue

            for idx_a, sym_a in enumerate(self.symbols):
                if idx_a == idx_d or idx_a == idx_h:
                    continue
                if sym_a.upper() not in electronegative:
                    continue

                pa = coords[idx_a]
                v_ha = pa - ph
                dist_ha = np.linalg.norm(v_ha)
                if 1.40 <= dist_ha <= 2.70:
                    # Angle D-H...A: angle between (pd - ph) and (pa - ph)
                    cos_angle = np.dot(v_dh, v_ha) / (len_dh * dist_ha)
                    angle_deg = math.degrees(math.acos(np.clip(cos_angle, -1.0, 1.0)))
                    if angle_deg >= 110.0:
                        hbonds.append((idx_d, idx_h, idx_a))

        return hbonds

    def _detect_non_covalent_interactions(
        self, coords: np.ndarray
    ) -> List[Tuple[str, np.ndarray, np.ndarray, float]]:
        """
        Detect non-covalent interactions (NCI):
        1. Halogen bonds: C-X ... Y (where X = Cl, Br, I; Y = O, N, S; angle C-X...Y >= 140°, dist 2.4 - 3.8 A)
        2. Pi-Pi stacking: Centroid to centroid of aromatic rings (dist 3.2 - 4.4 A, angle between normals <= 30° or >= 60° for T-shaped)
        Returns list of (type_str, start_pos, end_pos, distance).
        """
        ncis = []
        n = len(self.symbols)
        if n < 4 or len(coords) != n:
            return ncis

        # 1. Halogen Bonds (sigma-hole)
        halogens = {"CL", "Cl", "BR", "Br", "I"}
        acceptors = {"O", "N", "S"}
        carbon_halogens = []
        for u, v in self.bonds:
            if 0 <= u < n and 0 <= v < n:
                if self.symbols[u].upper() == "C" and self.symbols[v] in halogens:
                    carbon_halogens.append((u, v))
                elif self.symbols[v].upper() == "C" and self.symbols[u] in halogens:
                    carbon_halogens.append((v, u))

        for idx_c, idx_x in carbon_halogens:
            pc, px = coords[idx_c], coords[idx_x]
            v_cx = px - pc
            len_cx = np.linalg.norm(v_cx)
            if len_cx < 1e-4:
                continue
            for idx_y, sym_y in enumerate(self.symbols):
                if idx_y == idx_c or idx_y == idx_x:
                    continue
                if sym_y not in acceptors:
                    continue
                py = coords[idx_y]
                v_xy = py - px
                dist_xy = float(np.linalg.norm(v_xy))
                if 2.4 <= dist_xy <= 3.8:
                    cos_th = np.dot(v_cx, v_xy) / (len_cx * dist_xy)
                    ang_deg = math.degrees(math.acos(np.clip(cos_th, -1.0, 1.0)))
                    if ang_deg >= 135.0:
                        ncis.append(("Halogen Bond", px, py, dist_xy))

        # 2. Pi-Pi Ring Stacking
        try:
            from .ring_perception import RingPerception

            rp = RingPerception(self.symbols, coords, self.bonds)
            rings = rp.find_rings(max_size=6)
            aromatic_rings = [r for r in rings if len(r) in (5, 6)]
            if len(aromatic_rings) >= 2:
                centroids = []
                normals = []
                for ring in aromatic_rings:
                    pts = coords[list(ring)]
                    c_pt = np.mean(pts, axis=0)
                    # SVD normal
                    svd = np.linalg.svd(pts - c_pt)
                    norm_vec = svd[2][2]
                    centroids.append(c_pt)
                    normals.append(norm_vec / np.linalg.norm(norm_vec))

                for r1 in range(len(centroids)):
                    for r2 in range(r1 + 1, len(centroids)):
                        c1, c2 = centroids[r1], centroids[r2]
                        d_cent = float(np.linalg.norm(c1 - c2))
                        if 3.2 <= d_cent <= 4.4:
                            dot_n = abs(float(np.dot(normals[r1], normals[r2])))
                            ang_n = math.degrees(math.acos(np.clip(dot_n, -1.0, 1.0)))
                            if ang_n <= 32.0 or ang_n >= 60.0:  # Parallel or T-shaped
                                ncis.append(("π-π Stacking", c1, c2, d_cent))
        except Exception:
            logging.getLogger(__name__).debug("Ignored exception", exc_info=True)

        return ncis

    def _bond_order_name(self, u: int, v: int) -> str:
        key = (min(u, v), max(u, v))
        if key in self._delocalized_bonds():
            return "Aromatic / delocalized, 1.5"
        bo = self.bond_orders.get(key, 1)
        return {1: "Single", 2: "Double", 3: "Triple"}.get(bo, f"{bo}-fold")

    def set_molecule(
        self,
        symbols: List[str],
        coords: np.ndarray,
        user_bonds: Optional[List[Tuple[int, int]]] = None,
    ):
        self.stop_vibration(clear_mode=True)
        self.symbols = list(symbols)
        self.coords = np.array(coords, dtype=np.float64) if len(coords) > 0 else np.empty((0, 3))
        self.user_bonds = list(user_bonds) if user_bonds is not None else None
        n = len(self.symbols)
        # Clean up any stale selection indices that exceed the new molecule size
        if self.selected_atom_idx is not None and (
            self.selected_atom_idx < 0 or self.selected_atom_idx >= n
        ):
            self.selected_atom_idx = None
        self.multi_selected = [i for i in self.multi_selected if 0 <= i < n]
        if self.selected_bond is not None:
            bu, bv = self.selected_bond
            if bu < 0 or bu >= n or bv < 0 or bv >= n:
                self.selected_bond = None
        self.atom_move_drag_active = False
        self.atom_move_drag_idx = None
        self.atom_move_drag_indices = []
        self.atom_move_drag_start_coords = {}
        self.compute_bonds()
        self.fit_camera()
        self.update()

    def update_coords(self, coords: np.ndarray, user_bonds: Optional[List[Tuple[int, int]]] = None):
        """Update coordinates without resetting camera or view parameters."""
        self.coords = np.array(coords, dtype=np.float64) if len(coords) > 0 else np.empty((0, 3))
        if user_bonds is not None:
            self.user_bonds = list(user_bonds)
        n = len(self.coords)
        if self.selected_atom_idx is not None and (
            self.selected_atom_idx < 0 or self.selected_atom_idx >= n
        ):
            self.selected_atom_idx = None
        self.multi_selected = [i for i in self.multi_selected if 0 <= i < n]
        if self.selected_bond is not None:
            bu, bv = self.selected_bond
            if bu < 0 or bu >= n or bv < 0 or bv >= n:
                self.selected_bond = None
        self.compute_bonds()
        self.update()

    def _sanitize_bond_orders(self):
        """Remove out-of-range, non-existent, or chemically impossible (e.g. H=C) bond orders."""
        if not getattr(self, "bond_orders", None):
            return
        _MONOVALENT = {
            "H",
            "D",
            "T",
            "F",
            "Cl",
            "Br",
            "I",
            "Li",
            "Na",
            "K",
            "Rb",
            "Cs",
            "He",
            "Ne",
            "Ar",
            "Kr",
            "Xe",
        }
        n = len(self.symbols)
        bond_set = {(min(u, v), max(u, v)) for u, v in self.bonds}
        cleaned: Dict[Tuple[int, int], int] = {}
        for (u, v), order in list(self.bond_orders.items()):
            a, b = (u, v) if u <= v else (v, u)
            try:
                o_int = int(order)
            except Exception:
                continue
            if o_int <= 1 or a < 0 or b >= n or a == b:
                continue
            if (a, b) not in bond_set:
                continue
            if self.symbols[a] in _MONOVALENT or self.symbols[b] in _MONOVALENT:
                continue
            cleaned[(a, b)] = o_int
        self.bond_orders = cleaned

    def compute_bonds(self):
        """Auto detect covalent bonds based on pairwise covalent radii, strictly honoring user_bonds."""
        from .forcefield import detect_connectivity

        self.bonds = detect_connectivity(
            self.symbols,
            self.coords,
            user_bonds=self.user_bonds,
            strict=bool(getattr(self, "strict_bonds", False)),
        )
        self._sanitize_bond_orders()

    def initializeGL(self):
        _ensure_gl()
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_MULTISAMPLE)
        glEnable(GL_BLEND)
        glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE)
        glClearColor(0.12, 0.13, 0.16, 1.0)  # Modern dark slate background

        # Compile shaders
        self.shader_program = self._build_shader(VERTEX_SHADER_SRC, FRAGMENT_SHADER_SRC)
        self.surface_program = self._build_shader(SURFACE_VERTEX_SHADER, SURFACE_FRAGMENT_SHADER)

        # Adaptive LOD for software renderers and integrated GPUs (per-pixel Phong shading
        # keeps 24x32 spheres visually smooth while cutting vertex load 4x vs 48x64)
        try:
            raw_renderer = glGetString(GL_RENDERER)
            renderer_str = (
                raw_renderer.decode("utf-8", errors="ignore")
                if isinstance(raw_renderer, bytes)
                else str(raw_renderer or "")
            )
        except Exception:
            renderer_str = ""
        self.gl_renderer_name = renderer_str
        is_software_gl = any(
            k in renderer_str.lower()
            for k in ("llvmpipe", "swiftshader", "gdi generic", "softpipe")
        )
        self.is_software_gl = is_software_gl
        if renderer_str:
            logging.getLogger("agymolden").info(
                "OpenGL renderer: %s (software=%s)", renderer_str, is_software_gl
            )
        sphere_stacks, sphere_sectors = (16, 24) if is_software_gl else (24, 32)
        cyl_sectors = 16 if is_software_gl else 24

        # Build sphere geometry
        s_verts, s_inds = create_sphere_mesh(stacks=sphere_stacks, sectors=sphere_sectors)
        self.sphere_indices_count = len(s_inds)

        self.sphere_vao = glGenVertexArrays(1)
        glBindVertexArray(self.sphere_vao)

        self.sphere_vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self.sphere_vbo)
        glBufferData(GL_ARRAY_BUFFER, s_verts.nbytes, s_verts, GL_STATIC_DRAW)

        self.sphere_ebo = glGenBuffers(1)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.sphere_ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, s_inds.nbytes, s_inds, GL_STATIC_DRAW)

        # Pos
        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * 4, ctypes.c_void_p(0))
        # Normals equal positions for unit sphere
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 3 * 4, ctypes.c_void_p(0))

        # Dynamic instance buffer for fast batch rendering of spheres
        self.sphere_inst_vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self.sphere_inst_vbo)
        glBufferData(GL_ARRAY_BUFFER, 256, None, GL_DYNAMIC_DRAW)
        # 8 floats per instance: pos(3), radius(1), color(3), hl_flag(1) = 32 bytes
        inst_stride = 8 * 4
        # Attribute 2: instance_pos (vec3)
        glEnableVertexAttribArray(2)
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, inst_stride, ctypes.c_void_p(0))
        glVertexAttribDivisor(2, 1)
        # Attribute 3: instance_radius (float)
        glEnableVertexAttribArray(3)
        glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, inst_stride, ctypes.c_void_p(3 * 4))
        glVertexAttribDivisor(3, 1)
        # Attribute 4: instance_color (vec3)
        glEnableVertexAttribArray(4)
        glVertexAttribPointer(4, 3, GL_FLOAT, GL_FALSE, inst_stride, ctypes.c_void_p(4 * 4))
        glVertexAttribDivisor(4, 1)
        # Attribute 5: instance_hl (float)
        glEnableVertexAttribArray(5)
        glVertexAttribPointer(5, 1, GL_FLOAT, GL_FALSE, inst_stride, ctypes.c_void_p(7 * 4))
        glVertexAttribDivisor(5, 1)

        # Build cylinder geometry
        c_verts, c_inds = create_cylinder_mesh(sectors=cyl_sectors)
        self.cyl_indices_count = len(c_inds)

        self.cyl_vao = glGenVertexArrays(1)
        glBindVertexArray(self.cyl_vao)

        self.cyl_vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self.cyl_vbo)
        glBufferData(GL_ARRAY_BUFFER, c_verts.nbytes, c_verts, GL_STATIC_DRAW)

        self.cyl_ebo = glGenBuffers(1)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.cyl_ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, c_inds.nbytes, c_inds, GL_STATIC_DRAW)

        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * 4, ctypes.c_void_p(0))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * 4, ctypes.c_void_p(3 * 4))

        # Dynamic instance buffer for fast batch rendering of bond cylinders
        self.cyl_inst_vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self.cyl_inst_vbo)
        glBufferData(GL_ARRAY_BUFFER, 512, None, GL_DYNAMIC_DRAW)
        # 11 floats per cylinder instance: start_pos(3), radius(1), color(3), hl(1), end_pos(3) = 44 bytes
        cyl_inst_stride = 11 * 4
        glEnableVertexAttribArray(2)
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, cyl_inst_stride, ctypes.c_void_p(0))
        glVertexAttribDivisor(2, 1)
        glEnableVertexAttribArray(3)
        glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, cyl_inst_stride, ctypes.c_void_p(3 * 4))
        glVertexAttribDivisor(3, 1)
        glEnableVertexAttribArray(4)
        glVertexAttribPointer(4, 3, GL_FLOAT, GL_FALSE, cyl_inst_stride, ctypes.c_void_p(4 * 4))
        glVertexAttribDivisor(4, 1)
        glEnableVertexAttribArray(5)
        glVertexAttribPointer(5, 1, GL_FLOAT, GL_FALSE, cyl_inst_stride, ctypes.c_void_p(7 * 4))
        glVertexAttribDivisor(5, 1)
        glEnableVertexAttribArray(6)
        glVertexAttribPointer(6, 3, GL_FLOAT, GL_FALSE, cyl_inst_stride, ctypes.c_void_p(8 * 4))
        glVertexAttribDivisor(6, 1)

        glBindVertexArray(0)

        # Build cone geometry for vector arrowheads
        cone_verts, cone_inds = create_cone_mesh(sectors=16)
        self.cone_indices_count = len(cone_inds)

        self.cone_vao = glGenVertexArrays(1)
        glBindVertexArray(self.cone_vao)

        self.cone_vbo = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, self.cone_vbo)
        glBufferData(GL_ARRAY_BUFFER, cone_verts.nbytes, cone_verts, GL_STATIC_DRAW)

        self.cone_ebo = glGenBuffers(1)
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.cone_ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, cone_inds.nbytes, cone_inds, GL_STATIC_DRAW)

        glEnableVertexAttribArray(0)
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 6 * 4, ctypes.c_void_p(0))
        glEnableVertexAttribArray(1)
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 6 * 4, ctypes.c_void_p(3 * 4))

        glBindVertexArray(0)
        self._uniform_locs: Dict[str, int] = {}

        # GL 3.3+ Billboard Impostor Sphere & Cylinder VAOs + Shaders (for 10,000+ atom performance)
        try:
            self.impostor_sphere_program = self._build_shader(
                IMPOSTOR_SPHERE_VERT, IMPOSTOR_SPHERE_FRAG
            )
            self.impostor_cyl_program = self._build_shader(
                IMPOSTOR_CYLINDER_VERT, IMPOSTOR_CYLINDER_FRAG
            )
            q_verts, q_inds = create_billboard_quad_mesh()
            self.quad_indices_count = len(q_inds)
            self.quad_vbo = glGenBuffers(1)
            glBindBuffer(GL_ARRAY_BUFFER, self.quad_vbo)
            glBufferData(GL_ARRAY_BUFFER, q_verts.nbytes, q_verts, GL_STATIC_DRAW)
            self.quad_ebo = glGenBuffers(1)
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.quad_ebo)
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, q_inds.nbytes, q_inds, GL_STATIC_DRAW)

            # Impostor sphere VAO (shares sphere_inst_vbo)
            self.impostor_sphere_vao = glGenVertexArrays(1)
            glBindVertexArray(self.impostor_sphere_vao)
            glBindBuffer(GL_ARRAY_BUFFER, self.quad_vbo)
            glEnableVertexAttribArray(0)
            glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * 4, ctypes.c_void_p(0))
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.quad_ebo)
            glBindBuffer(GL_ARRAY_BUFFER, self.sphere_inst_vbo)
            inst_stride = 8 * 4
            glEnableVertexAttribArray(2)
            glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, inst_stride, ctypes.c_void_p(0))
            glVertexAttribDivisor(2, 1)
            glEnableVertexAttribArray(3)
            glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, inst_stride, ctypes.c_void_p(3 * 4))
            glVertexAttribDivisor(3, 1)
            glEnableVertexAttribArray(4)
            glVertexAttribPointer(4, 3, GL_FLOAT, GL_FALSE, inst_stride, ctypes.c_void_p(4 * 4))
            glVertexAttribDivisor(4, 1)
            glEnableVertexAttribArray(5)
            glVertexAttribPointer(5, 1, GL_FLOAT, GL_FALSE, inst_stride, ctypes.c_void_p(7 * 4))
            glVertexAttribDivisor(5, 1)

            # Impostor cylinder VAO (shares cyl_inst_vbo)
            self.impostor_cyl_vao = glGenVertexArrays(1)
            glBindVertexArray(self.impostor_cyl_vao)
            glBindBuffer(GL_ARRAY_BUFFER, self.quad_vbo)
            glEnableVertexAttribArray(0)
            glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3 * 4, ctypes.c_void_p(0))
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.quad_ebo)
            glBindBuffer(GL_ARRAY_BUFFER, self.cyl_inst_vbo)
            cyl_inst_stride = 11 * 4
            glEnableVertexAttribArray(2)
            glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, cyl_inst_stride, ctypes.c_void_p(0))
            glVertexAttribDivisor(2, 1)
            glEnableVertexAttribArray(3)
            glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, cyl_inst_stride, ctypes.c_void_p(3 * 4))
            glVertexAttribDivisor(3, 1)
            glEnableVertexAttribArray(4)
            glVertexAttribPointer(4, 3, GL_FLOAT, GL_FALSE, cyl_inst_stride, ctypes.c_void_p(4 * 4))
            glVertexAttribDivisor(4, 1)
            glEnableVertexAttribArray(5)
            glVertexAttribPointer(5, 1, GL_FLOAT, GL_FALSE, cyl_inst_stride, ctypes.c_void_p(7 * 4))
            glVertexAttribDivisor(5, 1)
            glEnableVertexAttribArray(6)
            glVertexAttribPointer(6, 3, GL_FLOAT, GL_FALSE, cyl_inst_stride, ctypes.c_void_p(8 * 4))
            glVertexAttribDivisor(6, 1)
            self.quad_vao = self.impostor_sphere_vao
            glBindVertexArray(0)
        except Exception as e:
            log.debug("GL 3.3+ impostor setup skipped (fallback to tessellated meshes): %s", e)
            self.impostor_sphere_program = 0
            self.impostor_cyl_program = 0
            self.quad_vao = 0

        # SSAO / Depth-Fog post-pass shader & fullscreen quad
        try:
            self.ssao_program = self._build_shader(SSAO_VERTEX_SHADER, SSAO_FRAGMENT_SHADER)
            fs_verts, fs_inds = create_fullscreen_quad_mesh()
            self.ssao_quad_vao = glGenVertexArrays(1)
            glBindVertexArray(self.ssao_quad_vao)
            self.ssao_quad_vbo = glGenBuffers(1)
            glBindBuffer(GL_ARRAY_BUFFER, self.ssao_quad_vbo)
            glBufferData(GL_ARRAY_BUFFER, fs_verts.nbytes, fs_verts, GL_STATIC_DRAW)
            self.ssao_quad_ebo = glGenBuffers(1)
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, self.ssao_quad_ebo)
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, fs_inds.nbytes, fs_inds, GL_STATIC_DRAW)
            glEnableVertexAttribArray(0)
            glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * 4, ctypes.c_void_p(0))
            glBindVertexArray(0)
        except Exception as e:
            log.debug("SSAO post-pass setup skipped (fallback to direct rendering): %s", e)
            self.ssao_program = 0
            self._ssao_fbo_supported = False

    def _uloc(self, name: str) -> int:
        """Return cached GL uniform location for ``self.shader_program``."""
        locs = getattr(self, "_uniform_locs", None)
        if locs is None:
            locs = {}
            self._uniform_locs = locs
        loc = locs.get(name)
        if loc is None:
            loc = glGetUniformLocation(self.shader_program, name)
            locs[name] = loc
        return loc

    def _get_cached_sphere_props(self, is_white_bg: bool):
        """Cache per-atom sphere radii and base RGB colors keyed by symbols and display style."""
        key = (
            tuple(self.symbols),
            self.style_mode,
            float(self.sphere_scale),
            float(self.cylinder_radius),
            bool(is_white_bg),
        )
        if getattr(self, "_cached_sphere_key", None) != key:
            n = len(self.symbols)
            radii = np.empty(n, dtype=np.float32)
            colors = np.empty((n, 3), dtype=np.float32)
            bg_mode = "white" if is_white_bg else "dark"
            style = self.style_mode
            if style == "Spacefill":
                for i, sym in enumerate(self.symbols):
                    radii[i] = get_vdw_radius(sym) * 0.75
                    colors[i] = get_color(sym, bg_mode=bg_mode)
            elif style == "Licorice / Tube":
                r_tube = float(self.cylinder_radius) * 1.05
                radii.fill(r_tube)
                for i, sym in enumerate(self.symbols):
                    colors[i] = get_color(sym, bg_mode=bg_mode)
            elif style == "Wireframe":
                radii.fill(0.05)
                for i, sym in enumerate(self.symbols):
                    colors[i] = get_color(sym, bg_mode=bg_mode)
            else:
                s_scale = float(self.sphere_scale)
                for i, sym in enumerate(self.symbols):
                    radii[i] = max(0.2, get_cov_radius(sym) * s_scale)
                    colors[i] = get_color(sym, bg_mode=bg_mode)
            self._cached_sphere_key = key
            self._cached_sphere_props = (radii, colors)
        return self._cached_sphere_props

    @property
    def depth_cue(self) -> bool:
        return bool(getattr(self, "use_depth_cueing", True))

    @depth_cue.setter
    def depth_cue(self, value: bool) -> None:
        self.use_depth_cueing = bool(value)

    def should_use_impostors(self, require_gl: bool = False) -> bool:
        """Return True when GL 3.3+ raycast billboard impostors should render spheres & bonds."""
        n_atoms = len(self.symbols)
        if require_gl:
            has_shaders = bool(
                getattr(self, "impostor_sphere_program", 0)
                and getattr(self, "impostor_sphere_vao", 0)
            )
            if not has_shaders:
                return False
        if n_atoms >= int(getattr(self, "auto_impostor_threshold", 2000)):
            return True
        return bool(
            getattr(self, "enable_impostors", True) and getattr(self, "use_modern_shaders", True)
        )

    def set_steric_overlay(
        self, overlay_data: Optional[Dict[str, Any]], show: Optional[bool] = None
    ) -> None:
        """Set or clear 3D SEQCROW/SambVca steric overlay data (sphere, quadrants, cone)."""
        self.steric_overlay = dict(overlay_data) if overlay_data is not None else None
        if show is not None:
            self.show_steric_overlay = bool(show)
        else:
            self.show_steric_overlay = overlay_data is not None
        self.update()

    def set_symmetry_overlay(
        self, sym_data: Optional[Any], show: Optional[bool] = None
    ) -> None:
        """Set or clear 3D symmetry elements overlay (C_n axes, sigma planes, inversion center)."""
        if sym_data is not None and not isinstance(sym_data, dict):
            from .symmetry import extract_symmetry_elements_3d

            sym_data = extract_symmetry_elements_3d(
                self.symbols, self.get_render_coords(), sym_res=sym_data
            )
        self.symmetry_overlay = sym_data
        if show is not None:
            self.show_symmetry_elements = bool(show)
        elif sym_data is None:
            self.show_symmetry_elements = False
        self.update()

    def _compute_atom_ao(self, coords: np.ndarray, radii: np.ndarray) -> np.ndarray:
        """Compute cached per-atom cavity ambient occlusion factor in [0.58, 1.0]."""
        n = len(coords)
        if n <= 1 or n > 1500:
            return np.ones(n, dtype=np.float32)
        key = (n, float(coords[0, 0]), float(coords[-1, -1]), float(radii[0]))
        if (
            getattr(self, "_ao_cache_key", None) == key
            and getattr(self, "_ao_cache_val", None) is not None
        ):
            return self._ao_cache_val
        diff = coords[:, None, :] - coords[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        np.fill_diagonal(dist2, np.inf)
        mask = dist2 < (4.5 * 4.5)
        r2 = (radii[None, :] ** 2) * mask
        occ = np.sum(r2 / np.maximum(dist2, 0.5), axis=1)
        ao = np.clip(1.0 - 0.55 * occ, 0.58, 1.0).astype(np.float32)
        self._ao_cache_key = key
        self._ao_cache_val = ao
        return ao

    def _build_sphere_instance_data(
        self,
        render_coords: np.ndarray,
        charges_arr: Optional[np.ndarray],
        is_white_bg: bool,
        clean_export: bool,
    ) -> np.ndarray:
        """Pack (N, 8) float32 sphere instance buffer [x, y, z, radius, r, g, b, highlight]."""
        n_atoms = len(self.symbols)
        inst_data = np.empty((n_atoms, 8), dtype=np.float32)
        radii, base_colors = self._get_cached_sphere_props(is_white_bg)
        inst_data[:, 0:3] = render_coords
        inst_data[:, 3] = radii
        if charges_arr is not None and len(charges_arr) >= n_atoms:
            for i in range(n_atoms):
                inst_data[i, 4:7] = self._charge_to_rgb(charges_arr[i])
        else:
            inst_data[:, 4:7] = base_colors
        if getattr(self, "use_depth_cueing", True) and n_atoms > 1:
            ao = self._compute_atom_ao(render_coords, radii)
            inst_data[:, 4:7] *= ao[:, None]

        inst_data[:, 7] = 0.0
        if not clean_export:
            for i in self.multi_selected:
                if 0 <= i < n_atoms:
                    inst_data[i, 7] = 2.0
            sel_idx = self.selected_atom_idx
            if sel_idx is not None and 0 <= sel_idx < n_atoms:
                inst_data[sel_idx, 7] = 1.0
            for i in self.picked_references:
                if 0 <= i < n_atoms:
                    inst_data[i, 7] = 3.0
            role_map = {"target": 4.0, "bond": 5.0, "angle": 6.0, "dihedral": 7.0}
            for i, role in self.highlighted_feature_atoms.items():
                if 0 <= i < n_atoms and role in role_map:
                    inst_data[i, 7] = role_map[role]
        return inst_data

    def _build_ghost_instance_data(
        self,
        render_coords: np.ndarray,
        face_shifts: List[np.ndarray],
        is_white_bg: bool,
    ) -> np.ndarray:
        """Pack vectorized (26*N, 8) float32 PBC ghost atom instance buffer."""
        n_atoms = len(self.symbols)
        if n_atoms == 0 or not face_shifts:
            return np.empty((0, 8), dtype=np.float32)
        shifts = np.asarray(face_shifts, dtype=np.float32)
        n_shifts = len(shifts)
        coords_f32 = np.asarray(render_coords, dtype=np.float32)
        ghost_pos = (coords_f32[None, :, :] + shifts[:, None, :]).reshape(-1, 3)

        bg_mode = "white" if is_white_bg else "dark"
        s_scale = float(self.sphere_scale)
        g_rad = np.array(
            [max(0.18, get_cov_radius(sym) * s_scale * 0.85) for sym in self.symbols],
            dtype=np.float32,
        )
        g_col = (
            np.array([get_color(sym, bg_mode=bg_mode) for sym in self.symbols], dtype=np.float32)
            * 0.75
            + 0.25
        )

        ghost_arr = np.empty((n_shifts * n_atoms, 8), dtype=np.float32)
        ghost_arr[:, 0:3] = ghost_pos
        ghost_arr[:, 3] = np.tile(g_rad, n_shifts)
        ghost_arr[:, 4:7] = np.tile(g_col, (n_shifts, 1))
        ghost_arr[:, 7] = 0.0
        return ghost_arr

    def _get_cached_topo(self, n_rc: int):
        """Return cached (delocalized_bonds, adj_graph), recomputing only when topology changes."""
        bo_items = tuple(sorted(getattr(self, "bond_orders", {}).items()))
        key = (n_rc, tuple(self.bonds), bo_items)
        if getattr(self, "_cached_topo_key", None) != key:
            deloc = self._delocalized_bonds()
            adj_graph: Dict[int, List[int]] = {}
            for u, w in self.bonds:
                if 0 <= u < n_rc and 0 <= w < n_rc:
                    adj_graph.setdefault(u, []).append(w)
                    adj_graph.setdefault(w, []).append(u)
            self._cached_topo_key = key
            self._cached_topo_val = (deloc, adj_graph)
        return self._cached_topo_val

    def _build_shader(self, v_src: str, f_src: str) -> int:
        def compile(src, s_type):
            shader = glCreateShader(s_type)
            glShaderSource(shader, src)
            glCompileShader(shader)
            status = glGetShaderiv(shader, GL_COMPILE_STATUS)
            if not status:
                err = glGetShaderInfoLog(shader).decode("utf-8", errors="ignore")
                raise RuntimeError(f"Shader compilation failed: {err}")
            return shader

        vs = compile(v_src, GL_VERTEX_SHADER)
        fs = compile(f_src, GL_FRAGMENT_SHADER)
        prog = glCreateProgram()
        glAttachShader(prog, vs)
        glAttachShader(prog, fs)
        glLinkProgram(prog)
        status = glGetProgramiv(prog, GL_LINK_STATUS)
        if not status:
            err = glGetProgramInfoLog(prog).decode("utf-8", errors="ignore")
            raise RuntimeError(f"Shader link failed: {err}")
        glDeleteShader(vs)
        glDeleteShader(fs)
        return prog

    def _build_bond_instance_data(
        self, render_coords: np.ndarray, is_white_bg: bool
    ) -> np.ndarray:
        """Pack (M, 11) float32 cylinder instance buffer [p1.xyz, rad, col.rgb, hl, p2.xyz]."""
        n_rc = len(render_coords)
        if not self.bonds or n_rc == 0:
            return np.empty((0, 11), dtype=np.float32)

        def _bond_contrast(c):
            lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
            if is_white_bg and lum < 0.42:
                return (min(1.0, c[0] + 0.16), min(1.0, c[1] + 0.16), min(1.0, c[2] + 0.16))
            if is_white_bg:
                if lum > 0.80:
                    return (min(c[0], 0.74), min(c[1], 0.76), min(c[2], 0.79))
            else:
                if lum < 0.60 and max(c) - min(c) < 0.12:
                    return (
                        min(1.0, c[0] + 0.12),
                        min(1.0, c[1] + 0.12),
                        min(1.0, c[2] + 0.12),
                    )
            return c

        bg_mode = "white" if is_white_bg else "dark"
        # Fast vectorized path for very large structures (>= 2,000 atoms) with single bonds
        if n_rc >= 2000 and not getattr(self, "bond_orders", None):
            bond_arr = np.asarray(self.bonds, dtype=np.int64)
            valid = (
                (bond_arr[:, 0] >= 0)
                & (bond_arr[:, 0] < n_rc)
                & (bond_arr[:, 1] >= 0)
                & (bond_arr[:, 1] < n_rc)
            )
            bond_arr = bond_arr[valid]
            if len(bond_arr) == 0:
                return np.empty((0, 11), dtype=np.float32)
            p1s = render_coords[bond_arr[:, 0]].astype(np.float32)
            p2s = render_coords[bond_arr[:, 1]].astype(np.float32)
            mids = 0.5 * (p1s + p2s)
            cyl_rad = float(self.cylinder_radius)
            if self.style_mode == "Licorice / Tube":
                cyl_rad *= 1.35
            elif self.style_mode == "Wireframe":
                cyl_rad *= 0.35
            _, atom_cols = self._get_cached_sphere_props(is_white_bg)
            c1s = atom_cols[bond_arr[:, 0]]
            c2s = atom_cols[bond_arr[:, 1]]
            m_b = len(bond_arr)
            out = np.empty((2 * m_b, 11), dtype=np.float32)
            out[0::2, 0:3] = p1s
            out[0::2, 3] = cyl_rad
            out[0::2, 4:7] = c1s
            out[0::2, 7] = 0.0
            out[0::2, 8:11] = mids
            out[1::2, 0:3] = mids
            out[1::2, 3] = cyl_rad
            out[1::2, 4:7] = c2s
            out[1::2, 7] = 0.0
            out[1::2, 8:11] = p2s
            return out

        right_cam, up_cam = self._get_camera_axes()
        view_cam = np.cross(right_cam, up_cam)
        deloc, adj_graph = self._get_cached_topo(n_rc)
        cyl_instances = []

        for i1, i2 in self.bonds:
            if not (0 <= i1 < n_rc and 0 <= i2 < n_rc):
                continue
            p1 = render_coords[i1]
            p2 = render_coords[i2]
            v = p2 - p1
            length = float(np.linalg.norm(v))
            if length < 1e-4:
                continue
            v_norm = v / length

            b_key = (min(i1, i2), max(i1, i2))
            order = self.bond_orders.get(b_key, 1)

            if order > 1 or b_key in deloc:
                nbrs = [k for k in adj_graph.get(i1, []) if k != i2] + [
                    k for k in adj_graph.get(i2, []) if k != i1
                ]
                in_plane_candidate = None
                if nbrs:
                    normals = []
                    for k in nbrs:
                        if not (0 <= k < n_rc):
                            continue
                        pk = render_coords[k]
                        vec_k = pk - p1
                        n_k = np.cross(v_norm, vec_k)
                        len_nk = np.linalg.norm(n_k)
                        if len_nk > 1e-3:
                            normals.append(n_k / len_nk)
                    if normals:
                        avg_n = normals[0].copy()
                        for nk in normals[1:]:
                            if np.dot(nk, avg_n) < 0:
                                avg_n -= nk
                            else:
                                avg_n += nk
                        len_avg = np.linalg.norm(avg_n)
                        if len_avg > 1e-3:
                            avg_n /= len_avg
                            cand = np.cross(avg_n, v_norm)
                            len_cand = np.linalg.norm(cand)
                            if len_cand > 1e-3:
                                in_plane_candidate = cand / len_cand

                cam_perp = np.cross(v_norm, up_cam)
                if np.linalg.norm(cam_perp) < 1e-3:
                    cam_perp = np.cross(v_norm, right_cam)
                len_cp = np.linalg.norm(cam_perp)
                cam_perp = (cam_perp / len_cp) if len_cp > 1e-4 else np.array([0.0, 1.0, 0.0])

                if in_plane_candidate is not None:
                    proj = in_plane_candidate - np.dot(in_plane_candidate, view_cam) * view_cam
                    proj_mag = np.linalg.norm(proj)
                    if proj_mag > 0.35:
                        perp = in_plane_candidate
                    else:
                        alpha = float(np.clip((proj_mag - 0.10) / 0.25, 0.0, 1.0))
                        blended = alpha * in_plane_candidate + (1.0 - alpha) * cam_perp
                        len_b = np.linalg.norm(blended)
                        perp = (blended / len_b) if len_b > 1e-4 else cam_perp
                else:
                    perp = cam_perp
            else:
                perp = np.array([0.0, 1.0, 0.0])

            if b_key in deloc:
                inward = deloc[b_key]
                side = inward if inward is not None else perp
                offsets = [(np.zeros(3), 1.0), (side * 0.12, 0.78)]
                cyl_rad = self.cylinder_radius * 0.65
            elif order == 1:
                offsets = [(np.zeros(3), 1.0)]
                cyl_rad = self.cylinder_radius
            elif order == 2:
                shift = 0.10
                offsets = [(perp * shift, 1.0), (-perp * shift, 1.0)]
                cyl_rad = self.cylinder_radius * 0.70
            else:
                shift = 0.13
                offsets = [(np.zeros(3), 1.0), (perp * shift, 1.0), (-perp * shift, 1.0)]
                cyl_rad = self.cylinder_radius * 0.60

            if self.style_mode == "Licorice / Tube":
                cyl_rad *= 1.35
            elif self.style_mode == "Wireframe":
                cyl_rad *= 0.35

            c1 = _bond_contrast(get_color(self.symbols[i1], bg_mode=bg_mode))
            c2 = _bond_contrast(get_color(self.symbols[i2], bg_mode=bg_mode))

            is_bond_selected = (
                not getattr(self, "export_clean_mode", False)
                and self.selected_bond is not None
                and (min(i1, i2), max(i1, i2))
                == (min(self.selected_bond), max(self.selected_bond))
            )
            if is_bond_selected:
                cyl_rad *= 1.25

            for off, len_scale in offsets:
                p1_off = p1 + off + v_norm * (0.5 * length * (1.0 - len_scale))
                mid_off = 0.5 * (p1 + p2) + off
                p2_off = mid_off + v_norm * (0.5 * length * len_scale)
                if is_bond_selected:
                    col1 = (1.0, 0.84, 0.0)
                    col2 = (1.0, 0.84, 0.0)
                    hl_val = 1.0
                else:
                    col1 = c1
                    col2 = c2
                    hl_val = 0.0
                cyl_instances.append(
                    (
                        float(p1_off[0]),
                        float(p1_off[1]),
                        float(p1_off[2]),
                        float(cyl_rad),
                        float(col1[0]),
                        float(col1[1]),
                        float(col1[2]),
                        hl_val,
                        float(mid_off[0]),
                        float(mid_off[1]),
                        float(mid_off[2]),
                    )
                )
                cyl_instances.append(
                    (
                        float(mid_off[0]),
                        float(mid_off[1]),
                        float(mid_off[2]),
                        float(cyl_rad),
                        float(col2[0]),
                        float(col2[1]),
                        float(col2[2]),
                        hl_val,
                        float(p2_off[0]),
                        float(p2_off[1]),
                        float(p2_off[2]),
                    )
                )

        return np.array(cyl_instances, dtype=np.float32) if cyl_instances else np.empty((0, 11), dtype=np.float32)

    def build_impostor_geometry(
        self, is_white_bg: Optional[bool] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build CPU-side sphere (N, 8) and cylinder (M, 11) impostor instance buffers."""
        if is_white_bg is None:
            is_white_bg = getattr(self, "bg_color_mode", "dark") == "white"
        render_coords = self.get_render_coords()
        charges_arr = (
            self._charges_and_dipole()[0] if getattr(self, "show_charges", False) else None
        )
        clean_export = getattr(self, "export_clean_mode", False)
        sph = (
            self._build_sphere_instance_data(render_coords, charges_arr, is_white_bg, clean_export)
            if len(self.symbols) > 0
            else np.empty((0, 8), dtype=np.float32)
        )
        cyl = (
            self._build_bond_instance_data(render_coords, is_white_bg)
            if self.style_mode != "Spacefill"
            else np.empty((0, 11), dtype=np.float32)
        )
        return sph, cyl

    def _ensure_ssao_fbo(self, fb_w: int, fb_h: int) -> bool:
        """Create or resize offscreen FBO with RGBA8 color + DEPTH24 textures for SSAO."""
        if (
            not getattr(self, "_ssao_fbo_supported", True)
            or not getattr(self, "ssao_program", 0)
            or not getattr(self, "ssao_quad_vao", 0)
            or fb_w <= 0
            or fb_h <= 0
        ):
            return False
        if self._ssao_fbo and self._ssao_fbo_size == (fb_w, fb_h):
            return True
        try:
            prev_fbo = int(glGetIntegerv(GL_FRAMEBUFFER_BINDING))
            if self._ssao_fbo:
                glDeleteFramebuffers(1, [int(self._ssao_fbo)])
                self._ssao_fbo = 0
            for tex_attr in ("_ssao_color_tex", "_ssao_depth_tex"):
                old_t = getattr(self, tex_attr, 0)
                if old_t:
                    glDeleteTextures(1, [int(old_t)])
                    setattr(self, tex_attr, 0)

            fbo = int(glGenFramebuffers(1))
            glBindFramebuffer(GL_FRAMEBUFFER, fbo)

            c_tex = int(glGenTextures(1))
            glBindTexture(GL_TEXTURE_2D, c_tex)
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, fb_w, fb_h, 0, GL_RGBA, GL_UNSIGNED_BYTE, None)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, c_tex, 0)

            d_tex = int(glGenTextures(1))
            glBindTexture(GL_TEXTURE_2D, d_tex)
            glTexImage2D(
                GL_TEXTURE_2D,
                0,
                GL_DEPTH_COMPONENT24,
                fb_w,
                fb_h,
                0,
                GL_DEPTH_COMPONENT,
                GL_FLOAT,
                None,
            )
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE)
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE)
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, d_tex, 0)

            status = glCheckFramebufferStatus(GL_FRAMEBUFFER)
            glBindFramebuffer(GL_FRAMEBUFFER, prev_fbo)
            glBindTexture(GL_TEXTURE_2D, 0)

            if status != GL_FRAMEBUFFER_COMPLETE:
                glDeleteFramebuffers(1, [fbo])
                glDeleteTextures(2, [c_tex, d_tex])
                self._ssao_fbo_supported = False
                return False

            self._ssao_fbo = fbo
            self._ssao_color_tex = c_tex
            self._ssao_depth_tex = d_tex
            self._ssao_fbo_size = (fb_w, fb_h)
            return True
        except Exception as e:
            log.debug("SSAO FBO initialization failed, using direct render fallback: %s", e)
            self._ssao_fbo_supported = False
            return False

    def resizeGL(self, w: int, h: int):
        if glViewport is None:
            _ensure_gl()
        dpr = float(self.devicePixelRatioF()) if hasattr(self, "devicePixelRatioF") else 1.0
        glViewport(0, 0, max(1, int(round(w * dpr))), max(1, int(round(h * dpr))))

    def paintGL(self):
        _ensure_gl()
        is_white_bg = getattr(self, "bg_color_mode", "dark") == "white"
        is_white_vp = is_white_bg and not getattr(self, "transparent_bg", False)

        # QPainter overlays (labels/HUD) leave GL state modified (depth test off, etc.), which made
        # atoms draw in index order instead of by depth. Restore the full 3D state every frame.
        glEnable(GL_DEPTH_TEST)
        glDepthFunc(GL_LESS)
        glDepthMask(GL_TRUE)
        glDisable(GL_CULL_FACE)
        glDisable(GL_SCISSOR_TEST)
        glDisable(GL_STENCIL_TEST)
        glEnable(GL_BLEND)
        glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE)

        if getattr(self, "transparent_bg", False):
            glClearColor(0.0, 0.0, 0.0, 0.0)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        elif getattr(self, "bg_color_mode", "dark") == "white":
            glClearColor(1.0, 1.0, 1.0, 1.0)
        else:
            glClearColor(0.12, 0.13, 0.16, 1.0)  # Modern dark slate background

        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        if len(self.coords) == 0:
            # Render Clean Jumpstart / Welcome Overlay when viewport is empty (Newcomer Friendly)
            painter = QtGui.QPainter(self)
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            w, h = self.width(), self.height()
            is_white_vp = getattr(self, "bg_color_mode", "dark") == "white" and not getattr(
                self, "transparent_bg", False
            )

            recent_paths: List[str] = []
            try:
                import time as _time

                now_t = _time.monotonic()
                if (
                    not hasattr(self, "_cached_recent_paths")
                    or (now_t - getattr(self, "_cached_recent_paths_t", 0.0)) > 5.0
                ):
                    from .session_state import get_settings

                    raw_rec = get_settings("AgyMol").value("recent_files", []) or []
                    if isinstance(raw_rec, str):
                        raw_rec = [raw_rec]
                    found: List[str] = []
                    for rp in raw_rec:
                        if isinstance(rp, str) and os.path.isfile(rp) and rp not in found:
                            found.append(rp)
                        if len(found) >= 3:
                            break
                    self._cached_recent_paths = found
                    self._cached_recent_paths_t = now_t
                recent_paths = list(self._cached_recent_paths)
            except Exception:
                logging.getLogger(__name__).debug(
                    "Ignored exception reading recent_files", exc_info=True
                )

            card_w = min(480, w - 40)
            card_h = 195 + (24 + len(recent_paths) * 19 if recent_paths else 0)
            card_x = (w - card_w) // 2
            card_y = max(10, (h - card_h) // 2)

            # Background card
            card_rect = QtCore.QRect(card_x, card_y, card_w, card_h)
            painter.setBrush(
                QtGui.QColor(248, 250, 252, 235) if is_white_vp else QtGui.QColor(15, 23, 42, 225)
            )
            painter.setPen(QtGui.QPen(QtGui.QColor("#cbd5e1" if is_white_vp else "#334155"), 1.5))
            painter.drawRoundedRect(card_rect, 10, 10)

            # Logo & Welcome Title
            painter.setFont(QtGui.QFont("DejaVu Sans", 14, QtGui.QFont.Weight.Bold))
            painter.setPen(QtGui.QColor("#0284c7" if is_white_vp else "#38bdf8"))
            painter.drawText(card_x + 20, card_y + 36, "⚛️ AgyMol Quantum Workbench")

            # Quick Tips / Shortcuts subtitle
            painter.setFont(QtGui.QFont("DejaVu Sans", 9))
            painter.setPen(QtGui.QColor("#475569" if is_white_vp else "#94a3b8"))
            painter.drawText(
                card_x + 20, card_y + 60, "Click any option below or use its shortcut to begin:"
            )

            # Interactive Clickable Hotspots
            shortcuts = [
                ("📂 Open Molecular File...", "Ctrl+O", "open_file"),
                ("✏️ Build from Name / SMILES...", "Ctrl+Shift+B", "build_name"),
                ("📚 Open Example Gallery...", "Gallery", "open_gallery"),
                ("🚀 Quick ORCA Calculation Studio...", "F5", "quick_orca"),
                ("⚡ Command Palette...", "Ctrl+K", "cmd_palette"),
            ]
            sy = card_y + 82
            self._welcome_hotspots = []
            for label, key, action_key in shortcuts:
                row_rect = QtCore.QRect(card_x + 16, sy - 14, card_w - 32, 20)
                self._welcome_hotspots.append((row_rect, action_key))

                # Pill / hover highlight
                painter.setFont(QtGui.QFont("DejaVu Sans", 8, QtGui.QFont.Weight.Bold))
                painter.setPen(QtGui.QColor("#0284c7" if is_white_vp else "#38bdf8"))
                painter.drawText(card_x + 24, sy, f"• {label}")
                painter.setPen(QtGui.QColor("#475569" if is_white_vp else "#cbd5e1"))
                painter.drawText(card_x + card_w - 95, sy, f"[{key}]")
                sy += 21

            if recent_paths:
                sy += 4
                painter.setFont(QtGui.QFont("DejaVu Sans", 8, QtGui.QFont.Weight.Bold))
                painter.setPen(QtGui.QColor("#64748b" if is_white_vp else "#94a3b8"))
                painter.drawText(card_x + 20, sy, "Recent Files:")
                sy += 18
                for rp in recent_paths:
                    row_rect = QtCore.QRect(card_x + 16, sy - 13, card_w - 32, 18)
                    self._welcome_hotspots.append((row_rect, f"recent:{rp}"))
                    painter.setFont(QtGui.QFont("DejaVu Sans", 8))
                    painter.setPen(QtGui.QColor("#0284c7" if is_white_vp else "#7dd3fc"))
                    bname = os.path.basename(rp)
                    painter.drawText(card_x + 24, sy, f"↺ {bname}")
                    sy += 19

            if getattr(self, "_drag_hover", False):
                self._draw_drop_overlay(painter, w, h)
            painter.end()
            return

        render_coords = self.get_render_coords()

        dpr = float(self.devicePixelRatioF()) if hasattr(self, "devicePixelRatioF") else 1.0
        fb_w = max(1, int(round(self.width() * dpr)))
        fb_h = max(1, int(round(self.height() * dpr)))
        use_ssao_pass = (
            bool(getattr(self, "enable_ssao", True))
            and not getattr(self, "transparent_bg", False)
            and self._ensure_ssao_fbo(fb_w, fb_h)
        )
        prev_fbo = 0
        if use_ssao_pass:
            prev_fbo = int(glGetIntegerv(GL_FRAMEBUFFER_BINDING))
            glBindFramebuffer(GL_FRAMEBUFFER, self._ssao_fbo)
            glViewport(0, 0, fb_w, fb_h)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        glUseProgram(self.shader_program)

        proj_mat = self._get_projection_matrix()
        view_mat = self._get_view_matrix()
        is_ortho_flag = 1 if getattr(self, "is_orthographic", False) else 0
        bg_rgb = (
            (0.97, 0.98, 0.99)
            if getattr(self, "bg_color_mode", "white") == "white"
            else (0.07, 0.09, 0.14)
        )
        use_impostors = self.should_use_impostors(require_gl=True)

        # Set uniforms (cached locations)
        loc_proj = self._uloc("u_proj")
        loc_view = self._uloc("u_view")
        loc_model = self._uloc("u_model")
        loc_norm = self._uloc("u_normal_mat")
        loc_color = self._uloc("u_color")
        loc_light = self._uloc("u_light_pos")
        loc_view_pos = self._uloc("u_view_pos")
        loc_hl = self._uloc("u_is_highlighted")
        loc_use_inst = self._uloc("u_use_instancing")

        c_x, c_y, c_z = 0.0, 0.0, 0.0
        if len(self.coords) > 0:
            c = np.mean(self.coords, axis=0)
            c_x, c_y, c_z = float(c[0]), float(c[1]), float(c[2])
        if hasattr(self, "rot_quat") and not self.rot_quat.isNull():
            inv_q = self.rot_quat.inverted()
            cw = inv_q.rotatedVector(QtGui.QVector3D(0.0, 0.0, float(self.zoom)))
            cam_world_pos = (cw.x() + c_x, cw.y() + c_y, cw.z() + c_z)
            lw = inv_q.rotatedVector(QtGui.QVector3D(15.0, 25.0, 20.0))
            light_world_pos = (
                cam_world_pos[0] + lw.x(),
                cam_world_pos[1] + lw.y(),
                cam_world_pos[2] + lw.z(),
            )
        else:
            cam_world_pos = (c_x, c_y, self.zoom + c_z)
            light_world_pos = (
                cam_world_pos[0] + 15.0,
                cam_world_pos[1] + 25.0,
                cam_world_pos[2] + 20.0,
            )

        glUniformMatrix4fv(loc_proj, 1, GL_FALSE, proj_mat.data())
        glUniformMatrix4fv(loc_view, 1, GL_FALSE, view_mat.data())
        glUniform3f(loc_light, light_world_pos[0], light_world_pos[1], light_world_pos[2])
        glUniform3f(loc_view_pos, cam_world_pos[0], cam_world_pos[1], cam_world_pos[2])
        glUniform1i(loc_use_inst, 0)
        loc_pub_outline = self._uloc("u_publication_outline")
        if loc_pub_outline != -1:
            glUniform1i(
                loc_pub_outline, 1 if getattr(self, "show_publication_outlines", False) else 0
            )

        loc_modern_glossy = self._uloc("u_modern_glossy")
        if loc_modern_glossy != -1:
            glUniform1i(loc_modern_glossy, 1 if getattr(self, "use_modern_shaders", False) else 0)

        loc_depth_cue = self._uloc("u_depth_cue")
        if loc_depth_cue != -1:
            glUniform1i(loc_depth_cue, 1 if getattr(self, "use_depth_cueing", True) else 0)

        loc_bg_col = self._uloc("u_bg_color")
        if loc_bg_col != -1:
            if getattr(self, "bg_color_mode", "white") == "white":
                glUniform3f(loc_bg_col, 0.97, 0.98, 0.99)
            else:
                glUniform3f(loc_bg_col, 0.07, 0.09, 0.14)

        loc_cam_dist = self._uloc("u_cam_dist")
        if loc_cam_dist != -1:
            glUniform1f(loc_cam_dist, float(getattr(self, "zoom", 15.0)))

        # 1. Render Bonds (Cylinders) via GPU instancing (Impostors or Tessellated)
        if self.style_mode != "Spacefill":
            cyl_inst_arr = self._build_bond_instance_data(render_coords, is_white_bg)
            if len(cyl_inst_arr) > 0 and self.cyl_inst_vbo:
                glBindBuffer(GL_ARRAY_BUFFER, self.cyl_inst_vbo)
                glBufferData(GL_ARRAY_BUFFER, cyl_inst_arr.nbytes, cyl_inst_arr, GL_DYNAMIC_DRAW)
                if (
                    use_impostors
                    and getattr(self, "impostor_cyl_program", 0)
                    and getattr(self, "impostor_cyl_vao", 0)
                ):
                    glUseProgram(self.impostor_cyl_program)
                    glUniformMatrix4fv(
                        glGetUniformLocation(self.impostor_cyl_program, "u_proj"),
                        1,
                        GL_FALSE,
                        proj_mat.data(),
                    )
                    glUniformMatrix4fv(
                        glGetUniformLocation(self.impostor_cyl_program, "u_view"),
                        1,
                        GL_FALSE,
                        view_mat.data(),
                    )
                    glUniform1i(
                        glGetUniformLocation(self.impostor_cyl_program, "u_is_ortho"), is_ortho_flag
                    )
                    glUniform1i(
                        glGetUniformLocation(self.impostor_cyl_program, "u_publication_outline"),
                        1 if getattr(self, "show_publication_outlines", False) else 0,
                    )
                    glUniform1i(
                        glGetUniformLocation(self.impostor_cyl_program, "u_depth_cue"),
                        1 if getattr(self, "use_depth_cueing", True) else 0,
                    )
                    glUniform3f(
                        glGetUniformLocation(self.impostor_cyl_program, "u_bg_color"),
                        bg_rgb[0],
                        bg_rgb[1],
                        bg_rgb[2],
                    )
                    glUniform1f(
                        glGetUniformLocation(self.impostor_cyl_program, "u_cam_dist"),
                        float(getattr(self, "zoom", 15.0)),
                    )
                    glBindVertexArray(self.impostor_cyl_vao)
                    glDrawElementsInstanced(
                        GL_TRIANGLES,
                        self.quad_indices_count,
                        GL_UNSIGNED_INT,
                        None,
                        len(cyl_inst_arr),
                    )
                    glBindVertexArray(0)
                    glUseProgram(self.shader_program)
                elif self.cyl_vao:
                    glBindVertexArray(self.cyl_vao)
                    glUniform1i(loc_use_inst, 2)
                    glDrawElementsInstanced(
                        GL_TRIANGLES,
                        self.cyl_indices_count,
                        GL_UNSIGNED_INT,
                        None,
                        len(cyl_inst_arr),
                    )
                    glUniform1i(loc_use_inst, 0)
                    glBindVertexArray(0)

        # 1b. Render Hydrogen Bonds (Dashed / segmented cyan cylinders) (Avogadro style)
        if (
            getattr(self, "show_hbonds", False)
            and len(self.symbols) > 2
            and len(render_coords) == len(self.symbols)
            and self.cyl_vao
        ):
            glBindVertexArray(self.cyl_vao)
            glUniform1i(loc_use_inst, 0)
            hbonds = self._detect_hydrogen_bonds(render_coords)
            cyl_rad_hb = 0.032
            glUniform1i(loc_hl, 0)
            glUniform3f(loc_color, 0.22, 0.85, 0.95)  # Cyan dash

            for idx_d, idx_h, idx_a in hbonds:
                ph = render_coords[idx_h]
                pa = render_coords[idx_a]
                v_ha = pa - ph
                dist_ha = float(np.linalg.norm(v_ha))
                if dist_ha < 1e-4:
                    continue
                u_ha = v_ha / dist_ha

                # Rotate cylinder from z-axis to u_ha
                z_axis = np.array([0.0, 0.0, 1.0])
                axis = np.cross(z_axis, u_ha)
                axis_len = np.linalg.norm(axis)
                angle_deg = 0.0
                if axis_len > 1e-6:
                    axis = axis / axis_len
                    angle_deg = math.degrees(math.acos(np.clip(np.dot(z_axis, u_ha), -1.0, 1.0)))
                elif np.dot(z_axis, u_ha) < 0:
                    axis = np.array([1.0, 0.0, 0.0])
                    angle_deg = 180.0
                else:
                    axis = np.array([0.0, 1.0, 0.0])
                    angle_deg = 0.0

                # 4-5 dashes along H...A
                n_dashes = max(3, int(dist_ha / 0.38))
                dash_len = (dist_ha / n_dashes) * 0.55
                step_len = dist_ha / n_dashes

                for step_i in range(n_dashes):
                    dash_start = ph + u_ha * (step_i * step_len + 0.1 * step_len)
                    m_dash = QtGui.QMatrix4x4()
                    m_dash.translate(
                        float(dash_start[0]), float(dash_start[1]), float(dash_start[2])
                    )
                    if angle_deg != 0:
                        m_dash.rotate(angle_deg, float(axis[0]), float(axis[1]), float(axis[2]))
                    m_dash.scale(cyl_rad_hb, cyl_rad_hb, float(dash_len))

                    glUniformMatrix4fv(loc_model, 1, GL_FALSE, m_dash.data())
                    glUniformMatrix3fv(loc_norm, 1, GL_FALSE, m_dash.normalMatrix().data())
                    glDrawElements(GL_TRIANGLES, self.cyl_indices_count, GL_UNSIGNED_INT, None)

        # 1c. Render Non-Covalent Interactions (NCI / Halogen Bonds & Pi-Pi Stacking)
        if (
            getattr(self, "show_nci", False)
            and len(self.symbols) > 3
            and len(render_coords) == len(self.symbols)
            and self.cyl_vao
        ):
            glBindVertexArray(self.cyl_vao)
            glUniform1i(loc_use_inst, 0)
            ncis = self._detect_non_covalent_interactions(render_coords)
            glUniform1i(loc_hl, 0)
            cyl_rad_nci = 0.030

            for nci_type, p1, p2, dist_nci in ncis:
                v_nci = p2 - p1
                dist = float(np.linalg.norm(v_nci))
                if dist < 1e-4:
                    continue
                u_nci = v_nci / dist

                # Colors: Orange for Halogen, Purple for Pi-Pi Stacking
                if "Halogen" in nci_type:
                    glUniform3f(loc_color, 0.98, 0.55, 0.15)  # Orange
                else:
                    glUniform3f(loc_color, 0.75, 0.35, 0.95)  # Purple

                z_axis = np.array([0.0, 0.0, 1.0])
                axis = np.cross(z_axis, u_nci)
                axis_len = np.linalg.norm(axis)
                angle_deg = 0.0
                if axis_len > 1e-6:
                    axis = axis / axis_len
                    angle_deg = math.degrees(math.acos(np.clip(np.dot(z_axis, u_nci), -1.0, 1.0)))
                elif np.dot(z_axis, u_nci) < 0:
                    axis = np.array([1.0, 0.0, 0.0])
                    angle_deg = 180.0
                else:
                    axis = np.array([0.0, 1.0, 0.0])
                    angle_deg = 0.0

                n_dashes = max(3, int(dist / 0.42))
                dash_len = (dist / n_dashes) * 0.50
                step_len = dist / n_dashes

                for step_i in range(n_dashes):
                    dash_start = p1 + u_nci * (step_i * step_len + 0.1 * step_len)
                    m_dash = QtGui.QMatrix4x4()
                    m_dash.translate(
                        float(dash_start[0]), float(dash_start[1]), float(dash_start[2])
                    )
                    if angle_deg != 0:
                        m_dash.rotate(angle_deg, float(axis[0]), float(axis[1]), float(axis[2]))
                    m_dash.scale(cyl_rad_nci, cyl_rad_nci, float(dash_len))

                    glUniformMatrix4fv(loc_model, 1, GL_FALSE, m_dash.data())
                    glUniformMatrix3fv(loc_norm, 1, GL_FALSE, m_dash.normalMatrix().data())
                    glDrawElements(GL_TRIANGLES, self.cyl_indices_count, GL_UNSIGNED_INT, None)
            glBindVertexArray(0)

        # 2. Render Atoms (Spheres) via GPU Instancing (single draw call for all spheres)
        charges_arr = (
            self._charges_and_dipole()[0] if getattr(self, "show_charges", False) else None
        )
        clean_export = getattr(self, "export_clean_mode", False)
        n_atoms = len(self.symbols)

        if n_atoms > 0:
            # Build instance data array: 8 float32 per atom [pos.xyz, rad, col.rgb, hl]
            inst_data = self._build_sphere_instance_data(
                render_coords, charges_arr, is_white_bg, clean_export
            )

            if use_impostors and self.sphere_inst_vbo:
                glUseProgram(self.impostor_sphere_program)
                glUniformMatrix4fv(
                    glGetUniformLocation(self.impostor_sphere_program, "u_proj"),
                    1,
                    GL_FALSE,
                    proj_mat.data(),
                )
                glUniformMatrix4fv(
                    glGetUniformLocation(self.impostor_sphere_program, "u_view"),
                    1,
                    GL_FALSE,
                    view_mat.data(),
                )
                glUniform1i(
                    glGetUniformLocation(self.impostor_sphere_program, "u_is_ortho"), is_ortho_flag
                )
                glUniform1i(
                    glGetUniformLocation(self.impostor_sphere_program, "u_publication_outline"),
                    1 if getattr(self, "show_publication_outlines", False) else 0,
                )
                glUniform1i(
                    glGetUniformLocation(self.impostor_sphere_program, "u_depth_cue"),
                    1 if getattr(self, "use_depth_cueing", True) else 0,
                )
                glUniform3f(
                    glGetUniformLocation(self.impostor_sphere_program, "u_bg_color"),
                    bg_rgb[0],
                    bg_rgb[1],
                    bg_rgb[2],
                )
                glUniform1f(
                    glGetUniformLocation(self.impostor_sphere_program, "u_cam_dist"),
                    float(getattr(self, "zoom", 15.0)),
                )
                glBindVertexArray(self.impostor_sphere_vao)
                glBindBuffer(GL_ARRAY_BUFFER, self.sphere_inst_vbo)
                glBufferData(GL_ARRAY_BUFFER, inst_data.nbytes, inst_data, GL_DYNAMIC_DRAW)
                glDrawElementsInstanced(
                    GL_TRIANGLES, self.quad_indices_count, GL_UNSIGNED_INT, None, n_atoms
                )
                if (
                    getattr(self, "show_ghost_atoms", False)
                    and getattr(self, "show_unit_cell", True)
                    and getattr(self, "unit_cell", None) is not None
                    and not clean_export
                ):
                    uc = self.unit_cell
                    M = uc.lattice_vectors
                    face_shifts = [
                        sx * M[0] + sy * M[1] + sz * M[2]
                        for sx in (-1, 0, 1)
                        for sy in (-1, 0, 1)
                        for sz in (-1, 0, 1)
                        if not (sx == 0 and sy == 0 and sz == 0)
                    ]
                    ghost_arr = self._build_ghost_instance_data(
                        render_coords, face_shifts, is_white_bg
                    )
                    if len(ghost_arr) > 0:
                        glBindBuffer(GL_ARRAY_BUFFER, self.sphere_inst_vbo)
                        glBufferData(GL_ARRAY_BUFFER, ghost_arr.nbytes, ghost_arr, GL_DYNAMIC_DRAW)
                        glDrawElementsInstanced(
                            GL_TRIANGLES,
                            self.quad_indices_count,
                            GL_UNSIGNED_INT,
                            None,
                            len(ghost_arr),
                        )
                glBindVertexArray(0)
                glUseProgram(self.shader_program)
            elif self.sphere_vao and self.sphere_inst_vbo:
                glBindVertexArray(self.sphere_vao)
                glBindBuffer(GL_ARRAY_BUFFER, self.sphere_inst_vbo)
                glBufferData(GL_ARRAY_BUFFER, inst_data.nbytes, inst_data, GL_DYNAMIC_DRAW)
                glUniform1i(loc_use_inst, 1)

                glDrawElementsInstanced(
                    GL_TRIANGLES, self.sphere_indices_count, GL_UNSIGNED_INT, None, n_atoms
                )

                # 2b. Optional: Render Translucent Periodic Boundary Ghost Atoms (VESTA / Mercury packing style)
                if (
                    getattr(self, "show_ghost_atoms", False)
                    and getattr(self, "show_unit_cell", True)
                    and getattr(self, "unit_cell", None) is not None
                    and not clean_export
                ):
                    uc = self.unit_cell
                    M = uc.lattice_vectors
                    face_shifts = [
                        sx * M[0] + sy * M[1] + sz * M[2]
                        for sx in (-1, 0, 1)
                        for sy in (-1, 0, 1)
                        for sz in (-1, 0, 1)
                        if not (sx == 0 and sy == 0 and sz == 0)
                    ]
                    ghost_arr = self._build_ghost_instance_data(
                        render_coords, face_shifts, is_white_bg
                    )
                    if len(ghost_arr) > 0:
                        glBindBuffer(GL_ARRAY_BUFFER, self.sphere_inst_vbo)
                        glBufferData(GL_ARRAY_BUFFER, ghost_arr.nbytes, ghost_arr, GL_DYNAMIC_DRAW)
                        glDrawElementsInstanced(
                            GL_TRIANGLES,
                            self.sphere_indices_count,
                            GL_UNSIGNED_INT,
                            None,
                            len(ghost_arr),
                        )

                glUniform1i(loc_use_inst, 0)
                glBindVertexArray(0)

        # 3. Render 3D Vibrational Normal Mode Displacement Vectors (Arrows)
        if (
            (self.vibrating or self.vib_displacements is not None)
            and self.vib_show_vectors
            and self.vib_displacements is not None
            and len(self.vib_displacements) == len(self.coords)
        ):
            v_scale = getattr(self, "vib_vector_scale", 1.0)
            # Shaft radius and cone dimensions
            shaft_r = 0.04 * max(0.4, v_scale)
            cone_r = 0.09 * max(0.4, v_scale)
            cone_len_ratio = 0.35  # fraction of vector length for arrowhead

            for i in range(len(self.coords)):
                d_vec = self.vib_displacements[i]
                d_len = float(np.linalg.norm(d_vec))
                if d_len < 0.02:
                    continue

                # Scale vector visually by amplitude and vector scale
                vec_len = d_len * self.vib_amplitude * 2.2 * v_scale
                if vec_len < 0.15:
                    vec_len = 0.15
                u_dir = d_vec / d_len

                # Arrow originates at base equilibrium position
                base_p = self.coords[i]
                shaft_len = vec_len * (1.0 - cone_len_ratio)
                head_len = vec_len * cone_len_ratio

                # Rotation from z-axis to u_dir
                z_axis = np.array([0.0, 0.0, 1.0])
                axis = np.cross(z_axis, u_dir)
                axis_len = np.linalg.norm(axis)
                angle_deg = 0.0
                if axis_len > 1e-6:
                    axis = axis / axis_len
                    angle_deg = math.degrees(math.acos(np.clip(np.dot(z_axis, u_dir), -1.0, 1.0)))
                elif np.dot(z_axis, u_dir) < 0:
                    axis = np.array([1.0, 0.0, 0.0])
                    angle_deg = 180.0
                else:
                    axis = np.array([0.0, 1.0, 0.0])
                    angle_deg = 0.0

                # Render Shaft (Cylinder)
                glBindVertexArray(self.cyl_vao)
                m_shaft = QtGui.QMatrix4x4()
                m_shaft.translate(float(base_p[0]), float(base_p[1]), float(base_p[2]))
                if angle_deg != 0:
                    m_shaft.rotate(angle_deg, float(axis[0]), float(axis[1]), float(axis[2]))
                m_shaft.scale(shaft_r, shaft_r, float(shaft_len))

                # Color: Vibrant Gold / Amber (38, 189, 248 or 245, 158, 11)
                glUniformMatrix4fv(loc_model, 1, GL_FALSE, m_shaft.data())
                glUniformMatrix3fv(loc_norm, 1, GL_FALSE, m_shaft.normalMatrix().data())
                glUniform3f(loc_color, 0.98, 0.75, 0.15)
                glUniform1i(loc_hl, 0)
                glDrawElements(GL_TRIANGLES, self.cyl_indices_count, GL_UNSIGNED_INT, None)

                # Render Arrowhead (Cone)
                glBindVertexArray(self.cone_vao)
                head_base = base_p + u_dir * shaft_len
                m_cone = QtGui.QMatrix4x4()
                m_cone.translate(float(head_base[0]), float(head_base[1]), float(head_base[2]))
                if angle_deg != 0:
                    m_cone.rotate(angle_deg, float(axis[0]), float(axis[1]), float(axis[2]))
                m_cone.scale(cone_r, cone_r, float(head_len))

                glUniformMatrix4fv(loc_model, 1, GL_FALSE, m_cone.data())
                glUniformMatrix3fv(loc_norm, 1, GL_FALSE, m_cone.normalMatrix().data())
                glUniform3f(loc_color, 0.98, 0.85, 0.25)
                glUniform1i(loc_hl, 0)
                glDrawElements(GL_TRIANGLES, self.cone_indices_count, GL_UNSIGNED_INT, None)

        # 3a. Render 3D Nuclear Force / Gradient Vectors (-dE/dx, Optimization Diagnostics)
        if (
            getattr(self, "show_forces", False)
            and getattr(self, "nuclear_forces", None) is not None
            and len(self.nuclear_forces) == len(self.coords)
        ):
            shaft_r = 0.045
            cone_r = 0.105
            cone_len_ratio = 0.32
            f_scale = getattr(self, "force_scale", 2.5)

            for i in range(len(self.coords)):
                f_vec = self.nuclear_forces[i]
                f_len = float(np.linalg.norm(f_vec))
                if f_len < 1e-4:
                    continue

                vec_len = max(0.20, min(3.5, f_len * f_scale))
                u_dir = f_vec / f_len

                base_p = self.coords[i]
                shaft_len = vec_len * (1.0 - cone_len_ratio)
                head_len = vec_len * cone_len_ratio

                z_axis = np.array([0.0, 0.0, 1.0])
                axis = np.cross(z_axis, u_dir)
                axis_len = np.linalg.norm(axis)
                angle_deg = 0.0
                if axis_len > 1e-6:
                    axis = axis / axis_len
                    angle_deg = math.degrees(math.acos(np.clip(np.dot(z_axis, u_dir), -1.0, 1.0)))
                elif np.dot(z_axis, u_dir) < 0:
                    axis = np.array([1.0, 0.0, 0.0])
                    angle_deg = 180.0
                else:
                    axis = np.array([0.0, 1.0, 0.0])
                    angle_deg = 0.0

                # Render Shaft (Cylinder) in Vibrant Coral/Orange-Red
                glBindVertexArray(self.cyl_vao)
                m_shaft = QtGui.QMatrix4x4()
                m_shaft.translate(float(base_p[0]), float(base_p[1]), float(base_p[2]))
                if angle_deg != 0:
                    m_shaft.rotate(angle_deg, float(axis[0]), float(axis[1]), float(axis[2]))
                m_shaft.scale(shaft_r, shaft_r, float(shaft_len))

                glUniformMatrix4fv(loc_model, 1, GL_FALSE, m_shaft.data())
                glUniformMatrix3fv(loc_norm, 1, GL_FALSE, m_shaft.normalMatrix().data())
                glUniform3f(loc_color, 0.95, 0.35, 0.15)  # Vibrant fiery orange-red
                glUniform1i(loc_hl, 0)
                glDrawElements(GL_TRIANGLES, self.cyl_indices_count, GL_UNSIGNED_INT, None)

                # Render Arrowhead (Cone)
                glBindVertexArray(self.cone_vao)
                head_base = base_p + u_dir * shaft_len
                m_cone = QtGui.QMatrix4x4()
                m_cone.translate(float(head_base[0]), float(head_base[1]), float(head_base[2]))
                if angle_deg != 0:
                    m_cone.rotate(angle_deg, float(axis[0]), float(axis[1]), float(axis[2]))
                m_cone.scale(cone_r, cone_r, float(head_len))

                glUniformMatrix4fv(loc_model, 1, GL_FALSE, m_cone.data())
                glUniformMatrix3fv(loc_norm, 1, GL_FALSE, m_cone.normalMatrix().data())
                glUniform3f(loc_color, 1.00, 0.50, 0.20)
                glUniform1i(loc_hl, 0)
                glDrawElements(GL_TRIANGLES, self.cone_indices_count, GL_UNSIGNED_INT, None)

        # 3b. Render 3D Electric Dipole Moment Vector (Magenta/Cyan Arrow)
        if getattr(self, "show_dipole", False) and len(render_coords) > 0:
            _, mu_vec, mu_mag = self._charges_and_dipole()
            if mu_mag >= 0.05:
                u_dir = mu_vec / mu_mag
                # Scale arrow length nicely (1.4 A base + 0.95 A per Debye, capped at 4.8 A)
                arrow_len = min(4.8, 1.4 + 0.95 * mu_mag)
                center_p = np.mean(render_coords, axis=0)
                base_p = center_p - 0.5 * arrow_len * u_dir
                shaft_len = arrow_len * 0.72
                head_len = arrow_len * 0.28
                shaft_r = 0.065
                cone_r = 0.16

                z_axis = np.array([0.0, 0.0, 1.0])
                axis = np.cross(z_axis, u_dir)
                axis_len = np.linalg.norm(axis)
                angle_deg = 0.0
                if axis_len > 1e-6:
                    axis = axis / axis_len
                    angle_deg = math.degrees(math.acos(np.clip(np.dot(z_axis, u_dir), -1.0, 1.0)))
                elif np.dot(z_axis, u_dir) < 0:
                    axis = np.array([1.0, 0.0, 0.0])
                    angle_deg = 180.0
                else:
                    axis = np.array([0.0, 1.0, 0.0])
                    angle_deg = 0.0

                glBindVertexArray(self.cyl_vao)
                m_shaft = QtGui.QMatrix4x4()
                m_shaft.translate(float(base_p[0]), float(base_p[1]), float(base_p[2]))
                if angle_deg != 0:
                    m_shaft.rotate(angle_deg, float(axis[0]), float(axis[1]), float(axis[2]))
                m_shaft.scale(shaft_r, shaft_r, float(shaft_len))
                glUniformMatrix4fv(loc_model, 1, GL_FALSE, m_shaft.data())
                glUniformMatrix3fv(loc_norm, 1, GL_FALSE, m_shaft.normalMatrix().data())
                glUniform3f(loc_color, 0.93, 0.28, 0.60)  # Vibrant magenta-pink
                glUniform1i(loc_hl, 0)
                glDrawElements(GL_TRIANGLES, self.cyl_indices_count, GL_UNSIGNED_INT, None)

                glBindVertexArray(self.cone_vao)
                head_base = base_p + u_dir * shaft_len
                m_cone = QtGui.QMatrix4x4()
                m_cone.translate(float(head_base[0]), float(head_base[1]), float(head_base[2]))
                if angle_deg != 0:
                    m_cone.rotate(angle_deg, float(axis[0]), float(axis[1]), float(axis[2]))
                m_cone.scale(cone_r, cone_r, float(head_len))
                glUniformMatrix4fv(loc_model, 1, GL_FALSE, m_cone.data())
                glUniformMatrix3fv(loc_norm, 1, GL_FALSE, m_cone.normalMatrix().data())
                glUniform3f(loc_color, 0.98, 0.45, 0.73)
                glUniform1i(loc_hl, 0)
                glDrawElements(GL_TRIANGLES, self.cone_indices_count, GL_UNSIGNED_INT, None)

        # 3b-1. Render Dynamic 3D IR Transition Dipole Moment Derivative Vector during vibration
        if (
            getattr(self, "vibrating", False)
            and getattr(self, "show_vib_dipole", True)
            and len(render_coords) > 0
        ):
            vib_disp = getattr(self, "vib_displacements", None)
            if vib_disp is None:
                vib_disp = getattr(self, "vibration_displacements", None)
            if vib_disp is not None and len(vib_disp) == len(render_coords):
                # Transition dipole derivative approx: sum(q_i * dr_i)
                charges_arr = (
                    self._charges_and_dipole()[0] if hasattr(self, "_charges_and_dipole") else None
                )
                if charges_arr is not None and len(charges_arr) == len(render_coords):
                    q = charges_arr
                else:
                    q = np.array([1.0 if s != "H" else 0.5 for s in self.symbols])
                disp = vib_disp
                # Oscillating displacement factor
                phase_val = getattr(self, "vib_phase", getattr(self, "vibration_phase", 0.0))
                cos_phase = math.cos(phase_val)
                d_mu = np.sum((q[:, None] * disp), axis=0) * cos_phase
                d_mag = np.linalg.norm(d_mu)
                if d_mag >= 0.01:
                    u_dir = d_mu / d_mag
                    arrow_len = min(3.8, max(0.8, d_mag * 1.5))
                    center_p = np.mean(render_coords, axis=0)
                    base_p = center_p - 0.5 * arrow_len * u_dir
                    shaft_len = arrow_len * 0.72
                    head_len = arrow_len * 0.28
                    shaft_r = 0.05
                    cone_r = 0.13

                    z_axis = np.array([0.0, 0.0, 1.0])
                    axis = np.cross(z_axis, u_dir)
                    axis_len = np.linalg.norm(axis)
                    angle_deg = 0.0
                    if axis_len > 1e-6:
                        axis = axis / axis_len
                        angle_deg = math.degrees(
                            math.acos(np.clip(np.dot(z_axis, u_dir), -1.0, 1.0))
                        )
                    elif np.dot(z_axis, u_dir) < 0:
                        axis = np.array([1.0, 0.0, 0.0])
                        angle_deg = 180.0

                    glBindVertexArray(self.cyl_vao)
                    m_shaft = QtGui.QMatrix4x4()
                    m_shaft.translate(float(base_p[0]), float(base_p[1]), float(base_p[2]))
                    if angle_deg != 0:
                        m_shaft.rotate(angle_deg, float(axis[0]), float(axis[1]), float(axis[2]))
                    m_shaft.scale(shaft_r, shaft_r, float(shaft_len))
                    glUniformMatrix4fv(loc_model, 1, GL_FALSE, m_shaft.data())
                    glUniformMatrix3fv(loc_norm, 1, GL_FALSE, m_shaft.normalMatrix().data())
                    glUniform3f(loc_color, 0.20, 0.85, 0.40)  # Vibrant emerald green
                    glUniform1i(loc_hl, 0)
                    glDrawElements(GL_TRIANGLES, self.cyl_indices_count, GL_UNSIGNED_INT, None)

                    glBindVertexArray(self.cone_vao)
                    head_base = base_p + u_dir * shaft_len
                    m_cone = QtGui.QMatrix4x4()
                    m_cone.translate(float(head_base[0]), float(head_base[1]), float(head_base[2]))
                    if angle_deg != 0:
                        m_cone.rotate(angle_deg, float(axis[0]), float(axis[1]), float(axis[2]))
                    m_cone.scale(cone_r, cone_r, float(head_len))
                    glUniformMatrix4fv(loc_model, 1, GL_FALSE, m_cone.data())
                    glUniformMatrix3fv(loc_norm, 1, GL_FALSE, m_cone.normalMatrix().data())
                    glUniform3f(loc_color, 0.40, 0.95, 0.55)
                    glUniform1i(loc_hl, 0)
                    glDrawElements(GL_TRIANGLES, self.cone_indices_count, GL_UNSIGNED_INT, None)

        # 3b-2. Render QTAIM / AIM Critical Points (BCP cyan, RCP yellow, CCP orange)
        if getattr(self, "show_qtaim_cps", False) and getattr(self, "qtaim_critical_points", None):
            glBindVertexArray(self.sphere_vao)
            for cp in self.qtaim_critical_points:
                # coords in angstrom
                pos = getattr(cp, "coords_angstrom", None)
                if pos is None:
                    continue
                cp_type = getattr(cp, "cp_type", "")
                # Nuclear (3,-3) are already atoms, so emphasize BCP (3,-1), RCP (3,+1), CCP (3,+3)
                if "(3,-1)" in cp_type:
                    # Bond Critical Point: Vibrant cyan/teal sphere
                    col = (0.05, 0.85, 0.85)
                    rad = 0.16
                elif "(3,+1)" in cp_type:
                    # Ring Critical Point: Vibrant amber/yellow sphere
                    col = (0.95, 0.80, 0.10)
                    rad = 0.14
                elif "(3,+3)" in cp_type:
                    # Cage Critical Point: Vibrant purple sphere
                    col = (0.75, 0.25, 0.90)
                    rad = 0.14
                else:
                    # (3,-3) Nuclear Attractor: Small silver marker
                    col = (0.80, 0.80, 0.85)
                    rad = 0.12

                m_cp = QtGui.QMatrix4x4()
                m_cp.translate(float(pos[0]), float(pos[1]), float(pos[2]))
                m_cp.scale(rad)
                glUniformMatrix4fv(loc_model, 1, GL_FALSE, m_cp.data())
                glUniformMatrix3fv(loc_norm, 1, GL_FALSE, m_cp.normalMatrix().data())
                glUniform3f(loc_color, col[0], col[1], col[2])
                glUniform1i(loc_hl, 0)
                glDrawElements(GL_TRIANGLES, self.sphere_indices_count, GL_UNSIGNED_INT, None)

        # 3b-3. Render QTAIM / Bader Gradient Bond Paths (Thin cylinders)
        if getattr(self, "show_qtaim_bond_paths", False) and getattr(
            self, "qtaim_bond_paths", None
        ):
            glBindVertexArray(self.cyl_vao)
            path_col = (0.10, 0.85, 0.65)  # Vibrant emerald/cyan bond path
            shaft_r = 0.035
            z_axis = np.array([0.0, 0.0, 1.0])
            for bpath in self.qtaim_bond_paths:
                if not bpath or len(bpath) < 2:
                    continue
                for seg_i in range(len(bpath) - 1):
                    p1 = np.array(bpath[seg_i], dtype=float)
                    p2 = np.array(bpath[seg_i + 1], dtype=float)
                    v_dir = p2 - p1
                    dist = float(np.linalg.norm(v_dir))
                    if dist < 1e-4:
                        continue
                    u_dir = v_dir / dist
                    cross = np.cross(z_axis, u_dir)
                    c_len = float(np.linalg.norm(cross))
                    if c_len > 1e-6:
                        axis = cross / c_len
                        angle_deg = math.degrees(
                            math.acos(np.clip(float(np.dot(z_axis, u_dir)), -1.0, 1.0))
                        )
                    elif float(np.dot(z_axis, u_dir)) < 0.0:
                        axis = np.array([1.0, 0.0, 0.0])
                        angle_deg = 180.0
                    else:
                        axis = np.array([0.0, 1.0, 0.0])
                        angle_deg = 0.0

                    m_seg = QtGui.QMatrix4x4()
                    m_seg.translate(float(p1[0]), float(p1[1]), float(p1[2]))
                    if angle_deg != 0.0:
                        m_seg.rotate(angle_deg, float(axis[0]), float(axis[1]), float(axis[2]))
                    m_seg.scale(shaft_r, shaft_r, dist)

                    glUniformMatrix4fv(loc_model, 1, GL_FALSE, m_seg.data())
                    glUniformMatrix3fv(loc_norm, 1, GL_FALSE, m_seg.normalMatrix().data())
                    glUniform3f(loc_color, path_col[0], path_col[1], path_col[2])
                    glUniform1i(loc_hl, 0)
                    glDrawElements(GL_TRIANGLES, self.cyl_indices_count, GL_UNSIGNED_INT, None)

        glBindVertexArray(0)
        glUseProgram(0)

        # 3b-4. SSAO + Depth-Fog Screen-Space Post-Pass
        if use_ssao_pass:
            glBindFramebuffer(GL_FRAMEBUFFER, prev_fbo)
            glViewport(0, 0, fb_w, fb_h)
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            glDisable(GL_BLEND)
            # Write scene depth from depth texture into default FBO via GL_ALWAYS so transparent surfaces occlude properly
            glDepthFunc(GL_ALWAYS)
            glDepthMask(GL_TRUE)
            glUseProgram(self.ssao_program)

            inv_proj, _ = proj_mat.inverted()
            glUniformMatrix4fv(
                glGetUniformLocation(self.ssao_program, "u_inv_proj"),
                1,
                GL_FALSE,
                inv_proj.data(),
            )
            glUniform2f(
                glGetUniformLocation(self.ssao_program, "u_texel_size"),
                1.0 / float(fb_w),
                1.0 / float(fb_h),
            )
            glUniform1i(
                glGetUniformLocation(self.ssao_program, "u_enable_ssao"),
                1 if getattr(self, "enable_ssao", True) else 0,
            )
            glUniform1i(
                glGetUniformLocation(self.ssao_program, "u_depth_cue"),
                1 if getattr(self, "use_depth_cueing", True) else 0,
            )
            glUniform3f(
                glGetUniformLocation(self.ssao_program, "u_bg_color"),
                bg_rgb[0],
                bg_rgb[1],
                bg_rgb[2],
            )
            glUniform1f(
                glGetUniformLocation(self.ssao_program, "u_cam_dist"),
                float(getattr(self, "zoom", 15.0)),
            )

            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, self._ssao_color_tex)
            glUniform1i(glGetUniformLocation(self.ssao_program, "u_color_tex"), 0)

            glActiveTexture(GL_TEXTURE1)
            glBindTexture(GL_TEXTURE_2D, self._ssao_depth_tex)
            glUniform1i(glGetUniformLocation(self.ssao_program, "u_depth_tex"), 1)

            glBindVertexArray(self.ssao_quad_vao)
            glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_INT, None)
            glBindVertexArray(0)
            glActiveTexture(GL_TEXTURE1)
            glBindTexture(GL_TEXTURE_2D, 0)
            glActiveTexture(GL_TEXTURE0)
            glBindTexture(GL_TEXTURE_2D, 0)
            glUseProgram(0)
            glDepthFunc(GL_LESS)
            glEnable(GL_BLEND)
            glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE)

        # 3c. Render 3D Volumetric Isosurfaces (Molecular Orbitals / ESP / Density)
        if getattr(self, "_retired_surface_gl_caches", None):
            for old_vao, old_vbo, old_ebo, _ in self._retired_surface_gl_caches:
                try:
                    glDeleteVertexArrays(1, [int(old_vao)])
                    glDeleteBuffers(2, [int(old_vbo), int(old_ebo)])
                except Exception as e:
                    log.debug("Failed deleting old GL buffers: %s", e)
            self._retired_surface_gl_caches.clear()
        active_surfaces = getattr(self, "active_isosurfaces", [])
        if active_surfaces:
            glUseProgram(self.surface_program)
            loc_s_proj = glGetUniformLocation(self.surface_program, "u_proj")
            loc_s_view = glGetUniformLocation(self.surface_program, "u_view")
            loc_s_col = glGetUniformLocation(self.surface_program, "u_color")
            loc_s_light = glGetUniformLocation(self.surface_program, "u_light_pos")
            loc_s_view_pos = glGetUniformLocation(self.surface_program, "u_view_pos")
            loc_s_opacity = glGetUniformLocation(self.surface_program, "u_opacity")
            loc_s_use_vcol = glGetUniformLocation(self.surface_program, "u_use_vertex_color")

            glUniformMatrix4fv(loc_s_proj, 1, GL_FALSE, proj_mat.data())
            glUniformMatrix4fv(loc_s_view, 1, GL_FALSE, view_mat.data())
            glUniform3f(
                loc_s_light,
                cam_world_pos[0] + 15.0,
                cam_world_pos[1] + 25.0,
                cam_world_pos[2] + 20.0,
            )
            glUniform3f(loc_s_view_pos, cam_world_pos[0], cam_world_pos[1], cam_world_pos[2])
            opacity = getattr(self, "surface_opacity", 0.82)
            glUniform1f(loc_s_opacity, float(opacity))

            # Enable blending for transparent orbital lobes.
            # Use glBlendFuncSeparate so RGB blends smoothly while alpha remains opaque (1.0),
            # preventing desktop / background windows from bleeding through transparent lobes.
            glEnable(GL_BLEND)
            if getattr(self, "transparent_bg", False):
                glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            else:
                glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE)

            # Disable depth writes during transparent surface rendering to eliminate Z-fighting & flicker.
            # Depth testing remains enabled so atoms and bonds inside the orbital are properly occluded.
            glDepthMask(GL_FALSE)

            mesh_style = getattr(self, "surface_mesh_style", "Solid")  # "Solid", "Wireframe"
            if mesh_style == "Wireframe":
                glPolygonMode(GL_FRONT_AND_BACK, GL_LINE)
            else:
                glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

            # Two-pass rendering for transparent solid meshes:
            # Pass 1: Render back-faces (cull front)
            # Pass 2: Render front-faces (cull back)
            # This ensures front and back transparent lobes blend consistently from any camera angle without flicker.
            passes = ["back", "front"] if mesh_style != "Wireframe" else ["both"]
            if mesh_style != "Wireframe":
                glEnable(GL_CULL_FACE)

            for p in passes:
                if p == "back":
                    glCullFace(GL_FRONT)
                elif p == "front":
                    glCullFace(GL_BACK)

                for mesh_obj in active_surfaces:
                    has_vcol = getattr(mesh_obj, "vertex_colors", None) is not None and len(
                        mesh_obj.vertex_colors
                    ) == len(mesh_obj.vertices)
                    glUniform1i(loc_s_use_vcol, 1 if has_vcol else 0)
                    glUniform3f(
                        loc_s_col,
                        float(mesh_obj.color[0]),
                        float(mesh_obj.color[1]),
                        float(mesh_obj.color[2]),
                    )

                    # Cache VAO / VBO / EBO on mesh_obj so rotating the camera does not re-upload meshes to GPU every frame
                    gl_cache = getattr(mesh_obj, "_gl_cache", None)
                    if gl_cache is None:
                        vao = glGenVertexArrays(1)
                        glBindVertexArray(vao)

                        vbo = glGenBuffers(1)
                        glBindBuffer(GL_ARRAY_BUFFER, vbo)
                        stride = 9 * 4 if has_vcol else 6 * 4
                        packed_v = np.empty(
                            (len(mesh_obj.vertices), 9 if has_vcol else 6), dtype=np.float32
                        )
                        packed_v[:, 0:3] = mesh_obj.vertices
                        packed_v[:, 3:6] = mesh_obj.normals
                        if has_vcol:
                            packed_v[:, 6:9] = mesh_obj.vertex_colors
                        glBufferData(GL_ARRAY_BUFFER, packed_v.nbytes, packed_v, GL_STATIC_DRAW)

                        ebo = glGenBuffers(1)
                        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
                        faces_flat = mesh_obj.faces.flatten().astype(np.uint32)
                        glBufferData(
                            GL_ELEMENT_ARRAY_BUFFER, faces_flat.nbytes, faces_flat, GL_STATIC_DRAW
                        )

                        glEnableVertexAttribArray(0)
                        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(0))
                        glEnableVertexAttribArray(1)
                        glVertexAttribPointer(
                            1, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(3 * 4)
                        )
                        if has_vcol:
                            glEnableVertexAttribArray(2)
                            glVertexAttribPointer(
                                2, 3, GL_FLOAT, GL_FALSE, stride, ctypes.c_void_p(6 * 4)
                            )

                        gl_cache = (vao, vbo, ebo, len(faces_flat))
                        try:
                            mesh_obj._gl_cache = gl_cache
                        except Exception as e:
                            log.debug("Failed to cache GL buffers on mesh_obj: %s", e)
                    else:
                        vao, vbo, ebo, n_indices = gl_cache
                        glBindVertexArray(vao)

                    glDrawElements(GL_TRIANGLES, gl_cache[3], GL_UNSIGNED_INT, None)
                    glBindVertexArray(0)

            if mesh_style != "Wireframe":
                glDisable(GL_CULL_FACE)
            else:
                glPolygonMode(GL_FRONT_AND_BACK, GL_FILL)

            # Re-enable depth writes for subsequent 3D passes / overlays
            glDepthMask(GL_TRUE)
            glUseProgram(0)

        # In clean PNG export mode, render strictly the 3D molecule (no 2D labels, rings, or HUD badges)
        if clean_export:
            return

        self._paint_2d_overlays(proj_mat, view_mat, render_coords, active_surfaces, charges_arr)

    # Mouse & Keyboard interaction
