"""2D QPainter HUD, measurement badges, PBC wireframe, and drop-target overlays for MoleculeViewer."""

import math
from typing import Any, Dict, List, Optional

import numpy as np
from PyQt6 import QtCore, QtGui

from .elements import get_color, get_cov_radius


class ViewerOverlaysMixin:
    """Mixin providing 2D QPainter HUD overlays drawn after the 3D OpenGL pass."""

    def _paint_2d_overlays(
        self,
        proj_mat: QtGui.QMatrix4x4,
        view_mat: QtGui.QMatrix4x4,
        render_coords: np.ndarray,
        active_surfaces: List[Any],
        charges_arr: Optional[np.ndarray],
    ) -> None:
        # Rubber-band selection rectangle
        if (
            getattr(self, "band_active", False)
            and self.band_start is not None
            and self.band_current is not None
        ):
            bp = QtGui.QPainter(self)
            bp.setPen(QtGui.QPen(QtGui.QColor(80, 190, 255), 1, QtCore.Qt.PenStyle.DashLine))
            bp.setBrush(QtGui.QColor(80, 190, 255, 45))
            bp.drawRect(QtCore.QRect(self.band_start, self.band_current).normalized())
            bp.end()

        # 4. Render 2D overlays (Atom labels & indices, active status banners, selection rings)
        is_white_vp = getattr(self, "bg_color_mode", "dark") == "white"
        has_selection = (
            (self.selected_atom_idx is not None)
            or bool(self.multi_selected)
            or (self.selected_bond is not None)
        )
        frozen_set = set(getattr(self, "frozen_atoms", set()) or set())
        surface_extrema = []
        for s in active_surfaces:
            if getattr(s, "show_extrema_labels", False) and getattr(s, "extrema_points", None):
                surface_extrema.extend(s.extrema_points)

        if (
            has_selection
            or bool(frozen_set)
            or bool(active_surfaces)
            or self.show_labels
            or self.show_indices
            or self.show_charges
            or self.show_dipole
            or getattr(self, "show_bond_lengths", False)
            or getattr(self, "show_axis_triad", True)
            or getattr(self, "show_scale_bar", False)
            or (
                getattr(self, "show_unit_cell", True)
                and getattr(self, "unit_cell", None) is not None
            )
            or self.vibrating
            or self.partial_reorder_mode
            or self.reordering_active
            or self.picking_active
            or surface_extrema
            or bool(getattr(self, "tweezers_active", False))
            or bool(getattr(self, "atom_move_drag_active", False))
            or (
                getattr(self, "show_steric_overlay", False)
                and getattr(self, "steric_overlay", None) is not None
            )
            or (
                getattr(self, "show_symmetry_elements", False)
                and getattr(self, "symmetry_overlay", None) is not None
            )
        ):
            painter = QtGui.QPainter(self)
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            painter.setFont(QtGui.QFont("DejaVu Sans", 9, QtGui.QFont.Weight.Bold))
            fm = painter.fontMetrics()

            mvp = proj_mat * view_mat
            w = self.width()
            h = self.height()

            # Render Periodic Boundary Conditions (PBC) Unit Cell wireframe & axis labels
            if (
                getattr(self, "show_unit_cell", True)
                and getattr(self, "unit_cell", None) is not None
            ):
                uc = self.unit_cell
                edges = uc.get_box_edges() if hasattr(uc, "get_box_edges") else []
                is_white_vp = self.bg_color_mode == "white" and not self.transparent_bg

                pen_a = QtGui.QPen(QtGui.QColor("#ef4444"), 2.2)
                pen_b = QtGui.QPen(QtGui.QColor("#10b981"), 2.2)
                pen_c = QtGui.QPen(QtGui.QColor("#3b82f6"), 2.2)
                pen_box = QtGui.QPen(
                    QtGui.QColor("#94a3b8" if is_white_vp else "#475569"),
                    1.4,
                    QtCore.Qt.PenStyle.DashLine,
                )

                origin_pt = getattr(uc, "origin", (0.0, 0.0, 0.0))
                for start_pt, end_pt, ax_label in edges:
                    p4_s = mvp * QtGui.QVector4D(
                        float(start_pt[0]), float(start_pt[1]), float(start_pt[2]), 1.0
                    )
                    p4_e = mvp * QtGui.QVector4D(
                        float(end_pt[0]), float(end_pt[1]), float(end_pt[2]), 1.0
                    )
                    if p4_s.w() <= 0.05 or p4_e.w() <= 0.05:
                        continue
                    ndc_s = p4_s / p4_s.w()
                    ndc_e = p4_e / p4_e.w()
                    sx_s = int((ndc_s.x() * 0.5 + 0.5) * w)
                    sy_s = int((-ndc_s.y() * 0.5 + 0.5) * h)
                    sx_e = int((ndc_e.x() * 0.5 + 0.5) * w)
                    sy_e = int((-ndc_e.y() * 0.5 + 0.5) * h)

                    is_origin_edge = np.allclose(start_pt, origin_pt, atol=1e-5)
                    if is_origin_edge and ax_label == "a":
                        painter.setPen(pen_a)
                    elif is_origin_edge and ax_label == "b":
                        painter.setPen(pen_b)
                    elif is_origin_edge and ax_label == "c":
                        painter.setPen(pen_c)
                    else:
                        painter.setPen(pen_box)

                    painter.drawLine(sx_s, sy_s, sx_e, sy_e)

                    if is_origin_edge:
                        painter.setFont(QtGui.QFont("DejaVu Sans", 9, QtGui.QFont.Weight.Bold))
                        if ax_label == "a":
                            painter.setPen(QtGui.QColor("#dc2626"))
                            painter.drawText(sx_e + 5, sy_e - 5, "a")
                        elif ax_label == "b":
                            painter.setPen(QtGui.QColor("#059669"))
                            painter.drawText(sx_e + 5, sy_e - 5, "b")
                        elif ax_label == "c":
                            painter.setPen(QtGui.QColor("#2563eb"))
                            painter.drawText(sx_e + 5, sy_e - 5, "c")

            # Render glowing high-contrast selection rings & frozen constraint rings around atoms
            if (has_selection or bool(frozen_set)) and len(render_coords) == len(self.symbols):
                for i in range(len(self.symbols)):
                    is_prim = i == self.selected_atom_idx
                    is_multi = i in self.multi_selected
                    is_froz = i in frozen_set
                    if not (is_prim or is_multi or is_froz):
                        continue
                    pos = render_coords[i]
                    p4 = mvp * QtGui.QVector4D(float(pos[0]), float(pos[1]), float(pos[2]), 1.0)
                    if p4.w() <= 0.05:
                        continue
                    ndc = p4 / p4.w()
                    sx = int((ndc.x() * 0.5 + 0.5) * w)
                    sy = int((-ndc.y() * 0.5 + 0.5) * h)
                    cov_r = get_cov_radius(self.symbols[i])
                    r_px = max(13.0, (cov_r / max(self.zoom, 1.0)) * h * 0.45)

                    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                    if is_froz:
                        # Frozen atom constraint halo (dashed icy blue-violet ring)
                        froz_pen = QtGui.QPen(
                            QtGui.QColor(99, 102, 241, 215), 2.2, QtCore.Qt.PenStyle.DashLine
                        )
                        painter.setPen(froz_pen)
                        painter.drawEllipse(QtCore.QPoint(sx, sy), int(r_px + 9), int(r_px + 9))
                    if is_prim:
                        # Primary: bright radiant gold ring + 4 tick marks
                        painter.setPen(QtGui.QPen(QtGui.QColor(250, 204, 21, 55), 7))
                        painter.drawEllipse(QtCore.QPoint(sx, sy), int(r_px + 7), int(r_px + 7))
                        painter.setPen(QtGui.QPen(QtGui.QColor(254, 240, 138), 2.5))
                        painter.drawEllipse(QtCore.QPoint(sx, sy), int(r_px + 5), int(r_px + 5))
                        painter.setPen(QtGui.QPen(QtGui.QColor(234, 179, 8), 2.0))
                        d_in = r_px + 3
                        d_out = r_px + 9
                        for ang in (45, 135, 225, 315):
                            rad = math.radians(ang)
                            x1 = int(sx + d_in * math.cos(rad))
                            y1 = int(sy + d_in * math.sin(rad))
                            x2 = int(sx + d_out * math.cos(rad))
                            y2 = int(sy + d_out * math.sin(rad))
                            painter.drawLine(x1, y1, x2, y2)
                    elif is_multi:
                        # Secondary: vibrant cyan ring
                        painter.setPen(QtGui.QPen(QtGui.QColor(56, 189, 248, 55), 5))
                        painter.drawEllipse(QtCore.QPoint(sx, sy), int(r_px + 6), int(r_px + 6))
                        painter.setPen(QtGui.QPen(QtGui.QColor(186, 230, 253), 2.0))
                        painter.drawEllipse(QtCore.QPoint(sx, sy), int(r_px + 4), int(r_px + 4))

            # Render 3D Elastic Strain Tether & Spring Line while dragging in Tweezers mode
            if (
                getattr(self, "atom_move_drag_active", False)
                and getattr(self, "atom_move_drag_idx", None) is not None
                and hasattr(self, "atom_move_drag_start_coord")
                and len(render_coords) == len(self.symbols)
            ):
                drag_i = self.atom_move_drag_idx
                if 0 <= drag_i < len(render_coords):
                    curr_pt = render_coords[drag_i]
                    orig_pt = self.atom_move_drag_start_coord
                    p4_curr = mvp * QtGui.QVector4D(
                        float(curr_pt[0]), float(curr_pt[1]), float(curr_pt[2]), 1.0
                    )
                    p4_orig = mvp * QtGui.QVector4D(
                        float(orig_pt[0]), float(orig_pt[1]), float(orig_pt[2]), 1.0
                    )
                    if p4_curr.w() > 0.05 and p4_orig.w() > 0.05:
                        ndc_c = p4_curr / p4_curr.w()
                        ndc_o = p4_orig / p4_orig.w()
                        sc_x = int((ndc_c.x() * 0.5 + 0.5) * w)
                        sc_y = int((-ndc_c.y() * 0.5 + 0.5) * h)
                        so_x = int((ndc_o.x() * 0.5 + 0.5) * w)
                        so_y = int((-ndc_o.y() * 0.5 + 0.5) * h)

                        dist_ang = float(np.linalg.norm(curr_pt - orig_pt))
                        if dist_ang > 0.05:
                            # Dynamic color: Green (0 Å) -> Yellow (0.8 Å) -> Red (> 1.5 Å)
                            t_strain = min(1.0, max(0.0, dist_ang / 1.6))
                            red = int(min(255, t_strain * 2.0 * 255))
                            green = int(min(255, (1.0 - max(0.0, t_strain - 0.5) * 2.0) * 255))
                            strain_col = QtGui.QColor(red, green, 40)

                            # Draw tether dashed line
                            pen_tether = QtGui.QPen(strain_col, 2.4, QtCore.Qt.PenStyle.DashLine)
                            painter.setPen(pen_tether)
                            painter.drawLine(so_x, so_y, sc_x, sc_y)

                            # Draw origin anchor ring
                            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                            painter.setPen(
                                QtGui.QPen(
                                    QtGui.QColor(
                                        strain_col.red(), strain_col.green(), strain_col.blue(), 180
                                    ),
                                    1.5,
                                )
                            )
                            painter.drawEllipse(QtCore.QPoint(so_x, so_y), 6, 6)

                            # Strain badge at midpoint
                            mid_x = (sc_x + so_x) // 2
                            mid_y = (sc_y + so_y) // 2
                            badge_txt = f"Δr = {dist_ang:.2f} Å"
                            painter.setFont(QtGui.QFont("DejaVu Sans", 8, QtGui.QFont.Weight.Bold))
                            bw = painter.fontMetrics().horizontalAdvance(badge_txt) + 8
                            bh = painter.fontMetrics().height() + 4
                            b_rect = QtCore.QRect(mid_x - bw // 2, mid_y - bh // 2, bw, bh)
                            painter.setBrush(QtGui.QColor(15, 23, 42, 220))
                            painter.setPen(QtGui.QPen(strain_col, 1.2))
                            painter.drawRoundedRect(b_rect, 4, 4)
                            painter.setPen(QtGui.QColor("#ffffff"))
                            painter.drawText(b_rect, QtCore.Qt.AlignmentFlag.AlignCenter, badge_txt)

            if self.show_labels or self.show_indices or self.show_charges or bool(frozen_set):
                for i, (sym, pos) in enumerate(zip(self.symbols, render_coords)):
                    if not (
                        self.show_labels
                        or self.show_indices
                        or self.show_charges
                        or (i in frozen_set)
                    ):
                        continue
                    p4 = mvp * QtGui.QVector4D(float(pos[0]), float(pos[1]), float(pos[2]), 1.0)
                    if p4.w() <= 0.05:
                        continue
                    ndc = p4 / p4.w()
                    screen_x = int((ndc.x() * 0.5 + 0.5) * w)
                    screen_y = int((-ndc.y() * 0.5 + 0.5) * h)

                    label_text = ""
                    if self.reordering_active:
                        if i in self.reorder_list:
                            order_num = self.reorder_list.index(i) + 1
                            label_text = f"#{order_num} ({sym})"
                        else:
                            label_text = f"{sym}{i + 1}"
                    elif self.show_labels and self.show_indices:
                        label_text = f"{sym}{i + 1}"
                    elif self.show_labels:
                        label_text = sym
                    elif self.show_indices:
                        label_text = f"{i + 1}"
                    if self.show_charges and charges_arr is not None and i < len(charges_arr):
                        q_str = f"{charges_arr[i]:+.2f}e"
                        label_text = f"{label_text} ({q_str})" if label_text else q_str
                    if i in frozen_set:
                        label_text = (
                            f"{label_text} 🔒".strip() if label_text else f"{sym}{i + 1} 🔒"
                        )

                    # Role tag when feature box is clicked in Z-Matrix
                    if i in self.highlighted_feature_atoms:
                        role_name = self.highlighted_feature_atoms[i].capitalize()
                        label_text = f"[{role_name}] {label_text}"

                    # Text pill styling: high-contrast background and crisp border adapted to dark/white viewport
                    is_white_vp = getattr(self, "bg_color_mode", "dark") == "white"
                    if is_white_vp:
                        bg_color = QtGui.QColor(248, 250, 252, 235)  # Light porcelain background
                        border_color = QtGui.QColor("#0284c7")
                        text_color = QtGui.QColor("#0f172a")  # Deep charcoal
                    else:
                        bg_color = QtGui.QColor(15, 23, 42, 220)  # Dark slate semi-transparent
                        border_color = QtGui.QColor("#38bdf8")
                        text_color = QtGui.QColor("#ffffff")

                    if self.partial_reorder_mode and i in self.partial_reorder_picks:
                        step_idx = self.partial_reorder_picks.index(i)
                        role = (
                            ["Target", "Bond", "Angle", "Dihedral"][step_idx]
                            if step_idx < 4
                            else f"#{step_idx + 1}"
                        )
                        label_text = f"[{role}] {sym}{i + 1}"
                        text_color = (
                            QtGui.QColor("#854d0e") if is_white_vp else QtGui.QColor("#fef08a")
                        )
                        border_color = (
                            QtGui.QColor("#d97706") if is_white_vp else QtGui.QColor("#f59e0b")
                        )
                        bg_color = (
                            QtGui.QColor(254, 243, 199, 240)
                            if is_white_vp
                            else QtGui.QColor(69, 26, 3, 230)
                        )
                    elif i in self.highlighted_feature_atoms:
                        role = self.highlighted_feature_atoms[i]
                        if role == "target":
                            text_color = (
                                QtGui.QColor("#854d0e") if is_white_vp else QtGui.QColor("#fef08a")
                            )
                            border_color = (
                                QtGui.QColor("#ca8a04") if is_white_vp else QtGui.QColor("#eab308")
                            )
                            bg_color = (
                                QtGui.QColor(254, 249, 195, 240)
                                if is_white_vp
                                else QtGui.QColor(50, 40, 5, 235)
                            )
                        elif role == "bond":
                            text_color = (
                                QtGui.QColor("#0e7490") if is_white_vp else QtGui.QColor("#a5f3fc")
                            )
                            border_color = (
                                QtGui.QColor("#0891b2") if is_white_vp else QtGui.QColor("#06b6d4")
                            )
                            bg_color = (
                                QtGui.QColor(207, 250, 254, 240)
                                if is_white_vp
                                else QtGui.QColor(8, 47, 73, 235)
                            )
                        elif role == "angle":
                            text_color = (
                                QtGui.QColor("#86198f") if is_white_vp else QtGui.QColor("#f5d0fe")
                            )
                            border_color = (
                                QtGui.QColor("#a21caf") if is_white_vp else QtGui.QColor("#c026d3")
                            )
                            bg_color = (
                                QtGui.QColor(250, 232, 255, 240)
                                if is_white_vp
                                else QtGui.QColor(59, 7, 100, 235)
                            )
                        elif role == "dihedral":
                            text_color = (
                                QtGui.QColor("#9a3412") if is_white_vp else QtGui.QColor("#fed7aa")
                            )
                            border_color = (
                                QtGui.QColor("#ea580c") if is_white_vp else QtGui.QColor("#f97316")
                            )
                            bg_color = (
                                QtGui.QColor(255, 237, 213, 240)
                                if is_white_vp
                                else QtGui.QColor(67, 20, 7, 235)
                            )
                    elif self.reordering_active and i in self.reorder_list:
                        text_color = (
                            QtGui.QColor("#15803d") if is_white_vp else QtGui.QColor("#86efac")
                        )
                        border_color = (
                            QtGui.QColor("#16a34a") if is_white_vp else QtGui.QColor("#22c55e")
                        )
                        if is_white_vp:
                            bg_color = QtGui.QColor(220, 252, 231, 240)
                    elif i in self.picked_references:
                        text_color = (
                            QtGui.QColor("#15803d") if is_white_vp else QtGui.QColor("#86efac")
                        )
                        border_color = (
                            QtGui.QColor("#16a34a") if is_white_vp else QtGui.QColor("#22c55e")
                        )
                        if is_white_vp:
                            bg_color = QtGui.QColor(220, 252, 231, 240)
                    elif i == self.selected_atom_idx:
                        text_color = (
                            QtGui.QColor("#854d0e") if is_white_vp else QtGui.QColor("#fef08a")
                        )
                        border_color = (
                            QtGui.QColor("#d97706") if is_white_vp else QtGui.QColor("#fbbf24")
                        )
                        if is_white_vp:
                            bg_color = QtGui.QColor(254, 243, 199, 245)
                    elif i in self.multi_selected:
                        text_color = (
                            QtGui.QColor("#0369a1") if is_white_vp else QtGui.QColor("#a5f3fc")
                        )
                        border_color = (
                            QtGui.QColor("#0284c7") if is_white_vp else QtGui.QColor("#38bdf8")
                        )
                        if is_white_vp:
                            bg_color = QtGui.QColor(224, 242, 254, 245)
                    else:
                        text_color = (
                            QtGui.QColor("#0f172a") if is_white_vp else QtGui.QColor("#f1f5f9")
                        )
                        border_color = (
                            QtGui.QColor(148, 163, 184, 200)
                            if is_white_vp
                            else QtGui.QColor(100, 116, 139, 180)
                        )

                    # Draw pill background
                    t_w = fm.horizontalAdvance(label_text)
                    t_h = fm.height()
                    pill_x = screen_x + 8
                    pill_y = screen_y - t_h - 2
                    pill_rect = QtCore.QRect(pill_x, pill_y, t_w + 10, t_h + 4)

                    painter.setBrush(bg_color)
                    painter.setPen(QtGui.QPen(border_color, 1.2))
                    painter.drawRoundedRect(pill_rect, 4, 4)

                    painter.setPen(text_color)
                    painter.drawText(pill_x + 5, pill_y + t_h - 1, label_text)

            # Render Chemcraft-style "Show All Bond Lengths" 3D overlays at bond midpoints
            if (
                getattr(self, "show_bond_lengths", False)
                and self.bonds
                and len(render_coords) == len(self.symbols)
            ):
                bl_font = QtGui.QFont("DejaVu Sans", 8, QtGui.QFont.Weight.Bold)
                painter.setFont(bl_font)
                bl_fm = painter.fontMetrics()
                vp_w = float(self.width())
                vp_h = float(self.height())
                for i1, i2 in self.bonds:
                    if not (0 <= i1 < len(render_coords) and 0 <= i2 < len(render_coords)):
                        continue
                    p1_arr = render_coords[i1]
                    p2_arr = render_coords[i2]
                    mid = 0.5 * (p1_arr + p2_arr)
                    p4 = mvp * QtGui.QVector4D(float(mid[0]), float(mid[1]), float(mid[2]), 1.0)
                    if p4.w() <= 0.05:
                        continue
                    ndc = p4 / p4.w()
                    sx = int((ndc.x() * 0.5 + 0.5) * vp_w)
                    sy = int((-ndc.y() * 0.5 + 0.5) * vp_h)
                    dist_val = float(np.linalg.norm(p2_arr - p1_arr))
                    bl_txt = f"{dist_val:.3f} Å"
                    tw = bl_fm.horizontalAdvance(bl_txt)
                    th = bl_fm.height()
                    bx = sx - tw // 2 - 4
                    by = sy - th // 2 - 2
                    b_rect = QtCore.QRect(bx, by, tw + 8, th + 4)
                    if is_white_vp:
                        painter.setBrush(QtGui.QColor(255, 255, 255, 225))
                        painter.setPen(QtGui.QPen(QtGui.QColor(15, 118, 110, 210), 1.2))
                    else:
                        painter.setBrush(QtGui.QColor(18, 22, 34, 215))
                        painter.setPen(QtGui.QPen(QtGui.QColor(56, 189, 248, 200), 1.2))
                    painter.drawRoundedRect(b_rect, 4, 4)
                    painter.setPen(
                        QtGui.QColor(15, 23, 42) if is_white_vp else QtGui.QColor(186, 230, 253)
                    )
                    painter.drawText(bx + 4, by + th - 2, bl_txt)
                painter.setFont(QtGui.QFont("DejaVu Sans", 9, QtGui.QFont.Weight.Bold))

            # Render GaussView-style 3D floating measurement overlays (Distance, Angle, Dihedral)
            active_measurements = []
            if self.show_measurements and len(self.multi_selected) >= 2:
                active_measurements.append(list(self.multi_selected))
            for pm in getattr(self, "pinned_measurements", []):
                if pm not in active_measurements:
                    active_measurements.append(pm)

            if active_measurements and len(render_coords) == len(self.symbols):

                def _proj_pos(pos_arr):
                    p4 = mvp * QtGui.QVector4D(
                        float(pos_arr[0]), float(pos_arr[1]), float(pos_arr[2]), 1.0
                    )
                    if p4.w() <= 0.05:
                        return None
                    ndc = p4 / p4.w()
                    vp_w = float(self.width())
                    vp_h = float(self.height())
                    return int((ndc.x() * 0.5 + 0.5) * vp_w), int((-ndc.y() * 0.5 + 0.5) * vp_h)

                def _draw_badge(sx, sy, text, border_col_hex, bg_alpha=230):
                    b_font = QtGui.QFont("DejaVu Sans", 9, QtGui.QFont.Weight.Bold)
                    painter.setFont(b_font)
                    b_fm = painter.fontMetrics()
                    tw = b_fm.horizontalAdvance(text)
                    th = b_fm.height()
                    bx = sx - tw // 2 - 6
                    by = sy - th // 2 - 3
                    b_rect = QtCore.QRect(bx, by, tw + 12, th + 6)
                    if is_white_vp:
                        painter.setBrush(QtGui.QColor(248, 250, 252, 240))
                        painter.setPen(QtGui.QPen(QtGui.QColor(border_col_hex), 1.5))
                        painter.drawRoundedRect(b_rect, 5, 5)
                        painter.setPen(QtGui.QColor("#0f172a"))
                    else:
                        painter.setBrush(QtGui.QColor(15, 23, 42, bg_alpha))
                        painter.setPen(QtGui.QPen(QtGui.QColor(border_col_hex), 1.5))
                        painter.drawRoundedRect(b_rect, 5, 5)
                        painter.setPen(QtGui.QColor("#ffffff"))
                    painter.drawText(bx + 6, by + th - 2, text)

                for meas in active_measurements:
                    k_sel = len(meas)
                    if not all(0 <= idx < len(render_coords) for idx in meas):
                        continue

                    if k_sel == 2:
                        a, b = meas[0], meas[1]
                        pa, pb = render_coords[a], render_coords[b]
                        dist = float(np.linalg.norm(pa - pb))
                        s_a = _proj_pos(pa)
                        s_b = _proj_pos(pb)
                        if s_a and s_b:
                            painter.setPen(
                                QtGui.QPen(
                                    QtGui.QColor(56, 189, 248, 200),
                                    2.0,
                                    QtCore.Qt.PenStyle.DashLine,
                                )
                            )
                            painter.drawLine(s_a[0], s_a[1], s_b[0], s_b[1])
                            s_mid = _proj_pos((pa + pb) * 0.5)
                            if s_mid:
                                # Educational reference: color-code if bond length is strained or clashing
                                badge_col = "#38bdf8"
                                if dist < 0.70:
                                    badge_col = "#ef4444"  # Severe clash (red)
                                elif dist < 0.95:
                                    badge_col = "#f59e0b"  # Short bond (amber)
                                _draw_badge(s_mid[0], s_mid[1], f"{dist:.3f} Å", badge_col)

                    elif k_sel == 3:
                        a, b, c = meas[0], meas[1], meas[2]
                        pa, pb, pc = render_coords[a], render_coords[b], render_coords[c]
                        v1 = pa - pb
                        v2 = pc - pb
                        cos_th = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
                        deg = float(math.degrees(math.acos(np.clip(cos_th, -1.0, 1.0))))
                        s_a, s_b, s_c = _proj_pos(pa), _proj_pos(pb), _proj_pos(pc)
                        if s_a and s_b and s_c:
                            painter.setPen(
                                QtGui.QPen(
                                    QtGui.QColor(192, 38, 211, 200),
                                    2.0,
                                    QtCore.Qt.PenStyle.DashLine,
                                )
                            )
                            painter.drawLine(s_a[0], s_a[1], s_b[0], s_b[1])
                            painter.drawLine(s_c[0], s_c[1], s_b[0], s_b[1])
                            u1 = v1 / (np.linalg.norm(v1) + 1e-12)
                            u2 = v2 / (np.linalg.norm(v2) + 1e-12)
                            bisect = u1 + u2
                            norm_b = np.linalg.norm(bisect)
                            pos_badge = (
                                pb + (bisect / norm_b) * 0.65
                                if norm_b > 1e-5
                                else pb + np.array([0.0, 0.5, 0.0])
                            )
                            s_badge = _proj_pos(pos_badge) or (s_b[0] + 25, s_b[1] - 25)
                            # Educational hint: compare with ideal tetrahedral (109.5°), planar (120°), or linear (180°)
                            ref_txt = ""
                            if abs(deg - 109.5) <= 3.5:
                                ref_txt = " (~sp³)"
                            elif abs(deg - 120.0) <= 3.5:
                                ref_txt = " (~sp²)"
                            elif abs(deg - 180.0) <= 3.5:
                                ref_txt = " (~sp)"
                            _draw_badge(
                                s_badge[0], s_badge[1], f"θ = {deg:.1f}°{ref_txt}", "#c026d3"
                            )

                    elif k_sel >= 4:
                        a, b, c, d = meas[:4]
                        pa, pb, pc, pd = (
                            render_coords[a],
                            render_coords[b],
                            render_coords[c],
                            render_coords[d],
                        )
                        b0 = -1.0 * (pb - pa)
                        b1 = pc - pb
                        b2 = pd - pc
                        b1_u = b1 / (np.linalg.norm(b1) + 1e-12)
                        v_vec = b0 - np.dot(b0, b1_u) * b1_u
                        w_vec = b2 - np.dot(b2, b1_u) * b1_u
                        deg = float(
                            math.degrees(
                                math.atan2(
                                    np.dot(np.cross(b1_u, v_vec), w_vec), np.dot(v_vec, w_vec)
                                )
                            )
                        )
                        s_a, s_b, s_c, s_d = (
                            _proj_pos(pa),
                            _proj_pos(pb),
                            _proj_pos(pc),
                            _proj_pos(pd),
                        )
                        if s_a and s_b and s_c and s_d:
                            painter.setPen(
                                QtGui.QPen(
                                    QtGui.QColor(249, 115, 22, 200),
                                    2.0,
                                    QtCore.Qt.PenStyle.DashLine,
                                )
                            )
                            painter.drawLine(s_a[0], s_a[1], s_b[0], s_b[1])
                            painter.drawLine(s_b[0], s_b[1], s_c[0], s_c[1])
                            painter.drawLine(s_c[0], s_c[1], s_d[0], s_d[1])
                            s_mid = _proj_pos((pb + pc) * 0.5)
                            if s_mid:
                                _draw_badge(s_mid[0], s_mid[1], f"φ = {deg:.1f}°", "#f97316")

            # Render Multiwfn-style Surface Extrema (V_min, V_max, ALIE min)
            if surface_extrema:
                painter.setFont(QtGui.QFont("DejaVu Sans", 8, QtGui.QFont.Weight.Bold))
                e_fm = painter.fontMetrics()
                for ext in surface_extrema[:16]:
                    pos = ext["pos"]
                    p4 = mvp * QtGui.QVector4D(float(pos[0]), float(pos[1]), float(pos[2]), 1.0)
                    if p4.w() <= 0.05:
                        continue
                    ndc = p4 / p4.w()
                    sx = int((ndc.x() * 0.5 + 0.5) * w)
                    sy = int((-ndc.y() * 0.5 + 0.5) * h)

                    is_min = ext.get("type") == "min"
                    lbl = ext.get("label", "")
                    tw = e_fm.horizontalAdvance(lbl)
                    th = e_fm.height()

                    # Dot marker
                    dot_color = QtGui.QColor("#38bdf8") if is_min else QtGui.QColor("#ef4444")
                    painter.setBrush(dot_color)
                    painter.setPen(QtGui.QPen(QtGui.QColor("#ffffff"), 1.2))
                    painter.drawEllipse(QtCore.QPoint(sx, sy), 4, 4)

                    # Text label pill
                    lx = sx + 6
                    ly = sy - th - 2
                    p_rect = QtCore.QRect(lx, ly, tw + 8, th + 3)
                    painter.setBrush(QtGui.QColor(15, 23, 42, 225))
                    painter.setPen(QtGui.QPen(dot_color, 1))
                    painter.drawRoundedRect(p_rect, 3, 3)
                    painter.setPen(QtGui.QColor("#f8fafc"))
                    painter.drawText(lx + 4, ly + th - 2, lbl)

            # Interactive / Vibrations instructions banner at the top
            banner_msg = ""
            border_banner = QtGui.QColor("#38bdf8")

            if self.vibrating:
                mode_str = (
                    f"Mode #{self.vib_mode_idx + 1}: " if self.vib_mode_idx is not None else ""
                )
                banner_msg = f"🎵 Vibrating Mode: {mode_str}{self.vib_frequency:.1f} cm⁻¹ (Amp: {self.vib_amplitude:.2f})"
                border_banner = QtGui.QColor("#f59e0b")
            elif self.partial_reorder_mode and self.partial_reorder_banner:
                banner_msg = self.partial_reorder_banner
                border_banner = QtGui.QColor("#f59e0b")
            elif self.reordering_active:
                banner_msg = f"Reordering Z-Matrix: Click atoms in desired sequence ({len(self.reorder_list)}/{len(self.symbols)} selected). Esc to cancel."
                border_banner = QtGui.QColor("#22c55e")
            elif self.picking_active and self.picking_banner:
                banner_msg = self.picking_banner
                border_banner = QtGui.QColor("#38bdf8")

            if banner_msg:
                banner_rect = QtCore.QRect(10, 38, w - 20, 32)
                painter.setBrush(QtGui.QColor(30, 41, 59, 235))
                painter.setPen(QtGui.QPen(border_banner, 2))
                painter.drawRoundedRect(banner_rect, 6, 6)

                painter.setPen(QtGui.QColor("#f8fafc"))
                painter.setFont(QtGui.QFont("DejaVu Sans", 10, QtGui.QFont.Weight.Bold))
                painter.drawText(banner_rect, QtCore.Qt.AlignmentFlag.AlignCenter, banner_msg)

            # Top-right HUD badge: Dipole moment & partial charge summary
            if (self.show_dipole or self.show_charges) and len(self.symbols) > 0:
                _, mu_v, mu_d = self._charges_and_dipole()
                dip_txt = f"Dipole |μ| = {mu_d:.2f} D  (δ⁻ Red → δ⁺ Blue)"
                painter.setFont(QtGui.QFont("DejaVu Sans", 9, QtGui.QFont.Weight.Bold))
                d_fm = painter.fontMetrics()
                d_tw = d_fm.horizontalAdvance(dip_txt)
                d_rect = QtCore.QRect(w - d_tw - 26, 8, d_tw + 16, 24)
                painter.setBrush(
                    QtGui.QColor(248, 250, 252, 240)
                    if is_white_vp
                    else QtGui.QColor(15, 23, 42, 220)
                )
                painter.setPen(
                    QtGui.QPen(QtGui.QColor("#db2777" if is_white_vp else "#ec4899"), 1.2)
                )
                painter.drawRoundedRect(d_rect, 5, 5)
                painter.setPen(QtGui.QColor("#831843" if is_white_vp else "#fdf2f8"))
                painter.drawText(d_rect, QtCore.Qt.AlignmentFlag.AlignCenter, dip_txt)

            # Top-left HUD badge: Active Element Brush indicator (off by default to keep 3D canvas uncluttered)
            if getattr(self, "show_brush_badge", False):
                brush_sym = getattr(self, "brush_element", "C") or "C"
                brush_text = f"Brush: {brush_sym}"
                painter.setFont(QtGui.QFont("DejaVu Sans", 9, QtGui.QFont.Weight.Bold))
                b_fm = painter.fontMetrics()
                b_tw = b_fm.horizontalAdvance(brush_text)
                # Layout: 8px pad | 10px dot | 6px gap | text | 10px pad
                b_rect = QtCore.QRect(10, 8, 8 + 10 + 6 + b_tw + 10, 24)
                painter.setBrush(
                    QtGui.QColor(248, 250, 252, 240)
                    if is_white_vp
                    else QtGui.QColor(15, 23, 42, 215)
                )
                painter.setPen(QtGui.QPen(QtGui.QColor("#0284c7" if is_white_vp else "#38bdf8"), 1))
                painter.drawRoundedRect(b_rect, 5, 5)
                # Dot in element color
                brush_col = get_color(brush_sym, bg_mode="white" if is_white_vp else "dark")
                painter.setBrush(
                    QtGui.QColor(
                        int(brush_col[0] * 255), int(brush_col[1] * 255), int(brush_col[2] * 255)
                    )
                )
                painter.setPen(QtCore.Qt.PenStyle.NoPen)
                painter.drawEllipse(b_rect.left() + 8, b_rect.center().y() - 4, 10, 10)
                painter.setPen(QtGui.QColor("#0f172a" if is_white_vp else "#f1f5f9"))
                text_rect = QtCore.QRect(
                    b_rect.left() + 24, b_rect.top(), b_tw + 10, b_rect.height()
                )
                painter.drawText(
                    text_rect,
                    QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.AlignmentFlag.AlignLeft,
                    brush_text,
                )

            # Left-Click drag visual line (elastic rubberband indicating new atom addition or cross-bond)
            if self.atom_add_drag_active:
                # Check if hovered over another atom
                hovered_target = self._pick_atom(self.atom_add_drag_current_pos, tolerance_px=30.0)
                is_cross = (
                    hovered_target is not None and hovered_target != self.atom_add_drag_anchor_idx
                )
                line_color = (
                    QtGui.QColor("#4ade80") if is_cross else QtGui.QColor("#38bdf8")
                )  # green for connect, blue for new
                pen = QtGui.QPen(line_color, 2, QtCore.Qt.PenStyle.DashLine)
                painter.setPen(pen)
                painter.drawLine(self.atom_add_drag_start_pos, self.atom_add_drag_current_pos)
                # Circle at end of drag
                painter.setBrush(
                    QtGui.QColor(line_color.red(), line_color.green(), line_color.blue(), 190)
                )
                painter.drawEllipse(self.atom_add_drag_current_pos, 8, 8)
                if is_cross:
                    # Label indicating connection / ring closure
                    tgt_sym = (
                        self.symbols[hovered_target] if hovered_target < len(self.symbols) else ""
                    )
                    snap_txt = f"Connect to {tgt_sym}{hovered_target + 1} (Ring / Cross-Bond)"
                    painter.setFont(QtGui.QFont("DejaVu Sans", 9, QtGui.QFont.Weight.Bold))
                    snap_rect = QtCore.QRect(
                        self.atom_add_drag_current_pos.x() + 12,
                        self.atom_add_drag_current_pos.y() - 12,
                        230,
                        22,
                    )
                    painter.setBrush(QtGui.QColor(22, 101, 52, 220))
                    painter.setPen(QtGui.QPen(QtGui.QColor("#86efac"), 1.2))
                    painter.drawRoundedRect(snap_rect, 4, 4)
                    painter.setPen(QtGui.QColor("#ffffff"))
                    painter.drawText(snap_rect, QtCore.Qt.AlignmentFlag.AlignCenter, snap_txt)
                elif self.active_drag_label:
                    # Label indicating element or fragment being added
                    painter.setFont(QtGui.QFont("DejaVu Sans", 9, QtGui.QFont.Weight.Bold))
                    d_fm = painter.fontMetrics()
                    d_tw = d_fm.horizontalAdvance(self.active_drag_label)
                    snap_rect = QtCore.QRect(
                        self.atom_add_drag_current_pos.x() + 12,
                        self.atom_add_drag_current_pos.y() - 12,
                        d_tw + 16,
                        22,
                    )
                    painter.setBrush(QtGui.QColor(15, 23, 42, 220))
                    painter.setPen(QtGui.QPen(QtGui.QColor("#38bdf8"), 1.2))
                    painter.drawRoundedRect(snap_rect, 4, 4)
                    painter.setPen(QtGui.QColor("#f8fafc"))
                    painter.drawText(
                        snap_rect, QtCore.Qt.AlignmentFlag.AlignCenter, self.active_drag_label
                    )

            # Top-left HUD badge: Publication Molecule Watermark / Figure Overlay (positioned below Element Brush badge)
            if getattr(self, "show_watermark", False) and len(self.symbols) > 0:
                # Formula & symmetry info
                sym_counts: Dict[str, int] = {}
                for s in self.symbols:
                    sym_counts[s] = sym_counts.get(s, 0) + 1
                # Hill system sorting: C first, then H, then alphabetical
                sorted_elems = sorted(
                    sym_counts.keys(),
                    key=lambda e: (0, e) if e == "C" else ((1, e) if e == "H" else (2, e)),
                )
                formula = "".join(
                    f"{e}{sym_counts[e] if sym_counts[e] > 1 else ''}" for e in sorted_elems
                )
                pt_grp = getattr(self, "current_point_group_label", "")
                wm_txt = f"{formula}  [{pt_grp}]" if pt_grp else formula

                painter.setFont(QtGui.QFont("DejaVu Sans", 9, QtGui.QFont.Weight.Bold))
                wfm = painter.fontMetrics()
                wtw = wfm.horizontalAdvance(wm_txt)
                wm_y = 74 if banner_msg else 38
                wrect = QtCore.QRect(10, wm_y, wtw + 14, 22)
                if is_white_vp:
                    painter.setBrush(QtGui.QColor(248, 250, 252, 230))
                    painter.setPen(QtGui.QPen(QtGui.QColor("#cbd5e1"), 1.0))
                else:
                    painter.setBrush(QtGui.QColor(15, 23, 42, 190))
                    painter.setPen(QtGui.QPen(QtGui.QColor("#475569"), 1.0))
                painter.drawRoundedRect(wrect, 4, 4)
                painter.setPen(QtGui.QColor("#0f172a" if is_white_vp else "#e2e8f0"))
                painter.drawText(wrect, QtCore.Qt.AlignmentFlag.AlignCenter, wm_txt)

            # Bottom-left HUD badge: Selection summary
            if has_selection and len(self.symbols) > 0:
                n_syms = len(self.symbols)
                if self.selected_bond is not None:
                    u, v = self.selected_bond
                    if 0 <= u < n_syms and 0 <= v < n_syms:
                        bo_name = self._bond_order_name(u, v)
                        sel_str = f"Selected Bond: {self.symbols[u]}{u + 1} — {self.symbols[v]}{v + 1} ({bo_name}) | Press 1, 2, 3 to change order"
                    else:
                        sel_str = "Selected: Bond"
                else:
                    valid_sel = [i for i in self.multi_selected if 0 <= i < n_syms]
                    if (
                        not valid_sel
                        and self.selected_atom_idx is not None
                        and 0 <= self.selected_atom_idx < n_syms
                    ):
                        valid_sel = [self.selected_atom_idx]
                    sel_count = len(valid_sel)
                    if sel_count > 0:
                        atoms_list = [f"{self.symbols[i]}{i + 1}" for i in valid_sel]
                        if sel_count <= 8:
                            sel_str = f"Selected ({sel_count}): {', '.join(atoms_list)}"
                        else:
                            shown = ", ".join(atoms_list[:6])
                            sel_str = (
                                f"Selected ({sel_count}): {shown}, ... (+{sel_count - 6} more)"
                            )
                    else:
                        sel_str = "Selected: 0 atoms"

                s_tw = fm.horizontalAdvance(sel_str)
                s_th = fm.height()
                badge_rect = QtCore.QRect(10, self.height() - s_th - 16, s_tw + 20, s_th + 8)
                if is_white_vp:
                    painter.setBrush(QtGui.QColor(254, 252, 232, 245))
                    painter.setPen(QtGui.QPen(QtGui.QColor("#d97706"), 1.5))
                    painter.drawRoundedRect(badge_rect, 5, 5)
                    painter.setPen(QtGui.QColor("#78350f"))
                else:
                    painter.setBrush(QtGui.QColor(15, 23, 42, 230))
                    painter.setPen(QtGui.QPen(QtGui.QColor("#fbbf24"), 1.5))
                    painter.drawRoundedRect(badge_rect, 5, 5)
                    painter.setPen(QtGui.QColor("#fef08a"))
                painter.drawText(badge_rect, QtCore.Qt.AlignmentFlag.AlignCenter, sel_str)

            # Active Tweezers HUD Mode Pill (Bottom Center-Left)
            if getattr(self, "tweezers_active", False) and len(self.symbols) > 0:
                twz_txt = "🧲 Tweezers Active: Left-Click & Drag any atom to move & relax"
                painter.setFont(QtGui.QFont("DejaVu Sans", 9, QtGui.QFont.Weight.Bold))
                twz_fm = painter.fontMetrics()
                twz_tw = twz_fm.horizontalAdvance(twz_txt)
                twz_th = twz_fm.height()
                twz_rect = QtCore.QRect(12, 12, twz_tw + 20, twz_th + 10)
                painter.setBrush(QtGui.QColor(2, 132, 199, 235))
                painter.setPen(QtGui.QPen(QtGui.QColor("#38bdf8"), 1.8))
                painter.drawRoundedRect(twz_rect, 6, 6)
                painter.setPen(QtGui.QColor("#ffffff"))
                painter.drawText(twz_rect, QtCore.Qt.AlignmentFlag.AlignCenter, twz_txt)
                painter.setFont(QtGui.QFont("DejaVu Sans", 9, QtGui.QFont.Weight.Bold))

            # Top-right HUD badge: Clear 3D Orbital / Surface Pill (positioned cleanly below the Formula/MW pill)
            if active_surfaces:
                surf_txt = "✖ Clear 3D Surface (Esc)"
                painter.setFont(QtGui.QFont("DejaVu Sans", 9, QtGui.QFont.Weight.Bold))
                s_fm = painter.fontMetrics()
                s_tw = s_fm.horizontalAdvance(surf_txt)
                has_formula_pill = len(self.symbols) > 0
                has_extra_badge = (self.show_dipole or self.show_charges) and has_formula_pill
                if has_extra_badge:
                    y_surf = 72
                elif has_formula_pill:
                    y_surf = 44
                else:
                    y_surf = 12
                s_w = s_tw + 18
                s_rect = QtCore.QRect(w - s_w - 12, y_surf, s_w, 26)
                self.clear_surface_rect = s_rect
                is_hover_clear = getattr(self, "clear_surface_hovered", False)
                painter.setBrush(
                    QtGui.QColor(220, 38, 38, 235)
                    if is_hover_clear
                    else QtGui.QColor(15, 23, 42, 225)
                )
                painter.setPen(QtGui.QPen(QtGui.QColor("#f87171"), 1.5))
                painter.drawRoundedRect(s_rect, 5, 5)
                painter.setPen(
                    QtGui.QColor("#ffffff") if is_hover_clear else QtGui.QColor("#fecaca")
                )
                painter.drawText(s_rect, QtCore.Qt.AlignmentFlag.AlignCenter, surf_txt)

                # If an ESP-mapped surface with a potential range is active, render a colorbar legend
                esp_mesh = next(
                    (m for m in active_surfaces if getattr(m, "esp_range", None) is not None), None
                )
                if esp_mesh is not None:
                    e_min, e_max = esp_mesh.esp_range
                    cbar_w = 170
                    cbar_h = 12
                    cbar_x = w - cbar_w - 20
                    cbar_y = y_surf + 48
                    box_rect = QtCore.QRect(cbar_x - 8, cbar_y - 16, cbar_w + 16, cbar_h + 36)
                    if is_white_vp:
                        painter.setBrush(QtGui.QColor(248, 250, 252, 240))
                        painter.setPen(QtGui.QPen(QtGui.QColor("#cbd5e1"), 1.2))
                    else:
                        painter.setBrush(QtGui.QColor(15, 23, 42, 230))
                        painter.setPen(QtGui.QPen(QtGui.QColor("#475569"), 1.2))
                    painter.drawRoundedRect(box_rect, 6, 6)

                    # Dynamic multi-stop gradient for realistic colormap preview
                    grad = QtGui.QLinearGradient(cbar_x, cbar_y, cbar_x + cbar_w, cbar_y)
                    cmap_raw = getattr(esp_mesh, "colormap_name", "bwr_r")
                    cmap_loaded = False
                    try:
                        import matplotlib as _mpl

                        _cmap = _mpl.colormaps.get(cmap_raw)
                        if _cmap is not None:
                            for i_s in range(9):
                                t_s = i_s / 8.0
                                r_c, g_c, b_c, _ = _cmap(t_s)
                                grad.setColorAt(
                                    t_s,
                                    QtGui.QColor(int(r_c * 255), int(g_c * 255), int(b_c * 255)),
                                )
                            cmap_loaded = True
                    except Exception:
                        cmap_loaded = False

                    if not cmap_loaded:
                        cmap_hint = str(cmap_raw).lower()
                        if "jet" in cmap_hint:
                            grad.setColorAt(0.00, QtGui.QColor("#ef4444"))
                            grad.setColorAt(0.25, QtGui.QColor("#f97316"))
                            grad.setColorAt(0.50, QtGui.QColor("#22c55e"))
                            grad.setColorAt(0.75, QtGui.QColor("#06b6d4"))
                            grad.setColorAt(1.00, QtGui.QColor("#2563eb"))
                        elif "spectral" in cmap_hint:
                            grad.setColorAt(0.00, QtGui.QColor("#d73027"))
                            grad.setColorAt(0.25, QtGui.QColor("#fee08b"))
                            grad.setColorAt(0.50, QtGui.QColor("#ffffbf"))
                            grad.setColorAt(0.75, QtGui.QColor("#91bfdb"))
                            grad.setColorAt(1.00, QtGui.QColor("#4575b4"))
                        else:  # bwr_r / RdBu / coolwarm_r standard
                            grad.setColorAt(0.00, QtGui.QColor("#dc2626"))
                            grad.setColorAt(0.48, QtGui.QColor("#f8fafc"))
                            grad.setColorAt(0.52, QtGui.QColor("#f8fafc"))
                            grad.setColorAt(1.00, QtGui.QColor("#2563eb"))

                    painter.setBrush(QtGui.QBrush(grad))
                    painter.setPen(QtGui.QPen(QtGui.QColor("#64748b"), 1.0))
                    painter.drawRect(cbar_x, cbar_y, cbar_w, cbar_h)

                    cbar_title = getattr(esp_mesh, "colorbar_title", "ESP Heatmap (a.u.)")
                    is_sym = (e_min < 0.0 < e_max) and ("log" not in cbar_title.lower())
                    painter.setFont(QtGui.QFont("DejaVu Sans", 7, QtGui.QFont.Weight.Bold))
                    painter.setPen(
                        QtGui.QColor(
                            "#dc2626"
                            if is_sym and is_white_vp
                            else (
                                "#f87171" if is_sym else ("#334155" if is_white_vp else "#cbd5e1")
                            )
                        )
                    )
                    painter.drawText(
                        cbar_x - 2,
                        cbar_y + cbar_h + 13,
                        f"{e_min:+.2f}" if is_sym else f"{e_min:.2g}",
                    )
                    painter.setPen(QtGui.QColor("#475569" if is_white_vp else "#cbd5e1"))
                    mid_lbl = "0" if is_sym else f"{0.5 * (e_min + e_max):.2g}"
                    painter.drawText(cbar_x + cbar_w // 2 - 8, cbar_y + cbar_h + 13, mid_lbl)
                    painter.setPen(
                        QtGui.QColor(
                            "#2563eb"
                            if is_sym and is_white_vp
                            else (
                                "#60a5fa" if is_sym else ("#334155" if is_white_vp else "#cbd5e1")
                            )
                        )
                    )
                    e_max_str = f"{e_max:+.2f}" if is_sym else f"{e_max:.2g}"
                    painter.drawText(cbar_x + cbar_w - 42, cbar_y + cbar_h + 13, e_max_str)
                    painter.setPen(QtGui.QColor("#334155" if is_white_vp else "#94a3b8"))
                    painter.drawText(cbar_x, cbar_y - 4, cbar_title)
            else:
                self.clear_surface_rect = None

            # 4. Render 3D Translation & Manipulation Gizmo (X=Red, Y=Green, Z=Blue) on selection center
            # Also render circular Torsion / Dihedral ring gizmo when exactly a single bond or 2 bonded atoms are selected
            if has_selection and len(render_coords) > 0 and not self.atom_add_drag_active:
                valid_sel = [i for i in self.multi_selected if 0 <= i < len(render_coords)]
                if (
                    not valid_sel
                    and self.selected_atom_idx is not None
                    and 0 <= self.selected_atom_idx < len(render_coords)
                ):
                    valid_sel = [self.selected_atom_idx]

                # 4a. 3D Torsion Ring Gizmo around selected bond axis
                selected_bond = getattr(self, "selected_bond", None)
                if not selected_bond and len(valid_sel) == 2:
                    u, v = valid_sel[0], valid_sel[1]
                    b_pair = (min(u, v), max(u, v))
                    if b_pair in getattr(self, "bonds", []):
                        selected_bond = b_pair

                if selected_bond:
                    u, v = selected_bond
                    if 0 <= u < len(render_coords) and 0 <= v < len(render_coords):
                        p_u = render_coords[u]
                        p_v = render_coords[v]
                        mid_w = (p_u + p_v) * 0.5
                        p4_mid = mvp * QtGui.QVector4D(
                            float(mid_w[0]), float(mid_w[1]), float(mid_w[2]), 1.0
                        )
                        if p4_mid.w() > 0.05:
                            ndc_mid = p4_mid / p4_mid.w()
                            mid_sx = int((ndc_mid.x() * 0.5 + 0.5) * w)
                            mid_sy = int((-ndc_mid.y() * 0.5 + 0.5) * h)

                            # Torsion ring radius on screen
                            ring_r = 28
                            is_torsion_active = getattr(self, "torsion_drag_active", False)
                            ring_col = (
                                QtGui.QColor("#38bdf8")
                                if not is_torsion_active
                                else QtGui.QColor("#fbbf24")
                            )

                            painter.save()
                            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing, True)
                            pen_ring = QtGui.QPen(
                                ring_col,
                                2.5 if is_torsion_active else 1.8,
                                QtCore.Qt.PenStyle.DashLine
                                if not is_torsion_active
                                else QtCore.Qt.PenStyle.SolidLine,
                            )
                            painter.setPen(pen_ring)
                            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                            painter.drawEllipse(QtCore.QPoint(mid_sx, mid_sy), ring_r, ring_r)

                            # Central torsion badge / angle indicator
                            painter.setBrush(QtGui.QColor(15, 23, 42, 210))
                            painter.setPen(QtGui.QPen(ring_col, 1.2))
                            badge_rect = QtCore.QRect(mid_sx - 28, mid_sy - 10, 56, 20)
                            painter.drawRoundedRect(badge_rect, 4, 4)
                            painter.setFont(QtGui.QFont("DejaVu Sans", 8, QtGui.QFont.Weight.Bold))
                            painter.setPen(QtGui.QColor("#f8fafc"))
                            painter.drawText(
                                badge_rect, QtCore.Qt.AlignmentFlag.AlignCenter, "Alt+Drag ↻"
                            )
                            painter.restore()

                # 4b. Translation gizmo (when show_manipulator_gizmo is enabled)
                if getattr(self, "show_manipulator_gizmo", False) and valid_sel:
                    center_world = np.mean(render_coords[valid_sel], axis=0)
                    p4_c = mvp * QtGui.QVector4D(
                        float(center_world[0]), float(center_world[1]), float(center_world[2]), 1.0
                    )
                    if p4_c.w() > 0.05:
                        ndc_c = p4_c / p4_c.w()
                        c_sx = int((ndc_c.x() * 0.5 + 0.5) * w)
                        c_sy = int((-ndc_c.y() * 0.5 + 0.5) * h)

                        # Arm length in world space
                        arm_len_w = 1.6
                        axes_data = [
                            (
                                "X",
                                np.array([arm_len_w, 0.0, 0.0]),
                                QtGui.QColor("#ef4444"),
                                QtGui.QColor("#fca5a5"),
                            ),
                            (
                                "Y",
                                np.array([0.0, arm_len_w, 0.0]),
                                QtGui.QColor("#22c55e"),
                                QtGui.QColor("#86efac"),
                            ),
                            (
                                "Z",
                                np.array([0.0, 0.0, arm_len_w]),
                                QtGui.QColor("#3b82f6"),
                                QtGui.QColor("#93c5fd"),
                            ),
                        ]
                        self.gizmo_screen_rects = {}
                        hover_ax = getattr(self, "gizmo_hover_axis", None)
                        active_ax = getattr(self, "active_gizmo_axis", None)

                        # Draw subtle central hub
                        painter.setBrush(QtGui.QColor(255, 255, 255, 180))
                        painter.setPen(QtGui.QPen(QtGui.QColor("#0f172a"), 1.5))
                        painter.drawEllipse(QtCore.QPoint(c_sx, c_sy), 4, 4)

                        for ax_name, ax_vec, ax_col, ax_light in axes_data:
                            tip_w = center_world + ax_vec
                            p4_tip = mvp * QtGui.QVector4D(
                                float(tip_w[0]), float(tip_w[1]), float(tip_w[2]), 1.0
                            )
                            if p4_tip.w() <= 0.05:
                                continue
                            ndc_tip = p4_tip / p4_tip.w()
                            t_sx = int((ndc_tip.x() * 0.5 + 0.5) * w)
                            t_sy = int((-ndc_tip.y() * 0.5 + 0.5) * h)

                            is_highlight = (hover_ax == ax_name) or (active_ax == ax_name)
                            col = ax_light if is_highlight else ax_col
                            line_w = 3.5 if is_highlight else 2.2

                            # Shaft
                            painter.setPen(QtGui.QPen(col, line_w))
                            painter.drawLine(c_sx, c_sy, t_sx, t_sy)

                            # Handle handle / box at tip
                            box_size = 14 if is_highlight else 10
                            handle_rect = QtCore.QRect(
                                t_sx - box_size // 2, t_sy - box_size // 2, box_size, box_size
                            )
                            self.gizmo_screen_rects[ax_name] = handle_rect

                            painter.setBrush(col)
                            painter.setPen(QtGui.QPen(QtGui.QColor("#0f172a"), 1.2))
                            painter.drawRoundedRect(handle_rect, 3, 3)

                            # Axis label
                            painter.setFont(QtGui.QFont("DejaVu Sans", 8, QtGui.QFont.Weight.Bold))
                            painter.setPen(QtGui.QColor("#ffffff"))
                            painter.drawText(t_sx + 8, t_sy + 4, ax_name)

            # 5. Render Corner 3D Orientation Axis Triad (Avogadro 2 / PyMOL / VMD style)
            if getattr(self, "show_axis_triad", True):
                triad_cx = w - 48
                triad_cy = h - (58 if getattr(self, "show_scale_bar", False) else 42)
                triad_len = 26.0
                # Background disc
                painter.setBrush(
                    QtGui.QColor(248, 250, 252, 200)
                    if is_white_vp
                    else QtGui.QColor(15, 23, 42, 185)
                )
                painter.setPen(
                    QtGui.QPen(QtGui.QColor("#cbd5e1" if is_white_vp else "#334155"), 1.0)
                )
                painter.drawEllipse(QtCore.QPoint(triad_cx, triad_cy), 34, 34)

                q_rot = (
                    self.rot_quat
                    if (hasattr(self, "rot_quat") and not self.rot_quat.isNull())
                    else (
                        QtGui.QQuaternion.fromAxisAndAngle(1.0, 0.0, 0.0, self.rot_x)
                        * QtGui.QQuaternion.fromAxisAndAngle(0.0, 1.0, 0.0, self.rot_y)
                    )
                )
                triad_axes = [
                    ("X", QtGui.QVector3D(1.0, 0.0, 0.0), QtGui.QColor("#ef4444")),
                    ("Y", QtGui.QVector3D(0.0, 1.0, 0.0), QtGui.QColor("#22c55e")),
                    ("Z", QtGui.QVector3D(0.0, 0.0, 1.0), QtGui.QColor("#3b82f6")),
                ]
                # Sort back-to-front by rotated z so front axes draw on top
                rotated_list = []
                for ax_lbl, v3, col in triad_axes:
                    rv = q_rot.rotatedVector(v3)
                    rotated_list.append((float(rv.z()), ax_lbl, float(rv.x()), float(rv.y()), col))
                rotated_list.sort(key=lambda item: item[0])

                painter.setFont(QtGui.QFont("DejaVu Sans", 8, QtGui.QFont.Weight.Bold))
                for _rz, ax_lbl, rx_v, ry_v, col in rotated_list:
                    ex = int(round(triad_cx + rx_v * triad_len))
                    ey = int(round(triad_cy - ry_v * triad_len))
                    painter.setPen(QtGui.QPen(col, 2.3))
                    painter.drawLine(triad_cx, triad_cy, ex, ey)
                    painter.setBrush(col)
                    painter.setPen(QtCore.Qt.PenStyle.NoPen)
                    painter.drawEllipse(QtCore.QPoint(ex, ey), 3, 3)
                    lx = int(round(triad_cx + rx_v * (triad_len + 8.0))) - 4
                    ly = int(round(triad_cy - ry_v * (triad_len + 8.0))) + 4
                    painter.setPen(col)
                    painter.drawText(lx, ly, ax_lbl)

            # 6. Render Calibrated 3D Scale Bar Overlay (PyMOL / ChimeraX style)
            if getattr(self, "show_scale_bar", False):
                vis_ang_h = max(1.0, self.zoom * 0.41421356 * 2.0)
                px_per_ang = float(max(1, h)) / vis_ang_h
                bar_ang = 1.0
                if px_per_ang * 1.0 < 45.0:
                    bar_ang = 2.0
                if px_per_ang * 2.0 < 45.0:
                    bar_ang = 5.0
                elif px_per_ang * 1.0 > 180.0:
                    bar_ang = 0.5
                bar_px = int(round(bar_ang * px_per_ang))
                bx2 = w - 16
                bx1 = bx2 - bar_px
                by = h - 18
                sb_rect = QtCore.QRect(bx1 - 8, by - 18, bar_px + 16, 26)
                painter.setBrush(
                    QtGui.QColor(248, 250, 252, 225)
                    if is_white_vp
                    else QtGui.QColor(15, 23, 42, 215)
                )
                painter.setPen(
                    QtGui.QPen(QtGui.QColor("#cbd5e1" if is_white_vp else "#475569"), 1.0)
                )
                painter.drawRoundedRect(sb_rect, 4, 4)

                fg_col = QtGui.QColor("#0f172a" if is_white_vp else "#f8fafc")
                painter.setPen(QtGui.QPen(fg_col, 2.2))
                painter.drawLine(bx1, by, bx2, by)
                painter.drawLine(bx1, by - 4, bx1, by + 4)
                painter.drawLine(bx2, by - 4, bx2, by + 4)
                painter.setFont(QtGui.QFont("DejaVu Sans", 8, QtGui.QFont.Weight.Bold))
                lbl_sb = f"{bar_ang:g} Å"
                sb_fm = painter.fontMetrics()
                sb_tw = sb_fm.horizontalAdvance(lbl_sb)
                painter.drawText(bx1 + (bar_px - sb_tw) // 2, by - 5, lbl_sb)

            # Live Molecular Formula & Mass HUD Pill (Top-Right Viewport)
            if len(self.symbols) > 0:
                from .elements import get_formula_and_weight

                formula, mw = get_formula_and_weight(self.symbols)
                pill_text = f"✨ {formula}  •  {mw:.2f} g/mol"

                painter.setFont(QtGui.QFont("DejaVu Sans", 8, QtGui.QFont.Weight.Bold))
                p_fm = painter.fontMetrics()
                p_tw = p_fm.horizontalAdvance(pill_text)
                p_th = p_fm.height()

                pill_pad_x = 10
                pill_pad_y = 5
                pill_w = p_tw + pill_pad_x * 2
                pill_h = p_th + pill_pad_y * 2
                pill_x = w - pill_w - 12
                pill_y = 12

                pill_rect = QtCore.QRect(pill_x, pill_y, pill_w, pill_h)
                is_white_vp = self.bg_color_mode == "white" and not getattr(
                    self, "transparent_bg", False
                )
                painter.setBrush(
                    QtGui.QBrush(
                        QtGui.QColor(255, 255, 255, 215)
                        if is_white_vp
                        else QtGui.QColor(15, 23, 42, 210)
                    )
                )
                painter.setPen(
                    QtGui.QPen(QtGui.QColor("#0284c7" if is_white_vp else "#38bdf8"), 1.2)
                )
                painter.drawRoundedRect(pill_rect, 6, 6)

                painter.setPen(QtGui.QColor("#0f172a" if is_white_vp else "#f8fafc"))
                painter.drawText(
                    pill_x + pill_pad_x, pill_y + pill_pad_y + p_fm.ascent(), pill_text
                )

            # Live Distance / Angle / Dihedral Measurement HUD Pill (Bottom-Left Viewport)
            hud_meas = getattr(self, "_hud_measurement_text", "")
            if hud_meas and len(getattr(self, "multi_selected", [])) in (2, 3, 4):
                painter.setFont(QtGui.QFont("DejaVu Sans", 9, QtGui.QFont.Weight.Bold))
                m_fm = painter.fontMetrics()
                m_tw = m_fm.horizontalAdvance(hud_meas)
                m_th = m_fm.height()
                m_rect = QtCore.QRect(12, max(12, h - m_th - 22), m_tw + 20, m_th + 10)
                is_white_vp = self.bg_color_mode == "white" and not getattr(
                    self, "transparent_bg", False
                )
                painter.setBrush(
                    QtGui.QColor(255, 255, 255, 225)
                    if is_white_vp
                    else QtGui.QColor(15, 23, 42, 220)
                )
                painter.setPen(
                    QtGui.QPen(QtGui.QColor("#0284c7" if is_white_vp else "#38bdf8"), 1.3)
                )
                painter.drawRoundedRect(m_rect, 6, 6)
                painter.setPen(QtGui.QColor("#0f172a" if is_white_vp else "#f8fafc"))
                painter.drawText(m_rect.x() + 10, m_rect.y() + 5 + m_fm.ascent(), hud_meas)

            if (
                getattr(self, "show_steric_overlay", False)
                and getattr(self, "steric_overlay", None) is not None
            ):
                self._draw_steric_overlay(painter, mvp, w, h, is_white_vp)

            if (
                getattr(self, "show_symmetry_elements", False)
                and getattr(self, "symmetry_overlay", None) is not None
            ):
                self._draw_symmetry_overlay(painter, mvp, w, h, is_white_vp)

            if getattr(self, "_drag_hover", False):
                self._draw_drop_overlay(painter, w, h)

            painter.end()

    def _draw_drop_overlay(self, painter: QtGui.QPainter, w: int, h: int) -> None:
        """Draw a PyMOL/Chimera-style drop-target highlight when dragging files over the 3D viewport."""
        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        pen = QtGui.QPen(QtGui.QColor("#38bdf8"), 2.5, QtCore.Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(QtGui.QColor(56, 189, 248, 22))
        painter.drawRoundedRect(QtCore.QRect(8, 8, max(10, w - 16), max(10, h - 16)), 10, 10)

        msg = "📂 Drop molecular / cube / orbital file(s) to open"
        painter.setFont(QtGui.QFont("DejaVu Sans", 10, QtGui.QFont.Weight.Bold))
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(msg)
        th = fm.height()
        bw = tw + 28
        bh = th + 16
        bx = (w - bw) // 2
        by = max(18, h - bh - 24)
        painter.setPen(QtGui.QPen(QtGui.QColor("#38bdf8"), 1.5))
        painter.setBrush(QtGui.QColor(15, 23, 42, 230))
        painter.drawRoundedRect(QtCore.QRect(bx, by, bw, bh), 8, 8)
        painter.setPen(QtGui.QColor("#f8fafc"))
        painter.drawText(bx + 14, by + 8 + fm.ascent(), msg)
        painter.restore()

    def _project_3d_point(
        self, pt, mvp: QtGui.QMatrix4x4, w: int, h: int
    ) -> tuple[float, float] | None:
        """Project a 3D world point (x, y, z) to 2D widget pixel coordinates."""
        p4 = mvp * QtGui.QVector4D(float(pt[0]), float(pt[1]), float(pt[2]), 1.0)
        if p4.w() <= 0.05:
            return None
        ndc = p4 / p4.w()
        sx = (ndc.x() * 0.5 + 0.5) * w
        sy = (-ndc.y() * 0.5 + 0.5) * h
        return (float(sx), float(sy))

    def _draw_steric_overlay(
        self,
        painter: QtGui.QPainter,
        mvp: QtGui.QMatrix4x4,
        w: int,
        h: int,
        is_white_vp: bool,
    ) -> None:
        """Render 3D steric map overlay: buried-volume sphere, quadrant badges, and Tolman cone."""
        data = getattr(self, "steric_overlay", None)
        if not isinstance(data, dict) or not data:
            return

        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)

        center = np.asarray(data.get("center", [0.0, 0.0, 0.0]), dtype=np.float64)
        radius = float(data.get("sphere_radius", 3.5))
        z_hat = np.asarray(data.get("axis_vector", [0.0, 0.0, 1.0]), dtype=np.float64)
        x_hat = np.asarray(data.get("x_hat", [1.0, 0.0, 0.0]), dtype=np.float64)
        y_hat = np.asarray(data.get("y_hat", [0.0, 1.0, 0.0]), dtype=np.float64)
        quadrants = data.get("quadrants") or {}
        vbur_total = float(data.get("percent_v_bur", 0.0))
        cone_deg = float(data.get("cone_angle_deg", 0.0))

        # 1. Draw equatorial + meridional wire rings for the buried-volume sphere
        ring_pen = QtGui.QPen(
            QtGui.QColor(56, 189, 248, 175) if not is_white_vp else QtGui.QColor(2, 132, 199, 175),
            1.6,
            QtCore.Qt.PenStyle.DashLine,
        )
        painter.setPen(ring_pen)
        painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
        thetas = np.linspace(0.0, 2.0 * np.pi, 49)
        for u_vec, v_vec in ((x_hat, y_hat), (x_hat, z_hat), (y_hat, z_hat)):
            poly = QtGui.QPolygonF()
            for th in thetas:
                pt3 = center + radius * (math.cos(float(th)) * u_vec + math.sin(float(th)) * v_vec)
                pt2 = self._project_3d_point(pt3, mvp, w, h)
                if pt2 is not None:
                    poly.append(QtCore.QPointF(pt2[0], pt2[1]))
            if poly.size() >= 3:
                painter.drawPolyline(poly)

        # 2. Draw 4 translucent quadrant wedges on the equatorial disk (NE, NW, SW, SE)
        quad_specs = [
            ("NE", "Q1_NE", 0.0, 0.5 * math.pi, QtGui.QColor(244, 63, 94)),
            ("NW", "Q2_NW", 0.5 * math.pi, math.pi, QtGui.QColor(249, 115, 22)),
            ("SW", "Q3_SW", math.pi, 1.5 * math.pi, QtGui.QColor(234, 179, 8)),
            ("SE", "Q4_SE", 1.5 * math.pi, 2.0 * math.pi, QtGui.QColor(16, 185, 129)),
        ]
        c2d = self._project_3d_point(center, mvp, w, h)
        font_badge = QtGui.QFont("DejaVu Sans", 8, QtGui.QFont.Weight.Bold)
        painter.setFont(font_badge)
        for q_name, q_alt, a0, a1, base_col in quad_specs:
            q_val = float(quadrants.get(q_alt, quadrants.get(q_name, vbur_total)))
            alpha = int(min(135, max(35, 35 + q_val * 1.1)))
            fill_col = QtGui.QColor(base_col.red(), base_col.green(), base_col.blue(), alpha)
            edge_col = QtGui.QColor(base_col.red(), base_col.green(), base_col.blue(), 200)
            wedge = QtGui.QPolygonF()
            if c2d is not None:
                wedge.append(QtCore.QPointF(c2d[0], c2d[1]))
            for th in np.linspace(a0, a1, 13):
                pt3 = center + radius * (math.cos(float(th)) * x_hat + math.sin(float(th)) * y_hat)
                pt2 = self._project_3d_point(pt3, mvp, w, h)
                if pt2 is not None:
                    wedge.append(QtCore.QPointF(pt2[0], pt2[1]))
            if wedge.size() >= 3:
                painter.setPen(QtGui.QPen(edge_col, 1.2))
                painter.setBrush(fill_col)
                painter.drawPolygon(wedge)

            # Quadrant percentage label at r * 0.65 along mid-angle
            mid_a = 0.5 * (a0 + a1)
            lbl3 = center + (radius * 0.68) * (math.cos(mid_a) * x_hat + math.sin(mid_a) * y_hat)
            lbl2 = self._project_3d_point(lbl3, mvp, w, h)
            if lbl2 is not None:
                txt = f"{q_name}: {q_val:.1f}%"
                fm = painter.fontMetrics()
                tw = fm.horizontalAdvance(txt) + 8
                th_px = fm.height() + 4
                rx = int(lbl2[0] - tw / 2)
                ry = int(lbl2[1] - th_px / 2)
                painter.setPen(QtGui.QPen(edge_col, 1.0))
                painter.setBrush(
                    QtGui.QColor(255, 255, 255, 215) if is_white_vp else QtGui.QColor(15, 23, 42, 215)
                )
                painter.drawRoundedRect(QtCore.QRect(rx, ry, tw, th_px), 4, 4)
                painter.setPen(QtGui.QColor("#0f172a") if is_white_vp else QtGui.QColor("#f8fafc"))
                painter.drawText(rx + 4, ry + 2 + fm.ascent(), txt)

        # 3. Draw Tolman cone outline rays if cone angle is available
        if cone_deg > 1.0:
            half_rad = math.radians(min(cone_deg, 355.0) * 0.5)
            cone_len = radius * 1.15
            cone_r = cone_len * math.sin(half_rad)
            cone_z = cone_len * math.cos(half_rad)
            cone_pen = QtGui.QPen(
                QtGui.QColor(168, 85, 247, 200), 1.6, QtCore.Qt.PenStyle.DotLine
            )
            painter.setPen(cone_pen)
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            rim_poly = QtGui.QPolygonF()
            for idx, th in enumerate(np.linspace(0.0, 2.0 * np.pi, 37)):
                pt3 = (
                    center
                    + cone_z * z_hat
                    + cone_r * (math.cos(float(th)) * x_hat + math.sin(float(th)) * y_hat)
                )
                pt2 = self._project_3d_point(pt3, mvp, w, h)
                if pt2 is not None:
                    rim_poly.append(QtCore.QPointF(pt2[0], pt2[1]))
                    if idx % 9 == 0 and c2d is not None:
                        painter.drawLine(
                            QtCore.QPointF(c2d[0], c2d[1]), QtCore.QPointF(pt2[0], pt2[1])
                        )
            if rim_poly.size() >= 3:
                painter.drawPolyline(rim_poly)

        # 4. Summary pill near projected center
        if c2d is not None:
            summary_parts = [f"%V_bur = {vbur_total:.1f}%"]
            if cone_deg > 1.0:
                summary_parts.append(f"θ = {cone_deg:.1f}°")
            ster = data.get("sterimol")
            if isinstance(ster, dict):
                summary_parts.append(f"L={ster.get('L', 0):.2f} B5={ster.get('B5', 0):.2f}")
            summary = " | ".join(summary_parts)
            painter.setFont(QtGui.QFont("DejaVu Sans", 9, QtGui.QFont.Weight.Bold))
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(summary) + 16
            th_px = fm.height() + 8
            sx = int(max(12, min(w - tw - 12, c2d[0] - tw / 2)))
            sy = int(max(12, min(h - th_px - 12, c2d[1] + 24)))
            painter.setPen(QtGui.QPen(QtGui.QColor("#38bdf8"), 1.3))
            painter.setBrush(
                QtGui.QColor(255, 255, 255, 230) if is_white_vp else QtGui.QColor(15, 23, 42, 230)
            )
            painter.drawRoundedRect(QtCore.QRect(sx, sy, tw, th_px), 6, 6)
            painter.setPen(QtGui.QColor("#0f172a") if is_white_vp else QtGui.QColor("#f8fafc"))
            painter.drawText(sx + 8, sy + 4 + fm.ascent(), summary)

        painter.restore()

    def _draw_symmetry_overlay(
        self,
        painter: QtGui.QPainter,
        mvp: QtGui.QMatrix4x4,
        w: int,
        h: int,
        is_white_vp: bool,
    ) -> None:
        """Render live 3D symmetry elements: C_n axes, translucent sigma mirror planes, and inversion center i."""
        data = getattr(self, "symmetry_overlay", None)
        if not isinstance(data, dict) or not data:
            return

        painter.save()
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)

        # 1. Translucent sigma mirror planes first (back-to-front approximation)
        sigma_planes = data.get("sigma_planes") or []
        for idx, pl in enumerate(sigma_planes):
            center = np.asarray(pl.get("center", [0.0, 0.0, 0.0]), dtype=np.float64)
            t1 = np.asarray(pl.get("tangent1", [1.0, 0.0, 0.0]), dtype=np.float64)
            t2 = np.asarray(pl.get("tangent2", [0.0, 1.0, 0.0]), dtype=np.float64)
            ext = float(pl.get("extent", 2.4))
            corners_3d = [
                center + ext * t1 + ext * t2,
                center - ext * t1 + ext * t2,
                center - ext * t1 - ext * t2,
                center + ext * t1 - ext * t2,
            ]
            poly = QtGui.QPolygonF()
            for c3 in corners_3d:
                c2 = self._project_3d_point(c3, mvp, w, h)
                if c2 is not None:
                    poly.append(QtCore.QPointF(c2[0], c2[1]))
            if poly.size() == 4:
                is_sh = "h" in str(pl.get("label", ""))
                col_base = QtGui.QColor(20, 184, 166) if is_sh else QtGui.QColor(56, 189, 248)
                painter.setPen(
                    QtGui.QPen(
                        QtGui.QColor(col_base.red(), col_base.green(), col_base.blue(), 195),
                        1.4,
                        QtCore.Qt.PenStyle.DashLine,
                    )
                )
                painter.setBrush(
                    QtGui.QColor(col_base.red(), col_base.green(), col_base.blue(), 38)
                )
                painter.drawPolygon(poly)
                lbl_pos = self._project_3d_point(corners_3d[0], mvp, w, h)
                if lbl_pos is not None:
                    painter.setFont(QtGui.QFont("DejaVu Sans", 8, QtGui.QFont.Weight.Bold))
                    painter.setPen(
                        QtGui.QColor("#0f766e" if is_sh else "#0284c7")
                        if is_white_vp
                        else QtGui.QColor("#5eead4" if is_sh else "#7dd3fc")
                    )
                    painter.drawText(
                        int(lbl_pos[0]) + 4,
                        int(lbl_pos[1]) - 4,
                        str(pl.get("label", f"σ{idx + 1}")),
                    )

        # 2. C_n rotational axes with dual arrowheads & order badges
        cn_axes = data.get("cn_axes") or []
        for ax in cn_axes:
            orig = np.asarray(ax.get("origin", [0.0, 0.0, 0.0]), dtype=np.float64)
            direction = np.asarray(ax.get("direction", [0.0, 0.0, 1.0]), dtype=np.float64)
            ext = float(ax.get("extent", 2.8))
            is_prin = bool(ax.get("is_principal", False))
            p_pos = self._project_3d_point(orig + ext * direction, mvp, w, h)
            p_neg = self._project_3d_point(orig - ext * direction, mvp, w, h)
            if p_pos is None or p_neg is None:
                continue

            col = QtGui.QColor("#f59e0b" if is_prin else "#a855f7")
            pen = QtGui.QPen(col, 2.8 if is_prin else 2.0)
            painter.setPen(pen)
            painter.drawLine(
                QtCore.QPointF(p_neg[0], p_neg[1]), QtCore.QPointF(p_pos[0], p_pos[1])
            )

            # Axis tip dot + label badge
            painter.setBrush(col)
            painter.drawEllipse(QtCore.QPointF(p_pos[0], p_pos[1]), 4.5, 4.5)
            lbl = str(ax.get("label", f"C{ax.get('order', 2)}"))
            painter.setFont(QtGui.QFont("DejaVu Sans", 8, QtGui.QFont.Weight.Bold))
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(lbl) + 8
            th_px = fm.height() + 4
            bx = int(p_pos[0] + 6)
            by = int(p_pos[1] - th_px / 2)
            painter.setPen(QtGui.QPen(col, 1.1))
            painter.setBrush(
                QtGui.QColor(255, 255, 255, 225) if is_white_vp else QtGui.QColor(15, 23, 42, 225)
            )
            painter.drawRoundedRect(QtCore.QRect(bx, by, tw, th_px), 4, 4)
            painter.setPen(QtGui.QColor("#0f172a") if is_white_vp else QtGui.QColor("#fef3c7"))
            painter.drawText(bx + 4, by + 2 + fm.ascent(), lbl)

        # 3. Inversion center i marker
        inv = data.get("inversion_center") or {}
        if inv.get("present"):
            inv_p = self._project_3d_point(inv.get("position", [0.0, 0.0, 0.0]), mvp, w, h)
            if inv_p is not None:
                pt = QtCore.QPointF(inv_p[0], inv_p[1])
                painter.setPen(QtGui.QPen(QtGui.QColor(244, 63, 94, 180), 2.0))
                painter.setBrush(QtGui.QColor(244, 63, 94, 70))
                painter.drawEllipse(pt, 9.0, 9.0)
                painter.setFont(QtGui.QFont("DejaVu Sans", 9, QtGui.QFont.Weight.Bold))
                painter.setPen(QtGui.QColor("#be123c") if is_white_vp else QtGui.QColor("#fda4af"))
                painter.drawText(int(inv_p[0]) + 11, int(inv_p[1]) - 6, "i")

        # 4. Top-left point-group HUD badge
        pg = str(data.get("point_group", "")).strip()
        if pg:
            hud = f"Symmetry: {pg} ({len(cn_axes)} C_n, {len(sigma_planes)} σ{', i' if inv.get('present') else ''})"
            painter.setFont(QtGui.QFont("DejaVu Sans", 8, QtGui.QFont.Weight.Bold))
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(hud) + 14
            th_px = fm.height() + 6
            painter.setPen(QtGui.QPen(QtGui.QColor("#a855f7"), 1.2))
            painter.setBrush(
                QtGui.QColor(255, 255, 255, 220) if is_white_vp else QtGui.QColor(15, 23, 42, 220)
            )
            painter.drawRoundedRect(QtCore.QRect(14, 14, tw, th_px), 5, 5)
            painter.setPen(QtGui.QColor("#0f172a") if is_white_vp else QtGui.QColor("#f3e8ff"))
            painter.drawText(21, 17 + fm.ascent(), hud)

        painter.restore()
