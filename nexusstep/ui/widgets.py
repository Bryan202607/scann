from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QAbstractItemView, QFrame, QHeaderView, QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget

from ..balance import Balance
from ..gait import FEATURES, KIND
from ..labels import LABELS, UNITS, fmt_balance, fmt_value
from ..signature import Profile
from ..skeleton import BONES, INDEX
from . import theme
from .theme import mono, sans

LEG_BONES = {(11, 13), (13, 15), (12, 14), (14, 16), (11, 12)}
LEG_JOINTS = {INDEX[f"{s}_{j}"] for s in "lr" for j in ("hip", "knee", "ankle")}


class Panel(QFrame):
    def __init__(self, title: str = "") -> None:
        super().__init__()
        self.setObjectName("panel")
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(18, 14, 18, 14)
        if title:
            label = QLabel(title)
            label.setObjectName("panelTitle")
            self.body.addWidget(label)


class LampPair(QWidget):
    """Voyants VERT et ROUGE : un seul allumé ; aucun allumé en attente."""

    def __init__(self) -> None:
        super().__init__()
        self._green: bool | None = None
        self.setMinimumSize(260, 150)

    def set_state(self, green: bool | None) -> None:
        self._green = green
        self.update()

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        r = min(h * 0.30, w * 0.17)
        for i, (label, lit, dim, on) in enumerate((("VERT", theme.GREEN, theme.GREEN_DIM, self._green is True),
                                                    ("ROUGE", theme.RED, theme.RED_DIM, self._green is False))):
            c = QPointF(w * (0.27 + 0.46 * i), h * 0.40)
            p.setPen(QPen(QColor(theme.EDGE), 2))
            p.setBrush(QColor(theme.BG))
            p.drawEllipse(c, r * 1.17, r * 1.17)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(lit if on else dim))
            p.drawEllipse(c, r, r)
            if on:
                p.setBrush(QColor(lit).lighter(150))
                p.drawEllipse(c + QPointF(-r * 0.3, -r * 0.3), r * 0.26, r * 0.26)
            p.setFont(mono(20, True))
            p.setPen(QColor(theme.TEXT if on else theme.MUTED))
            p.drawText(QRectF(c.x() - 70, c.y() + r * 1.3, 140, 30), Qt.AlignCenter, label)


def _sphere(p: QPainter, c: QPointF, r: float, color: QColor) -> None:
    g = QRadialGradient(c.x() - r * 0.3, c.y() - r * 0.3, r * 1.5)
    g.setColorAt(0.0, color.lighter(170))
    g.setColorAt(0.55, color)
    g.setColorAt(1.0, color.darker(180))
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(g))
    p.drawEllipse(c, r, r)


class BrindilleView(QWidget):
    """Brindille 3D vue de côté : os en segments, articulations en sphères, jambes en acier, repère métrique."""

    def __init__(self) -> None:
        super().__init__()
        self._pts: np.ndarray | None = None
        self._lengths: dict[str, float] = {}
        self.setMinimumSize(420, 420)

    def set_pose(self, pts: np.ndarray | None, lengths: dict[str, float] | None = None) -> None:
        self._pts, self._lengths = pts, lengths or {}
        self.update()

    def paintEvent(self, _) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        ground, scale = h - 56.0, (h - 100.0) / 1.85
        p.setPen(QPen(QColor(theme.TEXT), 3))
        p.drawLine(QPointF(10, ground), QPointF(w - 10, ground))
        p.setPen(QPen(QColor(theme.MUTED), 3))
        p.drawLine(QPointF(14, h - 22), QPointF(14 + 0.5 * scale, h - 22))
        p.setFont(mono(18))
        p.drawText(QPointF(22 + 0.5 * scale, h - 16), "0,5 m")
        if self._pts is None:
            p.setPen(QColor(theme.MUTED))
            p.setFont(sans(24))
            p.drawText(QRectF(0, 0, w, ground), Qt.AlignCenter, "En attente d'un passage…")
            return
        pts = self._pts
        cx = float(np.nanmean(pts[[INDEX["l_hip"], INDEX["r_hip"]], 0]))
        pos = lambda i: QPointF(w / 2 + (pts[i, 0] - cx) * scale, ground - pts[i, 2] * scale)
        ok = np.all(np.isfinite(pts), axis=1)
        for a, b in BONES:
            if ok[a] and ok[b]:
                leg = (a, b) in LEG_BONES
                pen = QPen(QColor(theme.STEEL if leg else theme.UPPER), 9 if leg else 5)
                pen.setCapStyle(Qt.RoundCap)
                p.setPen(pen)
                p.drawLine(pos(a), pos(b))
        for i in np.flatnonzero(ok):
            leg = int(i) in LEG_JOINTS
            _sphere(p, pos(int(i)), 13 if leg else 9, QColor(theme.STEEL if leg else theme.UPPER))
        p.setFont(mono(20, True))
        for side, col, sign in (("l", theme.AMBER, 1), ("r", theme.TEAL, -1)):
            for bone, a, b in (("thigh", "hip", "knee"), ("shank", "knee", "ankle")):
                ia, ib = INDEX[f"{side}_{a}"], INDEX[f"{side}_{b}"]
                if f"{bone}_{side}" not in self._lengths or not (ok[ia] and ok[ib]):
                    continue
                mid = (pos(ia) + pos(ib)) / 2
                # étiquettes en deux colonnes fixes (G à droite, D à gauche) reliées à l'os : jamais de chevauchement
                box = QRectF(w / 2 + (70 if sign > 0 else -200), mid.y() - 17, 130, 34)
                edge = QPointF(box.left() if sign > 0 else box.right(), mid.y())
                p.setPen(QPen(QColor(col), 1))
                p.drawLine(mid, edge)
                p.setBrush(QColor(theme.BG))
                p.drawRoundedRect(box, 4, 4)
                p.setPen(QColor(col))
                p.drawText(box, Qt.AlignCenter, f"{'G' if side == 'l' else 'D'} {self._lengths[f'{bone}_{side}'] * 1000:.0f} mm")


class MeasuresTable(QTableWidget):
    HEADERS = ("MESURE", "BRUT", "BALANCE", "CORRIGÉ", "PROFIL", "ÉCART")

    def __init__(self) -> None:
        super().__init__(len(FEATURES), len(self.HEADERS))
        self.setHorizontalHeaderLabels(self.HEADERS)
        self.verticalHeader().hide()
        self.setShowGrid(False)
        self.setAlternatingRowColors(True)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.NoSelection)
        self.setFocusPolicy(Qt.NoFocus)
        self.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for c in range(1, len(self.HEADERS)):
            self.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeToContents)
        for r, name in enumerate(FEATURES):
            self.verticalHeader().setSectionResizeMode(r, QHeaderView.Fixed)
            self.setRowHeight(r, 38)
            self._set(r, 0, f"{LABELS[name]} ({UNITS[KIND[name]]})", sans(20), theme.TEXT, Qt.AlignLeft)
        self.clear_values()

    def _set(self, r: int, c: int, text: str, font, color: str, align=Qt.AlignRight) -> None:
        item = QTableWidgetItem(text)
        item.setFont(font)
        item.setForeground(QColor(color))
        item.setTextAlignment(align | Qt.AlignVCenter)
        self.setItem(r, c, item)

    def clear_values(self) -> None:
        for r in range(len(FEATURES)):
            for c in range(1, len(self.HEADERS)):
                self._set(r, c, "", mono(20), theme.MUTED)

    def set_data(self, raw: dict, balance: Balance, corrected: dict, profile: Profile | None, z: dict) -> None:
        for r, name in enumerate(FEATURES):
            self._set(r, 1, fmt_value(name, raw[name]), mono(20), theme.MUTED)
            self._set(r, 2, fmt_balance(name, balance), mono(20), theme.MUTED)
            self._set(r, 3, fmt_value(name, corrected[name]), mono(20, True), theme.TEXT)
            if profile is not None and name in z:
                self._set(r, 4, fmt_value(name, profile.mean[name]), mono(20), theme.TEXT)
                self._set(r, 5, f"{z[name]:.2f}", mono(20, True), theme.GREEN if z[name] <= 1.0 else theme.RED)
            else:
                self._set(r, 4, "", mono(20), theme.MUTED)
                self._set(r, 5, "", mono(20), theme.MUTED)


class SimpleTable(QTableWidget):
    """Tableau de lecture à lignes sélectionnables (profils, comptes, journal)."""

    def __init__(self, headers: list[str], stretch: int = 0) -> None:
        super().__init__(0, len(headers))
        self.setHorizontalHeaderLabels(headers)
        self.verticalHeader().hide()
        self.setShowGrid(False)
        self.setAlternatingRowColors(True)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.horizontalHeader().setSectionResizeMode(stretch, QHeaderView.Stretch)
        for c in range(len(headers)):
            if c != stretch:
                self.horizontalHeader().setSectionResizeMode(c, QHeaderView.ResizeToContents)

    def set_rows(self, rows: list[list[str]], colors: dict[tuple[int, int], str] | None = None, mono_cols: tuple[int, ...] = ()) -> None:
        self.setRowCount(len(rows))
        for r, row in enumerate(rows):
            self.setRowHeight(r, 38)
            for c, text in enumerate(row):
                item = QTableWidgetItem(text)
                item.setFont(mono(20) if c in mono_cols else sans(20))
                item.setForeground(QColor((colors or {}).get((r, c), theme.TEXT)))
                item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                self.setItem(r, c, item)

    def selected(self, col: int = 0) -> str | None:
        row = self.currentRow()
        item = self.item(row, col) if row >= 0 else None
        return item.text() if item else None
