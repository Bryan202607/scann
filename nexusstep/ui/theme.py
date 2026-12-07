"""Charte graphique : ardoise et acier en mode sombre, Segoe UI + Consolas (repli DejaVu), voyants VERT / ROUGE nets."""
from __future__ import annotations

from PySide6.QtGui import QFont, QFontDatabase

BG, PANEL, GRID, EDGE = "#161A20", "#1F242C", "#313842", "#424B58"
TEXT, MUTED = "#E4E8ED", "#929CA9"
STEEL, UPPER, AMBER, TEAL = "#60A5E0", "#7E8C9C", "#FFB242", "#70D6C4"
GREEN, GREEN_DIM, RED, RED_DIM = "#26CD70", "#1C3C2C", "#EC424C", "#462226"


def _family(candidates: list[str]) -> str:
    available = set(QFontDatabase.families())
    return next((c for c in candidates if c in available), candidates[-1])


def sans(px: int, bold: bool = False) -> QFont:
    f = QFont(_family(["Segoe UI", "DejaVu Sans", "Arial"]))
    f.setPixelSize(px)
    f.setBold(bold)
    return f


def mono(px: int, bold: bool = False) -> QFont:
    f = QFont(_family(["Consolas", "DejaVu Sans Mono", "Courier New"]))
    f.setPixelSize(px)
    f.setBold(bold)
    return f


STYLE = f"""
QWidget {{ background: {BG}; color: {TEXT}; font-size: 20px; }}
QFrame#panel {{ background: {PANEL}; border: 1px solid {EDGE}; border-radius: 6px; }}
QFrame#panel QLabel {{ background: transparent; }}
QFrame#header {{ background: {PANEL}; border: none; }}
QFrame#header QLabel {{ background: transparent; }}
QLabel#panelTitle {{ color: {MUTED}; font-weight: bold; font-size: 20px; }}
QLabel#banner {{ background: {AMBER}; color: {BG}; font-weight: bold; padding: 8px; }}
QPushButton {{ background: {PANEL}; border: 1px solid {EDGE}; border-radius: 5px; padding: 10px 20px; }}
QPushButton:hover {{ border-color: {STEEL}; }}
QPushButton:disabled {{ color: {MUTED}; border-color: {GRID}; }}
QPushButton#primary {{ background: {STEEL}; color: {BG}; border: none; font-weight: bold; }}
QPushButton#primary:disabled {{ background: {GRID}; color: {MUTED}; }}
QPushButton#stop {{ border-color: {RED}; color: {RED}; }}
QLineEdit {{ background: {PANEL}; border: 1px solid {EDGE}; border-radius: 5px; padding: 9px; selection-background-color: {STEEL}; }}
QLineEdit:focus {{ border-color: {STEEL}; }}
QTableWidget {{ background: {PANEL}; border: none; alternate-background-color: #242A33; }}
QHeaderView::section {{ background: {PANEL}; color: {MUTED}; border: none; border-bottom: 1px solid {EDGE};
                        padding: 6px; font-weight: bold; }}
QDialog {{ background: {BG}; }}
QTabWidget::pane {{ border: 1px solid {EDGE}; border-radius: 6px; top: -1px; }}
QTabBar::tab {{ background: {PANEL}; color: {MUTED}; padding: 12px 26px; border: 1px solid {EDGE}; border-bottom: none;
               margin-right: 4px; border-top-left-radius: 6px; border-top-right-radius: 6px; }}
QTabBar::tab:selected {{ color: {TEXT}; background: {BG}; border-color: {STEEL}; }}
QSpinBox, QDoubleSpinBox, QComboBox {{ background: {PANEL}; border: 1px solid {EDGE}; border-radius: 5px; padding: 7px; }}
QTableWidget::item:selected {{ background: #2C3947; color: {TEXT}; }}
"""
