"""Rendu HD des aperçus (PNG 1920x1080) : palette ardoise/acier, sans-serif + monospace, suréchantillonnage x2."""
from __future__ import annotations

import textwrap
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .net.cluster import ClusterConfig
from .skeleton import BONES, INDEX

SS = 2  # suréchantillonnage pour un tracé lissé
W, H = 1920, 1080
BG, PANEL, GRID, EDGE = (22, 26, 32), (31, 36, 44), (49, 56, 66), (66, 75, 88)
TEXT, MUTED = (228, 232, 237), (146, 156, 169)
STEEL, UPPER, AMBER, TEAL = (96, 165, 224), (126, 140, 156), (255, 178, 66), (112, 214, 196)
GREEN, GREEN_DIM, RED, RED_DIM = (38, 205, 112), (28, 60, 44), (236, 66, 76), (70, 34, 38)
LEG_BONES = {(11, 13), (13, 15), (12, 14), (14, 16), (11, 12)}

_FONTS = {
    "sans": ["C:/Windows/Fonts/segoeui.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"],
    "sansb": ["C:/Windows/Fonts/segoeuib.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf"],
    "mono": ["C:/Windows/Fonts/consola.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "DejaVuSansMono.ttf"],
    "monob": ["C:/Windows/Fonts/consolab.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", "DejaVuSansMono-Bold.ttf"],
}


@lru_cache(maxsize=None)
def font(kind: str, size: int) -> ImageFont.FreeTypeFont:
    for path in _FONTS[kind]:
        try:
            return ImageFont.truetype(path, size * SS)
        except OSError:
            continue
    return ImageFont.load_default(size * SS)


class Canvas:
    def __init__(self, w: int = W, h: int = H) -> None:
        self.w, self.h = w, h
        self.img = Image.new("RGB", (w * SS, h * SS), BG)
        self.d = ImageDraw.Draw(self.img)

    @staticmethod
    def _s(v):
        return [c * SS for c in v] if isinstance(v, (list, tuple)) else v * SS

    def rect(self, box, fill=None, outline=None, width=1, radius=0) -> None:
        self.d.rounded_rectangle(self._s(box), radius * SS, fill=fill, outline=outline, width=width * SS)

    def line(self, pts, color, width=2) -> None:
        self.d.line([tuple(self._s(p)) for p in pts], fill=color, width=int(width * SS), joint="curve")

    def circle(self, c, r, fill=None, outline=None, width=1) -> None:
        x, y = c
        self.d.ellipse(self._s([x - r, y - r, x + r, y + r]), fill=fill, outline=outline, width=int(width * SS))

    def sphere(self, c, r, color) -> None:
        """Articulation : disque ombré avec un reflet discret pour lire le volume."""
        dark = tuple(int(v * 0.62) for v in color)
        self.circle(c, r, fill=dark)
        self.circle((c[0] - r * 0.08, c[1] - r * 0.08), r * 0.88, fill=color)
        self.circle((c[0] - r * 0.30, c[1] - r * 0.30), r * 0.34, fill=tuple(min(255, int(v * 1.35 + 20)) for v in color))

    def text(self, xy, s: str, kind="sans", size=24, color=TEXT, anchor="la") -> None:
        self.d.text(tuple(self._s(xy)), s, font=font(kind, size), fill=color, anchor=anchor)

    def width(self, s: str, kind: str, size: int) -> float:
        return self.d.textlength(s, font=font(kind, size)) / SS

    def panel(self, box, title: str | None = None) -> None:
        self.rect(box, fill=PANEL, outline=EDGE, width=1, radius=6)
        if title:
            self.text((box[0] + 20, box[1] + 14), title, "sansb", 26, MUTED)

    def save(self, path: Path) -> None:
        self.img.resize((self.w, self.h), Image.LANCZOS).save(path)


def draw_brindille(c: Canvas, pts: np.ndarray, leg_r: float = 11, other_r: float = 8,
                   leg_w: float = 9, other_w: float = 5) -> None:
    """Os (segments) puis articulations (sphères) ; membres inférieurs en acier vif, reste en gris ardoise."""
    ok = np.all(np.isfinite(pts), axis=1)
    for a, b in BONES:
        if ok[a] and ok[b]:
            leg = (a, b) in LEG_BONES
            c.line([tuple(pts[a]), tuple(pts[b])], STEEL if leg else UPPER, leg_w if leg else other_w)
    legs = {INDEX[f"{s}_{j}"] for s in "lr" for j in ("hip", "knee", "ankle")}
    for i in np.flatnonzero(ok):
        leg = i in legs
        c.sphere(tuple(pts[i]), leg_r if leg else other_r, STEEL if leg else UPPER)


def _fmt_m(v: float) -> str:
    return f"{v:g}".replace("-", "−").replace(".", ",") + " m"


def render_cameras(rig, dets: dict, est: np.ndarray, path: Path) -> None:
    """4 vues recadrées 960x500 (1:1) : brindille 3D reprojetée (acier) et détections 2D (anneaux rouges)."""
    c = Canvas()
    for n, cid in enumerate(rig.cameras):
        ox, oy = (n % 2) * 960, (n // 2) * 500
        proj = rig.project(cid, est)
        cx, cy = np.nanmean(proj, axis=0)
        x0 = float(np.clip(cx - 480, 0, rig.cameras[cid].size[0] - 960))
        y0 = float(np.clip(cy - 250, 0, rig.cameras[cid].size[1] - 500))
        c.rect((ox + 8, oy + 8, ox + 952, oy + 492), fill=PANEL, outline=EDGE, radius=6)
        for gx in range(80, 960, 80):
            c.line([(ox + gx, oy + 8), (ox + gx, oy + 492)], GRID, 1)
        for gy in range(80, 500, 80):
            c.line([(ox + 8, oy + gy), (ox + 952, oy + gy)], GRID, 1)
        shift = np.array([ox - x0, oy - y0])
        draw_brindille(c, proj + shift, 11, 8, 8, 5)
        for x, y, s in dets[cid]:
            if s > 0:
                c.circle((x + shift[0], y + shift[1]), 15, outline=RED, width=3)
        c.rect((ox + 24, oy + 24, ox + 150, oy + 70), fill=BG, outline=EDGE, radius=4)
        c.text((ox + 40, oy + 47), cid.upper(), "monob", 28, TEXT, "lm")
    c.rect((0, 1000, W, H), fill=BG)
    c.circle((60, 1040), 14, outline=RED, width=3)
    c.text((90, 1040), "détection 2D (modèle de pose, bruit simulé 1 px)", "sans", 30, TEXT, "lm")
    c.sphere((1010, 1040), 13, STEEL)
    c.text((1040, 1040), "brindille 3D reprojetée", "sans", 30, TEXT, "lm")
    c.save(path)


def render_3d(rig, est: np.ndarray, path: Path, duration: float) -> None:
    """Vue de côté (x, z) et vue de dessus (x, y) en mètres, trajectoires des chevilles."""
    c = Canvas()
    c.text((40, 28), f"BRINDILLE 3D — marche simulée de {duration:g} s".replace(".", ","), "sansb", 36)
    # vue de côté
    c.panel((40, 100, 1040, 640), "VUE DE CÔTÉ  (x, z)")
    s, ox, gy = 225.0, 540.0, 590.0
    side = lambda p: np.column_stack([ox + p[:, 0] * s, gy - p[:, 2] * s])
    for xm in np.arange(-2.0, 2.01, 0.5):
        c.line([(ox + xm * s, 150), (ox + xm * s, gy)], GRID, 1)
        c.text((ox + xm * s, gy + 8), _fmt_m(float(xm)) if xm % 1 == 0 else "", "mono", 22, MUTED, "ma")
    for zm in (0.5, 1.0, 1.5):
        c.line([(60, gy - zm * s), (1020, gy - zm * s)], GRID, 1)
        c.text((64, gy - zm * s - 4), _fmt_m(zm), "mono", 22, MUTED, "ls")
    c.line([(60, gy), (1020, gy)], TEXT, 3)
    top = lambda p: np.column_stack([1480 + p[:, 0] * 125, 560 - p[:, 1] * 125])
    for f in range(0, len(est) - 1, 8):
        draw_brindille(c, side(est[f]), 4, 3, 2, 2)
    # vue de dessus
    c.panel((1080, 100, 1880, 1000), "VUE DE DESSUS  (x, y) — carré de 6 m")
    c.rect((1480 - 375, 560 - 375, 1480 + 375, 560 + 375), outline=EDGE, width=2)
    for k in (-3, -2, -1, 0, 1, 2, 3):
        c.line([(1480 + k * 125, 185), (1480 + k * 125, 935)], GRID, 1)
        c.line([(1105, 560 - k * 125), (1855, 560 - k * 125)], GRID, 1)
    for k in (-3, 0, 3):
        c.text((1480 + k * 125, 950), _fmt_m(float(k)), "mono", 22, MUTED, "ma")
    for f in range(0, len(est) - 1, 8):
        draw_brindille(c, top(est[f]), 4, 3, 2, 2)
    for cid, cam in rig.cameras.items():
        p = tuple(top((-cam.R.T @ cam.t)[None])[0])
        c.rect((p[0] - 12, p[1] - 12, p[0] + 12, p[1] + 12), fill=TEXT)
        c.text((p[0] + (20 if p[0] < 1480 else -20), p[1] + (22 if p[1] < 560 else -22)), cid.upper(), "monob", 24, TEXT,
               "la" if p[0] < 1480 else "ra")
    for name, col in (("l_ankle", AMBER), ("r_ankle", TEAL)):
        for proj in (side, top):
            c.line([tuple(q) for q in proj(est[:, INDEX[name]])], col, 5)
    draw_brindille(c, side(est[-1]), 11, 8, 9, 5)
    draw_brindille(c, top(est[-1]), 9, 7, 7, 4)
    # légende
    c.panel((40, 670, 1040, 1000), "LÉGENDE")
    items = [("os et articulations des jambes (mesurés)", STEEL, "dot"), ("haut du corps", UPPER, "dot"),
             ("trajectoire cheville gauche", AMBER, "bar"), ("trajectoire cheville droite", TEAL, "bar")]
    for i, (label, col, kind) in enumerate(items):
        y = 755 + i * 46
        if kind == "dot":
            c.sphere((72, y), 12, col)
        else:
            c.line([(56, y), (90, y)], col, 6)
        c.text((112, y), label, "sans", 28, TEXT, "lm")
    c.text((60, 975), "poses fines : instants précédents · pose épaisse : dernière image", "sans", 24, MUTED, "ls")
    c.save(path)


def _header(c: Canvas, subtitle: str, right: str) -> None:
    c.rect((0, 0, W, 84), fill=PANEL)
    c.text((40, 42), "NEXUSSTEP", "sansb", 40, TEXT, "lm")
    c.text((350, 46), subtitle, "sans", 26, MUTED, "lm")
    c.text((W - 40, 42), right, "mono", 26, TEXT, "rm")


def _lamps(c: Canvas, x_green: int, x_red: int, y: int, green: bool) -> None:
    """Deux voyants, VERT et ROUGE : un seul allumé."""
    for x, lit, dim, label, on in ((x_green, GREEN, GREEN_DIM, "VERT", green), (x_red, RED, RED_DIM, "ROUGE", not green)):
        c.circle((x, y), 54, fill=BG, outline=EDGE, width=2)
        c.circle((x, y), 46, fill=lit if on else dim)
        if on:
            c.circle((x - 14, y - 14), 12, fill=tuple(min(255, v + 70) for v in lit))
        c.text((x, y + 77), label, "monob", 24, TEXT if on else MUTED, "mm")


_MACHINES = {  # rôle -> (numéro, titre, modules)
    "db": (1, "Serveur BDD", "base chiffrée · signatures · journal"),
    "fusion": (2, "Fusion 3D", "caméras · détection 2D des poses"),
    "skeleton": (3, "Brindille", "triangulation · squelette 3D"),
    "orchestrator": (4, "Maître d'orchestre", "mesures · signature · voyants"),
}
_STAGES = (("capture", "capture + poses 2D", STEEL), ("skeleton", "brindille 3D", TEAL),
           ("decision", "mesures + décision", AMBER), ("log", "journal", UPPER))


def render_network(path: Path, cluster: ClusterConfig, links: dict[str, tuple[bool, float | None]],
                   group_ms: dict[str, float], alone_ms: dict[str, float], green: bool, message: str, version: str) -> None:
    """Topologie du mode Groupé (4 machines + switch), état des liaisons, durée de chaque étape d'un passage."""
    c = Canvas()
    _header(c, "Architecture — mode Groupé sur switch réseau local", f"VERSION {version}")
    boxes = {"db": (60, 120), "orchestrator": (1300, 120), "fusion": (60, 420), "skeleton": (1300, 420)}
    c.rect((810, 250, 1110, 390), fill=PANEL, outline=EDGE, width=2, radius=10)
    c.text((960, 300), "SWITCH", "sansb", 34, TEXT, "mm")
    c.text((960, 345), "réseau local", "sans", 24, MUTED, "mm")
    anchors = {"db": ((620, 245), (810, 290)), "fusion": ((620, 545), (810, 355)),
               "orchestrator": ((1300, 245), (1110, 290)), "skeleton": ((1300, 545), (1110, 355))}
    for role, (x, y) in boxes.items():
        ok, ms = links.get(role, (True, None))
        col = (STEEL if ok else RED)
        a, b = anchors[role]
        c.line([a, b], col, 4)
        if role != "orchestrator":
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + (-34 if y < 300 else 34)
            c.text((mx, my - 14), "mTLS 1.3" if ok else "HORS LIGNE", "mono", 22, MUTED if ok else RED, "mm")
            if ok and ms is not None:
                c.text((mx, my + 14), f"{ms:.0f} ms", "monob", 24, TEXT, "mm")
        n, title, modules = _MACHINES[role]
        c.panel((x, y, x + 560, y + 250))
        c.text((x + 24, y + 22), f"MACHINE {n}", "sansb", 22, MUTED)
        c.text((x + 24, y + 58), title, "sansb", 36, TEXT)
        m = cluster.machines[role]
        c.text((x + 24, y + 118), f"{m.host}:{m.port}", "monob", 28, TEXT)
        c.text((x + 24, y + 164), modules, "sans", 24, MUTED)
        c.circle((x + 36, y + 216), 9, fill=GREEN if ok else RED)
        c.text((x + 58, y + 216), "EN LIGNE" if ok else "INJOIGNABLE", "monob", 22, GREEN if ok else RED, "lm")

    c.panel((40, 710, 1500, 1040), "DURÉE D'UN PASSAGE")
    scale = 1060 / max(sum(group_ms.values()), sum(alone_ms.values()), 1.0)
    for row, (label, ms) in enumerate((("Groupé", group_ms), ("Individuel", alone_ms))):
        y = 800 + row * 100
        c.text((64, y + 28), label, "sansb", 28, TEXT, "lm")
        x = 300.0
        for key, name, col in _STAGES:
            if key in ms:
                wd = ms[key] * scale
                c.rect((x, y, x + max(wd, 3), y + 56), fill=col, radius=3)
                x += max(wd, 3) + 2
        total = sum(ms.values())
        c.text((1480, y + 28), f"{total:.0f} ms" if ms else "—", "monob", 28, TEXT, "rm")
    for i, (key, name, col) in enumerate(_STAGES):
        lx = 64 + i * 340
        c.rect((lx, 988, lx + 22, 1010), fill=col, radius=3)
        c.text((lx + 34, 999), name, "sans", 24, TEXT, "lm")

    c.panel((1520, 710, 1880, 1040))
    _lamps(c, 1610, 1790, 810, green)
    c.text((1700, 935), "ACCÈS AUTORISÉ" if green else "ACCÈS REFUSÉ", "sansb", 32, GREEN if green else RED, "mm")
    for i, ln in enumerate(textwrap.wrap(message, 30)[:3]):
        c.text((1700, 975 + i * 28), ln, "mono", 22, TEXT if green else RED, "mm")
    c.save(path)
