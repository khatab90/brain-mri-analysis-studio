"""Generates the application's line icons (SVG), logo (SVG/PNG) and Windows .ico.

All icons are original simple 24×24 stroke drawings. The token CURRENT is replaced
with a colour at runtime so icons follow the theme.
Run:  python build_tools/make_icons.py
"""
from __future__ import annotations

import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "icons"

HEAD = ('<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" '
        'stroke="CURRENT" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">')


def gear_path() -> str:
    pts = []
    teeth, r_out, r_in = 8, 9.5, 7.3
    for i in range(teeth * 4):
        a = 2 * math.pi * i / (teeth * 4)
        r = r_out if (i % 4) in (1, 2) else r_in
        pts.append(f"{12 + r * math.cos(a):.2f},{12 + r * math.sin(a):.2f}")
    return f'<polygon points="{" ".join(pts)}"/><circle cx="12" cy="12" r="3"/>'


ICONS = {
    "dashboard": '<rect x="3" y="3" width="7.5" height="9" rx="1.5"/><rect x="13.5" y="3" width="7.5" height="5" rx="1.5"/>'
                 '<rect x="13.5" y="11" width="7.5" height="10" rx="1.5"/><rect x="3" y="15" width="7.5" height="6" rx="1.5"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="8.5" cy="9.5" r="1.8"/>'
             '<path d="M21 16l-5-5-9 9"/>',
    "process": '<path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h.01"/><circle cx="16" cy="6" r="2"/>'
               '<circle cx="10" cy="12" r="2"/><circle cx="18" cy="18" r="2"/>',
    "ai": '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 2v4M15 2v4M9 18v4M15 18v4M2 9h4M2 15h4M18 9h4M18 15h4"/>'
          '<path d="M10 14.5l2-5 2 5M10.7 13h2.6"/>',
    "compare": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M12 2v20"/><path d="M8 10l-2 2 2 2M16 10l2 2-2 2"/>',
    "results": '<path d="M4 20V4"/><path d="M4 20h16"/><rect x="7" y="12" width="3" height="5" rx="0.5"/>'
               '<rect x="12" y="8" width="3" height="9" rx="0.5"/><rect x="17" y="5" width="3" height="12" rx="0.5"/>',
    "settings": gear_path(),
    "open": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v1"/><path d="M3 7v11a2 2 0 0 0 2 2h12.5a2 2 0 0 0 1.9-1.4L22 12H7.5a2 2 0 0 0-1.9 1.4L3 20"/>',
    "play": '<path d="M7 4.5v15l12-7.5z"/>',
    "save": '<path d="M5 3h11l4 4v12a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V5a2 1 0 0 1 1-2z"/><path d="M8 3v5h7V3"/><rect x="7" y="13" width="10" height="6" rx="1"/>',
    "export": '<path d="M12 3v12"/><path d="M7 10l5 5 5-5"/><path d="M4 17v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2"/>',
    "pdf": '<path d="M6 2h8l5 5v13a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2z"/><path d="M14 2v5h5"/><path d="M8 13h8M8 17h5"/>',
    "zoom_in": '<circle cx="11" cy="11" r="7"/><path d="M21 21l-5-5M11 8v6M8 11h6"/>',
    "zoom_out": '<circle cx="11" cy="11" r="7"/><path d="M21 21l-5-5M8 11h6"/>',
    "fit": '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/><rect x="8" y="8" width="8" height="8" rx="1"/>',
    "actual": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M8 9v6M15 9v6M11.5 10.5v.01M11.5 13.5v.01"/>',
    "reset": '<path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/>',
    "check": '<path d="M5 12.5l4.5 4.5L19 7.5"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.5v.01"/>',
    "alert": '<path d="M12 3l9.5 17h-19z"/><path d="M12 10v4.5M12 17.5v.01"/>',
    "history": '<path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/><path d="M12 7.5V12l3 2"/>',
    "acquisition": '<path d="M4 8V5a1 1 0 0 1 1-1h3M16 4h3a1 1 0 0 1 1 1v3M20 16v3a1 1 0 0 1-1 1h-3M8 20H5a1 1 0 0 1-1-1v-3"/>'
                   '<ellipse cx="12" cy="12" rx="4.5" ry="5.5"/><path d="M12 6.5v11"/>',
    "preprocess": '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 15l6-6 4 4 3-3 5 5"/>',
    "enhance": '<circle cx="12" cy="12" r="8.5"/><path d="M12 3.5v17"/><path d="M12 3.5a8.5 8.5 0 0 1 0 17z" fill="CURRENT"/>',
    "filter": '<path d="M3 5h18l-7 8.5V20l-4-2v-4.5z"/>',
    "edges": '<path d="M12 3l9 9-9 9-9-9z"/><path d="M12 8l4 4-4 4-4-4z"/>',
    "threshold": '<rect x="3.5" y="3.5" width="17" height="17" rx="2"/><path d="M3.5 20.5L20.5 3.5"/>'
                 '<path d="M20.5 3.5v17h-17z" fill="CURRENT"/>',
    "morphology": '<circle cx="9" cy="12" r="5"/><circle cx="15" cy="12" r="5"/>',
    "components": '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="5" width="7" height="5" rx="1.5"/>'
                  '<rect x="6" y="14" width="10" height="7" rx="1.5"/>',
    "chevron_down": '<path d="M6 9l6 6 6-6"/>',
    "chevron_right": '<path d="M9 6l6 6-6 6"/>',
    "learn": '<path d="M2 8l10-5 10 5-10 5z"/><path d="M6 10v5c0 1.7 2.7 3 6 3s6-1.3 6-3v-5"/><path d="M22 8v6"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5z"/><path d="M3 13l9 5 9-5"/>',
    "cpu": '<rect x="5" y="5" width="14" height="14" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
           '<path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>',
    "folder": '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>',
    "eye": '<path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
    "mask": '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M8 15c0-4 2-7 5-7s3 3 2 5-2 4-4 4-3-1-3-2z" fill="CURRENT"/>',
    "grid": '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/>'
            '<rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
}

LOGO = """<svg xmlns="http://www.w3.org/2000/svg" width="256" height="256" viewBox="0 0 64 64">
<defs>
 <linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
  <stop offset="0" stop-color="#3B82F6"/><stop offset="1" stop-color="#22D3EE"/>
 </linearGradient>
</defs>
<rect x="2" y="2" width="60" height="60" rx="14" fill="#0B1220" stroke="url(#g)" stroke-width="2.5"/>
<path d="M32 13c-7 0-13 4-15 10-3 1-5 4-5 8 0 5 4 9 8 9 1 5 6 9 12 9" fill="none" stroke="url(#g)" stroke-width="3" stroke-linecap="round"/>
<path d="M32 13c7 0 13 4 15 10 3 1 5 4 5 8 0 5-4 9-8 9-1 5-6 9-12 9" fill="none" stroke="url(#g)" stroke-width="3" stroke-linecap="round"/>
<path d="M32 13v36" stroke="url(#g)" stroke-width="2.2" stroke-linecap="round"/>
<path d="M22 23c3 0 5 2 5 5M42 23c-3 0-5 2-5 5M20 33c3-1 6 0 7 3M44 33c-3-1-6 0-7 3M25 42c1-2 3-3 5-2M39 42c-1-2-3-3-5-2" fill="none" stroke="#94A3B8" stroke-width="2" stroke-linecap="round"/>
<circle cx="41" cy="22" r="4" fill="#22D3EE" opacity="0.9"/>
<path d="M8 54h48" stroke="#22D3EE" stroke-width="1.5" stroke-dasharray="2 3" opacity="0.6"/>
</svg>"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, body in ICONS.items():
        (OUT / f"{name}.svg").write_text(HEAD + body + "</svg>", encoding="utf-8")
    # fixed-colour helper icons used by the QSS (check marks, combo arrows)
    (OUT / "qss_check.svg").write_text(HEAD.replace("CURRENT", "#FFFFFF").replace('stroke-width="1.8"', 'stroke-width="3"')
                                       + ICONS["check"] + "</svg>", encoding="utf-8")
    for col, tag in (("#94A3B8", "dark"), ("#475569", "light")):
        (OUT / f"qss_chevron_{tag}.svg").write_text(HEAD.replace("CURRENT", col) + ICONS["chevron_down"] + "</svg>",
                                                     encoding="utf-8")
    (OUT / "logo.svg").write_text(LOGO, encoding="utf-8")
    try:
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QGuiApplication, QImage, QPainter
        from PySide6.QtSvg import QSvgRenderer
        from PIL import Image

        app = QGuiApplication.instance() or QGuiApplication([])
        r = QSvgRenderer(str(OUT / "logo.svg"))
        img = QImage(256, 256, QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        r.render(p)
        p.end()
        img.save(str(OUT / "logo.png"))
        Image.open(OUT / "logo.png").save(OUT / "app.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
        del app
    except Exception as exc:  # pragma: no cover
        print("PNG/ICO generation skipped:", exc)
    print(f"Wrote {len(ICONS)} icons to {OUT}")


if __name__ == "__main__":
    main()
