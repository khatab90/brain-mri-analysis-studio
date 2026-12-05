"""Theme engine: colour tokens + QSS template → application stylesheet."""
from __future__ import annotations

from string import Template

from utils.paths import asset_path

THEMES: dict[str, dict[str, str]] = {
    "Dark Medical Studio": {
        "bg": "#0B1220", "bg2": "#111C2E", "panel": "#17243A", "panel_alt": "#1C2B44",
        "input": "#0F1A2B", "viewer": "#070D18",
        "border": "#24344F", "border_strong": "#33476A",
        "accent": "#3B82F6", "accent_hover": "#2F6FE0", "accent_soft": "rgba(59,130,246,0.18)",
        "accent2": "#22D3EE",
        "success": "#22C55E", "success_soft": "rgba(34,197,94,0.15)",
        "warning": "#F59E0B", "warning_soft": "rgba(245,158,11,0.12)",
        "error": "#EF4444", "error_soft": "rgba(239,68,68,0.13)",
        "text": "#F1F5F9", "text2": "#94A3B8", "disabled": "#52627C",
        "hover": "#1F3050", "pressed": "#16243C",
        "chevron_tag": "dark", "mpl_bg": "#17243A", "mpl_grid": "#2A3B58",
    },
    "Light Clinical": {
        "bg": "#EEF2F7", "bg2": "#E3E9F1", "panel": "#FFFFFF", "panel_alt": "#F5F7FA",
        "input": "#FFFFFF", "viewer": "#0B1220",
        "border": "#D3DCE7", "border_strong": "#B6C3D4",
        "accent": "#2563EB", "accent_hover": "#1D4ED8", "accent_soft": "rgba(37,99,235,0.12)",
        "accent2": "#0891B2",
        "success": "#16A34A", "success_soft": "rgba(22,163,74,0.12)",
        "warning": "#D97706", "warning_soft": "rgba(217,119,6,0.12)",
        "error": "#DC2626", "error_soft": "rgba(220,38,38,0.10)",
        "text": "#0F172A", "text2": "#475569", "disabled": "#94A3B8",
        "hover": "#E8EEF6", "pressed": "#DCE4EF",
        "chevron_tag": "light", "mpl_bg": "#FFFFFF", "mpl_grid": "#E2E8F0",
    },
}
DEFAULT_THEME = "Dark Medical Studio"

_current = DEFAULT_THEME


def tokens(name: str | None = None) -> dict[str, str]:
    return THEMES.get(name or _current, THEMES[DEFAULT_THEME])


def current_name() -> str:
    return _current


def build_stylesheet(name: str) -> str:
    t = dict(tokens(name))
    t["check"] = asset_path("icons", "qss_check.svg").as_posix()
    t["chevron"] = asset_path("icons", f"qss_chevron_{t['chevron_tag']}.svg").as_posix()
    template = Template(asset_path("styles", "base.qss").read_text(encoding="utf-8"))
    return template.safe_substitute(t)


def apply_theme(app, name: str) -> None:
    global _current
    _current = name if name in THEMES else DEFAULT_THEME
    app.setStyleSheet(build_stylesheet(_current))


def apply_app_font(app) -> str:
    """Use the platform UI font (Segoe UI on Windows) with a sensible fallback chain."""
    from PySide6.QtGui import QFont, QFontDatabase
    families = set(QFontDatabase.families())
    for fam in ("Segoe UI", "Inter", "Noto Sans", "DejaVu Sans", "Arial"):
        if fam in families:
            app.setFont(QFont(fam, 10))
            return fam
    return app.font().family()
