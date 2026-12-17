"""VIGIL brand assets — SVG logo and brand identity helpers."""
from __future__ import annotations


def get_vigil_shield_svg(size: int = 60) -> str:
    """Return the VIGIL shield logo as a compact single-line SVG string."""
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 60 60" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<defs>'
        '<linearGradient id="shieldGrad" x1="0" y1="0" x2="60" y2="60" gradientUnits="userSpaceOnUse">'
        '<stop offset="0%" stop-color="#6556D9"/><stop offset="100%" stop-color="#8D80EB"/>'
        '</linearGradient>'
        '<linearGradient id="innerGrad" x1="0" y1="0" x2="60" y2="60" gradientUnits="userSpaceOnUse">'
        '<stop offset="0%" stop-color="#8D80EB" stop-opacity="0.3"/>'
        '<stop offset="100%" stop-color="#6556D9" stop-opacity="0.1"/>'
        '</linearGradient>'
        '</defs>'
        '<path d="M30 3 L54 12 L54 32 C54 44 42 54 30 58 C18 54 6 44 6 32 L6 12 Z" fill="url(#shieldGrad)"/>'
        '<path d="M30 8 L50 16 L50 32 C50 42 39 51 30 54.5 C21 51 10 42 10 32 L10 16 Z" '
        'fill="url(#innerGrad)" stroke="rgba(255,255,255,0.3)" stroke-width="0.5"/>'
        '<text x="30" y="40" text-anchor="middle" font-family="Inter,Helvetica,sans-serif" '
        'font-size="26" font-weight="800" fill="white" letter-spacing="-1" opacity="0.95">V</text>'
        '<line x1="10" y1="25" x2="50" y2="25" stroke="rgba(255,255,255,0.1)" stroke-width="0.5"/>'
        '<line x1="10" y1="30" x2="50" y2="30" stroke="rgba(255,255,255,0.1)" stroke-width="0.5"/>'
        '<line x1="10" y1="35" x2="50" y2="35" stroke="rgba(255,255,255,0.1)" stroke-width="0.5"/>'
        '</svg>'
    )


def get_vigil_wordmark_svg(width: int = 160, height: int = 40) -> str:
    """Return VIGIL wordmark as a compact SVG."""
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 160 40" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<text x="0" y="30" font-family="Inter,Helvetica,sans-serif" font-size="28" font-weight="800" '
        'fill="#6556D9" letter-spacing="4">VIGIL</text></svg>'
    )


def get_vigil_full_logo_html(shield_size: int = 48, show_tagline: bool = True) -> str:
    """Return full VIGIL brand block as clean single-line-indented HTML."""
    shield = get_vigil_shield_svg(shield_size)
    tagline = (
        '<p style="margin:2px 0 0 0; font-size:11px; color:#737B96; letter-spacing:0.5px;">'
        'Verified Intelligence &amp; Governance Inspection Layer</p>'
        if show_tagline else ""
    )
    return (
        '<div style="display:flex; align-items:center; gap:14px;">'
        f'<div style="flex-shrink:0;">{shield}</div>'
        '<div>'
        '<h1 style="margin:0; font-size:26px; font-weight:800; color:#202443; '
        'letter-spacing:3px; font-family:Inter,sans-serif;">VIGIL</h1>'
        f'{tagline}'
        '</div></div>'
    )
