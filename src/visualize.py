"""Result figures.

Uses only the standard library + Pillow so the pipeline runs without
matplotlib.  Charts are emitted as SVG (readable in Markdown and browsers),
and success cases are emitted as PNG grids.
"""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .data_utils import array_to_uint8


def _svg_header(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="24" y="34" font-family="sans-serif" font-size="17" '
        f'font-weight="600" fill="#1f2933">{html.escape(title)}</text>',
    ]


def queries_bar_chart(rows: list[dict], out_path: Path) -> None:
    """Bar chart of query count per image; red = success, gray = failure."""
    rows = sorted(rows, key=lambda r: r["image_id"])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    left, right, top, bottom = 60, 20, 60, 70
    width, height = 900, 420
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_q = max((int(r["queries"]) for r in rows), default=1) or 1
    max_q = int(np.ceil(max_q / 200.0) * 200)

    lines = _svg_header(width, height, "Queries per image (label-only boundary attack)")
    for i in range(5):
        y = top + plot_h * i / 4
        value = max_q * (1 - i / 4)
        lines.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" '
            f'stroke="#e4e7eb" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="11" fill="#7b8794">{value:.0f}</text>'
        )

    n = max(len(rows), 1)
    slot = plot_w / n
    bar_w = max(min(slot * 0.65, 44), 6)
    for i, r in enumerate(rows):
        q = int(r["queries"])
        bar_h = plot_h * q / max_q
        x = left + slot * i + (slot - bar_w) / 2
        y = top + plot_h - bar_h
        color = "#c0392b" if r["success"] else "#9aa5b1"
        lines.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" '
            f'height="{bar_h:.1f}" fill="{color}"/>'
        )
        lines.append(
            f'<text x="{x+bar_w/2:.1f}" y="{y-5:.1f}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="9" fill="#52606d">{q}</text>'
        )
        lines.append(
            f'<text x="{left+slot*(i+0.5):.1f}" y="{top+plot_h+18:.1f}" '
            f'text-anchor="end" transform="rotate(-35 {left+slot*(i+0.5):.1f} '
            f'{top+plot_h+18:.1f})" font-family="sans-serif" font-size="10" '
            f'fill="#52606d">{html.escape(str(r["image_id"]))}</text>'
        )

    lines.append(
        f'<text x="{left+plot_w/2:.1f}" y="{height-14}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="12" fill="#52606d">test image</text>'
    )
    lines.append(
        f'<text x="14" y="{top+plot_h/2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 14 {top+plot_h/2:.1f})" font-family="sans-serif" '
        f'font-size="12" fill="#52606d">oracle queries</text>'
    )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def distortion_scatter(rows: list[dict], out_path: Path) -> None:
    """Scatter of normalized L2 distortion vs queries for successful attacks."""
    points = [r for r in rows if r["success"]]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    left, right, top, bottom = 66, 24, 60, 66
    width, height = 760, 440
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_q = max((int(r["queries"]) for r in points), default=1) or 1
    max_d = max((float(r["l2_normalized"]) for r in points), default=0.01) or 0.01
    max_q = int(np.ceil(max_q / 200.0) * 200)
    max_d = float(np.ceil(max_d * 20) / 20)

    lines = _svg_header(width, height, "Distortion vs. query budget (successful attacks)")
    for i in range(5):
        y = top + plot_h * i / 4
        lines.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" '
            f'stroke="#e4e7eb" stroke-width="1"/>'
        )
        lines.append(
            f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="11" fill="#7b8794">'
            f'{max_d*(1-i/4):.3f}</text>'
        )
    for i, r in enumerate(points):
        x = left + plot_w * int(r["queries"]) / max_q
        y = top + plot_h * (1 - float(r["l2_normalized"]) / max_d)
        lines.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="#c0392b" '
            f'fill-opacity="0.8"><title>{html.escape(str(r["image_id"]))}: '
            f'{r["queries"]} queries, L2={r["l2_normalized"]:.4f}</title></circle>'
        )
        lines.append(
            f'<text x="{x+9:.1f}" y="{y-8:.1f}" font-family="sans-serif" '
            f'font-size="9" fill="#52606d">{html.escape(str(r["image_id"]))}</text>'
        )
    lines.append(
        f'<text x="{left+plot_w/2:.1f}" y="{height-14}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="12" fill="#52606d">oracle queries</text>'
    )
    lines.append(
        f'<text x="14" y="{top+plot_h/2:.1f}" text-anchor="middle" '
        f'transform="rotate(-90 14 {top+plot_h/2:.1f})" font-family="sans-serif" '
        f'font-size="12" fill="#52606d">normalized L2</text>'
    )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def success_case_grid(
    pairs: list[tuple[str, np.ndarray, np.ndarray]], out_path: Path, cols: int = 2
) -> None:
    """Save a grid where each row shows original | adversarial | difference."""
    if not pairs:
        return
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    h, w = pairs[0][1].shape[:2]
    gap, label_h, scale = 12, 22, 2
    cw, ch = w * scale, h * scale
    rows = len(pairs)
    canvas = Image.new(
        "RGB", (cols * (3 * cw + 2 * gap) + gap, rows * (ch + label_h + gap) + gap),
        "#ffffff",
    )
    draw = ImageDraw.Draw(canvas)
    for idx, (name, original, adversarial) in enumerate(pairs):
        diff = np.abs(
            np.asarray(adversarial, dtype=np.float32)
            - np.asarray(original, dtype=np.float32)
        )
        diff_vis = np.clip(diff * 5.0, 0, 1)
        panel = [array_to_uint8(original), array_to_uint8(adversarial), array_to_uint8(diff_vis)]
        y0 = gap + idx * (ch + label_h + gap)
        draw.text((gap, y0), name, fill="#1f2933")
        for j, arr in enumerate(panel):
            img = Image.fromarray(arr).resize((cw, ch), Image.Resampling.NEAREST)
            x0 = gap + j * (cw + gap)
            canvas.paste(img, (x0, y0 + label_h))
            draw.text(
                (x0, y0 + label_h + ch + 1),
                ["original", "adversarial", "diff x5"][j],
                fill="#7b8794",
            )
    canvas.save(out_path)
