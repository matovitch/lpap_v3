"""Lightweight inline-SVG loss curve for live notebook progress."""

from __future__ import annotations

import math
from collections.abc import Sequence
from html import escape

Series = Sequence[tuple[int, float]]


def _downsample(points: list[tuple[float, float]], limit: int = 400) -> list[tuple[float, float]]:
    if len(points) <= limit:
        return points
    # Bucket-average interior points while keeping exact endpoints.
    inner = points[1:-1]
    bins = limit - 2
    out = [points[0]]
    for i in range(bins):
        lo = (i * len(inner)) // bins
        hi = ((i + 1) * len(inner)) // bins
        chunk = inner[lo:hi]
        if chunk:
            out.append((sum(x for x, _ in chunk) / len(chunk), sum(y for _, y in chunk) / len(chunk)))
    out.append(points[-1])
    return out


def _nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / max(count - 1, 1)
    mag = 10 ** math.floor(math.log10(raw))
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = mult * mag
        if (hi - lo) / step <= count + 1:
            break
    start = math.ceil(lo / step) * step
    ticks = []
    val = start
    while val <= hi + 1e-12 * step:
        ticks.append(val)
        val += step
    return ticks or [lo, hi]


def _log_ticks(lo: float, hi: float) -> list[float]:
    e_lo = math.floor(math.log10(lo))
    e_hi = math.ceil(math.log10(hi))
    ticks = []
    for exp in range(e_lo, e_hi + 1):
        base = 10.0**exp
        for mult in (1.0, 2.0, 5.0):
            val = mult * base
            if lo * 0.999 <= val <= hi * 1.001:
                ticks.append(val)
    if len(ticks) < 2:
        return [lo, math.sqrt(lo * hi), hi]
    if len(ticks) > 7:
        step = max(1, len(ticks) // 5)
        ticks = ticks[::step]
    return ticks


def _fmt_step(step: float) -> str:
    if step >= 1000:
        val = step / 1000.0
        return f"{int(val)}k" if abs(val - round(val)) < 1e-6 else f"{val:.1f}k"
    return f"{int(round(step))}"


def _fmt_val(val: float) -> str:
    return f"{val:.3g}"


def loss_curve_svg(
    train: Series,
    validation: Series,
    *,
    metric: str,
    best_step: int | None = None,
    best_value: float | None = None,
    width: int = 760,
    height: int = 250,
) -> str:
    """Render train/validation series as a self-contained theme-aware SVG."""
    tr = [(float(s), float(v)) for s, v in train if math.isfinite(v)]
    va = [(float(s), float(v)) for s, v in validation if math.isfinite(v)]
    both = tr + va
    if not both:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'style="width:100%;max-width:{width}px;height:auto;font-family:ui-sans-serif,system-ui,sans-serif">'
            f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="6" '
            f'fill="rgba(128,128,128,0.06)" stroke="rgba(128,128,128,0.22)"/>'
            f'<text x="{width / 2:.1f}" y="{height / 2:.1f}" text-anchor="middle" '
            f'fill="currentColor" opacity="0.6" font-size="13">Waiting for {escape(metric)} metrics…</text></svg>'
        )

    pad_l, pad_r, pad_t, pad_b = 58, 18, 32, 30
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    xs = [x for x, _ in both]
    ys = [y for _, y in both]
    x_min = 0.0
    x_max = max(xs) if max(xs) > 0 else 1.0
    y_min_raw, y_max_raw = min(ys), max(ys)
    use_log = y_min_raw > 0 and (y_max_raw / y_min_raw) > 2.0

    if use_log:
        lo = math.log10(y_min_raw)
        hi = math.log10(y_max_raw)
        span = max(hi - lo, 0.2)
        lo -= 0.06 * span
        hi += 0.06 * span
        y_ticks = _log_ticks(10.0**lo, 10.0**hi)
        map_y = lambda v: pad_t + plot_h * (1.0 - (math.log10(v) - lo) / (hi - lo))  # noqa: E731
    else:
        span = max(y_max_raw - y_min_raw, abs(y_max_raw) * 0.1, 1e-6)
        lo = y_min_raw - 0.06 * span
        hi = y_max_raw + 0.06 * span
        y_ticks = _nice_ticks(lo, hi, 5)
        map_y = lambda v: pad_t + plot_h * (1.0 - (v - lo) / (hi - lo))  # noqa: E731

    x_ticks = _nice_ticks(x_min, x_max, 6)
    map_x = lambda s: pad_l + plot_w * ((s - x_min) / max(x_max - x_min, 1.0))  # noqa: E731

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'style="width:100%;max-width:{width}px;height:auto;font-family:ui-sans-serif,system-ui,sans-serif">',
        f'<rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="6" '
        f'fill="rgba(128,128,128,0.06)" stroke="rgba(128,128,128,0.22)"/>',
    ]

    for tick in y_ticks:
        py = map_y(tick)
        if pad_t - 1 <= py <= pad_t + plot_h + 1:
            parts.append(
                f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + plot_w}" y2="{py:.1f}" '
                f'stroke="rgba(128,128,128,0.2)" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{pad_l - 6}" y="{py + 3.5:.1f}" text-anchor="end" '
                f'fill="currentColor" opacity="0.7" font-size="10.5">{_fmt_val(tick)}</text>'
            )

    for tick in x_ticks:
        px = map_x(tick)
        if pad_l - 1 <= px <= pad_l + plot_w + 1:
            parts.append(
                f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + plot_h}" '
                f'stroke="rgba(128,128,128,0.14)" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{px:.1f}" y="{pad_t + plot_h + 16}" text-anchor="middle" '
                f'fill="currentColor" opacity="0.7" font-size="10.5">{_fmt_step(tick)}</text>'
            )

    tr_plot = _downsample(tr)
    if len(tr_plot) >= 2:
        coords = " ".join(f"{map_x(x):.1f},{map_y(y):.1f}" for x, y in tr_plot)
        parts.append(
            f'<polyline fill="none" stroke="#3b82f6" stroke-opacity="0.45" stroke-width="1.5" points="{coords}"/>'
        )
    elif len(tr_plot) == 1:
        x, y = tr_plot[0]
        parts.append(f'<circle cx="{map_x(x):.1f}" cy="{map_y(y):.1f}" r="2.5" fill="#3b82f6" opacity="0.7"/>')

    if len(va) >= 2:
        coords = " ".join(f"{map_x(x):.1f},{map_y(y):.1f}" for x, y in va)
        parts.append(f'<polyline fill="none" stroke="#f97316" stroke-width="2.2" points="{coords}"/>')
    for x, y in va[-200:]:
        parts.append(f'<circle cx="{map_x(x):.1f}" cy="{map_y(y):.1f}" r="2.3" fill="#f97316"/>')

    if best_value is not None and math.isfinite(best_value) and (not use_log or best_value > 0):
        by = map_y(best_value)
        if pad_t - 1 <= by <= pad_t + plot_h + 1:
            parts.append(
                f'<line x1="{pad_l}" y1="{by:.1f}" x2="{pad_l + plot_w}" y2="{by:.1f}" '
                f'stroke="#10b981" stroke-opacity="0.65" stroke-dasharray="4 3" stroke-width="1.2"/>'
            )
        if best_step is not None:
            bx = map_x(float(best_step))
            parts.append(
                f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="4.5" fill="#10b981" stroke="#ffffff" stroke-width="1.2"/>'
            )

    scale_note = " (log)" if use_log else ""
    parts.append(
        f'<text x="{pad_l}" y="20" fill="currentColor" font-size="12" font-weight="600">'
        f"{escape(metric)}{scale_note}</text>"
    )

    legend_items = ['<tspan fill="#3b82f6">━━</tspan> train', '<tspan fill="#f97316">●</tspan> val']
    if best_value is not None and math.isfinite(best_value):
        at = f" @ {best_step:,}" if best_step is not None else ""
        legend_items.append(f'<tspan fill="#10b981">●</tspan> best {best_value:.5g}{at}')
    parts.append(
        f'<text x="{pad_l + plot_w}" y="20" text-anchor="end" fill="currentColor" opacity="0.85" font-size="11">'
        + "   ".join(legend_items)
        + "</text>"
    )

    parts.append("</svg>")
    return "".join(parts)
