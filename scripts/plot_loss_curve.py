#!/usr/bin/env python3
"""Render train/val loss checkpoints from a nanoGPT log into TSV and SVG files."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


PATTERN = re.compile(r"step (\d+): train loss ([0-9.]+), val loss ([0-9.]+)")


def parse_points(log_path: Path) -> list[tuple[int, float, float]]:
    text = log_path.read_text()
    points = [(int(step), float(train), float(val)) for step, train, val in PATTERN.findall(text)]
    if not points:
        raise ValueError(f"no evaluation checkpoints found in {log_path}")
    return points


def write_tsv(points: list[tuple[int, float, float]], tsv_path: Path) -> None:
    tsv_path.write_text(
        "step\ttrain_loss\tval_loss\n"
        + "\n".join(f"{step}\t{train:.4f}\t{val:.4f}" for step, train, val in points)
        + "\n"
    )


def build_svg(points: list[tuple[int, float, float]], title: str) -> str:
    width, height = 900, 520
    margin_left, margin_right, margin_top, margin_bottom = 70, 30, 30, 60
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    steps = [step for step, _, _ in points]
    train_losses = [train for _, train, _ in points]
    val_losses = [val for _, _, val in points]

    x0 = min(steps)
    x1 = max(steps)
    y_min = min(min(train_losses), min(val_losses))
    y_max = max(max(train_losses), max(val_losses))
    y_pad = (y_max - y_min) * 0.08 or 0.1
    y0 = y_min - y_pad
    y1 = y_max + y_pad

    def sx(step: int) -> float:
        scale = x1 - x0 if x1 != x0 else 1
        return margin_left + (step - x0) / scale * plot_w

    def sy(loss: float) -> float:
        scale = y1 - y0 if y1 != y0 else 1
        return margin_top + (y1 - loss) / scale * plot_h

    train_points = " ".join(f"{sx(step):.1f},{sy(train):.1f}" for step, train, _ in points)
    val_points = " ".join(f"{sx(step):.1f},{sy(val):.1f}" for step, _, val in points)

    parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}' viewBox='0 0 {width} {height}'>",
        "<rect width='100%' height='100%' fill='#fffdf7'/>",
        f"<text x='70' y='20' font-family='Helvetica, Arial, sans-serif' font-size='20' fill='#222'>{title}</text>",
    ]

    y_ticks = 6
    for idx in range(y_ticks + 1):
        frac = idx / y_ticks
        y = margin_top + frac * plot_h
        label = y1 - frac * (y1 - y0)
        parts.append(
            f"<line x1='{margin_left}' y1='{y:.1f}' x2='{width - margin_right}' y2='{y:.1f}' stroke='#e6e0d4' stroke-width='1'/>"
        )
        parts.append(
            f"<text x='{margin_left - 12}' y='{y + 4:.1f}' text-anchor='end' font-family='Helvetica, Arial, sans-serif' font-size='12' fill='#555'>{label:.2f}</text>"
        )

    x_ticks = 5
    for idx in range(x_ticks + 1):
        frac = idx / x_ticks
        x = margin_left + frac * plot_w
        step = round(x0 + frac * (x1 - x0))
        parts.append(
            f"<line x1='{x:.1f}' y1='{margin_top}' x2='{x:.1f}' y2='{height - margin_bottom}' stroke='#f0ebe2' stroke-width='1'/>"
        )
        parts.append(
            f"<text x='{x:.1f}' y='{height - margin_bottom + 22}' text-anchor='middle' font-family='Helvetica, Arial, sans-serif' font-size='12' fill='#555'>{step}</text>"
        )

    parts.extend(
        [
            f"<rect x='{margin_left}' y='{margin_top}' width='{plot_w}' height='{plot_h}' fill='none' stroke='#8a8174' stroke-width='1.2'/>",
            f"<polyline fill='none' stroke='#1f77b4' stroke-width='3' points='{train_points}'/>",
            f"<polyline fill='none' stroke='#d62728' stroke-width='3' points='{val_points}'/>",
        ]
    )

    for step, train, val in points:
        parts.append(f"<circle cx='{sx(step):.1f}' cy='{sy(train):.1f}' r='4' fill='#1f77b4'/>")
        parts.append(f"<circle cx='{sx(step):.1f}' cy='{sy(val):.1f}' r='4' fill='#d62728'/>")

    legend_x = width - 220
    legend_y = 45
    parts.extend(
        [
            f"<line x1='{legend_x}' y1='{legend_y}' x2='{legend_x + 28}' y2='{legend_y}' stroke='#1f77b4' stroke-width='3'/>",
            f"<text x='{legend_x + 36}' y='{legend_y + 4}' font-family='Helvetica, Arial, sans-serif' font-size='13' fill='#333'>train loss</text>",
            f"<line x1='{legend_x}' y1='{legend_y + 24}' x2='{legend_x + 28}' y2='{legend_y + 24}' stroke='#d62728' stroke-width='3'/>",
            f"<text x='{legend_x + 36}' y='{legend_y + 28}' font-family='Helvetica, Arial, sans-serif' font-size='13' fill='#333'>val loss</text>",
            f"<text x='{width / 2:.1f}' y='{height - 12}' text-anchor='middle' font-family='Helvetica, Arial, sans-serif' font-size='13' fill='#333'>training step</text>",
            f"<text x='18' y='{height / 2:.1f}' text-anchor='middle' font-family='Helvetica, Arial, sans-serif' font-size='13' fill='#333' transform='rotate(-90 18 {height / 2:.1f})'>loss</text>",
            "</svg>",
        ]
    )
    return "\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log_path", type=Path)
    parser.add_argument("--tsv", dest="tsv_path", type=Path, required=True)
    parser.add_argument("--svg", dest="svg_path", type=Path, required=True)
    parser.add_argument("--title", default="nanoGPT loss curve")
    args = parser.parse_args()

    points = parse_points(args.log_path)
    args.tsv_path.parent.mkdir(parents=True, exist_ok=True)
    args.svg_path.parent.mkdir(parents=True, exist_ok=True)

    write_tsv(points, args.tsv_path)
    args.svg_path.write_text(build_svg(points, args.title))


if __name__ == "__main__":
    main()
