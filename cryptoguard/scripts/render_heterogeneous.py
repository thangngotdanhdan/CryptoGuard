"""Regenerate aggregate-only Track B figures with the Python standard library."""

import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports" / "heterogeneous"


def render(rows, title):
    height = 142 + 34 * len(rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 {height}" role="img">',
        f"<title>{escape(title)}</title>",
        "<desc>Validation AP by task. Points show three-seed means and lines show one sample standard deviation either side.</desc>",
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        '<g font-family="Arial, sans-serif" font-size="16" fill="#132d46">',
        f'<text x="22" y="32" font-size="22" font-weight="bold">{escape(title)}</text>',
        '<text x="22" y="57">Validation average precision · mean ± sample SD across three seeds · descriptive only</text>',
    ]
    y = 90
    for task, color in [("transaction", "#00695c"), ("address", "#7339a6")]:
        parts.append(
            f'<text x="22" y="{y}" fill="{color}" font-weight="bold">{task.upper()}S</text>'
        )
        for tick in range(6, 11):
            x = 345 + (tick - 6) * 103
            parts.append(f'<text x="{x}" y="{y}" text-anchor="middle">{tick / 10:.1f}</text>')
        parts.append(f'<text x="795" y="{y}">Mean ± SD</text>')
        for row in rows:
            if row["task"] != task:
                continue
            y += 34
            label = escape(row["model"] + "  /  " + row["configuration"])
            mean, sd = row["ap_mean"], row["ap_sd"]
            x = 345 + (float(mean) - 0.6) * 1030
            w = float(sd) * 1030
            assert 345 <= x - w <= x + w <= 757
            parts.extend(
                [
                    f'<text x="22" y="{y}">{label}</text>',
                    f'<path d="M345 {y - 6}H757" stroke="#dae3eb"/>',
                    f'<path d="M{x - w:.3f} {y - 6}H{x + w:.3f}" stroke="{color}" stroke-width="3"/>',
                    f'<circle cx="{x:.3f}" cy="{y - 6}" r="5" fill="{color}"/>',
                    f'<text x="795" y="{y}">{mean} ± {sd}</text>',
                ]
            )
        y += 35
    return "\n".join([*parts, "</g></svg>", ""])


def figures():
    with (ROOT / "validation_ap.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    yield "validation_ap.svg", render(rows, "Elliptic++ | Four heterogeneous studies")
    yield (
        "rgcn_ap.svg",
        render([r for r in rows if r["model"] == "R-GCN v2"], "R-GCN | Corrective v2"),
    )


if __name__ == "__main__":
    for name, svg in figures():
        (ROOT / name).write_text(svg, encoding="utf-8", newline="\n")
