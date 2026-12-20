"""Create accessible SVG charts from the registered Pop-FM summary tables."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree as ET

COLORS = {
    "pop": "#0955a1",
    "nonlinear": "#bb580e",
    "raw": "#725695",
    "observed": "#087a65",
    "background": "#667586",
}
LABELS = {
    "pop": "Pop-FM",
    "nonlinear": "等维非线性均值",
    "raw": "原始表达均值",
    "observed": "两批实测细胞",
    "background": "训练背景",
}
DARK, MUTED, GRID = "#152e47", "#506479", "#d8e1ea"


class Figure:
    def __init__(self, title, description, height):
        self.root = ET.Element(
            "svg",
            xmlns="http://www.w3.org/2000/svg",
            width="1180",
            height=str(height),
            viewBox=f"0 0 1180 {height}",
            role="img",
            **{"aria-labelledby": "title desc"},
        )
        ET.SubElement(self.root, "title", id="title").text = title
        ET.SubElement(self.root, "desc", id="desc").text = description
        ET.SubElement(self.root, "style").text = (
            'text{font-family:"Noto Sans CJK SC","Microsoft YaHei","PingFang SC",sans-serif;'
            "font-variant-numeric:tabular-nums}"
        )
        self.rect(0, 0, 1180, height, "#fff")
        self.text(32, 43, title, 26, DARK, weight=700)
        self.text(32, 73, description, 16, MUTED)
        self.line(32, 94, 1148, 94, GRID)

    def elem(self, kind, **attrs):
        return ET.SubElement(self.root, kind, {k.replace("_", "-"): str(v) for k, v in attrs.items()})

    def text(self, x, y, value, size=15, color=DARK, anchor="start", weight=400):
        self.elem(
            "text", x=x, y=y, font_size=size, fill=color, text_anchor=anchor, font_weight=weight
        ).text = str(value)

    def rect(self, x, y, w, h, color):
        self.elem("rect", x=x, y=y, width=w, height=h, fill=color, rx=3)

    def dot(self, x, y, color, r=4):
        self.elem("circle", cx=x, cy=y, r=r, fill=color)

    def line(self, x, y, x2, y2, color=GRID, w=1):
        self.elem("line", x1=x, y1=y, x2=x2, y2=y2, stroke=color, stroke_width=w)

    def save(self, path):
        ET.indent(self.root)
        ET.ElementTree(self.root).write(path, encoding="utf-8", xml_declaration=True)


def number(value, digits=3):
    if value is None:
        return "缺失"
    if value != 0 and (abs(value) < 10**-digits or abs(value) >= 1000):
        return f"{value:.2g}"
    return f"{value:.{digits}f}"


def simulation(summary, root):
    fig = Figure(
        "四类统计变化的编码差异",
        "点为扣除抽样波动后的相对距离 R，横线为按轮重采样的 95% 置信区间。各面板分别标度，竖线标出零点。",
        874,
    )
    panels = [
        ("state", "状态内共表达"),
        ("variance", "方差"),
        ("correlation", "相关性"),
        ("shape", "四阶中心矩"),
    ]
    methods = ("pop", "nonlinear", "raw")
    for i, (case, label) in enumerate(panels):
        x, y = 32 + (i % 2) * 576, 132 + (i // 2) * 373
        fig.text(x, y, label, 20, weight=700)
        fig.text(x + 141, y, "种子", 14, MUTED, "middle")
        fig.text(x + 526, y, "R", 15, MUTED, "end")
        rows = [r for r in summary["scores"] if r["scenario"] == "test" and r["case"] == case]
        rows.sort(key=lambda r: (methods.index(r["method"]), r["seed"]))
        limits = [0.0] + [n for r in rows for n in (r["R_ci"] or [])]
        lo, hi = min(limits), max(limits)
        span = hi - lo or 1.0
        lo, hi = lo - 0.03 * span, hi + 0.03 * span

        def pos(n, x=x, lo=lo, hi=hi):
            return x + 180 + 245 * (n - lo) / (hi - lo)

        for j, method in enumerate(methods):
            if j % 2 == 0:
                fig.rect(x, y + 17 + j * 96, 538, 92, "#f3f7fb")
            fig.text(x + 9, y + 68 + j * 96, LABELS[method], 15, COLORS[method], weight=600)
        fig.line(pos(0), y + 17, pos(0), y + 301, "#8296a9")
        for j, r in enumerate(rows):
            v = y + 34 + 32 * j
            c = COLORS[r["method"]]
            fig.text(x + 141, v + 5, r["seed"], 14, MUTED, "middle")
            if r["R_ci"]:
                a, b = r["R_ci"]
                fig.line(pos(a), v, pos(b), v, c, 2)
                fig.dot(pos(r["R"]), v, c)
            fig.text(x + 526, v + 5, number(r["R"]), 15, c, "end", 600)
        fig.line(x + 180, y + 307, x + 425, y + 307)
        for k in range(3):
            fig.text(x + 180 + k * 122.5, y + 328, number(lo + k * (hi - lo) / 2, 2), 13, MUTED, "middle")
    fig.save(root / "encoding.svg")


def real(summary, root):
    fig = Figure(
        "实测群体的分布还原",
        "每个扰动条件和每个细胞系分层等权。数值越小，分布越接近。横条按同一指标在两种划分中的最大值缩放。",
        864,
    )
    cols = ("pop", "nonlinear", "raw", "observed", "background")
    fields = [
        ("sw2", "切片二阶距离"),
        ("centered_sw2", "去均值后的距离"),
        ("mean_mae", "表达均值误差"),
        ("variance_mae", "表达方差误差"),
        ("zero_mae", "零表达比例误差"),
        ("corr_rmse", "共表达误差"),
    ]
    rows = {}
    for r in summary["overall"]:
        if r["control"]:
            continue
        if r["comparison"] == "generated_holdout":
            rows[r["split"], r["method"]] = r
        if r["method"] == "pop" and r["comparison"] in ("observed", "background"):
            rows[r["split"], r["comparison"]] = r
    for i, (split, label) in enumerate([("A", "A　留出细胞"), ("B", "B　留出靶基因")]):
        y = 132 + i * 350
        fig.text(32, y, label, 19, weight=700)
        for j, c in enumerate(cols):
            fig.text(319 + 182 * j, y, LABELS[c], 16, COLORS[c], "middle", 600)
        for k, (metric, title) in enumerate(fields):
            v = y + 41 + k * 48
            if k % 2 == 0:
                fig.rect(32, v - 23, 1116, 47, "#f4f7fb")
            fig.text(45, v + 6, title, 16)
            lim = max(r[metric] for r in rows.values()) or 1
            for j, c in enumerate(cols):
                score = rows[split, c][metric]
                x = 319 + 182 * j
                fig.text(x, v + 1, number(score, 4), 17, DARK, "middle")
                fig.rect(x - 60, v + 10, 120, 4, GRID)
                fig.rect(x - 60, v + 10, 120 * score / lim, 4, COLORS[c])
    fig.text(
        32,
        824,
        "前三列将生成细胞与独立评估细胞比较。后两列分别以输入细胞、同一细胞系的训练背景为参照。",
        15,
        MUTED,
    )
    fig.save(root / "reconstruction.svg")
    pairs(summary, root)


def pairs(summary, root):
    groups = {}
    with (root / "conditions.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] == "B" and r["comparison"] == "generated_holdout" and r["control"] == "False":
                groups.setdefault(r["line"], {}).setdefault(r["condition"], {})[r["method"]] = float(
                    r["sw2"]
                )
    fig = Figure(
        "留出靶基因后的配对差异",
        "横坐标为 Pop-FM 减去等维非线性均值的切片二阶距离。负值表示 Pop-FM 误差较小。每个小点代表一个扰动条件。",
        542,
    )
    primary = summary["primary"]
    delta = primary["sw2_pop_minus_nonlinear"]
    low, high = primary["ci"]
    diff = {line: [r["pop"] - r["nonlinear"] for r in cond.values()] for line, cond in groups.items()}
    bound = (
        max(abs(v) for v in [low, high] + [value for group in diff.values() for value in group]) * 1.08
        or 1
    )

    def pos(t):
        return 616 + 365 * t / bound

    for k in [-1, -0.5, 0, 0.5, 1]:
        x = pos(bound * k)
        fig.line(x, 137, x, 445, GRID if k else MUTED)
        fig.text(x, 472, number(bound * k, 4), 14, MUTED, "middle")
    for j, (line, values) in enumerate(sorted(diff.items())):
        y = 168 + 80 * j
        label = next(n for n in ("RPE1", "Jurkat", "K562") if n in line)
        fig.text(42, y + 5, f"{label}   n = {len(values)}", 17)
        for i, v in enumerate(sorted(values)):
            fig.dot(pos(v), y + ((i * 3) % 5 - 2) * 8, "#639abd", 4)
        fig.text(1132, y + 5, number(mean(values), 4), 16, DARK, "end")
    fig.line(32, 360, 1148, 360)
    fig.text(42, 409, "细胞系等权平均", 17, weight=700)
    fig.line(pos(low), 403, pos(high), 403, COLORS["pop"], 4)
    fig.dot(pos(delta), 403, COLORS["pop"], 6)
    fig.text(1132, 409, number(delta, 4), 17, COLORS["pop"], "end", 700)
    fig.text(
        32,
        518,
        f"横线为按靶基因整组重采样的 95% 置信区间  [{number(low, 5)}, {number(high, 5)}]。右侧数字为各组平均差。",
        15,
        MUTED,
    )
    fig.save(root / "paired.svg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["exp_001", "exp_002"])
    exp = parser.parse_args().experiment
    root = Path("outputs") / exp / "summary"
    summary = json.loads((root / "summary.json").read_text())
    (simulation if exp == "exp_001" else real)(summary, root)


if __name__ == "__main__":
    main()
