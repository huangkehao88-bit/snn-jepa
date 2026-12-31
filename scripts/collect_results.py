"""把 runs/ 下所有实验汇总成一张表（markdown + csv），论文表格直接用。

用法：
    python scripts/collect_results.py                # 扫 runs/，打印 markdown
    python scripts/collect_results.py --out docs/results.md --csv runs/results.csv

约定：每个实验目录 `runs/<exp>/summary.json`（预训练产出），
线性探测结果在 `runs/<exp>/linear_probe/summary.json`，缺了就当 n/a。
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

COLS = [
    ("exp", "实验"),
    ("kind", "编码器"),
    ("steps", "步数"),
    ("params_m", "参数(M)"),
    ("spike_layer_frac", "脉冲覆盖率"),
    ("spike_density", "脉冲密度"),
    ("energy_mj_45nm", "能耗(mJ)"),
    ("ann_energy_mj_45nm", "ANN能耗(mJ)"),
    ("energy_ratio_vs_ann", "能耗比"),
    ("total_mem_kb", "总内存(KB)"),
    ("probe_acc", "线性探测"),
    ("seconds", "耗时(s)"),
]


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def collect(root: Path) -> list[dict]:
    rows = []
    for exp_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        summary = _read(exp_dir / "summary.json")
        if not summary:
            continue
        probe = _read(exp_dir / "linear_probe" / "summary.json")
        # summary 里不存 model.kind，用脉冲密度反推：ANN 臂没有脉冲，密度恒为 0
        kind = "ann" if not summary.get("spike_density") else "snn"
        row = {"exp": exp_dir.name, "kind": kind}
        for key, _ in COLS[2:]:
            if key == "probe_acc":
                row[key] = probe.get("linear_probe_acc")
            else:
                row[key] = summary.get(key)
        rows.append(row)
    return rows


def _fmt(v) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float) or isinstance(v, int):
        if isinstance(v, float) and abs(v) < 10:
            return f"{v:.4g}"
        return f"{v}"
    return str(v)


def to_markdown(rows: list[dict]) -> str:
    head = "| " + " | ".join(title for _, title in COLS) + " |"
    sep = "|" + "|".join("---" for _ in COLS) + "|"
    body = ["| " + " | ".join(_fmt(r.get(key)) for key, _ in COLS) + " |" for r in rows]
    return "\n".join([head, sep, *body])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs")
    ap.add_argument("--out", default=None, help="markdown 落盘路径")
    ap.add_argument("--csv", default=None, help="csv 落盘路径")
    args = ap.parse_args()

    rows = collect(Path(args.root))
    if not rows:
        print(f"{args.root} 下没有 summary.json，先跑一次训练")
        return

    md = to_markdown(rows)
    print(md)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md + "\n", encoding="utf-8")
        print(f"\n已写入 {args.out}")
    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[k for k, _ in COLS])
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k, _ in COLS})
        print(f"已写入 {args.csv}")


if __name__ == "__main__":
    main()
