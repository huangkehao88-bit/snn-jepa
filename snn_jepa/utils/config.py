"""配置加载：base.yaml + 覆盖文件 + 命令行 --set 覆盖。"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _apply_dotted(cfg: dict, key: str, value) -> None:
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def _parse_scalar(text: str):
    try:
        return yaml.safe_load(text)
    except Exception:
        return text


def load_config(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--set", action="append", default=[], help="a.b=c 形式覆盖")
    args, _ = parser.parse_known_args(argv)

    cfg_path = Path(args.config)
    root = cfg_path.parent.parent if cfg_path.parent.name == "configs" else Path.cwd()
    base_path = root / "configs" / "base.yaml"

    cfg: dict = {}
    if base_path.exists() and base_path.resolve() != cfg_path.resolve():
        cfg = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}
    cfg = _deep_merge(cfg, yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {})

    for item in args.set:
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        _apply_dotted(cfg, k.strip(), _parse_scalar(v.strip()))
    return cfg