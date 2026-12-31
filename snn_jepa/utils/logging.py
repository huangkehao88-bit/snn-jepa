import json
import sys
import time
from pathlib import Path


class Logger:
    """极简日志：控制台 + runs/<exp>/train.log + metrics.json。"""

    def __init__(self, out_dir: str | Path):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.dir / "train.log"
        self.metrics: list[dict] = []
        self.t0 = time.time()

    def info(self, msg: str) -> None:
        line = f"[{time.time() - self.t0:7.1f}s] {msg}"
        print(line, flush=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def log(self, step: int, **kv) -> None:
        rec = {"step": step, **{k: float(v) for k, v in kv.items()}}
        self.metrics.append(rec)
        pretty = " ".join(f"{k}={v:.4f}" for k, v in kv.items())
        self.info(f"step {step:4d} | {pretty}")
        (self.dir / "metrics.json").write_text(
            json.dumps(self.metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def summary(self, **kv) -> None:
        (self.dir / "summary.json").write_text(
            json.dumps(kv, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        for k, v in kv.items():
            self.info(f"{k}: {v}")


def die(msg: str) -> None:
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(1)