"""训练入口模块。

刻意不做 __init__ 里的 eager import：`python -m snn_jepa.train.xxx`
需要模块以 __main__ 方式执行，提前 import 会触发 runpy 警告。
"""