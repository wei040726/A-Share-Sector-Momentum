"""仅使用 Python 标准库复算快照中的收益、波动、回撤和夏普。"""
import csv
import math
import statistics
import sys
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.reader(file))


def metrics(returns):
    nav, peak, dd = 1.0, 0.0, 0.0
    for value in returns:
        nav *= 1 + value
        peak = max(peak, nav)
        dd = min(dd, nav / peak - 1)
    rf = 1.02 ** (1 / 252) - 1
    vol = statistics.stdev(returns) * math.sqrt(252)
    return nav ** (252 / len(returns)) - 1, vol, dd, (statistics.mean(returns) - rf) * 252 / vol


def verify(root):
    for source, target in [("daily_returns", "backtest_metrics"),
                           ("walk_forward_returns", "walk_forward_metrics")]:
        header, *rows = read(root / (source + ".csv"))
        expected = dict((r[0], list(map(float, r[1:]))) for r in read(root / (target + ".csv"))[1:])
        dates = [row[0] for row in rows]
        if not dates or sorted(set(dates)) != dates or set(header[1:]) != set(expected):
            raise ValueError(f"{source} 日期或列名不匹配")
        for i, name in enumerate(header[1:], 1):
            actual = metrics([float(row[i]) for row in rows])
            if len(expected[name]) != 4 or not all(math.isclose(a, b, abs_tol=1e-10)
                                                   for a, b in zip(actual, expected[name])):
                raise ValueError(f"{name} 各指标复算不一致")
            print(f"OK  {name}  {len(rows)} 天  年化 {actual[0]:.2%}  回撤 {actual[2]:.2%}")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results")
