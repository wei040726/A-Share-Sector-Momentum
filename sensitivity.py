"""按单一条件对照主回测，原结果保持不变。请先运行 analyze.py。"""
from pathlib import Path

import pandas as pd

import backtest as bt


def main():
    prices = bt.load_close()
    pool = bt.build_universe(prices)
    rows = []

    def add(label, daily):
        rows.append({"实验": label, "首日": daily.index.min().date(),
                     "末日": daily.index.max().date(), **bt.perf_stats(daily)})

    add("滚动选参截止前一交易日", bt.walk_forward(prices, pool, prior_only=True)[0])
    add("相关性仅取调仓日前60日", bt.run_backtest(
        prices, pool, max_corr=0.85, prior_corr=True)[0])
    # 找出九个指数都能计算最长动量的首个调仓日，再由下一交易日开始回测。
    required = max(lb for lb, _ in bt.PARAM_GRID) + bt.SKIP + 1
    first = next(t for t, _ in bt.rebalance_dates(prices)
                 if prices.loc[:t, pool].tail(required).dropna().shape[0] == required)
    original_start = bt.BACKTEST_START
    try:
        bt.BACKTEST_START = prices.index[prices.index.get_loc(first) + 1]
        for lb, n in bt.PARAM_GRID:
            add(f"完整预热 {lb}日 / {n}行业",
                bt.run_backtest(prices, pool, lookback=lb, top_n=n)[0])
        add("完整预热 等权基准", bt.run_benchmark(prices, pool))
    finally:
        bt.BACKTEST_START = original_start
    table = pd.DataFrame(rows)
    table.to_csv(Path(bt.PROCESSED_DIR) / "sensitivity.csv", index=False, encoding="utf-8-sig")
    print(table.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
