# -*- coding: utf-8 -*-
"""动量轮动策略回测：
- 统一回测区间：所有参数组合、策略与基准均使用相同的起止日期，
  回测开始前的历史数据仅用于计算动量，不产生收益
- 固定标的池：仅纳入回测区间内数据完整的指数（自动剔除中证红利等
  中途停止更新的标的），策略与基准使用同一可投资范围
- 月末调仓、月内持仓权重随收益自然漂移，月内不做等权再平衡
- 按实际权重变化计算换手率与交易成本；基准采用相同的月度再平衡与成本规则
- 可选相关性约束：候选与已选指数的滚动相关系数超过阈值时跳过
- 样本外检验：训练/验证/测试切分与 Walk-Forward 滚动选参
- 显式使用 pct_change(fill_method=None)，避免不同 Pandas 版本前向填充
  缺失价格导致结果不可复现
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RISK_FREE_RATE = 0.02   # 无风险利率 2%
COST_RATE = 0.001       # 单边交易成本 0.1%
LOOKBACK = 120          # 动量回看期（交易日）
SKIP = 20               # 剔除最近 20 日
TOP_N = 3               # 持有行业数

# 统一回测区间：所有参数组合必须使用相同起止时间，保证可比性。
# 250 日策略需要额外 20 日预留，2016 年前五个持有月只有部分指数满足要求。
BACKTEST_START = pd.Timestamp("2016-03-01")
BACKTEST_END = pd.Timestamp("2025-12-31")

PARAM_GRID = [(lb, tn) for lb in (60, 120, 250) for tn in (2, 3, 5)]

NAME_MAP = {
    "000932": "中证消费",
    "000933": "中证医药",
    "399986": "中证银行",
    "399997": "中证白酒",
    "000922": "中证红利",
    "399989": "中证医疗",
    "399967": "中证军工",
    "399975": "证券公司",
    "399998": "中证煤炭",
    "000819": "中证有色",
}
CODE_MAP = {v: k for k, v in NAME_MAP.items()}

PROCESSED_DIR = "output"
REPORTS_DIR = "output/plots"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "Noto Sans CJK JP", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_close() -> pd.DataFrame:
    df = pd.read_csv(
        os.path.join(PROCESSED_DIR, "all_indexes.csv"),
        parse_dates=["trade_date"],
        dtype={"name": str},  # 指数代码按字符串读取，保留前导零
    )
    close = df.pivot(index="trade_date", columns="name", values="close").sort_index()
    close = close.rename(columns=NAME_MAP)
    return close  # 保留 NaN：历史较短或中途停止更新的指数由标的池筛选处理


def month_end_dates(close: pd.DataFrame) -> list:
    """取每个月最后一个交易日"""
    return [idx.index[-1] for _, idx in close.groupby(close.index.to_period("M"))]


def rebalance_dates(close: pd.DataFrame) -> list:
    """返回 [(调仓日 t, 下一调仓日 t_next), ...]，仅保留持有期与回测区间有交集的调仓日"""
    m_ends = month_end_dates(close)
    pairs = []
    for k in range(len(m_ends) - 1):
        t, t_next = m_ends[k], m_ends[k + 1]
        if t_next <= BACKTEST_START:
            continue  # 持有期完全在回测区间之前
        if t >= BACKTEST_END:
            break  # 持有期完全在回测区间之后
        pairs.append((t, t_next))
    return pairs


def build_universe(close: pd.DataFrame) -> list:
    """固定标的池：仅保留回测区间内无缺失、且首个调仓日有有效价格的指数。
    中途停止更新（如中证红利 2019-01-30 后无数据）的指数会被剔除。"""
    first_rb = rebalance_dates(close)[0][0]
    in_win = close.loc[BACKTEST_START:BACKTEST_END]
    return [c for c in close.columns
            if in_win[c].notna().all() and pd.notna(close.at[first_rb, c])]


def data_health_check(close: pd.DataFrame, universe: list) -> pd.DataFrame:
    """检查每个指数的起止时间、缺失交易日与价格异常，输出标的池筛选依据"""
    in_win = close.loc[BACKTEST_START:BACKTEST_END]
    rows = []
    for col in close.columns:
        s = close[col]
        first, last = s.first_valid_index(), s.last_valid_index()
        r = s.pct_change(fill_method=None)
        rows.append({
            "代码": CODE_MAP.get(col, ""),
            "名称": col,
            "起始日期": first.date() if first is not None else None,
            "结束日期": last.date() if last is not None else None,
            "样本数": int(s.notna().sum()),
            "起始后缺失交易日": int(s.loc[first:].isna().sum()) if first is not None else 0,
            "非正价格数": int((s <= 0).sum()),
            "单日涨跌超20%次数": int((r.abs() > 0.2).sum()),
            "回测区间内缺失": int(in_win[col].isna().sum()),
            "纳入标的池": col in universe,
        })
    return pd.DataFrame(rows)


def hold_with_drift(r_block: pd.DataFrame, weights: pd.Series):
    """以给定初始权重持有一个区间，权重随各资产收益自然漂移（月内不再平衡）。
    返回 (组合日收益, 期末漂移权重)。"""
    if weights.sum() == 0:  # 空仓
        return pd.Series(0.0, index=r_block.index), weights.copy()
    cum = (1.0 + r_block.fillna(0.0)).cumprod()      # 各资产区间累计净值
    port_cum = cum.mul(weights, axis=1).sum(axis=1)  # 组合净值（期初为 1）
    port_ret = port_cum.pct_change(fill_method=None)
    port_ret.iloc[0] = port_cum.iloc[0] - 1.0
    if port_cum.iloc[-1] > 0:
        end_w = weights * cum.iloc[-1] / port_cum.iloc[-1]
    else:
        end_w = pd.Series(0.0, index=weights.index)
    return port_ret, end_w


def select_with_corr_filter(ranked: list, n: int, ret: pd.DataFrame, i: int,
                            max_corr, corr_window: int) -> list:
    """按动量从高到低贪心选择；候选与已选指数的滚动相关系数超过阈值时跳过"""
    if not max_corr:
        return ranked[:n]
    # 保留报告原口径，含调仓日。严格滞后窗口的结果见 sensitivity.py。
    hist = ret.iloc[max(0, i - corr_window):i + 1]
    corr = hist.corr()
    picked = []
    for c in ranked:
        if all(pd.isna(corr.at[c, p]) or corr.at[c, p] <= max_corr for p in picked):
            picked.append(c)
            if len(picked) == n:
                break
    return picked


def run_backtest(close: pd.DataFrame, universe: list = None, allow_cash: bool = True,
                 lookback: int = LOOKBACK, skip: int = SKIP, top_n: int = TOP_N,
                 max_corr=None, corr_window: int = 60, param_schedule: dict = None,
                 prior_corr: bool = False):
    """param_schedule: {选参日: (回看期, 持仓数)}，用于 Walk-Forward 按时间切换参数"""
    if universe is None:
        universe = build_universe(close)
    ret = close[universe].pct_change(fill_method=None)
    strat_ret = []
    weights_hist = {}
    turnover_list = []
    prev_w = pd.Series(0.0, index=universe)  # 上一期期末的实际（漂移后）权重

    for t, t_next in rebalance_dates(close):
        i = close.index.get_loc(t)
        lb, tn = lookback, top_n
        if param_schedule:
            # 选参日之前的月份沿用默认参数（Walk-Forward 会从首个选参日之后开始截取）
            prior = [p for s, p in sorted(param_schedule.items()) if s <= t]
            if prior:
                lb, tn = prior[-1]

        mom = None
        if i >= lb + skip:
            # 动量：t-skip 日收盘相对 t-lb-skip 日收盘的收益率
            mom = close.iloc[i - skip] / close.iloc[i - lb - skip] - 1
            # 调仓日有效性检查：当日无有效价格的指数不得入选
            mom = mom.where(close.iloc[i].notna()).dropna()
            mom = mom.reindex(universe).dropna()  # 仅在固定标的池内排序

        if mom is None or mom.empty or (allow_cash and mom.max() <= 0):
            selected = []  # 历史不足或最强动量为负：空仓等待
        else:
            ranked = mom.sort_values(ascending=False).index.tolist()
            end = i - 1 if prior_corr else i
            span = corr_window - 1 if prior_corr else corr_window
            selected = select_with_corr_filter(ranked, tn, ret, end, max_corr, span)
        weights_hist[t] = selected

        target = pd.Series(0.0, index=universe)
        if selected:
            target[selected] = 1.0 / len(selected)
        # 换手率 = 实际权重变化绝对值之和的一半（基于漂移后的真实权重）
        turnover = (target - prev_w).abs().sum() / 2
        turnover_list.append({"date": t, "turnover": turnover})

        mask = (ret.index > t) & (ret.index <= t_next)
        period_ret, prev_w = hold_with_drift(ret.loc[mask], target)
        if len(period_ret) > 0 and turnover > 0:
            cost = turnover * 2 * COST_RATE  # 买卖双边成本
            period_ret.iloc[0] = (1.0 + period_ret.iloc[0]) * (1.0 - cost) - 1.0
        strat_ret.append(period_ret)

    strat = pd.concat(strat_ret).sort_index().loc[BACKTEST_START:BACKTEST_END]
    turnover_df = pd.DataFrame(turnover_list).set_index("date")
    return strat, weights_hist, turnover_df


def run_benchmark(close: pd.DataFrame, universe: list) -> pd.Series:
    """等权基准：与策略相同的调仓日、月度再平衡、权重漂移与成本规则"""
    ret = close[universe].pct_change(fill_method=None)
    bench_ret = []
    prev_w = pd.Series(0.0, index=universe)
    for t, t_next in rebalance_dates(close):
        target = pd.Series(1.0 / len(universe), index=universe)
        turnover = (target - prev_w).abs().sum() / 2
        mask = (ret.index > t) & (ret.index <= t_next)
        period_ret, prev_w = hold_with_drift(ret.loc[mask], target)
        if len(period_ret) > 0 and turnover > 0:
            cost = turnover * 2 * COST_RATE
            period_ret.iloc[0] = (1.0 + period_ret.iloc[0]) * (1.0 - cost) - 1.0
        bench_ret.append(period_ret)
    return pd.concat(bench_ret).sort_index().loc[BACKTEST_START:BACKTEST_END]


def perf_stats(daily: pd.Series) -> dict:
    """年化收益/波动/最大回撤；夏普采用日超额收益算术平均年化的标准口径"""
    cum = (1 + daily).cumprod()
    annual_return = cum.iloc[-1] ** (252 / len(daily)) - 1
    annual_vol = daily.std() * np.sqrt(252)
    dd = cum / cum.cummax() - 1
    daily_rf = (1 + RISK_FREE_RATE) ** (1 / 252) - 1
    excess = daily - daily_rf
    sharpe = excess.mean() / excess.std() * np.sqrt(252) if excess.std() > 0 else float("nan")
    return {
        "年化收益率": annual_return,
        "年化波动率": annual_vol,
        "最大回撤": dd.min(),
        "夏普比率": sharpe,
    }


def overlap_count(weights_hist: dict, a: str, b: str) -> int:
    """同时持有 a 与 b 的调仓期数"""
    return sum(1 for v in weights_hist.values() if a in v and b in v)


def oos_param_table(close: pd.DataFrame, universe: list, allow_cash: bool = True,
                    max_corr=None):
    """训练/验证/测试三段切分下各参数的夏普（历史模拟，非严格样本外）"""
    bench = run_benchmark(close, universe)
    splits = {"训练集 2016-03~2020-12": ("2016-03-01", "2020-12-31"),
              "验证集 2021-01~2022-12": ("2021-01-01", "2022-12-31"),
              "测试集 2023-01~2025-12": ("2023-01-01", "2025-12-31")}
    rows = []
    for lb, tn in PARAM_GRID:
        s, _, _ = run_backtest(close, universe, allow_cash, lb, SKIP, tn, max_corr)
        row = {"回看期": lb, "持仓数": tn}
        for name, (a, b) in splits.items():
            row[f"{name} 夏普"] = perf_stats(s.loc[a:b])["夏普比率"]
        rows.append(row)
    train_col = "训练集 2016-03~2020-12 夏普"
    grid = pd.DataFrame(rows).sort_values(train_col, ascending=False)
    bench_row = {"回看期": "等权基准", "持仓数": ""}
    for name, (a, b) in splits.items():
        bench_row[f"{name} 夏普"] = perf_stats(bench.loc[a:b])["夏普比率"]
    return grid, bench_row


def walk_forward(close: pd.DataFrame, universe: list, train_years: int = 3,
                 allow_cash: bool = True, max_corr=None, prior_only: bool = False):
    """滚动窗口验证：每年末用过去 train_years 年数据从参数网格中选出夏普最高的参数，用于下一年"""
    r_dates = [t for t, _ in rebalance_dates(close)]
    cache = {p: run_backtest(close, universe, allow_cash, p[0], SKIP, p[1], max_corr)[0]
             for p in PARAM_GRID}
    schedule = {}
    first_sel_year = (r_dates[0] + pd.DateOffset(years=train_years)).year
    for t in r_dates:
        if t.year < first_sel_year or t.month != 12:
            continue
        lo = t - pd.DateOffset(years=train_years)
        cutoff = t - pd.Timedelta(days=1) if prior_only else t
        best = max(PARAM_GRID, key=lambda p: perf_stats(cache[p].loc[lo:cutoff])["夏普比率"])
        schedule[t] = best
    wf, _, _ = run_backtest(close, universe, allow_cash,
                            param_schedule=schedule, max_corr=max_corr)
    # 选参日当天的收益属于上一持有期（仍用默认参数），从下一交易日开始截取
    return wf.loc[min(schedule) + pd.Timedelta(days=1):], schedule


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    close = load_close()

    # 数据体检与固定标的池
    universe = build_universe(close)
    health = data_health_check(close, universe)
    health.to_csv(os.path.join(PROCESSED_DIR, "data_health.csv"),
                  index=False, encoding="utf-8-sig")
    print("数据健康检查：")
    print(health.to_string(index=False))
    print(f"\n纳入标的池的 {len(universe)} 个指数：{', '.join(universe)}")
    print(f"统一回测区间：{BACKTEST_START.date()} ~ {BACKTEST_END.date()}\n")

    strat_cash, weights_hist, turnover_df = run_backtest(close, universe, allow_cash=True)
    strat_full, _, _ = run_backtest(close, universe, allow_cash=False)
    bench = run_benchmark(close, universe)

    stats = pd.DataFrame({
        "轮动+空仓规则": perf_stats(strat_cash),
        "轮动(始终满仓)": perf_stats(strat_full),
        "等权基准": perf_stats(bench),
    }).T
    print(f"回测区间 {strat_cash.index[0].date()} ~ {strat_cash.index[-1].date()}，共 {len(strat_cash)} 个交易日")
    print(stats.round(4).to_string())
    print(f"\n年均换手率（单边）：{turnover_df['turnover'].mean() * 12:.2f}")

    stats.to_csv(os.path.join(PROCESSED_DIR, "backtest_metrics.csv"),
                 encoding="utf-8-sig")
    pd.DataFrame({
        "轮动+空仓规则": strat_cash,
        "轮动(始终满仓)": strat_full,
        "等权基准": bench,
    }).to_csv(os.path.join(PROCESSED_DIR, "daily_returns.csv"), encoding="utf-8-sig")

    # 最近几期持仓明细
    print("\n最近 6 期持仓：")
    for t in sorted(weights_hist)[-6:]:
        hold = ", ".join(weights_hist[t]) if weights_hist[t] else "空仓(防守)"
        print(f"  {t.date()}: {hold}")

    # 净值对比图（使用带空仓规则的版本）
    cum_s = (1 + strat_cash).cumprod()
    cum_b = (1 + bench).cumprod()
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(cum_s, label="动量轮动策略(含空仓规则)")
    axes[0].plot(cum_b, label="等权基准", alpha=0.7)
    axes[0].set_title("策略净值 vs 等权基准")
    axes[0].legend()
    axes[0].grid(True)

    dd = cum_s / cum_s.cummax() - 1
    axes[1].fill_between(dd.index, dd, 0, color="red", alpha=0.3)
    axes[1].set_title("策略回撤")
    axes[1].grid(True)

    plt.tight_layout()
    out_path = os.path.join(REPORTS_DIR, "momentum_backtest.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"\n回测图已保存 -> {out_path}")

    # 参数敏感性分析（统一回测区间）
    print("\n参数敏感性分析（统一回测区间，含空仓规则）：")
    rows = []
    for lb, tn in PARAM_GRID:
        s, _, _ = run_backtest(close, universe, allow_cash=True, lookback=lb, top_n=tn)
        st = perf_stats(s)
        rows.append({
            "回看期": lb, "持仓数": tn,
            "年化收益": st["年化收益率"],
            "最大回撤": st["最大回撤"],
            "夏普比率": st["夏普比率"],
        })
    grid = pd.DataFrame(rows)
    print(grid.round(4).to_string(index=False))
    print(f"\n同期等权基准：年化收益 {perf_stats(bench)['年化收益率']:.2%}，"
          f"最大回撤 {perf_stats(bench)['最大回撤']:.2%}")
    grid.to_csv(os.path.join(PROCESSED_DIR, "param_sensitivity.csv"),
                index=False, encoding="utf-8-sig")

    # 相关性：无约束时高相关行业同时持有的期数
    pairs = (("中证白酒", "中证消费"), ("中证医药", "中证医疗"), ("中证有色", "中证煤炭"))
    print("\n高相关行业同时持有期数（无约束，120 日 / 3 行业）：")
    for a, b in pairs:
        print(f"  {a} + {b}: {overlap_count(weights_hist, a, b)} 期")

    # 相关性约束效果
    print("\n相关性约束效果（原口径含调仓日，共 61 条日收益）：")
    rows = []
    for mc in (None, 0.9, 0.85, 0.8, 0.7):
        s_c, wh_c, _ = run_backtest(close, universe, allow_cash=True, max_corr=mc)
        st = perf_stats(s_c)
        rows.append({
            "相关性阈值": "无约束" if mc is None else mc,
            "年化收益": st["年化收益率"],
            "最大回撤": st["最大回撤"],
            "夏普比率": st["夏普比率"],
            "白酒+消费期数": overlap_count(wh_c, "中证白酒", "中证消费"),
            "医药+医疗期数": overlap_count(wh_c, "中证医药", "中证医疗"),
        })
    corr_df = pd.DataFrame(rows)
    print(corr_df.round(4).to_string(index=False))
    corr_df.to_csv(os.path.join(PROCESSED_DIR, "corr_filter.csv"),
                   index=False, encoding="utf-8-sig")

    # 样本外切分检验
    grid_oos, bench_oos = oos_param_table(close, universe)
    train_col = "训练集 2016-03~2020-12 夏普"
    test_col = "测试集 2023-01~2025-12 夏普"
    print("\n样本外切分检验（按训练集夏普排序，夏普为日超额收益年化口径）：")
    print(grid_oos.round(4).to_string(index=False))
    print("  等权基准: " + ", ".join(f"{k.replace(' 夏普', '')} {v:.4f}"
                                   for k, v in bench_oos.items() if k.endswith("夏普")))
    best = grid_oos.iloc[0]
    print(f"  训练集最优参数: {int(best['回看期'])} 日 / {int(best['持仓数'])} 行业"
          f" -> 测试集夏普 {best[test_col]:.4f}")
    rho = grid_oos[train_col].corr(grid_oos[test_col], method="spearman")
    print(f"  训练集与测试集夏普的 Spearman 秩相关: {rho:.3f}"
          "（仅描述九组参数在两个时期的排名关系）")
    grid_oos.to_csv(os.path.join(PROCESSED_DIR, "oos_param_grid.csv"),
                    index=False, encoding="utf-8-sig")

    # Walk-Forward 滚动窗口验证
    wf, schedule = walk_forward(close, universe)
    wf_start = wf.index[0]
    wf_cmp = pd.DataFrame({
        "Walk-Forward(逐年选参)": wf,
        "固定 120 日 / 3 行业": strat_cash.loc[wf_start:],
        "等权基准": bench.loc[wf_start:],
    })
    wf_stats = pd.DataFrame({c: perf_stats(wf_cmp[c]) for c in wf_cmp.columns}).T
    print("\nWalk-Forward 验证（每年末用过去 3 年选参，下一年使用）：")
    print(f"样本外区间 {wf.index[0].date()} ~ {wf.index[-1].date()}，共 {len(wf)} 个交易日")
    print(wf_stats.round(4).to_string())
    print("历次选参结果：")
    for s, p in schedule.items():
        print(f"  {s.date()}: {p[0]} 日 / {p[1]} 行业")
    wf_stats.to_csv(os.path.join(PROCESSED_DIR, "walk_forward_metrics.csv"),
                    encoding="utf-8-sig")
    wf_cmp.to_csv(os.path.join(PROCESSED_DIR, "walk_forward_returns.csv"),
                  encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(10, 5))
    for c in wf_cmp.columns:
        ax.plot((1 + wf_cmp[c]).cumprod(), label=c)
    ax.set_title("Walk-Forward 样本外净值对比")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    wf_path = os.path.join(REPORTS_DIR, "walk_forward.png")
    plt.savefig(wf_path, dpi=300)
    plt.close()
    print(f"\nWalk-Forward 图已保存 -> {wf_path}")


if __name__ == "__main__":
    main()
