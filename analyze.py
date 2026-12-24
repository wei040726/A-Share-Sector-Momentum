# -*- coding: utf-8 -*-
"""行业指数分析：数据清洗、基础指标、净值/回撤图、相关性热力图"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

RISK_FREE_RATE = 0.02  # 无风险利率固定为 2%（报告中需说明）

RAW_DIR = "data/raw"
PROCESSED_DIR = "output"
REPORTS_DIR = "output/plots"

COLUMN_MAP = {
    "日期": "trade_date",
    "开盘": "open",
    "收盘": "close",
    "最高": "high",
    "最低": "low",
    "成交量": "volume",
    "成交额": "amount",
    "涨跌幅": "pct_change",
}

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "Noto Sans CJK JP", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_and_clean() -> dict[str, pd.DataFrame]:
    """读取原始 CSV，统一字段名、日期格式并排序去重"""
    data_dict = {}
    for path in sorted(glob.glob(os.path.join(RAW_DIR, "*.csv"))):
        code = os.path.splitext(os.path.basename(path))[0]
        df = pd.read_csv(path)
        df = df.rename(columns=COLUMN_MAP)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df.sort_values("trade_date").drop_duplicates(subset=["trade_date"])
        df["name"] = code
        data_dict[code] = df
        print(f"已加载 {code}: {len(df)} 行, 缺失值: {df[['trade_date', 'close']].isna().sum().sum()}")
    return data_dict


def compute_metrics(df: pd.DataFrame) -> dict:
    """计算年化收益、年化波动、最大回撤、夏普比率"""
    df = df.copy()
    df["daily_return"] = df["close"].pct_change(fill_method=None)
    df["cumulative_return"] = (1 + df["daily_return"]).cumprod() - 1
    df["running_max"] = df["close"].cummax()
    df["drawdown"] = df["close"] / df["running_max"] - 1

    annual_return = (df["close"].iloc[-1] / df["close"].iloc[0]) ** (252 / len(df)) - 1
    annual_volatility = df["daily_return"].std() * np.sqrt(252)
    max_drawdown = df["drawdown"].min()
    # 夏普比率：日超额收益算术平均年化（标准口径）
    daily_rf = (1 + RISK_FREE_RATE) ** (1 / 252) - 1
    excess = df["daily_return"].dropna() - daily_rf
    sharpe_ratio = (excess.mean() / excess.std() * np.sqrt(252)
                    if excess.std() > 0 else float("nan"))
    return {
        "df": df,
        "annual_return": annual_return,
        "annual_volatility": annual_volatility,
        "max_drawdown": max_drawdown,
        "sharpe_ratio": sharpe_ratio,
    }


def plot_return_drawdown(results: dict, name: str):
    """绘制单指数累计收益率与回撤图"""
    df = results["df"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    axes[0].plot(df["trade_date"], df["cumulative_return"])
    axes[0].set_title(f"{name} 累计收益率")
    axes[0].grid(True)

    axes[1].fill_between(df["trade_date"], df["drawdown"], 0, color="red", alpha=0.3)
    axes[1].set_title(f"{name} 回撤")
    axes[1].grid(True)

    plt.tight_layout()
    out_path = os.path.join(REPORTS_DIR, f"return_drawdown_{name}.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"图已保存 -> {out_path}")


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    data_dict = load_and_clean()
    if not data_dict:
        print("未找到原始数据，请先运行 fetch_data.py")
        return

    # 各指数指标
    metrics_rows = []
    all_frames = []
    for code, df in data_dict.items():
        results = compute_metrics(df)
        metrics_rows.append({
            "代码": code,
            "年化收益率": results["annual_return"],
            "年化波动率": results["annual_volatility"],
            "最大回撤": results["max_drawdown"],
            "夏普比率": results["sharpe_ratio"],
        })
        all_frames.append(results["df"])
        plot_return_drawdown(results, code)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(
        os.path.join(PROCESSED_DIR, "index_metrics.csv"),
        index=False, encoding="utf-8-sig",
    )
    print("\n各指数指标（无风险利率按 2% 计）：")
    print(metrics_df.round(4).to_string(index=False))

    # 合并数据并计算相关性
    all_data = pd.concat(all_frames, ignore_index=True)
    all_data.to_csv(
        os.path.join(PROCESSED_DIR, "all_indexes.csv"),
        index=False, encoding="utf-8-sig",
    )

    return_pivot = all_data.pivot(
        index="trade_date", columns="name", values="close"
    ).pct_change(fill_method=None)
    corr_matrix = return_pivot.corr()
    corr_matrix.to_csv(os.path.join(PROCESSED_DIR, "correlation_matrix.csv"), encoding="utf-8-sig")

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("行业日收益率相关性")
    plt.tight_layout()
    corr_path = os.path.join(REPORTS_DIR, "correlation.png")
    plt.savefig(corr_path, dpi=300)
    plt.close()
    print(f"相关性热力图已保存 -> {corr_path}")


if __name__ == "__main__":
    main()
