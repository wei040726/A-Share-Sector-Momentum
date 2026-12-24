# -*- coding: utf-8 -*-
"""获取行业指数历史数据并保存到 data/raw/"""
import os
import time

import akshare as ak
import pandas as pd

# 指数代码 -> 指数名称
INDEX_LIST = {
    "中证白酒": "399997",
    "中证医药": "000933",
    "中证银行": "399986",
    "中证消费": "000932",
    "中证红利": "000922",
    "中证医疗": "399989",
    "中证军工": "399967",
    "证券公司": "399975",
    "中证煤炭": "399998",
    "中证有色": "000819",
}

# 新浪备用接口使用的代码前缀
SINA_SYMBOL = {
    "399997": "sz399997",
    "000933": "sh000933",
    "399986": "sz399986",
    "000932": "sh000932",
    "000922": "sh000922",
    "399989": "sz399989",
    "399967": "sz399967",
    "399975": "sz399975",
    "399998": "sz399998",
    "000819": "sh000819",
}

START_DATE = "20150101"
END_DATE = "20251231"

RAW_DIR = "data/raw"
REQUEST_INTERVAL = 8  # 每次请求之间的间隔秒数，防止触发限流


def fetch_from_eastmoney(code: str) -> pd.DataFrame:
    """数据源一：东方财富（可能被限流）"""
    return ak.index_zh_hist_em(
        symbol=code,
        period="daily",
        start_date=START_DATE,
        end_date=END_DATE,
    )


def fetch_from_sina(code: str) -> pd.DataFrame:
    """数据源二：新浪财经（备用，列名统一成与东财一致的中文）"""
    df = ak.index_zh_daily_sina(symbol=SINA_SYMBOL[code])
    df = df.rename(columns={
        "date": "日期",
        "open": "开盘",
        "high": "最高",
        "low": "最低",
        "close": "收盘",
        "volume": "成交量",
    })
    df["日期"] = pd.to_datetime(df["日期"])
    start = pd.to_datetime(START_DATE)
    end = pd.to_datetime(END_DATE)
    df = df[(df["日期"] >= start) & (df["日期"] <= end)].reset_index(drop=True)
    return df


def fetch_one(name: str, code: str) -> pd.DataFrame | None:
    """抓取单个指数的日线数据，失败时返回 None"""
    path = os.path.join(RAW_DIR, f"{code}.csv")
    if os.path.exists(path):
        print(f"[跳过] 保留已有文件 {path}")
        return None

    try:
        df = fetch_from_eastmoney(code)
        if df is not None and not df.empty:
            print(f"[成功-东财] {name}({code}) 共 {len(df)} 条")
            return df
    except Exception as e:
        print(f"[东财失败] {name}({code}): {str(e)[:60]}...")

    try:
        df = fetch_from_sina(code)
        if df is not None and not df.empty:
            print(f"[成功-新浪] {name}({code}) 共 {len(df)} 条")
            return df
    except Exception as e:
        print(f"[失败] {name}({code}) 新浪数据源也失败: {str(e)[:60]}...")
    return None


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    print(f"=== fetch_data | 数据区间 {START_DATE} ~ {END_DATE} ===")
    for i, (name, code) in enumerate(INDEX_LIST.items()):
        if i > 0 and not os.path.exists(os.path.join(RAW_DIR, f"{code}.csv")):
            time.sleep(REQUEST_INTERVAL)
        df = fetch_one(name, code)
        if df is not None:
            path = os.path.join(RAW_DIR, f"{code}.csv")
            df.to_csv(path, index=False, encoding="utf-8-sig")
            print(f"  已保存 -> {path}")


if __name__ == "__main__":
    main()
