"""
每天由 GitHub Actions 執行：算 11 大產業裡「漲幾檔、跌幾檔」。

範圍：S&P 500 成分股，依 GICS 產業分到 11 個板塊（跟 XL 開頭那組板塊 ETF 對應）。
期間：近一週（5 個交易日）、近一個月（21 個交易日）。
輸出：data/breadth.json，給 usbbtrading.com 的板塊輪動頁讀取。

成分股名單從維基百科的 S&P 500 清單抓，抓到就存一份到 data/sp500_sectors.json；
哪天抓不到就用上一次存的那份。這支程式失敗不影響 rrg.json。
"""
import io
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

DATA = Path(__file__).resolve().parent.parent / "data"
OUT = DATA / "breadth.json"
LIST_CACHE = DATA / "sp500_sectors.json"
WIKI = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
SECTOR_ETF = {
    "Information Technology": "XLK", "Communication Services": "XLC",
    "Consumer Discretionary": "XLY", "Financials": "XLF", "Industrials": "XLI",
    "Materials": "XLB", "Energy": "XLE", "Health Care": "XLV",
    "Consumer Staples": "XLP", "Utilities": "XLU", "Real Estate": "XLRE",
}
WINDOWS = {"w": 5, "m": 21}


def fetch_members():
    req = urllib.request.Request(WIKI, headers={"User-Agent": "usbb-sector-rrg/1.0 (education; github actions)"})
    html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8")
    table = pd.read_html(io.StringIO(html), attrs={"id": "constituents"})[0]
    members = {}
    for sym, sector in zip(table["Symbol"], table["GICS Sector"]):
        etf = SECTOR_ETF.get(str(sector).strip())
        if etf:
            members[str(sym).strip().replace(".", "-")] = etf
    if len(members) < 400 or len(set(members.values())) < 11:
        raise RuntimeError(f"member list looks wrong: {len(members)}")
    return members


def load_members():
    try:
        members = fetch_members()
        LIST_CACHE.write_text(json.dumps(members, separators=(",", ":"), sort_keys=True), encoding="utf-8")
        return members
    except Exception as e:
        print("member list fetch failed, using cached list:", e)
        return json.loads(LIST_CACHE.read_text(encoding="utf-8"))


def count_breadth(close, members):
    """close：日線收盤 DataFrame（欄位是股票代號）。回傳 (最後交易日, {ETF: {...}})。"""
    close = close.dropna(how="all")
    need = max(WINDOWS.values()) + 1
    if len(close) < need:
        raise RuntimeError(f"too few days: {len(close)}")
    recent = close.index[-3]  # 最後一筆價格太舊（停牌、剛被剔除）的不算
    out = {etf: {"n": 0, **{k: [0, 0] for k in WINDOWS}} for etf in SECTOR_ETF.values()}
    for sym, etf in members.items():
        if sym not in close:
            continue
        px = close[sym].dropna()
        if len(px) < 2 or px.index[-1] < recent:
            continue
        counted = False
        for k, days in WINDOWS.items():
            if len(px) <= days:
                continue
            prev = px.iloc[-1 - days]
            if prev <= 0:
                continue
            counted = True
            chg = px.iloc[-1] / prev - 1
            if chg > 0:
                out[etf][k][0] += 1
            elif chg < 0:
                out[etf][k][1] += 1
        if counted:
            out[etf]["n"] += 1
    return close.index[-1].strftime("%Y-%m-%d"), out


def download_close(tickers):
    try:
        raw = yf.download(tickers, period="3mo", interval="1d", auto_adjust=True,
                          progress=False, threads=True)
    except Exception as e:
        print("download failed:", e)
        return pd.DataFrame()
    if raw is None or raw.empty:
        return pd.DataFrame()
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if not isinstance(close, pd.DataFrame):
        close = close.to_frame()
    if len(tickers) == 1:
        close.columns = tickers
    return close.copy()


def main():
    members = load_members()
    tickers = sorted(members)
    close = download_close(tickers)
    # 一次抓五百檔常會漏掉一些，漏的分小批補抓
    for attempt in range(3):
        missing = [t for t in tickers if t not in close or close[t].dropna().empty]
        if not missing:
            break
        print(f"retry {attempt + 1}: {len(missing)} missing")
        time.sleep(8 * (attempt + 1))
        for i in range(0, len(missing), 25):
            part = download_close(missing[i:i + 25])
            for t in part.columns:
                if part[t].notna().any():
                    close[t] = part[t]
            time.sleep(2)
    if close.empty:
        raise RuntimeError("download empty")
    asof, sectors = count_breadth(close, members)
    total = sum(v["n"] for v in sectors.values())
    if total < 400 or min(v["n"] for v in sectors.values()) < 5:
        raise RuntimeError(f"too few stocks priced: {total}")
    data = {
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "asof": asof, "universe": "S&P 500", "n": total,
        "windows": WINDOWS, "sectors": sectors,
    }
    OUT.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {OUT} asof={asof} stocks={total}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERROR:", e)
        sys.exit(1)
