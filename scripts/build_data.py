"""
每天由 GitHub Actions 執行：抓 11 個板塊 ETF 與 SPY 的週線，
用跟 Streamlit 版相同的 RRG 近似算法算出相對強度與相對動能，
存成 data/rrg.json，給 usbbtrading.com/rrg/ 的網頁讀取。

2026-12-18 新增（這兩項抓不到資料時只會略過，不影響原本的 rrg.json）：
1. rrg.json 多一欄 flow：每個板塊每週的成交金額，是自己過去 52 週平均的幾倍
   （用日線的「平均每日成交金額」算，所以本週還沒走完也能比）。網頁用它決定圓圈大小。
2. data/summer10y.json：板塊「轉進夏天」（相對強度、動能都 >= 100）之後 4／8／12 週，
   漲跌幅贏還是輸 SPY 的統計，分「近 3 年」和「全部（約 10 年）」兩組，含配息。
"""
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

BENCH = "SPY"
SECTORS = ["XLK", "XLC", "XLY", "XLF", "XLI", "XLV", "XLE", "XLB", "XLP", "XLU", "XLRE"]
WINDOW = 14
MOM_WINDOW = 6
OUT = Path(__file__).resolve().parent.parent / "data" / "rrg.json"
SUMMER_OUT = OUT.parent / "summer10y.json"
FLOW_WEEKS = 52
HORIZONS = [4, 8, 12]
RECENT_WEEKS = 156


def download(tickers):
    raw = yf.download(tickers, period="5y", interval="1wk", auto_adjust=True,
                      progress=False, threads=False)
    if raw is None or raw.empty:
        return pd.DataFrame()
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if not isinstance(close, pd.DataFrame):
        close = close.to_frame()
    if len(tickers) == 1:
        close.columns = tickers
    return close


def load_prices():
    tickers = SECTORS + [BENCH]
    close = download(tickers)
    for attempt in range(4):
        missing = [t for t in tickers if t not in close or close[t].dropna().empty]
        if not missing:
            break
        time.sleep(5 * (attempt + 1))
        for t in missing:
            try:
                one = download([t])
                if not one.empty and one[t].notna().any():
                    close[t] = one[t]
            except Exception as e:
                print("retry failed", t, e)
    close = close.dropna(how="all").ffill()
    good = [t for t in tickers if t in close and close[t].notna().any()]
    if BENCH not in good or len(good) - 1 < len(SECTORS):
        raise RuntimeError(f"price download incomplete: {good}")
    return close[good]


def compute(close):
    bench = close[BENCH]
    ratio, mom = {}, {}
    for t in SECTORS:
        rs = 100 * close[t] / bench
        r = 100 * rs.ewm(span=WINDOW).mean() / rs.rolling(WINDOW * 2).mean()
        m = 100 * r / r.rolling(MOM_WINDOW).mean()
        ratio[t], mom[t] = r, m
    ratio, mom = pd.DataFrame(ratio), pd.DataFrame(mom)
    ok = ratio.notna().all(axis=1) & mom.notna().all(axis=1)
    return ratio[ok], mom[ok]


def download_fields(tickers, period, interval):
    """回傳 (close, volume) 兩個 DataFrame；任何一檔缺資料就丟例外。"""
    raw = yf.download(tickers, period=period, interval=interval, auto_adjust=True,
                      progress=False, threads=False)
    if raw is None or raw.empty or not isinstance(raw.columns, pd.MultiIndex):
        raise RuntimeError("download empty")
    close, vol = raw["Close"], raw["Volume"]
    missing = [t for t in tickers if t not in close or close[t].dropna().empty]
    if missing:
        raise RuntimeError(f"missing {missing}")
    return close[tickers], vol[tickers]


def compute_flow(close_d, vol_d, week_index):
    """每週的平均每日成交金額 ÷ 自己前 52 週的平均。回傳 DataFrame（index 對齊 week_index）。"""
    dollar = (close_d * vol_d).dropna(how="all")
    idx = pd.DatetimeIndex(dollar.index).tz_localize(None).normalize()
    week = idx - pd.to_timedelta(idx.weekday, unit="D")  # 每週的週一
    weekly = dollar.groupby(week).mean()
    base = weekly.shift(1).rolling(FLOW_WEEKS, min_periods=FLOW_WEEKS // 2).mean()
    flow = weekly / base
    widx = pd.DatetimeIndex(week_index).tz_localize(None).normalize()
    return flow.reindex(widx)


def summer_stats(close):
    """close：週線收盤（含配息調整），欄位含 SECTORS 與 BENCH。"""
    close = close.dropna(how="all").ffill()
    bench = close[BENCH]
    n = len(close)
    dates = [d.strftime("%Y-%m-%d") for d in close.index]
    cut = max(0, n - 1 - RECENT_WEEKS)  # 近 3 年：只算這個位置之後才轉進夏天的
    sets = {"3y": {"from": dates[min(cut + 1, n - 1)], "rows": []}, "all": {"from": None, "rows": []}}
    for t in SECTORS:
        if t not in close:
            continue
        px = close[t]
        rs = 100 * px / bench
        r = 100 * rs.ewm(span=WINDOW).mean() / rs.rolling(WINDOW * 2).mean()
        m = 100 * r / r.rolling(MOM_WINDOW).mean()
        valid = (r.notna() & m.notna()).tolist()
        summer = ((r >= 100) & (m >= 100)).tolist()
        p, b = px.tolist(), bench.tolist()
        acc = {k: {"ent": 0, "k": [[0, 0, 0.0] for _ in HORIZONS]} for k in sets}
        for i in range(1, n):
            if not (valid[i] and valid[i - 1]):
                continue
            if sets["all"]["from"] is None or dates[i] < sets["all"]["from"]:
                sets["all"]["from"] = dates[i]
            if not summer[i] or summer[i - 1]:
                continue
            keys = ["all"] + (["3y"] if i > cut else [])
            for k in keys:
                acc[k]["ent"] += 1
            for j, h in enumerate(HORIZONS):
                e = i + h
                if e >= n or p[e] != p[e] or b[e] != b[e]:
                    continue
                ex = 100 * ((p[e] / p[i] - 1) - (b[e] / b[i] - 1))
                for k in keys:
                    c = acc[k]["k"][j]
                    c[0] += 1
                    c[1] += 1 if ex > 0 else 0
                    c[2] += ex
        for k in sets:
            sets[k]["rows"].append({
                "sym": t, "ent": acc[k]["ent"],
                "k": [[c[0], c[1], round(c[2] / c[0], 2) if c[0] else 0] for c in acc[k]["k"]],
            })
    return {"asof": dates[-1], "div": True, "weeks": HORIZONS, "sets": sets}


def main():
    close = load_prices()
    ratio, mom = compute(close)
    if len(ratio) < 60:
        raise RuntimeError(f"too few rows: {len(ratio)}")
    data = {
        "updated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bench": BENCH,
        "dates": [d.strftime("%Y-%m-%d") for d in ratio.index],
        "ratio": {t: [round(float(v), 3) for v in ratio[t]] for t in SECTORS},
        "mom": {t: [round(float(v), 3) for v in mom[t]] for t in SECTORS},
    }
    # 圓圈大小用的資金倍數；失敗就不帶這一欄，網頁會退回一樣大的圓圈
    try:
        close_d, vol_d = download_fields(SECTORS, "10y", "1d")
        flow = compute_flow(close_d, vol_d, ratio.index)
        data["flow"] = {
            t: [None if v != v else round(float(v), 2) for v in flow[t]] for t in SECTORS
        }
    except Exception as e:
        print("flow skipped:", e)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {OUT} rows={len(ratio)} last={data['dates'][-1]} flow={'flow' in data}")

    # 轉進夏天之後對比 SPY 的統計；失敗就保留上一份
    try:
        close_w, _ = download_fields(SECTORS + [BENCH], "10y", "1wk")
        stats = summer_stats(close_w)
        stats["updated"] = data["updated"]
        SUMMER_OUT.write_text(json.dumps(stats, separators=(",", ":")), encoding="utf-8")
        print(f"wrote {SUMMER_OUT} asof={stats['asof']}")
    except Exception as e:
        print("summer stats skipped:", e)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        # 抓不到資料就失敗退出，保留上一份 rrg.json，網頁照舊能用
        print("ERROR:", e)
        sys.exit(1)
