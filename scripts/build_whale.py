"""
每天由 GitHub Actions 執行：大戶雷達（13F 大戶常玩股 × 五套策略）
讀 data/whale13f.json（大戶常玩名單，一季更新一次）→ 抓每支股票與 SPY 近 6 年日 K
→ 用跟 Mac 版相同的規則算股性、最適合策略、今天的雷達狀態 → 存成 data/whale_radar.json
給 usbbtrading.com/courses/app/ 的「大戶雷達 13F」分頁直接讀，學生打開就有答案、不用自己掃描。
"""
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "whale"))
import strategies as S  # noqa: E402
import analysis as A    # noqa: E402

SRC = ROOT / "data" / "whale13f.json"
OUT = ROOT / "data" / "whale_radar.json"


def clean(x):
    """JSON 不能放 NaN / inf"""
    if isinstance(x, float):
        return None if (math.isnan(x) or math.isinf(x)) else round(x, 4)
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if hasattr(x, "item"):
        return clean(x.item())
    return x


def download(tickers):
    out = {}
    for i in range(0, len(tickers), 20):
        chunk = tickers[i:i + 20]
        for attempt in range(3):
            try:
                raw = yf.download([t.replace(".", "-") for t in chunk], period="6y", interval="1d",
                                  auto_adjust=True, progress=False, threads=False, group_by="ticker")
                break
            except Exception as e:
                print("下載失敗，重試", e)
                time.sleep(10)
        else:
            continue
        for t in chunk:
            key = t.replace(".", "-")
            try:
                df = raw[key] if isinstance(raw.columns, pd.MultiIndex) else raw
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
                if len(df) > 300:
                    out[t] = df
            except Exception:
                pass
        time.sleep(2)
    return out


def main():
    src = json.loads(SRC.read_text())
    tickers = [s["t"] for s in src["stocks"]]
    prices = download(tickers + ["SPY"])
    spy = prices.get("SPY")
    if spy is None:
        sys.exit("抓不到 SPY，今天不更新")
    stocks, asof = {}, None
    for s in src["stocks"]:
        t = s["t"]
        if t not in prices:
            stocks[t] = {"err": "抓不到股價"}
            continue
        res = S.evaluate_stock(prices[t], market=spy)
        if res is None:
            stocks[t] = {"err": "歷史資料不足"}
            continue
        flow = pd.DataFrame([{"period": pd.Timestamp(f["p"]), "buy_funds": f["b"], "sell_funds": f["s"]}
                             for f in s["flow"]])
        wz = A.whale_zones(res["d"], flow) if len(flow) else None
        ep = A.entry_pattern(res) if res["best"] else None
        prof = res["profile"]
        items = [dict(zip(["g", "name", "why", "lv", "rec"], x[:5]), best=(x[1] == res["best"]))
                 for x in S.radar_all(res, True)]
        m = res["matrix"]
        d = res["d"]
        asof = d.index[-1].strftime("%Y-%m-%d")
        stocks[t] = {
            "asof": asof, "close": d["Close"].iloc[-1],
            "pat": A.pattern_label(prof), "above": prof.get("pct_above_ma200"), "atrp": prof.get("atr_pct"),
            "best": res["best"], "items": items,
            "rows": [{"name": r["strategy"], "n": r["all_trades"], "win": r["all_win"], "avg": r["all_avg"],
                      "oos_n": r["oos_trades"], "oos_avg": r["oos_avg"], "mdd": r["all_mdd"]} for _, r in m.iterrows()],
            "entry": ep and {k: ep[k] for k in ("n", "pos52_med", "vs_ma50_med", "vs_ma200_med", "hold_med", "win")},
            "whale": wz and {k: wz[k] for k in ("buy_pos52", "sell_pos52", "netbuy_next6m", "netsell_next6m")},
            "low": S.mean_rev_low_zone(res),
        }
        print(f"✓ {t} {res['best']} {items[0]['g']}")
    spy_ok = bool(S.market_filter(spy).dropna().iloc[-1])
    out = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "asof": asof,
           "spy_above_200": spy_ok, "13f_last": src.get("last"), "stocks": stocks}
    OUT.write_text(json.dumps(clean(out), ensure_ascii=False, separators=(",", ":")))
    print("已輸出", OUT, len(stocks), "支")


if __name__ == "__main__":
    main()
