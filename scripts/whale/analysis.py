"""
把回測和 13F 變成「看得懂的結論」：
1. 股性 + 最適合的策略
2. 這套策略通常在哪裡進場 / 出場、抱多久
3. 大戶加碼的季度、減碼的季度，股價分別在什麼位置
"""
import numpy as np
import pandas as pd


def _loc(d, ts):
    """某一天的位置特徵"""
    i = d.index.get_indexer([ts], method="pad")[0]
    if i < 0:
        return None
    r = d.iloc[i]
    rng = r["HH252"] - r["LL252"]
    return {
        "pos52": (r["Close"] - r["LL252"]) / rng if rng > 0 else np.nan,     # 0=52週低點 1=52週高點
        "vs_ma50": r["Close"] / r["MA50"] - 1,
        "vs_ma200": r["Close"] / r["MA200"] - 1,
        "off_high20": r["Close"] / d["High"].iloc[max(0, i - 19):i + 1].max() - 1,
    }


def entry_pattern(res, strat=None):
    """某策略（預設最佳）過去每一筆進場時，股價在哪裡"""
    best = strat or res["best"]
    if best is None:
        return None
    tr = res["trades"][best]
    if tr is None or len(tr) == 0:
        return None
    d = res["d"]
    locs = [x for x in (_loc(d, t) for t in tr["sig_date"]) if x]
    L = pd.DataFrame(locs)
    reasons = tr["reason"].value_counts(normalize=True).to_dict()
    return {
        "n": len(tr),
        "pos52_med": L["pos52"].median(),
        "vs_ma50_med": L["vs_ma50"].median(),
        "vs_ma200_med": L["vs_ma200"].median(),
        "off_high20_med": L["off_high20"].median(),
        "hold_med": tr["bars"].median(),
        "ret_med": tr["ret"].median(),
        "win": (tr["ret"] > 0).mean(),
        "best_ret": tr["ret"].max(),
        "worst_ret": tr["ret"].min(),
        "exit_reasons": reasons,
    }


def whale_zones(d, flow):
    """把每一季大戶的加碼/減碼，對到那一季的股價位置"""
    if flow is None or len(flow) == 0:
        return None
    rows = []
    for _, f in flow.iterrows():
        p = pd.Timestamp(f["period"])
        q = d[(d.index > p - pd.DateOffset(months=3)) & (d.index <= p)]
        if len(q) < 20:
            continue
        loc = _loc(d, q.index[len(q) // 2])  # 季中位置
        if not loc:
            continue
        nxt = d[(d.index > p) & (d.index <= p + pd.DateOffset(months=6))]
        rows.append({
            "period": p, "buy": f["buy_funds"], "sell": f["sell_funds"],
            "net": f["buy_funds"] - f["sell_funds"],
            "q_low": q["Low"].min(), "q_high": q["High"].max(), "q_avg": q["Close"].mean(),
            "q_ret": q["Close"].iat[-1] / q["Close"].iat[0] - 1,
            "next6m": nxt["Close"].iat[-1] / q["Close"].iat[-1] - 1 if len(nxt) > 20 else np.nan,
            **loc,
        })
    z = pd.DataFrame(rows)
    if z.empty:
        return None

    def wavg(col, w):
        ww = z[w].clip(lower=0)
        return float((z[col] * ww).sum() / ww.sum()) if ww.sum() > 0 else np.nan

    net_buy = z[z["net"] > 0].sort_values("net", ascending=False)
    net_sell = z[z["net"] < 0].sort_values("net")
    return {
        "table": z,
        "buy_pos52": wavg("pos52", "buy"), "sell_pos52": wavg("pos52", "sell"),
        "buy_vs_ma200": wavg("vs_ma200", "buy"), "sell_vs_ma200": wavg("vs_ma200", "sell"),
        "buy_qret": wavg("q_ret", "buy"), "sell_qret": wavg("q_ret", "sell"),
        "netbuy_next6m": net_buy["next6m"].mean() if len(net_buy) else np.nan,
        "netsell_next6m": net_sell["next6m"].mean() if len(net_sell) else np.nan,
        "top_buy_q": net_buy.head(3)[["period", "net", "q_low", "q_high", "pos52"]].to_dict("records"),
        "top_sell_q": net_sell.head(3)[["period", "net", "q_low", "q_high", "pos52"]].to_dict("records"),
    }


# ---------------------------------------------------------------- 文字摘要
def _pct(x, sign=True):
    if x is None or not np.isfinite(x):
        return "—"
    return f"{x*100:+.0f}%" if sign else f"{x*100:.0f}%"


def _zone(p):
    if p is None or not np.isfinite(p):
        return "—"
    tag = "低檔" if p < 0.33 else ("中段" if p < 0.66 else "高檔")
    return f"52週區間 {p*100:.0f}% 的位置（{tag}）"


def summarize(ticker, issuer, score_row, res, ep, wz, status):
    L = [f"■ {ticker}　{issuer}"]
    L.append(f"大戶常玩分數 {score_row['score']:.0f}｜平均 {score_row['avg_holders']:.0f} 家大戶持有｜"
             f"{score_row['roundtrip_funds']} 家買過又賣過")
    prof = res["profile"] if res else {}
    L.append(f"股性：{prof.get('tags', '資料不足')}"
             + (f"（{_pct(prof.get('pct_above_ma200'), False)} 的時間站在 200MA 上）" if prof else ""))
    if res and res["best"]:
        m = res["matrix"].set_index("strategy").loc[res["best"]]
        L.append(f"最適合：{res['best']}")
        L.append(f"  過去（驗證期之前）{int(m['in_trades'])} 筆，勝率 {_pct(m['in_win'], False)}，平均每筆 {_pct(m['in_avg'])}")
        L.append(f"  最近 12 個月驗證：{int(m['oos_trades'])} 筆，勝率 {_pct(m['oos_win'], False)}，平均每筆 {_pct(m['oos_avg'])}")
        runner = res["matrix"][res["matrix"]["strategy"] != res["best"]].sort_values("in_exp_score", ascending=False).iloc[0]
        L.append(f"  次佳：{runner['strategy']}（平均每筆 {_pct(runner['in_avg'])}，{int(runner['in_trades'])} 筆）")
    else:
        L.append("最適合：沒有一套策略夠穩（先觀察）")
    if ep:
        L.append("通常的進場位置：")
        L.append(f"  在 {_zone(ep['pos52_med'])}，離 50MA {_pct(ep['vs_ma50_med'])}、離 200MA {_pct(ep['vs_ma200_med'])}，"
                 f"離近 20 天高點 {_pct(ep['off_high20_med'])}")
        ex = "、".join(f"{k} {v*100:.0f}%" for k, v in ep["exit_reasons"].items())
        L.append(f"  通常抱 {ep['hold_med']:.0f} 個交易日；出場方式：{ex}；單筆最好 {_pct(ep['best_ret'])}、最差 {_pct(ep['worst_ret'])}")
    if wz:
        L.append("大戶在哪裡買、哪裡賣（以季為單位）：")
        L.append(f"  加碼的季度：股價平均在 {_zone(wz['buy_pos52'])}，離 200MA {_pct(wz['buy_vs_ma200'])}，那一季股價 {_pct(wz['buy_qret'])}")
        L.append(f"  減碼的季度：股價平均在 {_zone(wz['sell_pos52'])}，離 200MA {_pct(wz['sell_vs_ma200'])}，那一季股價 {_pct(wz['sell_qret'])}")
        L.append(f"  淨加碼季之後 6 個月平均 {_pct(wz['netbuy_next6m'])}；淨減碼季之後 6 個月平均 {_pct(wz['netsell_next6m'])}")
        for t in wz["top_buy_q"][:2]:
            L.append(f"  最大加碼季 {t['period']:%Y-%m}：淨 +{int(t['net'])} 家，那季價格 {t['q_low']:.2f}～{t['q_high']:.2f}")
        for t in wz["top_sell_q"][:2]:
            L.append(f"  最大減碼季 {t['period']:%Y-%m}：淨 {int(t['net'])} 家，那季價格 {t['q_low']:.2f}～{t['q_high']:.2f}")
    L.append(f"現在：{status['status']}｜{status['detail']}")
    return "\n".join(L)


# ---------------------------------------------------------------- 白話版
STRAT_HOW = {
    "VCP 趨勢突破": "等股價整理到波動變小，再帶量突破近 20 天高點時進場",
    "均線多頭回踩": "等股價拉回到 20 日或 50 日均線附近、隔天站回去時進場",
    "纏論背馳(簡化)": "等股價破前低但動能沒跟著破（底背馳），再站回 20 日均線時進場",
    "MACD+KDJ 二次確認": "等 KDJ 從超賣區翻上、MACD 也金叉，兩個都確認才進場",
    "均值回歸(布林+RSI)": "等股價急跌到布林通道下緣、RSI 超賣時買，彈回 20 日均線就賣",
}


def pattern_label(prof):
    if not prof:
        return "資料不足"
    above, atrp, ac = prof["pct_above_ma200"], prof["atr_pct"], prof["autocorr"]
    if above >= 0.7:
        return "趨勢慢慢漲型" if atrp < 0.03 else "趨勢猛衝型（漲多也震得兇）"
    if above < 0.4:
        return "弱勢型（多數時間在 200 日線下）"
    return "高波動震盪型" if atrp >= 0.03 else "區間震盪型"


def _zone_word(p):
    if p is None or not np.isfinite(p):
        return "—"
    return "低檔" if p < 0.33 else ("中段" if p < 0.66 else "高檔")


def plain_story(ticker, res, ep, wz, st):
    """給一般人看的四句話：什麼股性、用什麼策略、通常在哪進出、大戶在哪買賣"""
    prof = res["profile"]
    out = {}
    out["pattern"] = pattern_label(prof)
    out["pattern_why"] = (f"過去 3 年有 {prof['pct_above_ma200']*100:.0f}% 的時間站在 200 日均線上，"
                          f"每天平均波動 {prof['atr_pct']*100:.1f}%") if prof else ""
    best = res["best"]
    if best:
        m = res["matrix"].set_index("strategy").loc[best]
        out["strategy"] = best
        out["strategy_how"] = STRAT_HOW[best]
        out["strategy_record"] = (f"過去 {int(m['all_trades'])} 次，贏 {m['all_win']*100:.0f}%，"
                                  f"平均每次 {m['all_avg']*100:+.1f}%")
    else:
        out["strategy"] = "先觀察"
        out["strategy_how"] = "五套策略在這支股票上都不夠穩，先不要硬做"
        out["strategy_record"] = ""
    if ep:
        out["timing"] = (f"通常在股價位於 52 週區間的{_zone_word(ep['pos52_med'])}（{ep['pos52_med']*100:.0f}%）、"
                         f"離 50 日線 {ep['vs_ma50_med']*100:+.0f}% 時進場，大約抱 {ep['hold_med']:.0f} 個交易日")
    else:
        out["timing"] = ""
    if wz and np.isfinite(wz["buy_pos52"]):
        out["whale"] = (f"大戶加碼時股價多在{_zone_word(wz['buy_pos52'])}（{wz['buy_pos52']*100:.0f}%），"
                        f"減碼時多在{_zone_word(wz['sell_pos52'])}（{wz['sell_pos52']*100:.0f}%）")
    else:
        out["whale"] = ""
    out["now"] = f"{st['status']}：{st['detail']}"
    return out
