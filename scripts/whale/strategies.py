"""
五套策略 + 回測引擎 + 每支股票找最適合的策略
全部只做多；訊號在收盤出現 → 隔天開盤成交；盤中跌破停損 → 停損價出場
"""
import numpy as np
import pandas as pd

COST = 0.001  # 來回手續費+滑價 0.1%


# ---------------------------------------------------------------- 指標
def add_indicators(df):
    d = df.copy()
    c, h, l = d["Close"], d["High"], d["Low"]
    for n in (20, 50, 60, 150, 200):
        d[f"MA{n}"] = c.rolling(n).mean()
    d["VOL50"] = d["Volume"].rolling(50).mean()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    d["ATR10"] = tr.rolling(10).mean()
    d["ATR14"] = tr.rolling(14).mean()
    d["ATR50"] = tr.rolling(50).mean()
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    d["DIF"] = ema12 - ema26
    d["DEA"] = d["DIF"].ewm(span=9, adjust=False).mean()
    d["HIST"] = d["DIF"] - d["DEA"]
    low9, high9 = l.rolling(9).min(), h.rolling(9).max()
    rsv = (c - low9) / (high9 - low9).replace(0, np.nan) * 100
    d["K"] = rsv.ewm(alpha=1 / 3, adjust=False).mean()
    d["D"] = d["K"].ewm(alpha=1 / 3, adjust=False).mean()
    d["J"] = 3 * d["K"] - 2 * d["D"]
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["RSI"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    sd = c.rolling(20).std()
    d["BB_L"] = d["MA20"] - 2 * sd
    d["HH20"] = h.rolling(20).max().shift(1)
    d["HH252"] = h.rolling(252).max()
    d["LL252"] = l.rolling(252).min()
    return d


# ---------------------------------------------------------------- 各策略訊號
# 每個策略回傳 (entry: bool Series, exit: bool Series, stop: float Series = 進場當下的停損價)

def strat_vcp(d):
    """VCP 趨勢突破：Trend Template + 波動收縮 + 帶量突破 20 日高"""
    tt = ((d["Close"] > d["MA50"]) & (d["MA50"] > d["MA150"]) & (d["MA150"] > d["MA200"]) &
          (d["MA200"] > d["MA200"].shift(20)) & (d["Close"] >= d["HH252"] * 0.75) &
          (d["Close"] >= d["LL252"] * 1.25))
    contract = (d["ATR10"] / d["ATR50"]).rolling(10).min() < 0.75
    breakout = (d["Close"] > d["HH20"]) & (d["Volume"] > 1.4 * d["VOL50"])
    entry = tt & contract & breakout
    exit_ = d["Close"] < d["MA50"]
    stop = np.maximum(d["Close"] * 0.92, d["Close"] - 2 * d["ATR14"])
    return entry, exit_, stop


def strat_pullback(d):
    """均線多頭回踩反彈：多頭排列，回踩 20/50MA 後收盤站回前一天高點"""
    bull = (d["MA20"] > d["MA50"]) & (d["MA50"] > d["MA150"]) & (d["Close"] > d["MA50"])
    touch = ((d["Low"] <= d["MA20"] * 1.01) | (d["Low"] <= d["MA50"] * 1.01))
    touched = touch.rolling(3).max().astype(bool)
    rebound = (d["Close"] > d["High"].shift(1)) & (d["Close"] > d["Open"])
    entry = bull & touched & rebound
    exit_ = d["Close"] < d["MA50"] * 0.98
    stop = np.minimum(d["Low"].rolling(3).min(), d["MA50"]) * 0.98
    return entry, exit_, stop


def _pivots(d, k=5):
    """確認型轉折點：k 根K棒後才確認，避免偷看未來"""
    lo, hi = d["Low"], d["High"]
    is_lo = lo == lo.rolling(2 * k + 1, center=True).min()
    is_hi = hi == hi.rolling(2 * k + 1, center=True).max()
    # 第 i 根的轉折點要到 i+k 才知道
    return is_lo.shift(k).fillna(False).astype(bool), is_hi.shift(k).fillna(False).astype(bool)


def strat_chan(d, k=5, wait=15):
    """纏論簡化版：底背馳（價格破前低、MACD 綠柱/DIF 不破）確認後，收盤站上 MA20 進場；頂背馳或跌破背馳低點出場"""
    n = len(d)
    lo_conf, hi_conf = _pivots(d, k)
    low, high, dif = d["Low"].to_numpy(), d["High"].to_numpy(), d["DIF"].to_numpy()
    close, ma20 = d["Close"].to_numpy(), d["MA20"].to_numpy()
    entry = np.zeros(n, bool); exit_ = np.zeros(n, bool); stop = np.full(n, np.nan)
    last_lo = None; last_hi = None; armed_until = -1; armed_stop = np.nan
    for i in range(n):
        if lo_conf.iat[i]:
            j = i - k
            if last_lo is not None and low[j] < low[last_lo] and dif[j] > dif[last_lo]:
                armed_until = i + wait; armed_stop = low[j]
            last_lo = j
        if hi_conf.iat[i]:
            j = i - k
            if last_hi is not None and high[j] > high[last_hi] and dif[j] < dif[last_hi]:
                exit_[i] = True
            last_hi = j
        if i <= armed_until and close[i] > ma20[i] and close[i] > armed_stop:
            entry[i] = True; stop[i] = armed_stop * 0.99; armed_until = -1
    idx = d.index
    # 底背馳進場時股價本來就在 60MA 下，所以要先站上過 60MA，之後再跌破才算出場
    was_above = (d["Close"] > d["MA60"]).astype(int).rolling(10).max().fillna(0).astype(bool)
    exit_s = pd.Series(exit_, idx) | (was_above & (d["Close"] < d["MA60"] * 0.97))
    return pd.Series(entry, idx), exit_s, pd.Series(stop, idx)


def strat_macd_kdj(d):
    """MACD + KDJ 二次確認：3 天內 KDJ 的 J 從 20 以下翻上，且 MACD 金叉；MACD 死叉出場"""
    golden = (d["DIF"] > d["DEA"]) & (d["DIF"].shift() <= d["DEA"].shift())
    j_up = (d["J"].shift(1) < 20) & (d["J"] > d["J"].shift(1))
    j_recent = j_up.rolling(4).max().astype(bool)
    entry = golden & j_recent & (d["Close"] > d["MA200"] * 0.9)
    exit_ = (d["DIF"] < d["DEA"]) & (d["DIF"].shift() >= d["DEA"].shift())
    stop = d["Close"] - 2.5 * d["ATR14"]
    return entry, exit_, stop


def strat_meanrev(d):
    """均值回歸：長期趨勢沒壞（站在 200MA 之上）時，跌破布林下緣且 RSI<35 → 買；回到 20MA 賣"""
    entry = (d["Close"] < d["BB_L"]) & (d["RSI"] < 35) & (d["Close"] > d["MA200"])
    if "MKT_OK" in d:                      # 大盤濾網：SPY 在 200 日線之下就不做
        entry = entry & d["MKT_OK"]
    exit_ = d["Close"] > d["MA20"]
    stop = d["Close"] - 3 * d["ATR14"]
    return entry, exit_, stop


STRATEGIES = {
    "VCP 趨勢突破": strat_vcp,
    "均線多頭回踩": strat_pullback,
    "纏論背馳(簡化)": strat_chan,
    "MACD+KDJ 二次確認": strat_macd_kdj,
    "均值回歸(布林+RSI)": strat_meanrev,
}


# ---------------------------------------------------------------- 回測
def backtest(d, entry, exit_, stop, max_hold=120):
    o, h, l, c = (d[x].to_numpy() for x in ("Open", "High", "Low", "Close"))
    ent, ex, st = entry.to_numpy(), exit_.to_numpy(), stop.to_numpy()
    idx = d.index
    trades = []
    pos = None
    n = len(d)
    for i in range(1, n):
        if pos is None:
            if ent[i - 1] and np.isfinite(st[i - 1]):
                px = o[i]
                if st[i - 1] >= px:      # 跳空跌破停損，放棄
                    continue
                pos = {"entry_date": idx[i], "entry": px, "stop": st[i - 1], "i": i, "sig_date": idx[i - 1]}
        if pos is not None:
            out_px = None; reason = None
            if l[i] <= pos["stop"]:
                out_px = min(o[i], pos["stop"]); reason = "停損"
            elif i > pos["i"] and ex[i - 1]:
                out_px = o[i]; reason = "出場訊號"
            elif i - pos["i"] >= max_hold:
                out_px = c[i]; reason = "持有到期"
            if out_px is not None:
                trades.append({**{k: pos[k] for k in ("sig_date", "entry_date", "entry", "stop")},
                               "exit_date": idx[i], "exit": out_px, "reason": reason,
                               "ret": out_px / pos["entry"] - 1 - COST, "bars": i - pos["i"]})
                pos = None
    open_pos = None
    if pos is not None:
        open_pos = {**pos, "last": c[-1], "unreal": c[-1] / pos["entry"] - 1}
    return pd.DataFrame(trades), open_pos


def stats(tr):
    if tr is None or len(tr) == 0:
        return {"trades": 0, "win": np.nan, "avg": np.nan, "pf": np.nan, "total": 0.0, "mdd": np.nan, "exp_score": -np.inf}
    r = tr["ret"]
    gains, losses = r[r > 0].sum(), -r[r < 0].sum()
    eq = (1 + r).cumprod()
    mdd = (eq / eq.cummax() - 1).min()
    pf = gains / losses if losses > 0 else np.inf
    n = len(r)
    # 評分：平均報酬 × 筆數平方根（避免只有 1~2 筆運氣好的策略勝出）
    exp_score = r.mean() * np.sqrt(n) if n >= 1 else -np.inf
    return {"trades": n, "win": (r > 0).mean(), "avg": r.mean(), "pf": pf,
            "total": eq.iat[-1] - 1, "mdd": mdd, "exp_score": exp_score}


def profile(d):
    """股性描述：趨勢型 / 震盪型 / 高波動"""
    x = d.dropna(subset=["MA200"]).tail(756)
    if len(x) < 60:
        return {}
    above = (x["Close"] > x["MA200"]).mean()
    r = x["Close"].pct_change().dropna()
    ac = r.autocorr(1)
    atrp = (x["ATR14"] / x["Close"]).mean()
    tags = []
    if above > 0.7:
        tags.append("長期趨勢向上")
    elif above < 0.4:
        tags.append("長期偏弱")
    else:
        tags.append("區間震盪")
    if ac < -0.05:
        tags.append("短線易反轉")
    elif ac > 0.05:
        tags.append("短線有慣性")
    tags.append("高波動" if atrp > 0.035 else ("低波動" if atrp < 0.018 else "中波動"))
    return {"pct_above_ma200": above, "autocorr": ac, "atr_pct": atrp, "tags": "、".join(tags)}


def market_filter(spy):
    """SPY 收盤在 200 日線之上 = True（大盤不是空頭）"""
    c = spy["Close"]
    ma = c.rolling(200, min_periods=60).mean()
    return (c > ma).where(ma.notna())          # 還算不出 200 日線的日子＝未知，不擋


def evaluate_stock(df, oos_months=12, min_trades=4, market=None):
    """所有策略回測 → 用樣本內(最近12個月以前)選最佳 → 最近12個月驗證
    market：SPY 的價格，有給就啟用大盤濾網"""
    d = add_indicators(df).dropna(subset=["MA200"])
    if market is not None:
        ok = market_filter(market).dropna().reindex(d.index, method="ffill")
        d["MKT_OK"] = ok.fillna(True).astype(bool)
    if len(d) < 300:
        return None
    split = d.index[-1] - pd.DateOffset(months=oos_months)
    rows, all_trades, sigs = [], {}, {}
    for name, fn in STRATEGIES.items():
        e, x, s = fn(d)
        e, x = e.fillna(False).astype(bool), x.fillna(False).astype(bool)
        tr, open_pos = backtest(d, e, x, s)
        tr_in = tr[tr["entry_date"] < split] if len(tr) else tr
        tr_out = tr[tr["entry_date"] >= split] if len(tr) else tr
        si, so, sa = stats(tr_in), stats(tr_out), stats(tr)
        rows.append({"strategy": name,
                     **{f"in_{k}": v for k, v in si.items()},
                     **{f"oos_{k}": v for k, v in so.items()},
                     **{f"all_{k}": v for k, v in sa.items()}})
        all_trades[name] = tr
        sigs[name] = (e, x, s, open_pos)
    m = pd.DataFrame(rows)
    ok = m[(m["in_trades"] >= min_trades) & (m["in_pf"] > 1.2) & (m["in_avg"] > 0)]
    if ok.empty:
        best = None
    else:
        best = ok.sort_values("in_exp_score", ascending=False).iloc[0]["strategy"]
    return {"d": d, "matrix": m, "best": best, "trades": all_trades, "sigs": sigs,
            "split": split, "profile": profile(d)}


def current_status(res, strat=None):
    """策略（預設最佳）現在的狀態：持有中 / 剛出現進場訊號 / 等待中，並給關鍵價位"""
    best = strat or res["best"]
    if best is None:
        return {"status": "沒有適合的策略", "detail": "回測下五套策略都不夠穩，先放觀察名單"}
    d = res["d"]
    e, x, s, open_pos = res["sigs"][best]
    last = d.iloc[-1]
    date = d.index[-1].strftime("%Y-%m-%d")
    if open_pos is not None:
        return {"status": "持有中（依規則）",
                "detail": f"{open_pos['entry_date']:%Y-%m-%d} 以 {open_pos['entry']:.2f} 進場，停損 {open_pos['stop']:.2f}，"
                          f"目前 {open_pos['last']:.2f}（{open_pos['unreal']*100:+.1f}%）",
                "entry_ref": open_pos["entry"], "stop_ref": open_pos["stop"]}
    if bool(e.iloc[-1]):
        return {"status": "今天出現進場訊號",
                "detail": f"{date} 收盤 {last['Close']:.2f} 觸發，規則是隔天開盤進場，停損參考 {s.iloc[-1]:.2f}",
                "entry_ref": last["Close"], "stop_ref": s.iloc[-1]}
    hint = {
        "VCP 趨勢突破": f"等帶量突破 20 日高 {last['HH20']:.2f}（量 > 50日均量 1.4 倍）",
        "均線多頭回踩": f"等回踩 20MA {last['MA20']:.2f} / 50MA {last['MA50']:.2f} 後收盤站回前一天高點",
        "纏論背馳(簡化)": "等出現新的底背馳，再收盤站上 20MA",
        "MACD+KDJ 二次確認": f"等 KDJ 的 J 從 20 以下翻上 + MACD 金叉（目前 J={last['J']:.0f}）",
        "均值回歸(布林+RSI)": (f"暫停：股價 {last['Close']:.2f} 在 200 日線 {last['MA200']:.2f} 之下，這套策略只在長期趨勢向上時才做"
                           if last["Close"] <= last["MA200"] else
                           "暫停：大盤（SPY）在 200 日線之下，這套策略在空頭時容易失靈"
                           if ("MKT_OK" in d and not bool(last["MKT_OK"])) else
                           f"等跌破布林下緣 {last['BB_L']:.2f} 且 RSI<35（目前 RSI={last['RSI']:.0f}）"),
    }[best]
    return {"status": "等待中", "detail": hint}


# ---------------------------------------------------------------- 今天的雷達
def _chan_armed(d, k=5, wait=15):
    """最近是否剛出現底背馳、還在等站上 20MA（回傳背馳低點或 None）"""
    lo_conf, _ = _pivots(d, k)
    low, dif = d["Low"].to_numpy(), d["DIF"].to_numpy()
    idx = np.where(lo_conf.to_numpy())[0]
    if len(idx) < 2:
        return None
    i2, i1 = idx[-1], idx[-2]
    j2, j1 = i2 - k, i1 - k
    n = len(d)
    if low[j2] < low[j1] and dif[j2] > dif[j1] and n - 1 - i2 <= wait:
        after = d.iloc[i2:]
        if not ((after["Close"] > after["MA20"]) & (after["Close"] > low[j2])).any():
            return float(low[j2])
    return None


def mean_rev_low_zone(res):
    """均值回歸：用過去每次訊號後的真正低點，換算成今天的低點參考區"""
    d = res["d"]
    tr = res["trades"].get("均值回歸(布林+RSI)")
    if tr is None or len(tr) < 3:
        return None
    deps = []
    for _, x in tr.iterrows():
        w = d.loc[x["sig_date"]:x["exit_date"]]
        s = d.loc[x["sig_date"]]
        deps.append(w["Low"].min() / s["MA20"] - 1)
    deps = np.array(deps)
    ma20 = d["MA20"].iloc[-1]
    return {"mid": ma20 * (1 + np.median(deps)), "lo": ma20 * (1 + deps.min()),
            "hi": ma20 * (1 + deps.max()), "n": len(deps)}


def radar(res, strat=None):
    """回傳 (分組, 一句話理由, 關鍵價位)。分組：進場 / 觀察 / 持有 / 暫停 / 等待"""
    strat = strat or res["best"]
    if strat is None:
        return "暫停", "沒有夠穩的策略", ""
    d = res["d"]
    last = d.iloc[-1]
    e, x, s, open_pos = res["sigs"][strat]
    c = last["Close"]
    if open_pos is not None:
        return ("持有", f"{open_pos['entry_date']:%m/%d} 依規則進場 {open_pos['entry']:.2f}，目前 {pct_s(open_pos['unreal'])}",
                f"停損 {open_pos['stop']:.2f}")
    if bool(e.iloc[-1]) or bool(e.iloc[-2]):
        when = "今天" if bool(e.iloc[-1]) else "昨天"
        stop = s.iloc[-1] if bool(e.iloc[-1]) else s.iloc[-2]
        return "進場", f"{when}出現進場訊號（規則是隔天開盤進場）", f"停損參考 {stop:.2f}"

    if strat == "均值回歸(布林+RSI)":
        if c <= last["MA200"]:
            return "暫停", "股價在 200 日線之下", f"200 日線 {last['MA200']:.2f}"
        if "MKT_OK" in d and not bool(last["MKT_OK"]):
            return "暫停", "大盤 SPY 在 200 日線之下", ""
        if last["BB_L"] <= last["MA200"]:
            return "暫停", "布林下緣已低於 200 日線，跌到下緣時趨勢已破", f"200 日線 {last['MA200']:.2f}"
        gap = c / last["BB_L"] - 1
        z = mean_rev_low_zone(res)
        zone = f"；過去低點換算今天約 {z['lo']:.0f}～{z['hi']:.0f}" if z else ""
        if gap < 0.04 or last["RSI"] < 42:
            return "觀察", f"離布林下緣只剩 {gap*100:.1f}%，RSI {last['RSI']:.0f}", f"觸發價 < {last['BB_L']:.2f}{zone}"
        return "等待", f"離布林下緣還有 {gap*100:.1f}%", f"觸發價 < {last['BB_L']:.2f}{zone}"

    if strat == "均線多頭回踩":
        bull = last["MA20"] > last["MA50"] > last["MA150"] and c > last["MA50"]
        if not bull:
            return "等待", "均線還沒多頭排列", ""
        g20, g50 = c / last["MA20"] - 1, c / last["MA50"] - 1
        if min(abs(g20), abs(g50)) < 0.03 or last["Low"] <= last["MA20"] * 1.01:
            return "觀察", f"多頭排列，股價離 20 日線 {g20*100:+.1f}%、50 日線 {g50*100:+.1f}%", \
                   f"等收盤站上前一天高點 {last['High']:.2f}"
        return "等待", f"多頭排列，還沒拉回（離 20 日線 {g20*100:+.1f}%）", f"20 日線 {last['MA20']:.2f}"

    if strat == "VCP 趨勢突破":
        tt = (c > last["MA50"] > last["MA150"] > last["MA200"]) and c >= last["HH252"] * 0.75
        contract = (d["ATR10"] / d["ATR50"]).tail(10).min() < 0.75
        gap = last["HH20"] / c - 1
        if tt and contract and gap < 0.05:
            return "觀察", f"趨勢樣板通過、波動收縮，離突破點只剩 {gap*100:.1f}%", f"突破價 {last['HH20']:.2f}（要帶量）"
        return "等待", "趨勢樣板或收縮還沒到位", ""

    if strat == "纏論背馳(簡化)":
        lo = _chan_armed(d)
        if lo is not None:
            return "觀察", "剛出現底背馳，等收盤站上 20 日線", f"20 日線 {last['MA20']:.2f}；背馳低點 {lo:.2f}"
        return "等待", "還沒出現新的底背馳", ""

    if strat == "MACD+KDJ 二次確認":
        if last["J"] < 20:
            return "觀察", f"KDJ 的 J = {last['J']:.0f}，進入超賣區", "等 J 翻上 + MACD 金叉"
        if (last["DEA"] - last["DIF"]) / max(abs(last["DEA"]), 1e-9) < 0.1 and last["DIF"] < last["DEA"]:
            return "觀察", f"MACD 快要金叉（J = {last['J']:.0f}）", "等 MACD 金叉，且 3 天內 J 從 20 以下翻上"
        return "等待", f"J = {last['J']:.0f}，還沒到超賣區", ""
    return "等待", "", ""


def pct_s(x):
    return f"{x*100:+.1f}%"


def radar_all(res, include_others=True):
    """最佳策略 + 其他在這支股票上過去也賺錢的策略（至少 4 次、平均為正、勝率過半）"""
    out = []
    m = res["matrix"].set_index("strategy")
    names = [res["best"]] if res["best"] else []
    if include_others:
        for s_name, r in m.iterrows():
            if s_name != res["best"] and r["all_trades"] >= 4 and r["all_avg"] > 0 and r["all_win"] >= 0.5:
                names.append(s_name)
    if not names:
        return [("暫停", None, "沒有夠穩的策略", "", "")]
    for s_name in names:
        g, why, lv = radar(res, s_name)
        r = m.loc[s_name]
        rec = f"過去 {int(r['all_trades'])} 次、贏 {r['all_win']*100:.0f}%、平均 {r['all_avg']*100:+.1f}%"
        out.append((g, s_name, why, lv, rec))
    return out
