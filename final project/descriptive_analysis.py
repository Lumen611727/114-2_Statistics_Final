"""
Descriptive analysis(描述統計):把 32 種「Elo + 因素」組合的【準確率】與【ROI】,
以及原始資料 / 特徵 / 市場賠率的 EDA,全部畫成圖,給報告的描述統計章節用。

重用 elo_vs_factors.py 的所有計算(Elo、特徵、賠率載入、模型),
本檔只新增「逐折 / 逐年 / 逐注」的拆解與各種 EDA 圖。

產出(全部存到同一個資料夾 reports/descriptive/):
  === 結果類(32 組合)===
  fig1_accuracy_scatter.png  每個組合的『5 折準確率』mean(x) vs std(y),純 Elo 標紅
  fig2_roi_scatter.png       每個組合的『各年份 ROI』mean(x) vs std(y),x=0 為損益平衡
  fig3_distributions.png     32 個組合的準確率 / ROI 分布(箱型圖 + 散點)
  fig4_drop_top3.png         每組各自抽掉獲利最高 3 注前後的 ROI 對照(敏感度分析)
  === A. 特徵與目標 EDA ===
  fig5_feature_corr.png      6 特徵 + outcome 的相關係數熱圖(看 val~elo 共線、因素與結果不相關)
  fig6_feature_by_outcome.png 各特徵依『主隊不敗 / 敗』分組的箱型圖(只有 elo 分得開)
  fig7_elo_calibration.png   elo_diff 分箱 vs 實際主隊不敗率(Elo 單調有效)
  === B. 原始資料總覽(49k 場)===
  fig8_matches_over_time.png 各年代國際賽場次
  fig9_home_advantage.png    非中立場主隊勝率隨年代(主場優勢)
  fig10_goals_hist.png       主 / 客 / 總進球數分布(近似 Poisson)
  fig11_tournament_mix.png   賽事類型佔比
  === C. 市場 / 賠率 ===
  fig12_bookmaker_margin.png 莊家抽水(overround)分布
  fig13_implied_calibration.png 市場隱含主勝機率 分箱 vs 實際主勝率(市場校準良好)
  fig14_implied_vs_elo.png   elo_diff vs 市場隱含主勝機率(市場已內含 Elo 資訊)
  === D. 身價共線性 ===
  fig15_value_vs_elo.png     各隊身價 vs Elo 散點(val≈elo)
  fig16_value_by_year.png    各屆身價分布箱型圖
  === 文字 ===
  descriptive_summary.txt    文字摘要
  descriptive_table.csv      32 列明細

執行(專案根目錄):  python descriptive_analysis.py
依賴:matplotlib 之外,與 elo_vs_factors.py 相同(pandas/numpy/xgboost/sklearn/scipy)。
"""
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # 不開視窗,直接存檔
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

import elo_vs_factors as ev      # 重用既有計算邏輯(import 不會觸發其 main())

# 中文字型(Windows 內建黑體),並讓負號正常顯示
plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

WC_YEARS = ev.WC_YEARS

# 所有輸出(圖、摘要、表)統一收進這一個資料夾
OUT_DIR = "reports/descriptive"

# 特徵 -> 中文短標(畫圖用)
FEAT_LABEL = {
    "elo_diff": "elo 差", "rest_days_diff": "休息天數差", "distance_adv_diff": "距離優勢差",
    "climate_adv_diff": "氣候適應差", "temp_penalty_diff": "氣溫懲罰差", "value_diff": "身價差",
}
FEAT_ORDER = list(FEAT_LABEL.keys())


# ============================================================
# 逐折 / 逐年 / 逐注 的拆解(結果類圖用)
# ============================================================
def accuracy_folds(feat, features):
    """LOTO-CV:回傳『每一屆當測試』的準確率清單(每個組合 -> 最多 5 個值)。"""
    accs = []
    for year in WC_YEARS:
        train = feat[feat["year"] != year]
        test = feat[feat["year"] == year]
        if len(train) == 0 or len(test) == 0:
            continue
        m = ev.new_model()
        m.fit(train[features], train["outcome"])
        accs.append(accuracy_score(test["outcome"], m.predict(test[features])))
    return np.array(accs, dtype=float)


def bet_profits(feat, features, odds):
    """回傳該組合在 LOTO 價值投注下『每一注』的損益陣列(每注本金 100)。"""
    log = []
    ev.roi_eval(feat, features, odds, strict=False, log=log)
    return np.array([x["損益"] for x in log], dtype=float)


def roi_from_profits(p):
    return p.sum() / (len(p) * 100) * 100 if len(p) else np.nan


def roi_drop_topk(p, k=3):
    if len(p) <= k:
        return np.nan
    idx = np.argsort(p)[::-1][:k]
    return roi_from_profits(np.delete(p, idx))


def roi_by_year(feat, features, odds):
    """LOTO 價值投注,但『逐年』回傳 ROI:{year: roi%}(只含當年有下注的年份)。"""
    import xgboost as xgb
    out = {}
    years_with_odds = sorted({yr for (yr, _) in odds} & set(WC_YEARS))
    for ty in years_with_odds:
        train = feat[feat["year"] != ty]
        test = feat[feat["year"] == ty]
        if len(train) == 0 or len(test) == 0:
            continue
        model = xgb.XGBClassifier(objective="multi:softprob", num_class=3,
                                  eval_metric="mlogloss", max_depth=3,
                                  n_estimators=50, random_state=42)
        model.fit(train[features], train["result3"])
        invest = ret = 0
        for _, row in test.iterrows():
            o = odds.get((ty, frozenset([row["home_team"], row["away_team"]])))
            if o is None:
                continue
            home_odds = o.get(row["home_team"]); away_odds = o.get(row["away_team"])
            if home_odds is None or away_odds is None:
                continue
            p_away, p_draw, p_home = model.predict_proba(
                pd.DataFrame([row[features]], columns=features))[0]
            side = bet_odds = None; won = False
            if o["draw"] is not None:
                nl_odds = 1 / (1 / home_odds + 1 / o["draw"])
                ev_nl = (p_home + p_draw) * nl_odds - 1
                ev_aw = p_away * away_odds - 1
                if ev_nl > 0.05 and ev_nl >= ev_aw:
                    side, bet_odds, won = "nl", nl_odds, row["result3"] in (1, 2)
                elif ev_aw > 0.05:
                    side, bet_odds, won = "aw", away_odds, row["result3"] == 0
            else:
                ev_h = p_home * home_odds - 1; ev_a = p_away * away_odds - 1
                if ev_h > 0.05 and ev_h >= ev_a:
                    side, bet_odds, won = "h", home_odds, row["result3"] == 2
                elif ev_a > 0.05:
                    side, bet_odds, won = "a", away_odds, row["result3"] == 0
            if side is None:
                continue
            invest += 100; ret += (100 * bet_odds if won else 0)
        if invest > 0:
            out[ty] = (ret - invest) / invest * 100
    return out


# ============================================================
# 主流程
# ============================================================
def main():
    print("載入資料、計算 Elo(約 49,000 場,需數秒)...")
    df = pd.read_csv("data/international_results/results.csv")
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["home_score", "away_score"]).sort_values("date").reset_index(drop=True)
    df = ev.compute_elo(df)
    sq_values, sq_year_means, sq_src = ev.load_squad_values()
    print("身價來源:", sq_src)
    feat = ev.build_features(df, sq_values, sq_year_means)
    odds, odds_src = ev.load_scraped_odds()
    print("賠率來源:", odds_src)

    extras = list(ev.EXTRA_FACTORS.keys())
    combos = []
    for r in range(len(extras) + 1):
        for c in itertools.combinations(extras, r):
            combos.append(["elo_diff"] + list(c))

    rows = []
    for features in combos:
        label = " + ".join(["elo"] + [ev.EXTRA_FACTORS[f] for f in features if f != "elo_diff"])
        a = accuracy_folds(feat, features)
        yr = roi_by_year(feat, features, odds)
        yvals = np.array(list(yr.values()), dtype=float)
        p = bet_profits(feat, features, odds)
        rows.append({
            "label": label,
            "is_pure_elo": features == ["elo_diff"],
            "acc_mean": a.mean() * 100, "acc_std": a.std(ddof=1) * 100,
            "roi_ymean": yvals.mean() if len(yvals) else np.nan,
            "roi_ystd": yvals.std(ddof=1) if len(yvals) > 1 else np.nan,
            "n_bets": len(p),
            "roi_full": roi_from_profits(p),
            "roi_trim3": roi_drop_topk(p, 3),
        })
    res = pd.DataFrame(rows)
    pure = res[res["is_pure_elo"]].iloc[0]

    # ===== 結果類圖(fig1~4)=====
    make_result_figures(res, pure)

    # ===== EDA 圖(fig5~16)=====
    make_extra_eda(df, feat, odds, sq_values)

    # ===== 文字對照表 =====
    write_summary(res, pure, odds_src)


def make_result_figures(res, pure):
    others = res[~res["is_pure_elo"]]

    # 圖1:準確率 scatter
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(others["acc_mean"], others["acc_std"], s=45, c="#4C72B0",
               alpha=0.75, edgecolors="white", label="Elo + 因素組合 (31)")
    ax.scatter([pure["acc_mean"]], [pure["acc_std"]], s=260, marker="*",
               c="#D62728", edgecolors="black", zorder=5, label="純 Elo")
    ax.axvline(pure["acc_mean"], ls="--", c="#D62728", alpha=0.4)
    ax.set_xlabel("平均準確率 mean(5 折 LOTO-CV)  %")
    ax.set_ylabel("準確率標準差 std(跨 5 折)  %")
    ax.set_title("圖1  各組合準確率的 mean vs std\n純 Elo 在最右(mean 最高)、std 不高 → 加因素未能往右推")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); _save(fig, "fig1_accuracy_scatter.png")

    # 圖2:ROI scatter
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(others["roi_ymean"], others["roi_ystd"], s=45, c="#55A868",
               alpha=0.75, edgecolors="white", label="Elo + 因素組合 (31)")
    ax.scatter([pure["roi_ymean"]], [pure["roi_ystd"]], s=260, marker="*",
               c="#D62728", edgecolors="black", zorder=5, label="純 Elo")
    ax.axvline(0, ls="--", c="gray", label="損益平衡 (ROI=0)")
    ax.set_xlabel("平均 ROI mean(各年份等權平均)  %")
    ax.set_ylabel("ROI 標準差 std(跨年份)  %")
    ax.set_title("圖2  各組合 ROI 的 mean vs std\nstd 遠大於 mean、跨過 0 線 → 正 ROI 在高變異下不可靠")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); _save(fig, "fig2_roi_scatter.png")

    # 圖3:分布
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    _box(axes[0], res["acc_mean"].values, pure["acc_mean"],
         "準確率(各組合 5 折平均) %", "圖3a  32 組合準確率分布(很窄)")
    _box(axes[1], res["roi_full"].values, pure["roi_full"],
         "ROI(各組合全部下注) %", "圖3b  32 組合 ROI 分布")
    axes[1].axhline(0, ls="--", c="gray", alpha=0.6)
    fig.tight_layout(); _save(fig, "fig3_distributions.png")

    # 圖4:抽掉最賺 3 注
    full = res["roi_full"].dropna(); trim = res["roi_trim3"].dropna()
    fm, fs = full.mean(), full.std(ddof=1)
    tm, ts = trim.mean(), trim.std(ddof=1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    ax = axes[0]
    bars = ax.bar(["抽掉前\n(全部下注)", "各組抽掉\n最賺 3 注後"], [fm, tm],
                  yerr=[fs, ts], capsize=8, color=["#4C72B0", "#C44E52"], alpha=0.85)
    ax.axhline(0, ls="--", c="gray")
    for b, v in zip(bars, [fm, tm]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:+.2f}%",
                ha="center", va="bottom" if v >= 0 else "top", fontweight="bold")
    ax.set_ylabel("32 組合的平均 ROI %  (誤差棒 = std)")
    ax.set_title("圖4a  抽掉前 vs 抽掉後(32 組整體 mean±std)")
    ax = axes[1]
    ax.scatter(res["roi_full"], res["roi_trim3"], s=45, c="#4C72B0",
               alpha=0.75, edgecolors="white", label="各組合 (32)")
    ax.scatter([pure["roi_full"]], [pure["roi_trim3"]], s=260, marker="*",
               c="#D62728", edgecolors="black", zorder=5, label="純 Elo")
    lo = min(res["roi_full"].min(), res["roi_trim3"].min()) - 2
    hi = max(res["roi_full"].max(), res["roi_trim3"].max()) + 2
    ax.plot([lo, hi], [lo, hi], ls=":", c="gray", label="y = x(沒變化)")
    ax.axhline(0, ls="--", c="#C44E52", alpha=0.6, label="抽掉後 ROI=0")
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("抽掉前 ROI %"); ax.set_ylabel("各組抽掉最賺 3 注後 ROI %")
    ax.set_title("圖4b  逐組配對:幾乎全部落到對角線下方、多數跌破 0")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); _save(fig, "fig4_drop_top3.png")


# ============================================================
# EDA 圖(fig5~16)
# ============================================================
def _odds_join(feat, odds):
    """把世界盃每場比賽接上對應賠率,回傳含隱含機率 / 抽水 / 實際結果的 DataFrame。"""
    recs = []
    for _, row in feat.iterrows():
        o = odds.get((row["year"], frozenset([row["home_team"], row["away_team"]])))
        if o is None:
            continue
        h = o.get(row["home_team"]); a = o.get(row["away_team"]); d = o.get("draw")
        if h is None or a is None or d is None:
            continue
        ih, idr, ia = 1 / h, 1 / d, 1 / a
        s = ih + idr + ia
        recs.append({"year": row["year"], "elo_diff": row["elo_diff"], "result3": row["result3"],
                     "margin": s - 1, "p_home": ih / s, "p_draw": idr / s, "p_away": ia / s})
    return pd.DataFrame(recs)


def make_extra_eda(df, feat, odds, sq_values):
    # ---------- A1 (fig5):特徵相關係數熱圖 ----------
    cols = FEAT_ORDER + ["outcome"]
    labels = [FEAT_LABEL[c] for c in FEAT_ORDER] + ["主隊不敗"]
    corr = feat[cols].corr().values
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center",
                    color="white" if abs(corr[i, j]) > 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("圖5  特徵相關係數熱圖\n身價差與 elo 差高度相關(共線);各因素與『主隊不敗』幾乎不相關")
    fig.tight_layout(); _save(fig, "fig5_feature_corr.png")

    # ---------- A2 (fig6):各特徵依結果分組箱型圖 ----------
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, f in zip(axes.ravel(), FEAT_ORDER):
        lose = feat[feat["outcome"] == 0][f]; nl = feat[feat["outcome"] == 1][f]
        bp = ax.boxplot([lose, nl], labels=["主隊敗", "主隊不敗"], widths=0.6,
                        patch_artist=True, showmeans=True)
        for patch, c in zip(bp["boxes"], ["#C44E52", "#4C72B0"]):
            patch.set_facecolor(c); patch.set_alpha(0.6)
        ax.set_title(FEAT_LABEL[f]); ax.grid(alpha=0.3, axis="y")
    fig.suptitle("圖6  各特徵依『主隊不敗 / 敗』分組:只有 elo 差兩組明顯分開,其餘四因素幾乎重疊",
                 fontsize=12)
    fig.tight_layout(); _save(fig, "fig6_feature_by_outcome.png")

    # ---------- A3 (fig7):elo_diff 分箱 vs 實際不敗率 ----------
    feat2 = feat.copy()
    feat2["bin"] = pd.qcut(feat2["elo_diff"], 8, duplicates="drop")
    g = feat2.groupby("bin", observed=True).agg(
        x=("elo_diff", "mean"), rate=("outcome", "mean"), n=("outcome", "size")).reset_index()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(g["x"], g["rate"] * 100, "o-", c="#4C72B0", ms=8)
    for _, r in g.iterrows():
        ax.annotate(f"n={int(r['n'])}", (r["x"], r["rate"] * 100),
                    textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax.axhline(50, ls="--", c="gray", alpha=0.6)
    ax.set_xlabel("該分箱的平均 elo 差(賽前主−客)")
    ax.set_ylabel("實際『主隊不敗』比率 %")
    ax.set_title("圖7  elo 差分箱 vs 實際主隊不敗率\nElo 差越大、不敗率單調上升 → Elo 單獨就是強預測子")
    ax.grid(alpha=0.3)
    fig.tight_layout(); _save(fig, "fig7_elo_calibration.png")

    # ---------- B1 (fig8):各年代場次 ----------
    yr = df["date"].dt.year
    dec = (yr // 10 * 10)
    dc = dec.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar([f"{int(d)}s" for d in dc.index], dc.values, color="#4C72B0", alpha=0.85)
    ax.set_ylabel("場次"); ax.set_xlabel("年代")
    ax.set_title(f"圖8  國際賽場次的時間分布(共 {len(df):,} 場,1872 年至今)")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); _save(fig, "fig8_matches_over_time.png")

    # ---------- B2 (fig9):主場優勢隨年代 ----------
    nn = df[~df["neutral"].astype(bool)].copy()
    nn["dec"] = nn["date"].dt.year // 10 * 10
    nn["home_win"] = (nn["home_score"] > nn["away_score"]).astype(float)
    nn["draw"] = (nn["home_score"] == nn["away_score"]).astype(float)
    hg = nn.groupby("dec").agg(win=("home_win", "mean"), draw=("draw", "mean"),
                               n=("home_win", "size")).reset_index()
    hg = hg[hg["n"] >= 30]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(hg["dec"], hg["win"] * 100, "o-", c="#4C72B0", label="主隊勝率")
    ax.plot(hg["dec"], (hg["win"] + hg["draw"]) * 100, "s--", c="#55A868", label="主隊不敗率")
    ax.axhline(50, ls=":", c="gray", alpha=0.6)
    ax.set_xlabel("年代"); ax.set_ylabel("比率 %")
    ax.set_title("圖9  主場優勢:非中立場主隊勝率 / 不敗率隨年代\n長期穩定高於 50% → Elo 設 HOME_ADVANTAGE=100 有實證依據")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); _save(fig, "fig9_home_advantage.png")

    # ---------- B3 (fig10):進球數分布 ----------
    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.arange(0, 11) - 0.5
    ax.hist([df["home_score"].clip(0, 10), df["away_score"].clip(0, 10)], bins=bins,
            label=["主隊進球", "客隊進球"], color=["#4C72B0", "#C44E52"], alpha=0.8)
    ax.set_xticks(range(0, 11)); ax.set_xlabel("單場進球數(封頂 10)"); ax.set_ylabel("場次")
    ax.set_title("圖10  主 / 客隊單場進球數分布(右偏、近似 Poisson;主隊整體略高 → 主場優勢)")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); _save(fig, "fig10_goals_hist.png")

    # ---------- B4 (fig11):賽事類型佔比 ----------
    def bucket(t):
        if "qualification" in t:
            return "各賽事資格賽"
        if t == "FIFA World Cup":
            return "世界盃會內賽"
        if "Friendly" in t:
            return "友誼賽"
        return "其他正式賽"
    tb = df["tournament"].map(bucket).value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(tb.index[::-1], tb.values[::-1], color="#4C72B0", alpha=0.85)
    for i, v in enumerate(tb.values[::-1]):
        ax.text(v, i, f" {v:,}({v/len(df)*100:.0f}%)", va="center", fontsize=9)
    ax.set_xlabel("場次")
    ax.set_title("圖11  賽事類型佔比(K 值依此分級;世界盃會內賽僅佔極小部分)")
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout(); _save(fig, "fig11_tournament_mix.png")

    # ---------- C 組:接上賠率 ----------
    od = _odds_join(feat, odds)
    if len(od):
        # C1 (fig12):莊家抽水
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(od["margin"] * 100, bins=25, color="#C44E52", alpha=0.8)
        mu = od["margin"].mean() * 100
        ax.axvline(mu, ls="--", c="black", label=f"平均抽水 {mu:.1f}%")
        ax.set_xlabel("莊家抽水 overround = 1/H+1/D+1/A - 1  (%)"); ax.set_ylabel("場次")
        ax.set_title(f"圖12  莊家抽水分布(n={len(od)} 場)\n平均約 {mu:.1f}% → 這是價值投注必須先克服的內建劣勢")
        ax.legend(); ax.grid(alpha=0.3, axis="y")
        fig.tight_layout(); _save(fig, "fig12_bookmaker_margin.png")

        # C2 (fig13):隱含主勝機率校準
        od2 = od.copy(); od2["pb"] = pd.qcut(od2["p_home"], 6, duplicates="drop")
        cg = od2.groupby("pb", observed=True).agg(
            x=("p_home", "mean"), act=("result3", lambda s: (s == 2).mean()),
            n=("result3", "size")).reset_index()
        fig, ax = plt.subplots(figsize=(7, 6.5))
        ax.plot([0, 1], [0, 1], ls=":", c="gray", label="完美校準 y=x")
        ax.plot(cg["x"], cg["act"], "o-", c="#4C72B0", ms=8, label="市場")
        for _, r in cg.iterrows():
            ax.annotate(f"n={int(r['n'])}", (r["x"], r["act"]),
                        textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        ax.set_xlabel("市場隱含主勝機率(去抽水後)"); ax.set_ylabel("實際主勝比率")
        ax.set_title("圖13  市場隱含主勝機率 vs 實際主勝率\n幾乎貼著對角線 → 莊家賠率校準良好,難找系統性 edge")
        ax.legend(); ax.grid(alpha=0.3)
        fig.tight_layout(); _save(fig, "fig13_implied_calibration.png")

        # C3 (fig14):elo_diff vs 隱含主勝機率
        fig, ax = plt.subplots(figsize=(8, 6))
        sc = ax.scatter(od["elo_diff"], od["p_home"] * 100, s=35, c=od["year"],
                        cmap="viridis", alpha=0.8, edgecolors="white")
        fig.colorbar(sc, ax=ax, label="年份")
        ax.set_xlabel("賽前 elo 差(主−客)"); ax.set_ylabel("市場隱含主勝機率 %")
        ax.set_title("圖14  elo 差 vs 市場隱含主勝機率\n兩者強烈正相關 → 市場賠率本身已內含 Elo 等級資訊")
        ax.grid(alpha=0.3)
        fig.tight_layout(); _save(fig, "fig14_implied_vs_elo.png")

    # ---------- D 組:身價 ----------
    # 各 (年, 隊) 的世界盃賽前 Elo(取平均)
    wcdf = df[(df["tournament"] == "FIFA World Cup") & (df["date"].dt.year.isin(WC_YEARS))]
    team_elo = {}
    for _, r in wcdf.iterrows():
        y = r["date"].year
        team_elo.setdefault((y, r["home_team"]), []).append(r["home_elo_pre"])
        team_elo.setdefault((y, r["away_team"]), []).append(r["away_elo_pre"])
    drec = []
    for (y, t), elos in team_elo.items():
        v = sq_values.get((y, t))
        if v is not None and v > 0:
            drec.append({"year": y, "team": t, "elo": np.mean(elos), "value": v})
    dval = pd.DataFrame(drec)
    if len(dval):
        # D1 (fig15):身價 vs Elo
        fig, ax = plt.subplots(figsize=(8, 6))
        sc = ax.scatter(dval["value"], dval["elo"], s=40, c=dval["year"],
                        cmap="viridis", alpha=0.8, edgecolors="white")
        fig.colorbar(sc, ax=ax, label="年份")
        r_pear = dval["value"].corr(dval["elo"])
        ax.set_xlabel("全隊身價(百萬歐元,Transfermarkt)"); ax.set_ylabel("賽前 Elo")
        ax.set_title(f"圖15  各隊身價 vs Elo(每點 = 一隊一屆,r={r_pear:.2f})\n"
                     "身價越高 Elo 越高 → val 與 elo 共線,難提供額外資訊")
        ax.grid(alpha=0.3)
        fig.tight_layout(); _save(fig, "fig15_value_vs_elo.png")

        # D2 (fig16):各屆身價分布
        years = sorted(dval["year"].unique())
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.boxplot([dval[dval["year"] == y]["value"].values for y in years],
                   labels=[str(y) for y in years], showmeans=True, patch_artist=True,
                   boxprops=dict(facecolor="#DDE6F0"))
        ax.set_ylabel("全隊身價(百萬歐元)"); ax.set_xlabel("世界盃年份")
        ax.set_title("圖16  各屆參賽隊身價分布(隨年份膨脹、屆內差距拉大)")
        ax.grid(alpha=0.3, axis="y")
        fig.tight_layout(); _save(fig, "fig16_value_by_year.png")


# ============================================================
# 文字摘要
# ============================================================
def write_summary(res, pure, odds_src):
    full = res["roi_full"].dropna(); trim = res["roi_trim3"].dropna()
    full_mean, full_std = full.mean(), full.std(ddof=1)
    trim_mean, trim_std = trim.mean(), trim.std(ddof=1)
    full_pos = int((res["roi_full"] > 0).sum())
    trim_pos = int((res["roi_trim3"] > 0).sum())
    ranked = res.sort_values("roi_full", ascending=False)

    lines = []
    lines.append("描述統計摘要(32 種 Elo + 因素組合)")
    lines.append("=" * 72)
    lines.append(f"賠率來源 : {odds_src}")
    lines.append(f"年份     : {WC_YEARS}(準確率全用;ROI 只含有賠率且有下注的年份)")
    lines.append("-" * 72)
    lines.append("【準確率】(各組合 = 5 折 LOTO-CV 平均)")
    lines.append(f"  32 組整體:mean={res['acc_mean'].mean():.2f}%  std={res['acc_mean'].std(ddof=1):.2f}%"
                 f"  範圍 {res['acc_mean'].min():.2f}% ~ {res['acc_mean'].max():.2f}%")
    lines.append(f"  純 Elo    :mean={pure['acc_mean']:.2f}%(組合自身 5 折 std={pure['acc_std']:.2f}%)")
    lines.append("-" * 72)
    lines.append("【ROI】每組各自抽掉『獲利最高 3 注』前後對照(穩健度 / 敏感度分析)")
    lines.append(f"  抽掉前(全部下注):32 組 mean={full_mean:+.2f}%  std={full_std:.2f}%  正報酬 {full_pos}/32 組")
    lines.append(f"  各組抽掉最賺 3 注後:32 組 mean={trim_mean:+.2f}%  std={trim_std:.2f}%  正報酬 {trim_pos}/32 組")
    lines.append(f"  → 32 組平均 ROI 變動 {trim_mean - full_mean:+.2f} 個百分點;正報酬組數 {full_pos} → {trim_pos}")
    lines.append(f"  純 Elo:抽掉前 {pure['roi_full']:+.2f}%(共 {int(pure['n_bets'])} 注)→ 抽掉最賺 3 注 {pure['roi_trim3']:+.2f}%")
    lines.append("  抽掉前 ROI 最高的 5 組(最依賴少數幸運注者):")
    for _, r in ranked.head(5).iterrows():
        lines.append(f"      {r['label']:<32} {r['roi_full']:+.2f}% → 抽 3 注後 {r['roi_trim3']:+.2f}%")
    lines.append("-" * 72)
    lines.append("解讀:準確率分布很窄、純 Elo 已接近最佳;ROI 看似多數為正,但每組只要抽掉自己")
    lines.append("      『最賺的 3 注』,平均 ROI 與正報酬組數都大幅下滑(多數翻負)→ 正 ROI 來自")
    lines.append("      少數高賠率爆冷命中,並非穩定 edge。與專案總結『無法穩定打敗莊家』一致。")
    text = "\n".join(lines)
    print("\n" + text)
    import os
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "descriptive_summary.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    res.sort_values("acc_mean", ascending=False).to_csv(
        os.path.join(OUT_DIR, "descriptive_table.csv"), index=False, encoding="utf-8-sig")
    print(f"\n已輸出(全部圖 + 摘要 + 表)至同一資料夾 -> {OUT_DIR}/")


def _save(fig, name):
    import os
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("  已存圖:", path)


def _box(ax, vals, pure_val, ylabel, title):
    vals = vals[~np.isnan(vals)]
    ax.boxplot(vals, vert=True, widths=0.5, showmeans=True,
               patch_artist=True, boxprops=dict(facecolor="#DDE6F0"))
    jitter = 1 + (np.random.RandomState(0).rand(len(vals)) - 0.5) * 0.25
    ax.scatter(jitter, vals, s=28, c="#4C72B0", alpha=0.6, edgecolors="white", zorder=3)
    ax.scatter([1], [pure_val], s=220, marker="*", c="#D62728",
               edgecolors="black", zorder=5, label="純 Elo")
    ax.set_ylabel(ylabel); ax.set_title(title)
    ax.set_xticks([1]); ax.set_xticklabels(["32 組合"])
    ax.legend(); ax.grid(alpha=0.3, axis="y")


if __name__ == "__main__":
    main()
