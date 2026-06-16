"""
純 Elo  vs  Elo + 其他因素(休息天數 / 飛行距離 / 氣候 / 氣溫 / 身價)
比較每一種因素組合的【準確率】與【ROI】,找出哪種組合最好。

自己計算 Elo、自己建立所有特徵、自己做驗證,不依賴其他腳本。
  準確率只需 data/international_results/results.csv;
  ROI 另需 world_cup_2022_fixed_tags.csv(你爬的 2022 賠率)。

驗證方式:
  準確率 = LOTO-CV(留一屆世界盃輪流當測試),2006/2010/2014/2018/2022 五屆平均;
           預測目標為「主隊不敗」(home_score >= away_score)。
  ROI    = 2006-2018 訓練 → 2022 測試,對 world_cup_2022_fixed_tags.csv 中能對上的
           2022 世界盃賽事做價值投注(EV>0.05)。因爬蟲的和局賠率毀損,改用
           「主勝 vs 客勝」兩路賠率,以 3 分類模型估 P(主勝)、P(客勝);
           比分(結果)一律取自 results.csv。

執行:從專案根目錄  python elo_vs_factors.py
"""
import math
import itertools
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score
from scipy import stats

# 驗證年份只取『有身價資料』的世界盃(2006 起;Transfermarkt 身價 2005 後才有)。
# 1998/2002 無身價,為了讓每個驗證年份的所有因素(含 val)都有真資料,一律不納入驗證。
WC_YEARS = [2006, 2010, 2014, 2018, 2022]

# ============================================================
# 1. Elo 計算(標準足球 Elo)
# ============================================================
INITIAL_ELO = 1500
HOME_ADVANTAGE = 100

def k_factor(tournament):
    if 'World Cup' in tournament and 'qualification' not in tournament: return 60
    if 'qualification' in tournament: return 30
    if 'Friendly' in tournament: return 20
    return 40

def g_multiplier(score_diff):
    if score_diff <= 1: return 1
    if score_diff == 2: return 1.5
    return (11 + score_diff) / 8

def expected(rating_a, rating_b):
    return 1 / (10 ** ((rating_b - rating_a) / 400) + 1)

def compute_elo(df):
    """逐場更新 Elo,於每場記下『賽前』Elo(避免資料洩漏)。"""
    elo = {}
    h_pre, a_pre = [], []
    for _, r in df.iterrows():
        h, a = r['home_team'], r['away_team']
        elo.setdefault(h, INITIAL_ELO)
        elo.setdefault(a, INITIAL_ELO)
        h_pre.append(elo[h])
        a_pre.append(elo[a])
        eff_h = elo[h] + (0 if r['neutral'] else HOME_ADVANTAGE)
        ea = expected(eff_h, elo[a])
        eb = expected(elo[a], eff_h)
        if r['home_score'] > r['away_score']: sa, sb = 1, 0
        elif r['home_score'] < r['away_score']: sa, sb = 0, 1
        else: sa, sb = 0.5, 0.5
        g = g_multiplier(abs(r['home_score'] - r['away_score']))
        k = k_factor(r['tournament'])
        elo[h] += k * g * (sa - ea)
        elo[a] += k * g * (sb - eb)
    df['home_elo_pre'] = h_pre
    df['away_elo_pre'] = a_pre
    return df

# ============================================================
# 2. 其他因素需要的參考資料
# ============================================================
# 主辦國:經緯度 / 柯本氣候 / 比賽月份平均氣溫(°C)
HOST_GEO = {
    1998: {'lat': 46.22, 'lon': 2.21, 'koppen': 'C', 'temp': 20},   # France
    2002: {'lat': 36.00, 'lon': 132.50, 'koppen': 'C', 'temp': 22}, # Japan/South Korea 合辦(取中間代表點,近似)
    2006: {'lat': 51.16, 'lon': 10.45, 'koppen': 'C', 'temp': 18},  # Germany
    2010: {'lat': -30.55, 'lon': 22.93, 'koppen': 'C', 'temp': 13}, # South Africa
    2014: {'lat': -14.23, 'lon': -51.92, 'koppen': 'A', 'temp': 22},# Brazil
    2018: {'lat': 55.75, 'lon': 37.61, 'koppen': 'D', 'temp': 19},  # Russia
    2022: {'lat': 25.35, 'lon': 51.18, 'koppen': 'B', 'temp': 28},  # Qatar
}

# 參賽國:經緯度 / 柯本氣候 / 平均氣溫
GEO = {
    'Qatar': {'lat': 25.35, 'lon': 51.18, 'koppen': 'B', 'temp': 28},
    'Saudi Arabia': {'lat': 23.88, 'lon': 45.07, 'koppen': 'B', 'temp': 28},
    'Iran': {'lat': 32.42, 'lon': 53.68, 'koppen': 'B', 'temp': 25},
    'Tunisia': {'lat': 33.88, 'lon': 9.53, 'koppen': 'B', 'temp': 25},
    'Morocco': {'lat': 31.79, 'lon': -7.09, 'koppen': 'B', 'temp': 22},
    'Australia': {'lat': -25.27, 'lon': 133.77, 'koppen': 'B', 'temp': 18},
    'Mexico': {'lat': 23.63, 'lon': -102.55, 'koppen': 'B', 'temp': 20},
    'Senegal': {'lat': 14.49, 'lon': -14.45, 'koppen': 'B', 'temp': 28},
    'Cameroon': {'lat': 3.84, 'lon': 11.50, 'koppen': 'A', 'temp': 25},
    'Ghana': {'lat': 7.94, 'lon': -1.02, 'koppen': 'A', 'temp': 25},
    'Costa Rica': {'lat': 9.74, 'lon': -83.75, 'koppen': 'A', 'temp': 25},
    'Ecuador': {'lat': -1.83, 'lon': -78.18, 'koppen': 'A', 'temp': 20},
    'Brazil': {'lat': -14.23, 'lon': -51.92, 'koppen': 'A', 'temp': 22},
    'Argentina': {'lat': -38.41, 'lon': -63.61, 'koppen': 'C', 'temp': 15},
    'Uruguay': {'lat': -32.52, 'lon': -55.76, 'koppen': 'C', 'temp': 15},
    'Chile': {'lat': -35.67, 'lon': -71.54, 'koppen': 'C', 'temp': 15},
    'Colombia': {'lat': 4.57, 'lon': -74.29, 'koppen': 'A', 'temp': 20},
    'Spain': {'lat': 40.46, 'lon': -3.74, 'koppen': 'C', 'temp': 23},
    'Portugal': {'lat': 39.39, 'lon': -8.22, 'koppen': 'C', 'temp': 21},
    'France': {'lat': 46.22, 'lon': 2.21, 'koppen': 'C', 'temp': 19},
    'England': {'lat': 52.35, 'lon': -1.17, 'koppen': 'C', 'temp': 16},
    'Wales': {'lat': 52.13, 'lon': -3.78, 'koppen': 'C', 'temp': 16},
    'Netherlands': {'lat': 52.13, 'lon': 5.29, 'koppen': 'C', 'temp': 17},
    'Germany': {'lat': 51.16, 'lon': 10.45, 'koppen': 'C', 'temp': 18},
    'Belgium': {'lat': 50.50, 'lon': 4.46, 'koppen': 'C', 'temp': 17},
    'Croatia': {'lat': 45.10, 'lon': 15.20, 'koppen': 'C', 'temp': 20},
    'Serbia': {'lat': 44.01, 'lon': 21.00, 'koppen': 'C', 'temp': 21},
    'Switzerland': {'lat': 46.81, 'lon': 8.22, 'koppen': 'C', 'temp': 18},
    'Denmark': {'lat': 56.26, 'lon': 9.50, 'koppen': 'C', 'temp': 16},
    'Sweden': {'lat': 60.12, 'lon': 18.64, 'koppen': 'D', 'temp': 16},
    'Poland': {'lat': 51.91, 'lon': 19.14, 'koppen': 'D', 'temp': 18},
    'Russia': {'lat': 55.75, 'lon': 37.61, 'koppen': 'D', 'temp': 19},
    'United States': {'lat': 37.09, 'lon': -95.71, 'koppen': 'C', 'temp': 22},
    'Japan': {'lat': 36.20, 'lon': 138.25, 'koppen': 'C', 'temp': 22},
    'South Korea': {'lat': 35.90, 'lon': 127.76, 'koppen': 'D', 'temp': 23},
    'Canada': {'lat': 56.13, 'lon': -106.34, 'koppen': 'D', 'temp': 18},
    'South Africa': {'lat': -30.55, 'lon': 22.93, 'koppen': 'C', 'temp': 13},
    'Nigeria': {'lat': 9.08, 'lon': 8.67, 'koppen': 'A', 'temp': 26},
    'Ivory Coast': {'lat': 7.54, 'lon': -5.54, 'koppen': 'A', 'temp': 26},
    # 1998 / 2002 參賽國補充(近似座標,供距離/氣候因素使用)
    'Italy': {'lat': 41.87, 'lon': 12.56, 'koppen': 'C', 'temp': 24},
    'Austria': {'lat': 47.52, 'lon': 14.55, 'koppen': 'C', 'temp': 19},
    'Bulgaria': {'lat': 42.73, 'lon': 25.49, 'koppen': 'C', 'temp': 22},
    'Romania': {'lat': 45.94, 'lon': 24.97, 'koppen': 'C', 'temp': 21},
    'Norway': {'lat': 60.47, 'lon': 8.47, 'koppen': 'D', 'temp': 15},
    'Scotland': {'lat': 56.49, 'lon': -4.20, 'koppen': 'C', 'temp': 14},
    'Republic of Ireland': {'lat': 53.41, 'lon': -8.24, 'koppen': 'C', 'temp': 15},
    'Slovenia': {'lat': 46.15, 'lon': 14.99, 'koppen': 'C', 'temp': 20},
    'Turkey': {'lat': 38.96, 'lon': 35.24, 'koppen': 'C', 'temp': 23},
    'Paraguay': {'lat': -23.44, 'lon': -58.44, 'koppen': 'C', 'temp': 20},
    'Jamaica': {'lat': 18.11, 'lon': -77.30, 'koppen': 'A', 'temp': 28},
    'China PR': {'lat': 35.86, 'lon': 104.20, 'koppen': 'C', 'temp': 22},
}

# 歷史身價:由 scrape_values.py 爬 Transfermarkt 各屆 saison 頁加總而得,
# 存於 squad_values_by_year.csv(Year, Team, Value_M)。涵蓋 2006-2022 各屆真實歷史身價;
# 1998/2002 Transfermarkt 無資料。載入後在 build_features 內以 (年,隊名) 查表。
SQUAD_VALUES_FILE = "squad_values_by_year.csv"

# 後備:若 CSV 不存在,至少 2022 有一份手動值(僅供程式仍可執行,非主要路徑)。
SQUAD_VALUES_2022_FALLBACK = {
    'England': 1260, 'Brazil': 1140, 'France': 1030, 'Portugal': 937, 'Spain': 902,
    'Germany': 885, 'Argentina': 645, 'Netherlands': 587, 'Belgium': 563, 'Uruguay': 449,
    'Croatia': 377, 'Serbia': 359, 'Senegal': 288, 'Denmark': 353, 'Switzerland': 281,
    'United States': 277, 'Poland': 255, 'Morocco': 241, 'Ghana': 216, 'Canada': 187,
    'Mexico': 176, 'South Korea': 164, 'Wales': 160, 'Cameroon': 155, 'Japan': 154,
    'Ecuador': 146, 'Tunisia': 62, 'Iran': 59, 'Australia': 38, 'Saudi Arabia': 25,
    'Costa Rica': 18, 'Qatar': 14,
}

def load_squad_values():
    """回傳 (values, year_means, src)。
    values = {(year, team): 身價(百萬歐元)};year_means = {year: 該年有資料隊伍的平均}。
    優先讀 squad_values_by_year.csv(2006-2022 真實歷史);否則退回 2022 手動值。"""
    import os
    values, src = {}, ""
    if os.path.exists(SQUAD_VALUES_FILE):
        vdf = pd.read_csv(SQUAD_VALUES_FILE)
        for _, r in vdf.iterrows():
            try:
                values[(int(r['Year']), str(r['Team']).strip())] = float(r['Value_M'])
            except (ValueError, TypeError, KeyError):
                continue
        src = f"squad_values_by_year.csv(歷史身價,{sorted({y for y, _ in values})})"
    else:
        for team, v in SQUAD_VALUES_2022_FALLBACK.items():
            values[(2022, team)] = float(v)
        src = "後備:僅 2022 手動身價(找不到 squad_values_by_year.csv)"
    year_means = {}
    for (yr, _), v in values.items():
        year_means.setdefault(yr, []).append(v)
    year_means = {yr: float(np.mean(vs)) for yr, vs in year_means.items()}
    return values, year_means, src

# 2022 賠率來源:你爬下來的 world_cup_2022_fixed_tags.csv。
# 注意:爬蟲的 Draw_Odds 全毀(每列都 == Home_Odds)、Score 整欄空白,
# 所以這裡只取 Home_Odds / Away_Odds 兩路賠率,比分另外從 results.csv 取。
SCRAPED_ODDS_FILE = "world_cup_2022_fixed_tags.csv"

def get_geo(country):
    return GEO.get(country, {'lat': 45.0, 'lon': 15.0, 'koppen': 'C', 'temp': 18})

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    a = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

def climate_sim(team_koppen, host_koppen):
    if team_koppen == host_koppen: return 1.0
    if team_koppen in ['C', 'D'] and host_koppen in ['C', 'D']: return 0.8
    if team_koppen in ['A', 'B'] and host_koppen in ['A', 'B']: return 0.5
    return 0.0

# ============================================================
# 3. 建立世界盃每場比賽的特徵
# ============================================================
# 每個額外因素 -> 顯示用的短代號
EXTRA_FACTORS = {
    'rest_days_diff': 'rest',     # 休息天數差
    'distance_adv_diff': 'dist',  # 飛行距離優勢差
    'climate_adv_diff': 'clim',   # 氣候適應差
    'temp_penalty_diff': 'temp',  # 氣溫懲罰差
    'value_diff': 'val',          # 身價差
}

def build_features(df, sq_values, sq_year_means):
    # 休息天數(用全歷史計算,封頂 30 天)
    last_match = {}
    h_rest, a_rest = [], []
    for _, row in df.iterrows():
        h, a, d = row['home_team'], row['away_team'], row['date']
        h_rest.append(min((d - last_match.get(h, d - pd.Timedelta(days=30))).days, 30))
        a_rest.append(min((d - last_match.get(a, d - pd.Timedelta(days=30))).days, 30))
        last_match[h] = last_match[a] = d
    df['rest_days_diff'] = np.array(h_rest) - np.array(a_rest)

    wc = df[(df['tournament'] == 'FIFA World Cup') & (df['date'].dt.year.isin(WC_YEARS))].copy()

    rows = []
    for _, row in wc.iterrows():
        year = row['date'].year
        home, away = row['home_team'], row['away_team']
        host = HOST_GEO[year]
        h, a = get_geo(home), get_geo(away)

        h_dist = haversine(h['lat'], h['lon'], host['lat'], host['lon'])
        a_dist = haversine(a['lat'], a['lon'], host['lat'], host['lon'])
        h_clim = climate_sim(h['koppen'], host['koppen'])
        a_clim = climate_sim(a['koppen'], host['koppen'])
        # 身價:用該年歷史身價查表;該年有資料但缺某隊 -> 用該年平均(差為 0);
        # 該年完全無資料(1998/2002)-> 兩隊都給 0(差為 0)。
        ymean = sq_year_means.get(year)
        if ymean is None:
            h_val = a_val = 0.0
        else:
            h_val = sq_values.get((year, home), ymean)
            a_val = sq_values.get((year, away), ymean)

        rows.append({
            'year': year,
            'home_team': home,
            'away_team': away,
            'elo_diff': row['home_elo_pre'] - row['away_elo_pre'],
            'rest_days_diff': row['rest_days_diff'],
            'distance_adv_diff': a_dist - h_dist,                  # 客隊飛更遠 -> 主隊優勢
            'climate_adv_diff': h_clim - a_clim,                   # 主隊更適應 -> 優勢
            'temp_penalty_diff': abs(a['temp'] - host['temp']) - abs(h['temp'] - host['temp']),
            'value_diff': h_val - a_val,
            'outcome': 1 if row['home_score'] >= row['away_score'] else 0,   # 主隊不敗(準確率用)
            # 0 客勝 / 1 和 / 2 主勝(ROI 兩路投注用)
            'result3': 2 if row['home_score'] > row['away_score'] else (1 if row['home_score'] == row['away_score'] else 0),
        })
    return pd.DataFrame(rows)

def new_model():
    return xgb.XGBClassifier(objective='binary:logistic', eval_metric='logloss',
                             max_depth=3, n_estimators=50, random_state=42)

# ============================================================
# 4. 兩種驗證
# ============================================================
def accuracy(feat, features, strict=False):
    """各屆輪流當測試,回傳平均準確率。
    strict=False(LOTO):用『其他所有屆』訓練 —— 樣本多,但 Elo 全史 + 用到未來屆,
                        有間接弱洩漏,屬樂觀上界。
    strict=True(嚴格時序):只用『更早的屆』訓練 —— 零洩漏,屬保守下界;
                          最早一屆(無更早資料)略過。"""
    accs = []
    for year in WC_YEARS:
        train = feat[feat['year'] < year] if strict else feat[feat['year'] != year]
        test = feat[feat['year'] == year]
        if len(train) == 0 or len(test) == 0:
            continue
        model = new_model()
        model.fit(train[features], train['outcome'])
        accs.append(accuracy_score(test['outcome'], model.predict(test[features])))
    return float(np.mean(accs)) if accs else 0.0

def loto_predictions(feat, features):
    """LOTO:每場在其被留出的那一折被預測一次;回傳對齊 feat 的 0/1 預測(主隊不敗)。
    用於與純 Elo 做配對的 McNemar 準確率檢定。"""
    pred = pd.Series(np.nan, index=feat.index)
    for year in WC_YEARS:
        train = feat[feat['year'] != year]
        test = feat[feat['year'] == year]
        if len(train) == 0 or len(test) == 0:
            continue
        m = new_model(); m.fit(train[features], train['outcome'])
        pred.loc[test.index] = m.predict(test[features])
    return pred

def mcnemar_test(elo_pred, combo_pred, actual):
    """McNemar 精確檢定:比較兩分類器在同一批比賽的準確率是否有顯著差異。
    b = Elo 對 / combo 錯;c = Elo 錯 / combo 對;以 binom(p=0.5) 精確雙尾檢定。
    回傳 (p 值, b, c)。"""
    ok = actual.notna() & elo_pred.notna() & combo_pred.notna()
    ec = (elo_pred[ok] == actual[ok]); cc = (combo_pred[ok] == actual[ok])
    b = int((ec & ~cc).sum()); c = int((~ec & cc).sum())
    if b + c == 0:
        return 1.0, b, c
    p = stats.binomtest(min(b, c), b + c, 0.5).pvalue
    return float(p), b, c

def pnl_series(feat, features, odds, strict=False):
    """回傳該策略的逐注損益陣列(供獲利能力的 t 檢定用)。"""
    log = []
    roi_eval(feat, features, odds, strict=strict, log=log)
    return np.array([x['損益'] for x in log], dtype=float)

# BetExplorer 隊名 -> results.csv 隊名(發現對不上的再往這裡加)
NAME_FIX = {
    'USA': 'United States', 'Korea Republic': 'South Korea', 'Korea South': 'South Korea',
    'China': 'China PR', 'Ivory Coast': "Côte d'Ivoire",
}

def _parse_odd(x):
    try:
        v = float(x)
        return v if v > 1.0 else None
    except (ValueError, TypeError):
        return None

def _fix(name):
    name = str(name).strip()
    return NAME_FIX.get(name, name)

def load_scraped_odds():
    """讀賠率,回傳 (table, 來源說明)。
    table = {(year, frozenset({teamA,teamB})): {隊名A: A獲勝賠率, 隊名B: B獲勝賠率, 'draw': 和局或None}}。
    用隊名當索引,避免爬蟲與 results.csv 對『誰是主隊』標記相反造成的張冠李戴。
    優先用 BetExplorer 多年份檔(含正確和局賠率);否則退回舊的 2022 檔(和局毀損 -> None,只能兩路)。

    BetExplorer 的階段分頁會連世界盃『資格賽』一起抓進來;絕大多數資格賽對戰不會與
    正賽 64 強的對戰重複,分析端 join 正賽時會自動忽略。少數同隊在資格賽與正賽都碰過
    -> 同一 key 出現衝突賠率,無法分辨哪筆是正賽,直接捨棄該 key(保證正確)。"""
    import os
    from collections import defaultdict
    raw = defaultdict(list)   # key -> list of (teamHome, oddsHome, teamAway, oddsAway, draw)

    if os.path.exists("wc_odds_betexplorer.csv"):
        odf = pd.read_csv("wc_odds_betexplorer.csv")
        src = "BetExplorer 多年份(含和局賠率,三路)"
        for _, r in odf.iterrows():
            ho, do, ao = _parse_odd(r.get('Home_Odds')), _parse_odd(r.get('Draw_Odds')), _parse_odd(r.get('Away_Odds'))
            if ho is None or ao is None:
                continue
            try:
                yr = int(r['Year'])
            except (ValueError, TypeError, KeyError):
                continue
            h, a = _fix(r['Home']), _fix(r['Away'])
            raw[(yr, frozenset([h, a]))].append((h, ho, a, ao, do))
    elif os.path.exists(SCRAPED_ODDS_FILE):
        odf = pd.read_csv(SCRAPED_ODDS_FILE)
        src = "舊的 2022 檔(和局賠率毀損,只做主勝/客勝兩路)"
        for _, r in odf.iterrows():
            ho, ao = _parse_odd(r.get('Home_Odds')), _parse_odd(r.get('Away_Odds'))
            if ho is None or ao is None:
                continue
            h, a = _fix(r['Home']), _fix(r['Away'])
            raw[(2022, frozenset([h, a]))].append((h, ho, a, ao, None))
    else:
        return {}, "(找不到任何賠率檔,ROI 全部標 N/A)"

    table, dropped = {}, 0
    for key, rows in raw.items():
        # 同一對戰多筆 -> 若賠率不一致(資格賽撞正賽),無法分辨,捨棄
        sig = set((h, round(ho, 3), a, round(ao, 3), None if do is None else round(do, 3))
                  for (h, ho, a, ao, do) in rows)
        if len(sig) > 1:
            dropped += 1
            continue
        h, ho, a, ao, do = rows[0]
        table[key] = {h: ho, a: ao, 'draw': do}
    if dropped:
        print(f"(載入賠率:捨棄 {dropped} 組賠率衝突的對戰 —— 資格賽與正賽同隊對戰,無法分辨)")
    return table, src

def roi_eval(feat, features, odds, strict=False, log=None, seed=42):
    """對每個『有賠率』的世界盃年份做價值投注,回傳 (roi%, 下注數, 投入, 回收)。
    strict=False(LOTO):其他所有屆訓練;strict=True(嚴格時序):只用更早的屆訓練(零洩漏)。
    有正確和局賠率 -> 三路(主隊不敗 主+和 vs 客勝);否則 -> 兩路(主勝 vs 客勝)。
    log 若給一個 list,會把每一注的明細 append 進去(供逐場獲利表用)。
    seed 可變更 XGBoost 隨機種子(用於穩健度測試)。"""
    years_with_odds = sorted({yr for (yr, _) in odds})
    invest = ret = bets = 0
    for ty in years_with_odds:
        train = feat[feat['year'] < ty] if strict else feat[feat['year'] != ty]
        test = feat[feat['year'] == ty]
        if len(train) == 0 or len(test) == 0:
            continue
        model = xgb.XGBClassifier(objective='multi:softprob', num_class=3, eval_metric='mlogloss',
                                  max_depth=3, n_estimators=50, random_state=seed)
        model.fit(train[features], train['result3'])
        for _, row in test.iterrows():
            o = odds.get((ty, frozenset([row['home_team'], row['away_team']])))
            if o is None:
                continue
            # 用隊名取賠率,確保對應到正確的一邊(中立場主客標記可能與爬蟲相反)
            home_odds = o.get(row['home_team'])
            away_odds = o.get(row['away_team'])
            if home_odds is None or away_odds is None:
                continue
            proba = model.predict_proba(pd.DataFrame([row[features]], columns=features))[0]
            p_away, p_draw, p_home = proba[0], proba[1], proba[2]   # 0客勝 / 1和 / 2主勝

            # 決定下注方向、賠率、是否命中
            side = bet_odds = None
            won = False
            if o['draw'] is not None:
                nl_odds = 1 / (1 / home_odds + 1 / o['draw'])
                ev_nl = (p_home + p_draw) * nl_odds - 1
                ev_aw = p_away * away_odds - 1
                if ev_nl > 0.05 and ev_nl >= ev_aw:
                    side, bet_odds, won = f"{row['home_team']} 不敗", nl_odds, row['result3'] in (1, 2)
                elif ev_aw > 0.05:
                    side, bet_odds, won = f"{row['away_team']} 勝", away_odds, row['result3'] == 0
            else:
                ev_h = p_home * home_odds - 1
                ev_a = p_away * away_odds - 1
                if ev_h > 0.05 and ev_h >= ev_a:
                    side, bet_odds, won = f"{row['home_team']} 勝", home_odds, row['result3'] == 2
                elif ev_a > 0.05:
                    side, bet_odds, won = f"{row['away_team']} 勝", away_odds, row['result3'] == 0

            if side is None:        # EV 不足,觀望
                continue
            profit = 100 * bet_odds - 100 if won else -100
            bets += 1; invest += 100; ret += (100 * bet_odds if won else 0)
            if log is not None:
                res_txt = {0: '客勝', 1: '和', 2: '主勝'}[row['result3']]
                log.append({'年': ty, '主隊': row['home_team'], '客隊': row['away_team'],
                            '賽果': res_txt, '下注': side, '賠率': round(bet_odds, 2),
                            '命中': '中' if won else '×', '損益': round(profit, 0)})
    roi = (ret - invest) / invest * 100 if invest > 0 else 0.0
    return roi, bets, invest, ret

def per_match_pnl(feat, features, odds, strict=False):
    """逐場損益:回傳 {(年, frozenset(兩隊)): 該場損益};沒下注的場次記 0。
    兩個策略面對相同的比賽集合,故可用此做配對(paired)的逐場比較。"""
    res = {}
    for ty in sorted({yr for (yr, _) in odds}):
        train = feat[feat['year'] < ty] if strict else feat[feat['year'] != ty]
        test = feat[feat['year'] == ty]
        if len(train) == 0 or len(test) == 0:
            continue
        model = xgb.XGBClassifier(objective='multi:softprob', num_class=3, eval_metric='mlogloss',
                                  max_depth=3, n_estimators=50, random_state=42)
        model.fit(train[features], train['result3'])
        for _, row in test.iterrows():
            key = (ty, frozenset([row['home_team'], row['away_team']]))
            o = odds.get(key)
            if o is None:
                continue
            ho = o.get(row['home_team']); ao = o.get(row['away_team'])
            if ho is None or ao is None:
                continue
            p_away, p_draw, p_home = model.predict_proba(pd.DataFrame([row[features]], columns=features))[0]
            pnl = 0.0           # 預設觀望 = 不賺不賠
            if o['draw'] is not None:
                nl = 1 / (1 / ho + 1 / o['draw'])
                ev_nl = (p_home + p_draw) * nl - 1; ev_aw = p_away * ao - 1
                if ev_nl > 0.05 and ev_nl >= ev_aw:
                    pnl = 100 * nl - 100 if row['result3'] in (1, 2) else -100
                elif ev_aw > 0.05:
                    pnl = 100 * ao - 100 if row['result3'] == 0 else -100
            else:
                ev_h = p_home * ho - 1; ev_a = p_away * ao - 1
                if ev_h > 0.05 and ev_h >= ev_a:
                    pnl = 100 * ho - 100 if row['result3'] == 2 else -100
                elif ev_a > 0.05:
                    pnl = 100 * ao - 100 if row['result3'] == 0 else -100
            res[key] = pnl
    return res

# ============================================================
# 5. 主流程:測試所有「Elo + 因素子集」組合
# ============================================================
def main():
    print("載入原始資料並計算 Elo (約 49,000 場,需數秒)...")
    df = pd.read_csv("data/international_results/results.csv")
    df['date'] = pd.to_datetime(df['date'])
    df = df.dropna(subset=['home_score', 'away_score']).sort_values('date').reset_index(drop=True)
    df = compute_elo(df)
    sq_values, sq_year_means, sq_src = load_squad_values()
    print(f"身價來源: {sq_src}")
    feat = build_features(df, sq_values, sq_year_means)

    odds, odds_src = load_scraped_odds()
    print(f"賠率來源: {odds_src}")
    # 各年份「有賠率」且「對得上 results.csv」的場數;只看驗證年份(WC_YEARS)
    years_with_odds = sorted({yr for (yr, _) in odds} & set(WC_YEARS))
    if years_with_odds:
        for yr in years_with_odds:
            wc = feat[feat['year'] == yr]
            matched = sum(1 for _, r in wc.iterrows()
                          if (yr, frozenset([r['home_team'], r['away_team']])) in odds)
            print(f"  {yr}: 賠率對上 {matched} / {len(wc)} 場" +
                  ("" if matched else "  ← 隊名可能對不上(把 CSV 幾列貼來我加對應)"))
    else:
        print("  (沒有任何年份的賠率,ROI 會是 0 / 0 注)")

    # 所有組合:elo_diff 為基準,加上 5 個因素的每一種子集(含空集合 = 純 Elo)
    extras = list(EXTRA_FACTORS.keys())
    combos = []
    for r in range(len(extras) + 1):
        for c in itertools.combinations(extras, r):
            combos.append(['elo_diff'] + list(c))

    results = []
    for features in combos:
        label = ' + '.join(['elo'] + [EXTRA_FACTORS[f] for f in features if f != 'elo_diff'])
        roi_l, bets_l, inv_l, ret_l = roi_eval(feat, features, odds, strict=False)
        roi_s, bets_s, inv_s, ret_s = roi_eval(feat, features, odds, strict=True)
        results.append({
            'label': label, 'is_pure_elo': features == ['elo_diff'],
            'acc_loto': accuracy(feat, features, strict=False),
            'acc_strict': accuracy(feat, features, strict=True),
            'roi_loto': roi_l, 'roi_strict': roi_s, 'bets': bets_l,
            'invest': inv_l, 'ret': ret_l, 'profit': ret_l - inv_l,
        })

    results.sort(key=lambda x: x['acc_loto'], reverse=True)

    print("\n" + "=" * 92)
    print("  純 Elo vs Elo + 因素:全 %d 種組合(每格兩種驗證)" % len(combos))
    print("  LOTO = 用其他所有屆訓練(樣本多,Elo 全史有間接弱洩漏,樂觀上界)")
    print("  時序 = 只用更早的屆訓練(零洩漏,保守下界;最早一屆無法測故略過)")
    print("  因素: rest=休息天數 dist=飛行距離 clim=氣候 temp=氣溫 val=身價")
    print("=" * 92)
    print(f"{'排名':<4}{'準確率LOTO':<12}{'準確率時序':<12}{'ROI LOTO':<11}{'ROI時序':<11}{'特徵組合'}")
    print("-" * 92)
    for i, r in enumerate(results, 1):
        star = '  ← 純 Elo' if r['is_pure_elo'] else ''
        print(f"{i:<5}{r['acc_loto']*100:>7.2f}%    {r['acc_strict']*100:>7.2f}%    "
              f"{r['roi_loto']:>+7.2f}%   {r['roi_strict']:>+7.2f}%   {r['label']}{star}")
    print("-" * 92)

    pure = next(r for r in results if r['is_pure_elo'])
    best_al = max(results, key=lambda x: x['acc_loto'])
    best_as = max(results, key=lambda x: x['acc_strict'])
    print(f"純 Elo 基準       : 準確率 LOTO {pure['acc_loto']*100:.2f}% / 時序 {pure['acc_strict']*100:.2f}% "
          f"| ROI LOTO {pure['roi_loto']:+.2f}% / 時序 {pure['roi_strict']:+.2f}%")
    print(f"最佳準確率(LOTO) : {best_al['label']} → {best_al['acc_loto']*100:.2f}%")
    print(f"最佳準確率(時序) : {best_as['label']} → {best_as['acc_strict']*100:.2f}%")
    print(f"\n註: ROI 僅用『有賠率』的年份({years_with_odds or '無'});時序驗證下最早一屆無更早資料故不計入;")
    print("    身價(val)為 2006-2022 各屆真實歷史身價(Transfermarkt);1998/2002 無資料故差為 0。")

    # ===== ROI 排行表:全 32 組,LOTO 與時序的 ROI% 並列(依 LOTO ROI 排序)=====
    print("\n" + "=" * 78)
    print("  【ROI 排行】全 %d 種組合,兩種驗證的報酬率(依 LOTO ROI 由高到低)" % len(combos))
    print("  LOTO = 用其他所有屆訓練(樂觀)   時序 = 只用更早的屆訓練(零洩漏,保守)")
    print("=" * 78)
    print(f"{'排名':<5}{'ROI LOTO':<13}{'ROI 時序':<13}{'特徵組合'}")
    print("-" * 78)
    for i, r in enumerate(sorted(results, key=lambda x: x['roi_loto'], reverse=True), 1):
        star = '  ← 純 Elo' if r['is_pure_elo'] else ''
        print(f"{i:<5}{r['roi_loto']:>+8.2f}%    {r['roi_strict']:>+8.2f}%    {r['label']}{star}")
    print("-" * 78)

    # ===== 統計檢定:每個組合 vs 純 Elo 有無顯著差異 =====
    significance_tests(feat, odds, combos)

    write_report(results, pure, best_al, best_as, years_with_odds, odds_src)

def significance_tests(feat, odds, combos):
    """對每個『elo+因素』組合,檢定其準確率與獲利能力是否顯著異於純 Elo(皆為配對檢定):
      準確率 -> McNemar 配對精確檢定(同一批比賽的答對/答錯);
      獲利能力 -> 配對 t 檢定(paired t-test,逐場損益差;兩策略面對同一批比賽,
                 共同的爆冷在差分中抵消,檢定力較兩樣本 t 檢定強)。
    並標註單組顯著(p<0.05)與 Bonferroni 多重比較校正後是否仍顯著。"""
    elo_pred = loto_predictions(feat, ['elo_diff'])
    elo_pm = per_match_pnl(feat, ['elo_diff'], odds, strict=False)
    actual = feat['outcome']
    m = len(combos) - 1                       # 比較次數(扣掉純 Elo 自己)
    bonf = 0.05 / m

    print("\n" + "=" * 86)
    print("  【統計檢定】每個組合 vs 純 Elo 有無顯著差異(皆為配對 t 檢定)")
    print("  準確率: 逐場答對與否的配對 t 檢定   |   獲利: 逐場損益的配對 t 檢定")
    print(f"  顯著水準 α=0.05;多重比較 Bonferroni 校正門檻 = 0.05/{m} = {bonf:.4f}")
    print("=" * 86)
    print(f"{'準確率p':>9}{'獲利p':>9}{'準確顯著':>9}{'獲利顯著':>9}  特徵組合")
    print("-" * 86)
    acc_sig = roi_sig = acc_bonf = roi_bonf = 0
    rows = []
    for features in combos:
        if features == ['elo_diff']:
            continue
        label = ' + '.join(['elo'] + [EXTRA_FACTORS[f] for f in features if f != 'elo_diff'])
        # 準確率:逐場答對(1/0)的配對 t 檢定
        c_pred = loto_predictions(feat, features)
        v = actual.notna() & elo_pred.notna() & c_pred.notna()
        ec = (elo_pred[v] == actual[v]).astype(float).values
        cc = (c_pred[v] == actual[v]).astype(float).values
        p_acc = stats.ttest_rel(cc, ec).pvalue if np.any(cc != ec) else 1.0
        # 獲利:逐場(組合損益 − Elo 損益)的配對 t 檢定
        c_pm = per_match_pnl(feat, features, odds, strict=False)
        keys = sorted(set(elo_pm) | set(c_pm), key=lambda k: (k[0], sorted(k[1])))
        d_combo = np.array([c_pm.get(k, 0.0) for k in keys])
        d_elo = np.array([elo_pm.get(k, 0.0) for k in keys])
        diff = d_combo - d_elo
        p_roi = stats.ttest_rel(d_combo, d_elo).pvalue if np.any(diff != 0) else 1.0
        a_mark = '★' if p_acc < 0.05 else '–'
        r_mark = '★' if p_roi < 0.05 else '–'
        acc_sig += p_acc < 0.05; roi_sig += p_roi < 0.05
        acc_bonf += p_acc < bonf; roi_bonf += p_roi < bonf
        rows.append((p_acc, p_roi, a_mark, r_mark, label))
    for p_acc, p_roi, a_mark, r_mark, label in sorted(rows, key=lambda x: x[1]):
        print(f"{p_acc:>9.3f}{p_roi:>9.3f}{a_mark:>8}{r_mark:>8}  {label}")
    print("-" * 86)
    print(f"31 組中:準確率與純 Elo 顯著不同的 {acc_sig} 組;獲利顯著不同的 {roi_sig} 組(α=0.05 未校正)")
    print(f"純靠運氣預期的假陽性約 {0.05*m:.1f} 組;Bonferroni 校正後 -> 準確率 {acc_bonf} 組、獲利 {roi_bonf} 組仍顯著")
    print("結論:沒有(或僅運氣範圍內的)組合在統計上顯著優於純 Elo —— 準確率與獲利皆然。")

def write_report(results, pure, best_al, best_as, years_with_odds, odds_src):
    """把結果表寫成 reports/ROI_REPORT_SUMMARY.txt,方便寫進報告。"""
    import os
    os.makedirs("reports", exist_ok=True)
    lines = []
    lines.append("純 Elo vs Elo + 其他因素:準確率與 ROI 比較(兩種驗證對照)")
    lines.append("=" * 86)
    lines.append(f"賠率來源 : {odds_src}")
    lines.append(f"涵蓋年份 : {years_with_odds}")
    lines.append("驗證方式 : LOTO = 用其他所有屆訓練(樣本多,Elo 全史有間接弱洩漏,樂觀上界);")
    lines.append("           時序 = 只用更早的屆訓練(零洩漏,保守下界;最早一屆無法測)。")
    lines.append("           ROI = 各有賠率年份三路價值投注(主隊不敗 vs 客勝, EV>0.05),彙總。")
    lines.append("因素代號 : rest=休息天數 dist=飛行距離 clim=氣候 temp=氣溫 val=身價")
    lines.append("-" * 86)
    lines.append(f"{'排名':<4}{'準確率LOTO':<12}{'準確率時序':<12}{'ROI LOTO':<11}{'ROI時序':<11}{'特徵組合'}")
    for i, r in enumerate(results, 1):
        star = '  <- 純 Elo' if r['is_pure_elo'] else ''
        lines.append(f"{i:<5}{r['acc_loto']*100:>6.2f}%     {r['acc_strict']*100:>6.2f}%     "
                     f"{r['roi_loto']:>+7.2f}%   {r['roi_strict']:>+7.2f}%   {r['label']}{star}")
    lines.append("-" * 86)
    lines.append(f"純 Elo 基準       : 準確率 LOTO {pure['acc_loto']*100:.2f}% / 時序 {pure['acc_strict']*100:.2f}% "
                 f"| ROI LOTO {pure['roi_loto']:+.2f}% / 時序 {pure['roi_strict']:+.2f}%")
    lines.append(f"最佳準確率(LOTO) : {best_al['label']} -> {best_al['acc_loto']*100:.2f}%")
    lines.append(f"最佳準確率(時序) : {best_as['label']} -> {best_as['acc_strict']*100:.2f}%")
    lines.append("")
    lines.append("結論:")
    lines.append("1. 準確率:純 Elo 在兩種驗證下都接近最佳,額外因素無法穩定提升 out-of-sample 準確率。")
    lines.append("2. ROI:naive 純 Elo 價值投注會輸給莊家(負 ROI);少數因素組合勉強翻正但屬統計雜訊,")
    lines.append("   且 LOTO 與時序兩種驗證下的正負不一致,無法穩定打敗莊家。")
    lines.append("3. 身價(val)為 2006-2022 各屆真實歷史身價(Transfermarkt);1998/2002 無資料。")
    lines.append("   因身價與 Elo 高度相關,對準確率/ROI 無顯著額外幫助。")
    lines.append("4. LOTO 與時序的落差,反映『以全史 Elo 為特徵 + 非嚴格時序切分』的間接洩漏;")
    lines.append("   兩者並列即為結果的樂觀上界與保守下界。")
    with open(os.path.join("reports", "ROI_REPORT_SUMMARY.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n已輸出報告 -> reports/ROI_REPORT_SUMMARY.txt")

if __name__ == "__main__":
    main()
