"""
全部國際賽訓練 -> 世界盃驗證(回應「該用其他賽事資料訓練」)。
- 訓練:每個世界盃年,用『該屆開賽前的所有國際賽』(數萬場)訓練 -> 零洩漏時序 + 大樣本。
- 驗證:準確率與 ROI 只在世界盃。
- 距離/氣候改為『相對每場實際場地』,故全部 49k 場都算得出(身價無此資料,不納入)。
依賴:data/international_results/results.csv、data/country_geo.csv、wc_odds_betexplorer.csv
"""
import math, itertools
import numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import accuracy_score
import importlib.util
spec = importlib.util.spec_from_file_location("evf", "elo_vs_factors.py")
evf = importlib.util.module_from_spec(spec); spec.loader.exec_module(evf)

# 驗證只取『有身價資料』的世界盃(2006 起);1998/2002 無身價,不納入驗證。
WC_YEARS=[2006,2010,2014,2018,2022]
GEO=pd.read_csv("data/country_geo.csv")
GEO={r['name']:(r['lat'],r['lon']) for _,r in GEO.iterrows()}

def hav(a,b):
    if a is None or b is None: return None
    R=6371.0; la1,lo1,la2,lo2=map(math.radians,[a[0],a[1],b[0],b[1]])
    h=math.sin((la2-la1)/2)**2+math.cos(la1)*math.cos(la2)*math.sin((lo2-lo1)/2)**2
    return R*2*math.atan2(math.sqrt(h),math.sqrt(1-h))

def build_all(df):
    # 休息天數(全史)
    last={}; hr=[]; ar=[]
    for _,r in df.iterrows():
        h,a,d=r['home_team'],r['away_team'],r['date']
        hr.append(min((d-last.get(h,d-pd.Timedelta(days=30))).days,30))
        ar.append(min((d-last.get(a,d-pd.Timedelta(days=30))).days,30))
        last[h]=last[a]=d
    df['rest_days_diff']=np.array(hr)-np.array(ar)
    # 場地相對:距離差、氣候(緯度)差
    td=[]; cd=[]
    for _,r in df.iterrows():
        v=GEO.get(r['country']); H=GEO.get(r['home_team']); A=GEO.get(r['away_team'])
        h_tr=hav(H,v); a_tr=hav(A,v)
        td.append((a_tr-h_tr) if (h_tr is not None and a_tr is not None) else 0.0)
        if v and H and A:
            cd.append(abs(A[0]-v[0])-abs(H[0]-v[0]))   # 客隊緯度差 - 主隊緯度差
        else: cd.append(0.0)
    df['travel_diff']=td; df['climate_diff']=cd
    # 身價差(若有 squad_values_all.csv):各隊各年身價,缺則 0(差為 0)
    vd=[]
    for _,r in df.iterrows():
        y=r['date'].year
        hv=VAL.get((r['home_team'],y)); av=VAL.get((r['away_team'],y))
        vd.append((hv-av) if (hv is not None and av is not None) else 0.0)
    df['value_diff']=vd
    df['elo_diff']=df['home_elo_pre']-df['away_elo_pre']
    df['notlose']=(df['home_score']>=df['away_score']).astype(int)
    df['result3']=np.where(df['home_score']>df['away_score'],2,np.where(df['home_score']==df['away_score'],1,0))
    return df

def load_values():
    """讀 squad_values_all.csv(全國家隊×每年身價);沒有就回空 dict。"""
    import os
    if not os.path.exists("squad_values_all.csv"): return {}
    v=pd.read_csv("squad_values_all.csv")
    return {(r['Team'],int(r['Year'])):float(r['Value_M']) for _,r in v.iterrows() if r['Value_M']>0}

def wc_start(df,y):
    m=df[(df['tournament']=='FIFA World Cup')&(df['date'].dt.year==y)]
    return m['date'].min()

print("計算 Elo 與場地相對特徵(全 49k 場,需一點時間)...")
VAL=load_values()
print(f"身價資料(squad_values_all.csv):{len(VAL)} 筆 (team,year)" if VAL else "身價資料:無(val 將恆為 0)")
df=pd.read_csv("data/international_results/results.csv")
df['date']=pd.to_datetime(df['date']); df=df.dropna(subset=['home_score','away_score']).sort_values('date').reset_index(drop=True)
df=evf.compute_elo(df); df=build_all(df)
odds,_=evf.load_scraped_odds()

FEATS={'travel_diff':'travel','climate_diff':'clim','rest_days_diff':'rest','value_diff':'val'}
combos=[['elo_diff']+list(c) for r in range(len(FEATS)+1) for c in itertools.combinations(FEATS,r)]

def run(features):
    accs=[]; inv=ret=bets=0
    for y in WC_YEARS:
        start=wc_start(df,y)
        train=df[df['date']<start]                      # 該屆開賽前的所有國際賽
        test=df[(df['tournament']=='FIFA World Cup')&(df['date'].dt.year==y)]
        if len(train)<500 or len(test)==0: continue
        # 準確率
        m=xgb.XGBClassifier(objective='binary:logistic',eval_metric='logloss',max_depth=3,n_estimators=80,random_state=42)
        m.fit(train[features],train['notlose'])
        accs.append(accuracy_score(test['notlose'],m.predict(test[features])))
        # ROI(三路)
        m3=xgb.XGBClassifier(objective='multi:softprob',num_class=3,eval_metric='mlogloss',max_depth=3,n_estimators=80,random_state=42)
        m3.fit(train[features],train['result3'])
        for _,row in test.iterrows():
            o=odds.get((y,frozenset([row['home_team'],row['away_team']])))
            if not o: continue
            ho=o.get(row['home_team']); ao=o.get(row['away_team'])
            if ho is None or ao is None: continue
            pa,pdr,ph=m3.predict_proba(pd.DataFrame([row[features]],columns=features))[0]
            if o['draw']:
                nl=1/(1/ho+1/o['draw']); evn=(ph+pdr)*nl-1; eva=pa*ao-1
                if evn>0.05 and evn>=eva: bets+=1;inv+=100;ret+=100*nl if row['result3'] in(1,2) else 0
                elif eva>0.05: bets+=1;inv+=100;ret+=100*ao if row['result3']==0 else 0
            else:
                evh=ph*ho-1; eva=pa*ao-1
                if evh>0.05 and evh>=eva: bets+=1;inv+=100;ret+=100*ho if row['result3']==2 else 0
                elif eva>0.05: bets+=1;inv+=100;ret+=100*ao if row['result3']==0 else 0
    roi=(ret-inv)/inv*100 if inv>0 else 0.0
    return np.mean(accs)*100, roi, bets

print("\n=== 全部比賽訓練 → 世界盃驗證(零洩漏時序;距離/氣候=場地相對)===")
print(f"{'準確率':>8}{'ROI':>10}{'下注':>6}  特徵組合")
print("-"*60)
res=[]
for f in combos:
    a,r,b=run(f); lab=' + '.join(['elo']+[FEATS[x] for x in f if x!='elo_diff'])
    res.append((a,r,b,lab))
for a,r,b,lab in sorted(res,key=lambda x:-x[0]):
    mark='  <=純Elo' if lab=='elo' else ''
    print(f"{a:>7.2f}%{r:>+9.2f}%{b:>5}  {lab}{mark}")
