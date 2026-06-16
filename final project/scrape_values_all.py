"""
大規模身價爬蟲:所有(出現在世界盃的)國家隊 × 每年(2005-2022)的全隊身價。
輸出 squad_values_all.csv(Year, Team, Value_M)。供 elo_all_train.py 的 val 因素使用。

特性:可中斷續跑 —— 每抓一筆就 append 到 CSV,已抓過的 (Team,Year) 自動跳過。
被擋/斷線就直接重跑本檔,會接著沒做完的繼續。

⚠️ Transfermarkt 反爬,需在你機器上跑(或 Remote Control):  ! python scrape_values_all.py
⚠️ 約 100 隊 × 18 年 ≈ 1800 頁,2-3 小時。身價資料 2005 年後才有。
"""
import re, time, os
import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from webdriver_manager.chrome import ChromeDriverManager

YEARS = list(range(2005, 2023))   # 2005-2022
PART_URL = "https://www.transfermarkt.com/weltmeisterschaft-{y}/teilnehmer/pokalwettbewerb/{c}"
WM = {2002:'WM02',2006:'WM06',2010:'WM10',2014:'WM14',2018:'WM18',2022:'WM22'}
SQUAD = "https://www.transfermarkt.com/{slug}/kader/verein/{cid}/saison_id/{y}/plus/1"
TEAMS_FILE = "teams_tm.csv"     # 隊伍->(slug,id) 快取
OUT = "squad_values_all.csv"
NAME_FIX = {'USA':'United States','Korea, South':'South Korea','IR Iran':'Iran',
 'Cote d\'Ivoire':"Côte d'Ivoire",'China':'China PR','Czech Republic':'Czechia','Turkiye':'Turkey'}

def drv():
    o=Options()
    o.add_argument("--disable-blink-features=AutomationControlled")
    o.add_experimental_option("excludeSwitches",["enable-automation"])
    o.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
    return webdriver.Chrome(service=Service(ChromeDriverManager().install()),options=o)
def fix(n): return NAME_FIX.get((n or '').strip(),(n or '').strip())
def to_m(t):
    m=re.search(r"€\s*([\d.,]+)\s*(bn|m|k)",t or ""); 
    if not m: return 0.0
    n=float(m.group(1).replace(',','')); return n*1000 if m.group(2)=='bn' else (n if m.group(2)=='m' else n/1000)

def get_teams(d):
    if os.path.exists(TEAMS_FILE):
        t=pd.read_csv(TEAMS_FILE); return {r['team']:(r['slug'],str(r['cid'])) for _,r in t.iterrows()}
    teams={}
    for y,c in WM.items():
        d.get(PART_URL.format(y=y,c=c)); time.sleep(5)
        for r in d.find_elements(By.CSS_SELECTOR,"table.items > tbody > tr"):
            fl=r.find_elements(By.CSS_SELECTOR,"img.flaggenrahmen")
            if not fl: continue
            team=fix(fl[0].get_attribute('title'))
            ln=r.find_elements(By.CSS_SELECTOR,"a[href*='/verein/']")
            if not team or not ln: continue
            m=re.search(r"/([^/]+)/(?:startseite|kader|spielplan)/verein/(\d+)",ln[0].get_attribute('href') or "")
            if m and team not in teams: teams[team]=(m.group(1),m.group(2))
        print(f"  收集隊伍中... {y}: 累計 {len(teams)} 隊")
    pd.DataFrame([{'team':t,'slug':s,'cid':c} for t,(s,c) in teams.items()]).to_csv(TEAMS_FILE,index=False,encoding='utf-8-sig')
    return teams

def squad_total(d,slug,cid,y):
    d.get(SQUAD.format(slug=slug,cid=cid,y=y)); time.sleep(3.2)
    return round(sum(to_m(c.get_attribute('textContent')) for c in
            d.find_elements(By.CSS_SELECTOR,"table.items > tbody > tr td.rechts.hauptlink")),1)

def main():
    done=set()
    if os.path.exists(OUT):
        ex=pd.read_csv(OUT); done={(r['Team'],int(r['Year'])) for _,r in ex.iterrows()}
        print(f"續跑:已完成 {len(done)} 筆")
    d=drv()
    try:
        teams=get_teams(d)
        print(f"共 {len(teams)} 隊 × {len(YEARS)} 年 = {len(teams)*len(YEARS)} 筆")
        for team,(slug,cid) in sorted(teams.items()):
            for y in YEARS:
                if (team,y) in done: continue
                try: v=squad_total(d,slug,cid,y)
                except Exception: v=0.0
                pd.DataFrame([{'Year':y,'Team':team,'Value_M':v}]).to_csv(
                    OUT,mode='a',header=not os.path.exists(OUT),index=False,encoding='utf-8-sig')
                done.add((team,y))
                if v>0: print(f"  {team} {y}: €{v:.0f}M")
    finally:
        d.quit()
    print(f"\n完成。總筆數約 {len(done)} -> {OUT}")

if __name__=="__main__":
    main()
