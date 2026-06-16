"""
爬 Transfermarkt 各屆世界盃『每隊當年全隊身價』,輸出 squad_values_by_year.csv,
讓 elo_vs_factors.py 的 val(身價差)在 2006-2022 各屆都有【真實歷史】資料。

作法(關鍵):一定要用每隊的 saison_id 賽季頁,才是當年的歷史身價;
  參賽頁本身顯示的是現值(已驗證,不可用)。
  1. 參賽頁 -> 取每隊的 (隊名, slug, club_id)。
  2. 逐隊載入 /{slug}/kader/verein/{id}/saison_id/{year}/plus/1,
     把球員身價欄(td.rechts.hauptlink,用 textContent)加總 = 該隊當年身價。

只做 2006-2022:Transfermarkt 的身價追蹤約 2005 年後才完整,1998/2002 沒有歷史資料。
身價值是「當年該隊所有徵召球員」的加總(>23 人),作為強弱代理值,各隊各年算法一致。

⚠️ 需要 Chrome + Selenium,約 160 頁、跑 10-15 分鐘。請自己跑或用 Remote Control:
       ! python scrape_values.py
"""
import re
import time
import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from webdriver_manager.chrome import ChromeDriverManager

WM_CODE = {2006: 'WM06', 2010: 'WM10', 2014: 'WM14', 2018: 'WM18', 2022: 'WM22'}
PART_URL = "https://www.transfermarkt.com/weltmeisterschaft-{year}/teilnehmer/pokalwettbewerb/{code}"
SQUAD_URL = "https://www.transfermarkt.com/{slug}/kader/verein/{cid}/saison_id/{year}/plus/1"
OUT_FILE = "squad_values_by_year.csv"

# Transfermarkt 國名 -> results.csv 國名
NAME_FIX = {
    'USA': 'United States', 'Korea, South': 'South Korea', 'IR Iran': 'Iran',
    'Cote d\'Ivoire': "Côte d'Ivoire", 'China': 'China PR', 'Czech Republic': 'Czechia',
    'Turkiye': 'Turkey',
}


def setup_driver():
    opts = Options()
    opts.add_argument("--disable-blink-features=AutomationControlled")
    opts.add_experimental_option("excludeSwitches", ["enable-automation"])
    opts.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
    return webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=opts)


def fix(name):
    name = (name or "").strip()
    return NAME_FIX.get(name, name)


def to_m(txt):
    m = re.search(r"€\s*([\d.,]+)\s*(bn|m|k)", txt or "")
    if not m:
        return 0.0
    num = float(m.group(1).replace(',', ''))
    return num * 1000 if m.group(2) == 'bn' else (num if m.group(2) == 'm' else num / 1000)


def get_participants(driver, year, code):
    """回傳 [(隊名, slug, club_id), ...] —— 取自參賽頁的隊伍連結。"""
    driver.get(PART_URL.format(year=year, code=code))
    time.sleep(5)
    out, seen = [], set()
    # 參賽表的每列:國旗 title = 國名;隊伍連結 href 含 /verein/<id>
    rows = driver.find_elements(By.CSS_SELECTOR, "table.items > tbody > tr")
    for r in rows:
        flags = r.find_elements(By.CSS_SELECTOR, "img.flaggenrahmen")
        if not flags:
            continue
        team = fix(flags[0].get_attribute('title'))
        links = r.find_elements(By.CSS_SELECTOR, "a[href*='/verein/']")
        href = links[0].get_attribute('href') if links else ""
        m = re.search(r"/([^/]+)/(?:startseite|kader|spielplan)/verein/(\d+)", href)
        if not team or not m or team in seen:
            continue
        seen.add(team)
        out.append((team, m.group(1), m.group(2)))
    return out


def squad_total(driver, slug, cid, year):
    """載入該隊該年賽季頁,加總球員身價(百萬歐元)。"""
    driver.get(SQUAD_URL.format(slug=slug, cid=cid, year=year))
    time.sleep(3.5)
    total = 0.0
    for cell in driver.find_elements(By.CSS_SELECTOR, "table.items > tbody > tr td.rechts.hauptlink"):
        total += to_m(cell.get_attribute('textContent'))
    return round(total, 1)


def main():
    driver = setup_driver()
    all_rows, per_year = [], {}
    try:
        for year, code in WM_CODE.items():
            print(f"\n===== {year} ({code}) =====")
            try:
                teams = get_participants(driver, year, code)
            except Exception as e:
                print(f"  ⚠️ 參賽頁失敗,跳過 {year}: {type(e).__name__}: {e}")
                per_year[year] = 0
                continue
            print(f"  參賽 {len(teams)} 隊,逐隊抓身價...")
            n = 0
            for team, slug, cid in teams:
                try:
                    val = squad_total(driver, slug, cid, year)
                except Exception:
                    val = 0.0
                if val > 0:
                    all_rows.append({'Year': year, 'Team': team, 'Value_M': val})
                    n += 1
                    print(f"    ✅ {team:<22} €{val:.0f}M")
                else:
                    print(f"    ⚠️ {team:<22} 無身價(略過)")
            per_year[year] = n
    finally:
        driver.quit()

    print("\n===== 各屆結果 =====")
    for y in WM_CODE:
        print(f"  {y}: {per_year.get(y, 0)} 隊")
    if all_rows:
        pd.DataFrame(all_rows).to_csv(OUT_FILE, index=False, encoding='utf-8-sig')
        print(f"\n🎉 已存 {len(all_rows)} 列 -> {OUT_FILE}")
    else:
        print("\n❌ 完全沒抓到。")


if __name__ == "__main__":
    main()
