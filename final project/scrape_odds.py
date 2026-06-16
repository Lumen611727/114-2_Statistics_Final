"""
爬 BetExplorer 各屆世界盃賠率(主勝/和局/客勝)+ 比分,輸出 wc_odds_betexplorer.csv
供 elo_vs_factors.py 的 ROI 使用。

為什麼用 BetExplorer(而非 OddsPortal):
  - 賠率直接放在 data-odd 屬性裡,好抓、不會出現「主勝==和局」的毀損。
  - 同一頁就有比分,且是逐屆的世界盃頁面,不會混進會外賽。

⚠️ 需要 Chrome + Selenium,且 BetExplorer 有反爬蟲(可能跳驗證碼)。
   請『自己』在終端機互動式執行,才能手動過驗證碼:

       ! python scrape_odds.py

若某一屆抓到 0 筆(版面可能已改),會把該頁存成 debug_<year>.html,回報後一起調選擇器。
"""
import re
import time
import pandas as pd
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.chrome import ChromeDriverManager

# 要爬的屆數。越早的賠率 BetExplorer 越可能沒收錄 —— 空的會自動略過並列在總表。
YEARS = [1990, 1994, 1998, 2002, 2006, 2010, 2014, 2018, 2022]
URL = "https://www.betexplorer.com/football/world/world-cup-{year}/results/"
OUT_FILE = "wc_odds_betexplorer.csv"


def setup_driver():
    opts = Options()
    opts.add_argument("--disable-blink-features=AutomationControlled")
    opts.add_experimental_option("excludeSwitches", ["enable-automation"])
    opts.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
    return webdriver.Chrome(service=Service(ChromeDriverManager().install()), options=opts)


def _wait_table(driver, year):
    try:
        WebDriverWait(driver, 15).until(
            EC.presence_of_element_located((By.CLASS_NAME, "table-main")))
    except Exception:
        print(f"  {year} 頁面載入逾時(可能要過驗證碼)。")
        time.sleep(8)  # 留時間讓你手動處理


def _collect(driver, year, data, seen):
    """解析目前載入頁面的賽事列,新賽事(去重後)加入 data。"""
    # 2026 版面:每場是 <a class="in-match">Home - Away</a>,
    # 賠率在同一 <tr> 的三個 td.table-main__odds(值為文字內容,非 data-odd 屬性)。
    for a_el in driver.find_elements(By.CSS_SELECTOR, "a.in-match"):
        try:
            teams_text = a_el.text.strip()           # "France - Croatia"
            if " - " not in teams_text:
                continue
            home, away = [t.strip() for t in teams_text.split(" - ", 1)]
            key = (home, away)
            if key in seen:
                continue

            tr = a_el.find_element(By.XPATH, "./ancestor::tr[1]")
            odds_tds = tr.find_elements(By.CSS_SELECTOR, "td.table-main__odds")
            if len(odds_tds) < 3:
                continue
            h = (odds_tds[0].text or "").strip()
            d = (odds_tds[1].text or "").strip()
            a = (odds_tds[2].text or "").strip()
            if not (h and d and a):
                continue

            try:
                score = tr.find_element(By.CSS_SELECTOR, "td.h-text-center a").text.strip()
            except Exception:
                score = ""

            seen.add(key)
            data.append({
                'Year': year, 'Home': home, 'Away': away, 'Score': score,
                'Home_Odds': h, 'Draw_Odds': d, 'Away_Odds': a,
            })
            print(f"  ✅ {home} {score} {away} -> {h}/{d}/{a}")
        except Exception:
            continue


def scrape_year(driver, year):
    base = URL.format(year=year)
    print(f"\n--- {year} 年: {base} ---")
    driver.get(base)
    _wait_table(driver, year)

    # BetExplorer 把每屆拆成多個『階段(stage)』分頁:預設頁只有 FINAL(淘汰賽),
    # 小組賽在 ?stage=<id> 連結裡。先列舉所有階段,逐一造訪、去重,才能拿到全部 64 場。
    stage_ids = []
    for a_el in driver.find_elements(By.CSS_SELECTOR, "a[href*='stage=']"):
        href = a_el.get_attribute('href') or ""
        m = re.search(r'stage=([A-Za-z0-9]+)', href)
        if m and m.group(1) not in stage_ids:
            stage_ids.append(m.group(1))

    data, seen = [], set()
    # 先抓預設頁(FINAL 階段,已載入)
    _collect(driver, year, data, seen)
    # 再逐一抓其餘階段(用乾淨的 ?stage=<id>,不帶 activecountry 以免被單一國家過濾)
    for sid in stage_ids:
        driver.get(f"{base}?stage={sid}")
        _wait_table(driver, year)
        time.sleep(2)
        _collect(driver, year, data, seen)

    print(f"  {year}: 階段數 {len(stage_ids) + 1},共抓到 {len(data)} 場")
    if not data:
        with open(f"debug_{year}.html", "w", encoding="utf-8") as f:
            f.write(driver.page_source)
        print(f"  ❌ {year} 抓到 0 筆,已存 debug_{year}.html")
    return data


def main():
    driver = setup_driver()
    all_data = []
    per_year = {}          # 每屆抓到幾場(0 = 空)
    try:
        for year in YEARS:
            try:
                rows = scrape_year(driver, year)
            except Exception as e:
                # 單一年份出錯(逾時/版面異常/被擋)不應中斷其他年份
                print(f"  ⚠️ {year} 發生例外,跳過: {type(e).__name__}: {e}")
                rows = []
            per_year[year] = len(rows)
            all_data += rows
            time.sleep(4)  # 禮貌延遲,避免被封
    finally:
        driver.quit()

    # 各屆狀態總表(空年份在這裡一目了然)
    print("\n===== 各屆結果 =====")
    got = [y for y in YEARS if per_year.get(y, 0) > 0]
    empty = [y for y in YEARS if per_year.get(y, 0) == 0]
    for y in YEARS:
        n = per_year.get(y, 0)
        print(f"  {y}: {n} 場" + ("" if n else "   ← 空(略過,不影響其他年)"))
    print(f"成功 {len(got)} 屆: {got}   空 {len(empty)} 屆: {empty}")

    if all_data:
        df = pd.DataFrame(all_data).drop_duplicates(subset=['Year', 'Home', 'Away'])
        df.to_csv(OUT_FILE, index=False, encoding='utf-8-sig')
        print(f"\n🎉 已存 {len(df)} 場(僅含有資料的年份) -> {OUT_FILE}")
        # 健檢:賠率三欄應彼此不同
        dup = (df['Home_Odds'].astype(str) == df['Draw_Odds'].astype(str)).sum()
        print(f"健檢: 主勝==和局 的列數 = {dup}（應接近 0)")
        if empty:
            print(f"提醒: {empty} 這幾屆是空的。可只重跑它們(把 YEARS 改成 {empty} 再執行),"
                  f"或直接用現有年份做分析 —— elo_vs_factors.py 會自動只用有賠率的年份。")
    else:
        print("\n❌ 完全沒抓到任何年份的資料,請看 debug_*.html 或回報錯誤。")


if __name__ == "__main__":
    main()
