#!/usr/bin/env python
"""E2E: открывает дашборд в Chromium, делает скриншоты всех разделов, ловит ошибки страницы.
Запуск: python scripts/e2e_screenshots.py [URL] [папка_скриншотов]   (сервер streamlit уже запущен)"""
import sys
from pathlib import Path
from playwright.sync_api import sync_playwright

url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8501"
out = Path(sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "screenshots")
out.mkdir(exist_ok=True)
TABS = ["Динамика", "Разрезы", "Воронка и эскалации", "Сбои агента", "AS-IS и качество данных"]
errors = []
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1500, "height": 1000})
    pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    pg.on("console", lambda m: errors.append(f"console.error: {m.text}") if m.type == "error" else None)
    pg.goto(url, wait_until="networkidle")
    pg.wait_for_selector(".kpi", timeout=60000)
    pg.wait_for_timeout(2500)

    def check(name):
        exc = pg.locator("[data-testid='stException']").count()
        if exc:
            errors.append(f"{name}: исключение Streamlit на странице: {pg.locator('[data-testid=stException]').first.inner_text()[:300]}")

    pg.screenshot(path=out / "01_kpi_overview.png", full_page=False)
    check("обзор")
    pg.set_viewport_size({"width": 1500, "height": 3600})
    for i, t in enumerate(TABS, start=2):
        pg.get_by_role("tab", name=t).click()
        pg.wait_for_timeout(2500)
        check(t)
        pg.screenshot(path=out / f"0{i}_{['trends','segments','funnel','failures','asis_quality'][i-2]}.png", full_page=True)
    # фильтры: выбираем канал, категорию, период
    pg.set_viewport_size({"width": 1500, "height": 1000})
    pg.get_by_role("tab", name="Динамика").click()
    pg.get_by_text("14 дней", exact=True).click()
    pg.wait_for_timeout(3000)
    check("период 14 дней")
    pg.screenshot(path=out / "07_period_14d.png", full_page=False)
    body = pg.inner_text("body")
    for bad in ["Traceback", "NameError", "KeyError", "ValueError", "TypeError", "AttributeError", "·"]:
        if bad in body:
            errors.append(f"в тексте страницы найдено: {bad}")
    b.close()
print("ОШИБКИ:" if errors else "Ошибок на странице нет.")
for e in errors:
    print(" -", e)
sys.exit(1 if errors else 0)
