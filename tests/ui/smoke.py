import asyncio, os, sys
from playwright.async_api import async_playwright
URL = "http://localhost:8765/sub/pawhearth/"
OUT = "/workspace/petfinder-fur-good/docs/screenshots"
os.makedirs(OUT, exist_ok=True)

async def verdict(page):
    v = await page.inner_text("section:has-text('Verification result')")
    return " | ".join(l for l in v.splitlines() if l.strip())[:600]

async def main():
    errors = []
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        ctx = await b.new_context(viewport={"width": 1366, "height": 900}, accept_downloads=True)
        page = await ctx.new_page()
        page.on("dialog", lambda d: asyncio.ensure_future(d.accept()))
        page.on("console", lambda m: errors.append("console:" + m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append("pageerror:" + str(e)))
        page.on("requestfailed", lambda r: errors.append("reqfail:" + r.url))
        await page.goto(URL); await page.evaluate("localStorage.clear()"); await page.reload()
        await page.wait_for_selector("text=Daily Care Check-In")
        await page.wait_for_timeout(500)
        # cold-start genuine (no history), quick submit
        await page.click("text=Sample A"); await page.click("text=Submit check-in"); await page.wait_for_timeout(300)
        print("COLD genuine quick:", await verdict(page))
        # cold-start genuine, 12 s spent
        await page.click("text=Reset my data"); await page.wait_for_timeout(300); await page.wait_for_timeout(12000)
        await page.click("text=Sample B"); await page.click("text=Submit check-in"); await page.wait_for_timeout(300)
        print("COLD genuine 12s:", await verdict(page))
        # demo history
        await page.click("text=Reset my data"); await page.wait_for_timeout(300)
        await page.click("text=Load 7-day demo history"); print("ledger after history:", await page.evaluate("JSON.parse(localStorage.getItem('pawhearth.ledger.v1')).events.length"))
        await page.wait_for_timeout(12000)
        await page.click("text=Sample A"); await page.click("text=Submit check-in"); await page.wait_for_timeout(300)
        print("HISTORY genuine 12s:", await verdict(page))
        await page.click("details summary"); await page.wait_for_timeout(200)
        print("FEATURES:", " | ".join((await page.inner_text("details")).splitlines())[:1500])
        await page.screenshot(path=OUT + "/01_checkin_genuine.png", full_page=True)
        if await page.locator("text=Download Impact Share Card").count():
            async with page.expect_download() as d:
                await page.click("text=Download Impact Share Card")
            dl = await d.value; await dl.save_as("/tmp/share.png"); print("share card bytes", os.path.getsize("/tmp/share.png"))
        await page.click("text=Sample A"); await page.click("text=Submit check-in"); await page.wait_for_timeout(300)
        print("DUPLICATE re-upload:", await verdict(page))
        for label in ["Burst script", "Recycled photo", "Regular cadence"]:
            await page.click("button:has-text('" + label + "')"); await page.wait_for_timeout(400)
            print("ATTACK", label, ":", await verdict(page))
            sim = await page.evaluate("window.__pawhearthLastSim")
            print("   injected:", [(round(s["p"], 4), s["status"]) for s in sim])
        await page.screenshot(path=OUT + "/02_checkin_attack.png", full_page=True)
        await page.click("button:has-text('Off · genuine owner')")
        # rescue
        await page.click("role=tab[name='Rescue Pool & Risk Scorer']")
        await page.wait_for_selector("text=Score Any New Pet")
        print("catalog cards", await page.locator("article").count())
        open("/tmp/rescue.txt", "w").write(await page.inner_text("main"))
        await page.screenshot(path=OUT + "/03_rescue.png", full_page=False)
        # premium
        await page.click("role=tab[name='Premium Care Studio']")
        await page.wait_for_selector("text=Premium Care Studio")
        await page.click("button:has-text('Sample C')"); await page.wait_for_timeout(300)
        await page.screenshot(path=OUT + "/04_premium.png", full_page=True)
        await page.locator("button:has-text('Unlock for RM 12')").first.click()
        await page.wait_for_selector("text=Simulated Demo Checkout — No Real Charge")
        await page.click("text=Complete simulated purchase"); await page.wait_for_timeout(1000)
        yb = page.locator("button:has-text('Download PNG')")
        print("yearbook download enabled:", await yb.is_enabled())
        async with page.expect_download() as d: await yb.click()
        dl = await d.value; await dl.save_as("/tmp/yearbook.png"); print("yearbook bytes", os.path.getsize("/tmp/yearbook.png"))
        await page.click("button:has-text('Milestone card')")
        async with page.expect_download() as d: await yb.click()
        dl = await d.value; await dl.save_as("/tmp/milestone.png"); print("milestone bytes", os.path.getsize("/tmp/milestone.png"))
        await page.click("button:has-text('Unlock full coach report')")
        await page.click("text=Complete simulated purchase"); await page.wait_for_timeout(1000)
        print("coach unlocked:", await page.locator("text=Honest limitation").is_visible())
        await page.screenshot(path=OUT + "/04b_premium_unlocked.png", full_page=True)
        await page.click("role=tab[name='Sponsor & Unit Economics']")
        await page.wait_for_selector("text=Unit Economics Simulator")
        await page.screenshot(path=OUT + "/05_sponsor.png", full_page=True)
        await page.click("role=tab[name='Model Card & Validation']")
        await page.wait_for_selector("text=Model Card & Validation"); await page.wait_for_timeout(800)
        print("images", await page.evaluate("[...document.images].map(i => [i.getAttribute('src'), i.naturalWidth])"))
        await page.screenshot(path=OUT + "/06_modelcard.png", full_page=True)
        m = await ctx.new_page(); await m.set_viewport_size({"width": 390, "height": 844})
        for h in ["", "#rescue", "#premium", "#sponsor", "#model"]:
            await m.goto(URL + h); await m.wait_for_timeout(900)
            print("mobile", h or "#checkin", await m.evaluate("[document.documentElement.scrollWidth, window.innerWidth]"))
        await m.screenshot(path=OUT + "/07_mobile_rescue.png", full_page=False)
        await b.close()
    print("ERRORS:", errors)
asyncio.run(main())
