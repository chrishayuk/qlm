"""Optional offline layout regression with local headless Chromium. Run from the bundle."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import json,sys
root=Path.cwd()
with sync_playwright() as pw:
    local=list(Path.home().glob("Library/Caches/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-mac-*/chrome-headless-shell"))
    browser=pw.chromium.launch(headless=True,executable_path=str(sorted(local)[-1]) if local else None)
    for width,height in [(1440,950),(1024,900),(390,844)]:
        ctx=browser.new_context(viewport={'width':width,'height':height},offline=True)
        page=ctx.new_page();page.set_default_timeout(12000)
        errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto((root/'REPORT.html').as_uri())
        state=page.evaluate("""() => ({
            tables:document.querySelectorAll('table').length,
            headings:document.querySelectorAll('h2').length,
            figures:document.querySelectorAll('figure').length,
            absent:[...document.querySelectorAll('a[href^="#"]')].filter(a=>!document.getElementById(a.getAttribute('href').slice(1))).map(a=>a.href),
            overflow:document.documentElement.scrollWidth-window.innerWidth,
            scrollTables:[...document.querySelectorAll('.table')].filter(x=>x.scrollWidth>x.clientWidth+2).length,
            plot:[...document.querySelectorAll('svg text')].every(t=>{const r=t.getBoundingClientRect(),s=t.ownerSVGElement.getBoundingClientRect();return r.left>=s.left-1&&r.right<=s.right+1}),
            offsite:[...document.links].filter(a=>a.protocol!=='file:').length,
            links:[...document.links].map(a=>a.getAttribute('href')).filter(x=>!x.startsWith('#'))
        })""")
        files=state.pop('links')
        for link in files:
            p=(root/link).resolve()
            assert p.is_relative_to(root) and p.is_file(),link
        state.update(width=width,links=len(files),errors=errors)
        print(json.dumps(state),flush=True)
        assert not errors and state['tables']==18 and state['headings']==11 and state['figures']==3 and not state['absent'] and state['overflow']==0 and state['plot'] and not state['offsite']
        if len(sys.argv)>1:
            page.screenshot(path=f'{sys.argv[1]}/first-{width}.png')
            if width==1440:
                for i,fig in enumerate(page.locator('figure').all()):fig.screenshot(path=f'{sys.argv[1]}/fig-{i}.png')
        page.goto((root/'examples/graphs.html').as_uri())
        assert page.locator('.changed').count()==2
        assert page.evaluate('document.documentElement.scrollWidth === window.innerWidth')
        for a in page.locator('a').all():
            q=a.get_attribute('href')
            if q.startswith('#'):assert page.locator(q).count()==1
            else:assert (root/'examples'/q).resolve().is_file(),q
        first=page.locator('details').first
        first.locator('summary').first.click()
        assert not first.evaluate('x=>x.open')
        print(json.dumps({'syntax_viewer':True,'width':width,'details':page.locator("details").count()}),flush=True)
        ctx.close()
    browser.close()
