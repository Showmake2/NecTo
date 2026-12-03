// Optional development check: requires Playwright and an installed Chromium browser.
// Usage: node web/tests/browser_smoke.cjs URL BROWSER_EXECUTABLE OUTPUT_DIRECTORY
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');
(async () => {
  const [url, executablePath, output] = process.argv.slice(2);
  fs.mkdirSync(output, {recursive: true});
  const browser = await chromium.launch({executablePath, headless:true, args:['--use-angle=swiftshader']});
  const errors=[], external=[];
  try {
    const page=await browser.newPage({viewport:{width:1440,height:1100}});
    page.on('pageerror', error=>errors.push(error.message));
    page.on('request', request=>{if(!request.url().startsWith(url)&&!request.url().startsWith('data:')&&!request.url().startsWith('blob:'))external.push(request.url());});
    await page.goto(url, {waitUntil:'networkidle'});
    await page.locator('#example').click();
    await page.locator('#structure-name').filter({hasText:'1UBQ.pdb'}).waitFor();
    assert.equal(await page.locator('#viewer canvas').count(),1,'The offline 3Dmol viewer must create a canvas');
    await page.locator('#residue').selectOption('A:27');
    await page.locator('#mutant').selectOption('R');
    await page.locator('#add').click();
    assert.match(await page.locator('#mutations').inputValue(),/A,27,,K,R/);
    assert.equal(await page.locator('#score').isDisabled(),true,'A missing checkpoint must disable inference');
    await page.screenshot({path:path.join(output,'desktop.png'),fullPage:true});
    await page.setViewportSize({width:390,height:844});
    await page.reload({waitUntil:'networkidle'});
    await page.locator('#example').click();
    await page.locator('#structure-name').filter({hasText:'1UBQ.pdb'}).waitFor();
    const size=await page.evaluate(()=>({scroll:document.documentElement.scrollWidth,width:innerWidth}));
    assert.ok(size.scroll<=size.width+1,'The mobile page must not overflow horizontally');
    await page.screenshot({path:path.join(output,'mobile.png'),fullPage:true});
    assert.deepEqual(errors,[],'Uncaught browser exceptions');
    assert.deepEqual(external,[],'The local UI must not require external assets');
    const result={passed:true,uncaught_exceptions:errors,external_requests:external,desktop:'desktop.png',mobile:'mobile.png',real_model_forward:false};
    fs.writeFileSync(path.join(output,'receipt.json'),JSON.stringify(result,null,2));
    process.stdout.write(JSON.stringify(result));
  } finally { await browser.close(); }
})().catch(error=>{process.stderr.write(error.stack);process.exitCode=1;});
