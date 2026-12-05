import { after, before, test } from 'node:test';
import assert from 'node:assert/strict';
import type { Browser, Page } from 'playwright';
import type { Server } from 'node:http';
import { launch, openPage, startServer } from './harness';

let server: Server;
let base: string;
let browser: Browser;

before(async () => {
  const s = await startServer();
  server = s.server;
  base = s.url;
  browser = await launch();
});

after(async () => {
  await browser?.close();
  server?.close();
});

async function ready(page: Page): Promise<void> {
  await page.waitForSelector('body[data-ready="true"]', { timeout: 15000 });
}

test('boots, tokenizes the default prompt and shows the four steps', async () => {
  const { page, errors } = await openPage(browser, base);
  await ready(page);
  assert.ok((await page.locator('#tokens .chip').count()) > 3);
  assert.ok((await page.locator('#embedding .bar-row').count()) > 0);
  assert.ok((await page.locator('#attention table.attn').count()) === 1);
  assert.ok((await page.locator('#next .bar-row').count()) === 10);
  assert.deepEqual(errors, []);
  await page.close();
});

test('typing a new prompt updates the tokens', async () => {
  const { page } = await openPage(browser, base);
  await ready(page);
  await page.fill('#prompt', 'Bonjour');
  await page.waitForFunction(() => document.getElementById('continuation')?.textContent === 'Bonjour');
  assert.ok((await page.locator('#tokens .chip').count()) > 0);
  await page.close();
});

test('sampling appends a token to the continuation', async () => {
  const { page } = await openPage(browser, base);
  await ready(page);
  await page.fill('#prompt', 'Le chat');
  const before = await page.textContent('#continuation');
  await page.click('#sample');
  await page.waitForFunction((b) => document.getElementById('continuation')?.textContent !== b, before);
  assert.ok((await page.textContent('#chosen'))?.length);
  await page.close();
});

test('the French switch translates the page and persists', async () => {
  const { page } = await openPage(browser, base);
  await ready(page);
  await page.click('#lang');
  assert.equal(await page.getAttribute('html', 'lang'), 'fr');
  assert.match((await page.textContent('#s1')) ?? '', /Jetons/);
  await page.reload();
  await ready(page);
  assert.equal(await page.getAttribute('html', 'lang'), 'fr');
  await page.close();
});

test('clicking a token selects it for the embedding view', async () => {
  const { page } = await openPage(browser, base);
  await ready(page);
  const chips = page.locator('#tokens .chip');
  await chips.nth(1).click();
  assert.equal(await chips.nth(1).getAttribute('aria-pressed'), 'true');
  await page.close();
});
