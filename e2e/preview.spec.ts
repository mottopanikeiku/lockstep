import { expect, test } from '@playwright/test';
import { encodeShare } from '../src/game/share';
import { basics } from '../src/levels/basics';

const map = basics[0];

test('a same-tab preview preserves pending work until edited and never reappears on reload', async ({ page }) => {
  await page.clock.install({ time: new Date('2025-01-01T00:00:00Z') });
  await page.goto('./?view=map');
  const url = page.url();
  const link = `${url}#${await encodeShare(map.id, map.reference)}`;
  const editor = page.locator('.cm-content');
  await expect(editor).toContainText('threadIdx.x');
  await page.clock.pauseAt(new Date('2025-01-01T01:00:00Z'));
  await editor.press('ControlOrMeta+a');
  await page.keyboard.insertText('// unfinished Map');

  await page.goto(link);
  await expect(page.locator('.shared-note')).toBeVisible();
  await expect(page).toHaveURL(url);
  await editor.press('ControlOrMeta+z');
  await expect(editor).toContainText('a[i] + 10.0f');
  await page.reload();
  await expect(editor).toHaveText('// unfinished Map');

  await page.goto(link);
  await expect(page.locator('.shared-note')).toBeVisible();
  await editor.press('ControlOrMeta+a');
  await page.keyboard.insertText('// revised Map');
  await page.reload();
  await expect(editor).toHaveText('// revised Map');
  await expect(page.locator('.shared-note')).toHaveCount(0);
});

test('running the current draft while a link opens takes precedence over the late preview', async ({ page }) => {
  await page.goto('./');
  const editor = page.locator('.cm-content');
  await editor.press('ControlOrMeta+a');
  await page.keyboard.insertText(map.reference);
  await page.evaluate((hash) => {
    // Run after navigation starts, without waiting for decompression to finish.
    window.addEventListener('hashchange', () => document.getElementById('run')!.click(), { once: true });
    location.hash = hash;
  }, await encodeShare(map.id, map.starter));
  await expect(page.locator('#score .status')).toHaveText('solved');
  await expect(page).not.toHaveURL(/#/);
  await page.reload();
  await expect(editor).toContainText('a[i] + 10.0f');
});
