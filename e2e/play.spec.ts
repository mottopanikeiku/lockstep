import { expect, test, type Page } from '@playwright/test';
import { encodeShare } from '../src/game/share';
import { advancedLevels } from '../src/levels/advanced';
import { basics } from '../src/levels/basics';
import { sharedLevels } from '../src/levels/shared';

const map = basics[0];

async function edit(page: Page, code: string) {
  await page.locator('.cm-content').click();
  await page.keyboard.press('ControlOrMeta+a');
  await page.keyboard.insertText(code);
}

async function solveMap(page: Page) {
  await edit(page, map.reference);
  await page.locator('#run').click();
  await expect(page.locator('#score .status')).toHaveText('solved');
}

async function openLevel(page: Page, title: string) {
  await page.locator('#level-button').click();
  await page.locator('#level-list').getByText(title, { exact: true }).click();
  await expect(page.locator('h1')).toHaveText(title);
}

test('resetting an untouched starter or changing the theme preserves another tab’s solution', async ({ page, context }) => {
  const older = await context.newPage();
  await older.goto('./');
  await expect(older.locator('h1')).toHaveText('Map');
  await page.goto('./');
  await solveMap(page);
  const dialogs: string[] = [];
  older.on('dialog', async (d) => {
    dialogs.push(d.message());
    await d.dismiss();
  });
  await older.locator('#reset').click();
  expect(dialogs).toEqual([]);
  await older.locator('#theme').click();
  const theme = await older.locator('html').getAttribute('data-theme');
  await page.reload();
  await expect(page.locator('html')).toHaveAttribute('data-theme', theme!);
  await expect(page.locator('.cm-content')).toContainText('a[i] + 10.0f');
  await page.locator('#level-button').click();
  await expect(page.locator('#level-list button').filter({ hasText: 'Zip' })).toBeEnabled();
});

test('confirming reset of an older draft opens rather than erases the new save', async ({ page, context }) => {
  await page.goto('./');
  await solveMap(page);
  const older = await context.newPage();
  await older.goto('./');
  await expect(older.locator('.cm-content')).toContainText('a[i] + 10.0f');
  await edit(page, '// newer work');
  await page.locator('#run').click();
  await older.locator('#theme').click();
  older.once('dialog', (d) => d.accept());
  await older.locator('#reset').click();
  await expect(older.locator('.cm-content')).toHaveText('// newer work');
  await page.reload();
  await expect(page.locator('.cm-content')).toHaveText('// newer work');

  page.once('dialog', (d) => d.accept());
  await page.locator('#reset').click();
  await page.locator('.cm-content').press('ControlOrMeta+z');
  await page.reload();
  await expect(page.locator('.cm-content')).toHaveText(map.starter, { useInnerText: true });
  await openLevel(page, 'Zip');
});

test('undo cannot cross a reload or a change of level, but still undoes edits', async ({ page }) => {
  await page.goto('./');
  await solveMap(page);
  await edit(page, '// Map draft');
  await openLevel(page, 'Zip');
  await edit(page, '// Zip draft');
  await openLevel(page, 'Map');
  const code = page.locator('.cm-content');
  await page.reload();
  await expect(code).toHaveText('// Map draft');
  await code.press('ControlOrMeta+z');
  await expect(code).toHaveText('// Map draft');
  await openLevel(page, 'Zip');
  await code.press('ControlOrMeta+z');
  await expect(code).toHaveText('// Zip draft');
  await edit(page, '// revision');
  await code.press('ControlOrMeta+z');
  await expect(code).toHaveText('// Zip draft');
  await page.reload();
  await expect(code).toHaveText('// Zip draft');
  await openLevel(page, 'Map');
  await expect(code).toHaveText('// Map draft');
});

test('a share is a snapshot, not a replacement for later edits or level choices', async ({ page, context }) => {
  await page.goto('./');
  await solveMap(page);
  await page.locator('#share').click();
  await expect(page).toHaveURL(/#map\//);
  const link = page.url();
  await edit(page, '// later Map draft');
  await expect(page).not.toHaveURL(/#map\//);
  await page.reload();
  await expect(page.locator('.cm-content')).toHaveText('// later Map draft');

  const incoming = await context.newPage();
  await incoming.goto(link);
  await expect(incoming.locator('.shared-note')).toBeVisible();
  await incoming.locator('.cm-content').press('ControlOrMeta+z');
  await expect(incoming.locator('.cm-content')).toContainText('a[i] + 10.0f');
  await incoming.reload();
  await expect(incoming.locator('.cm-content')).toHaveText('// later Map draft');

  await openLevel(page, 'Zip');
  await page.locator('#share').click();
  await expect(page).toHaveURL(/#zip\//);
  await openLevel(page, 'Map');
  await expect(page).not.toHaveURL(/#zip\//);
  await page.reload();
  await expect(page.locator('h1')).toHaveText('Map');
  await expect(page.locator('.cm-content')).toHaveText('// later Map draft');
});

test('switching levels and reloading flush pending edits before the debounce fires', async ({ page }) => {
  await page.clock.install({ time: new Date('2025-01-01T00:00:00Z') });
  await page.goto('./');
  await solveMap(page);
  await page.clock.pauseAt(new Date('2025-01-01T01:00:00Z'));
  await edit(page, '// unfinished Map');
  await openLevel(page, 'Zip');
  await edit(page, '// unfinished Zip');
  await page.reload();
  await expect(page.locator('.cm-content')).toHaveText('// unfinished Zip');
  await openLevel(page, 'Map');
  await expect(page.locator('.cm-content')).toHaveText('// unfinished Map');
});

test('blocked storage still allows solving, unlocking and revisiting a draft', async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(window, 'localStorage', {
      get() { throw new DOMException('Storage denied', 'SecurityError'); },
    });
  });
  await page.goto('./');
  await expect(page.locator('#storage-warning')).toBeVisible();
  await solveMap(page);
  await page.getByRole('button', { name: /Next: Zip/ }).click();
  await expect(page.locator('h1')).toHaveText('Zip');
  await openLevel(page, 'Map');
  await expect(page.locator('.cm-content')).toContainText('a[i] + 10.0f');
});

test('Map explains both the counterexample and a one-ulp mismatch', async ({ page }) => {
  await page.goto('./');
  await edit(page, map.reference.replace('a[i]', 'i'));
  await page.locator('#run').click();
  await expect(page.locator('#problem')).toContainText('Second input');
  await expect(page.locator('#outputs')).toContainText('32 of 32 wrong');
  await edit(page, map.reference.replace('10.0f', '10.000001f'));
  await page.locator('#run').click();
  const detail = 'out[0] should be 10 but is 10.000001';
  await expect(page.locator('#problem')).toContainText(`${detail} (6 wrong values)`);
  await expect(page.locator('#outputs li').first()).toHaveText(detail);
});

test('clicking the fallback lane on a sparse load follows it to the full store', async ({ page }) => {
  await page.goto('./');
  await edit(page, map.reference.replace('out[i] = a[i]', `float v = a[i];
  if (i == 7 || i == 8) v = a[i];
  out[i] = v`));
  await page.locator('#run').click();
  await page.locator('#access-peak').click();
  const lane = page.getByRole('slider', { name: 'Follow an active lane' });
  await lane.press('End');
  await expect(lane).toHaveAttribute('aria-valuenow', '31');
  await page.locator('#access-next').click();
  await expect(lane).toHaveAttribute('aria-valuemin', '7');
  await expect(lane).toHaveAttribute('aria-valuemax', '8');
  await expect(lane).toHaveAttribute('aria-valuenow', '7');
  const width = await lane.evaluate((el) => el.clientWidth);
  await lane.click({ position: { x: 48 + (width - 48) * 7.5 / 32, y: 16 } });
  await page.locator('#access-next').click();
  await expect(lane).toHaveAttribute('aria-valuetext', /Lane 7 writes out\[7\]/);
});

const matrices = [...sharedLevels, ...advancedLevels];
for (const [id, width] of [['axis-sum', 390], ['softmax', 390], ['softmax', 320]] as const) {
  const level = matrices.find((l) => l.id === id)!;
  test(`${level.title} scrolls inside the figure and keeps the last column visible at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 844 });
    await page.goto(`./#${await encodeShare(level.id, level.reference)}`);
    await expect(page.locator('h1')).toHaveText(level.title);
    await page.locator('#run').click();
    await expect(page.locator('#score .status')).toHaveText('solved');
    await page.locator('#access-peak').click();
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(width);
    const fig = page.locator('.mem').filter({ hasText: 'input' });
    await fig.scrollIntoViewIfNeeded();
    const point = await fig.evaluate((el) => {
      el.scrollLeft = el.scrollWidth;
      const rect = el.querySelector('canvas')!.getBoundingClientRect();
      return { x: rect.right - 2, y: rect.top + 1 };
    });
    await page.mouse.move(point.x, point.y);
    const tip = page.locator('.tooltip');
    await expect(tip).toBeVisible();
    await expect(tip).toContainText(`row 0, col ${id === 'axis-sum' ? 255 : 127}`);

    if (id === 'softmax') {
      const last = await fig.locator('canvas').evaluate((canvas) => {
        canvas.scrollIntoView({ block: 'end', inline: 'end' });
        const rect = canvas.getBoundingClientRect();
        return { x: rect.right - 2, y: rect.bottom - 2 };
      });
      expect(last.y).toBeGreaterThan(830);
      await page.mouse.move(last.x, last.y);
      await expect(tip).toContainText('row 15, col 127');
      await expect(tip).toBeVisible();
      const box = (await tip.boundingBox())!;
      expect(box.x).toBeGreaterThanOrEqual(0);
      expect(box.x + box.width).toBeLessThanOrEqual(width);
      expect(box.y).toBeGreaterThanOrEqual(0);
      expect(box.y + box.height).toBeLessThan(last.y);
    }
  });
}
