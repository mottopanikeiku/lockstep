import { expect, test } from '@playwright/test';

test('loads the game and solves level 1', async ({ page }) => {
  const errors: string[] = [];
  page.on('pageerror', (e) => errors.push(e.message));
  await page.goto('./');
  await expect(page.locator('h1')).toHaveText('Map');
  await expect(page.locator('.intro')).toContainText('A CUDA kernel is a function');

  await page.locator('.cm-content').click();
  await page.keyboard.press('ControlOrMeta+a');
  await page.keyboard.insertText(
    '__global__ void map(const float* a, float* out) {\n  int i = threadIdx.x;\n  out[i] = a[i] + 10.0f;\n}\n',
  );
  await page.getByRole('button', { name: /^Run/ }).click();

  await expect(page.locator('#problem')).toContainText('All three scores match par.');
  await expect(page.locator('#score .status')).toHaveText('solved');
  await expect(page.locator('#outputs')).toContainText('all 32 values match');
  await expect(page.locator('#step-info')).toContainText('step 4 of 4');

  // Play starts over from the first step and stops at the last one.
  await page.getByRole('button', { name: 'Play' }).click();
  await expect(page.getByRole('button', { name: 'Pause' })).toBeVisible();
  await expect(page.getByRole('button', { name: 'Play' })).toBeVisible();
  await expect(page.locator('#step-info')).toContainText('step 4 of 4');

  // Stepping moves through the trace and highlights the source line.
  await page.getByRole('button', { name: 'Step back' }).click();
  await expect(page.locator('#step-info')).toContainText('store out');
  await expect(page.locator('.cm-step-line')).toHaveText('  out[i] = a[i] + 10.0f;');

  // The timeline and the global shortcut must not both step on the same key.
  await page.locator('#timeline').press('Alt+ArrowLeft');
  await expect(page.locator('#step-info')).toContainText('step 2 of 4');

  // The load and store tie. Peak finds the load, and its selected lane follows the store.
  await page.getByRole('button', { name: /Peak/ }).click();
  const lane = page.getByRole('slider', { name: 'Follow an active lane' });
  await lane.press('End');
  await expect(lane).toHaveAttribute('aria-valuetext', /Lane 31 reads a\[31\].*sector 3, word 7/);
  await page.getByRole('button', { name: 'Next memory access' }).click();
  await expect(lane).toHaveAttribute('aria-valuetext', /Lane 31 writes out\[31\]/);
  await lane.press('Home');
  await expect(lane).toHaveAttribute('aria-valuetext', /Lane 0 writes out\[0\].*sector 0, word 0/);

  // A shared link opens the same code in a fresh page.
  await page.getByRole('button', { name: 'Share' }).click();
  await expect(page).toHaveURL(/#map\/[A-Za-z0-9_-]+$/);
  const fresh = await page.context().newPage();
  await fresh.goto(page.url());
  await expect(fresh.locator('.shared-note')).toBeVisible();
  await expect(fresh.locator('.cm-content')).toContainText('out[i] = a[i] + 10.0f;');
  expect(errors).toEqual([]);
});
