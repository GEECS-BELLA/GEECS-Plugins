import { copyFile, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { expect, test } from '@playwright/test';
import { loadOverview } from '../check.mjs';

test('an overview resolves ordered, reusable screens with isolated fixture selection', async ({ page }) => {
  const dir = await mkdtemp(join(tmpdir(), 'assembly-'));
  const file = name => join(dir, name);
  const save = (name, value) => writeFile(file(name), JSON.stringify(value));
  try {
    for (const name of ['position', 'signal']) {
      for (const suffix of ['screen', 'fixtures']) {
        await copyFile(new URL('../examples/steering-s1.' + suffix + '.json', import.meta.url),
          file(name + '.' + suffix + '.json'));
      }
    }
    const path = file('bench.overview.json');
    await save('bench.overview.json', { title: 'Bench', initial: 'pair', elements: [
      { label: 'Pair', assembly: 'pair' }, { label: 'Single', assembly: 'single' },
    ] });
    await save('single.assembly.json', { title: 'Single instrument', components: ['position'] });
    for (const components of [[], ['position', 'position'], ['../outside']]) {
      await save('pair.assembly.json', { title: 'Pair', components });
      await expect(loadOverview(path)).rejects.toThrow(/unique sibling/);
    }
    await save('pair.assembly.json', { title: 'Instrument pair', components: ['signal', 'position'] });
    let watched;
    const data = await loadOverview(path, files => { watched = files; });
    expect(watched).toContain(file('position.fixtures.json'));
    expect(data.panels.pair.components.map(c => c.id)).toEqual(['signal', 'position']);
    await page.route('**/preview-documents.json', r => r.fulfill({ json: data }));
    await page.goto('/');
    const pickers = page.getByLabel('Offline fixture');
    await expect(pickers).toHaveCount(2);
    await pickers.last().selectOption({ index: 1 });
    await page.reload();
    await expect(pickers.first()).toHaveValue('0');
    await expect(pickers.last()).toHaveValue('1');
    await page.getByRole('button', { name: 'Single' }).click();
    await expect(page.getByRole('heading', { name: 'Single instrument' })).toBeVisible();
    await expect(pickers).toHaveCount(1);
  } finally {
    await rm(dir, { recursive: true, force: true });
  }
});
