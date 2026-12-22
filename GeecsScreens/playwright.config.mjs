import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests',
  use: { baseURL: 'http://127.0.0.1:5417' },
  webServer: [{
    command: 'node preview.mjs',
    env: { PREVIEW_PORT: '5417' },
    url: 'http://127.0.0.1:5417',
  }, {
    command: 'node preview.mjs examples/example.overview.json',
    env: { PREVIEW_PORT: '5418' },
    url: 'http://127.0.0.1:5418',
  }, {
    command: 'node preview.mjs tests/data/regression.overview.json',
    env: { PREVIEW_PORT: '5419' },
    url: 'http://127.0.0.1:5419',
  }, {
    command: 'node build-live.mjs && pnpm exec vite preview --host 127.0.0.1 --port 5420 --strictPort',
    url: 'http://127.0.0.1:5420/operator.html',
  }],
});
