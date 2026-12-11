import { defineConfig } from '@playwright/test';

export default defineConfig({
  testDir: './tests',
  use: { baseURL: 'http://127.0.0.1:5417' },
  webServer: [{
    command: 'node preview.mjs',
    env: { PREVIEW_PORT: '5417' },
    url: 'http://127.0.0.1:5417',
  }, {
    command: 'node preview.mjs examples/transport.overview.json',
    env: { PREVIEW_PORT: '5418' },
    url: 'http://127.0.0.1:5418',
  }],
});
