import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer, normalizePath } from 'vite';
import { checkDocuments, expandFixtures } from './documents.mjs';

const root = fileURLToPath(new URL('.', import.meta.url));
const [input = 'examples/chicane.screen.json', ...extra] = process.argv.slice(2);
if (extra.length || !input.endsWith('.screen.json')) {
  throw new Error('Usage: pnpm preview <file.screen.json>');
}
const screenPath = resolve(input);
const fixturePath = screenPath.replace(/\.screen\.json$/, '.fixtures.json');

async function documents() {
  const screen = JSON.parse(await readFile(screenPath, 'utf8'));
  const fixtures = JSON.parse(await readFile(fixturePath, 'utf8'));
  checkDocuments(screen, fixtures);
  return { screen, fixtures: expandFixtures(fixtures) };
}

await documents();
const server = await createServer({
  root,
  configFile: false,
  resolve: { dedupe: ['react', 'react-dom', '@slaclab/canopy-react', '@carbon/react'] },
  server: { host: '127.0.0.1', port: Number(process.env.PREVIEW_PORT ?? 5173), strictPort: true },
  plugins: [{
    name: 'geecs-preview-documents',
    configureServer(server) {
      server.watcher.add([screenPath, fixturePath]);
      server.middlewares.use('/preview-documents.json', async (_req, res) => {
        res.setHeader('Content-Type', 'application/json');
        res.setHeader('Cache-Control', 'no-store');
        try {
          res.end(JSON.stringify(await documents()));
        } catch (err) {
          res.statusCode = 422;
          res.end(JSON.stringify({ error: err.message }));
        }
      });
    },
    handleHotUpdate({ file, server }) {
      if (file === normalizePath(screenPath) || file === normalizePath(fixturePath)) {
        server.ws.send({ type: 'full-reload' });
        return [];
      }
    },
  }],
});
await server.listen();
server.printUrls();
