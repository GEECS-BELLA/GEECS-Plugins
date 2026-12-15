import { fixtureRelay } from './fixture-relay.mjs';
import { loadDocuments, loadOverview } from './check.mjs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createServer, normalizePath } from 'vite';
import { expandFixtures } from './documents.mjs';

const root = fileURLToPath(new URL('.', import.meta.url));
const [input = 'examples/chicane.screen.json', ...extra] = process.argv.slice(2);
const overview = input.endsWith('.overview.json');
if (extra.length || (!overview && !input.endsWith('.screen.json'))) {
  throw new Error('Usage: pnpm preview <file.screen.json|file.overview.json>');
}
const screenPath = resolve(input);
const fixturePath = screenPath.replace(/\.screen\.json$/, '.fixtures.json');

let watched = new Set([normalizePath(screenPath)]);
async function documents() {
  function watch(files) {
    watched = new Set(files.map(normalizePath));
  }
  if (overview) return loadOverview(screenPath, watch);
  watch([screenPath, fixturePath]);
  const { screen, fixtures } = await loadDocuments(screenPath);
  return { screen, fixtures: expandFixtures(fixtures) };
}

await documents();
const server = await createServer({
  root,
  configFile: false,
  resolve: { dedupe: ['react', 'react-dom', '@slaclab/canopy-react', '@carbon/react'] },
  server: { fs: { allow: [root, resolve(root,'../GEECS-Schemas/geecs_schemas/screen_ir'), resolve(root,'../GeecsWebTheme/geecs_web_theme/static'), resolve(root,'../GeecsControlRoom/geecs_control_room/static')] }, host: '127.0.0.1', port: Number(process.env.PREVIEW_PORT ?? 5173), strictPort: process.env.PREVIEW_PORT !== '0' },
  plugins: [{
    name: 'geecs-preview-documents',
    configureServer(server) {
      server.middlewares.use(fixtureRelay);
      server.watcher.add(dirname(screenPath));
      // Vite's legacy hot-update hook handles edits; also recover on file creation or removal.
      const reload = file => {
        if (watched.has(normalizePath(file))) server.ws.send({ type: 'full-reload' });
      };
      server.watcher.on('add', reload).on('unlink', reload);
      server.middlewares.use('/preview-documents.json', async (_req, res) => {
        res.setHeader('Content-Type', 'application/json');
        res.setHeader('Cache-Control', 'no-store');
        try {
          const data = await documents();
          res.end(JSON.stringify(data));
        } catch (err) {
          res.statusCode = 422;
          res.end(JSON.stringify({ error: err.message }));
        }
      });
    },
    handleHotUpdate({ file, server }) {
      if (watched.has(file)) {
        server.ws.send({ type: 'full-reload' });
        return [];
      }
    },
  }],
});
await server.listen();
server.printUrls();
