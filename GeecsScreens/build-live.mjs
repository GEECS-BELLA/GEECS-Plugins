import { build } from 'vite';
await build({
  base: './',
  resolve: { dedupe: ['react', 'react-dom', '@slaclab/canopy-react', '@carbon/react'] },
  build: { target: 'esnext', rolldownOptions: { input: ['operator.html', 'transport.html'] } },
});
