import { readFileSync } from 'node:fs';
import { defineConfig } from 'vitest/config';

export default defineConfig({
  base: '/lockstep/',
  plugins: [{
    name: 'lockstep-license',
    apply: 'build',
    generateBundle() {
      this.emitFile({ type: 'asset', fileName: 'LICENSE', source: readFileSync(new URL('./LICENSE', import.meta.url)) });
    },
  }],
  build: {
    target: 'es2022',
    license: { fileName: 'THIRD-PARTY-LICENSES.md' },
    rolldownOptions: { input: ['index.html', 'docs/warp-atlas/warp-atlas.html'] },
  },
  test: { include: ['test/**/*.test.ts'] },
});
