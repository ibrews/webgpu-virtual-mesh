import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  build: {
    outDir: 'dist-canyon',
    target: 'es2022',
    rollupOptions: {
      input: 'src/xr/canyon.ts',
      preserveEntrySignatures: 'strict',
      output: { entryFileNames: 'canyon-scene.js' },
    },
  },
});
