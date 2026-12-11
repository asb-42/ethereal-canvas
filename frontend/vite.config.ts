import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// The built SPA is committed as `frontend/dist` and served by FastAPI, with
// hash-based routing so no server rewrite is needed.
export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    proxy: {
      // Dev server talks to the running API (scripts/run_api.sh).
      '/v1': 'http://127.0.0.1:7861',
      '/health': 'http://127.0.0.1:7861',
      '/openapi.json': 'http://127.0.0.1:7861',
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
})
