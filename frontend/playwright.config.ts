import { defineConfig } from '@playwright/test'

// E2E runs the built SPA served by FastAPI, against deterministic stub
// engines (EC_ENGINE=stub), so no GPU or weights are required.
const port = Number(process.env.EC_E2E_PORT ?? 7862)
const python = process.env.EC_PYTHON ?? 'python3'
const baseURL = `http://127.0.0.1:${port}`

export default defineConfig({
  testDir: './e2e',
  timeout: 60_000,
  expect: { timeout: 20_000 },
  use: { baseURL, trace: 'on-first-retry' },
  webServer: {
    command:
      `EC_ENGINE=stub EC_API_HOST=127.0.0.1 EC_API_PORT=${port} ` +
      `"${python}" -m uvicorn modules.api.server:app ` +
      `--host 127.0.0.1 --port ${port}`,
    cwd: '..',
    url: `${baseURL}/health`,
    reuseExistingServer: !process.env.CI,
    timeout: 120_000,
  },
})