import { expect, test } from '@playwright/test'

// Golden flows against the built SPA served by FastAPI, with deterministic
// stub engines (EC_ENGINE=stub). No GPU, weights or network calls.
test('app shell loads', async ({ page }) => {
  await page.goto('/')
  await expect(page.getByText('Ethereal Canvas').first()).toBeVisible()
})

test('generate produces an image through the job queue', async ({ page }) => {
  await page.goto('/')
  await page.locator('textarea').first().fill('a lighthouse in fog')
  await page.getByTestId('generate-btn').click()
  await expect(page.getByTestId('result-image')).toBeVisible({ timeout: 30_000 })
})

test('jobs view lists jobs', async ({ page }) => {
  await page.goto('/#/jobs')
  await expect(page.getByText('Jobs').first()).toBeVisible()
  await expect(page.locator('.p-datatable')).toBeVisible()
})

test('video view produces a playable clip', async ({ page }) => {
  await page.goto('/#/video')
  await page.locator('textarea').first().fill('a paper boat drifting downstream')
  await page.getByTestId('generate-video-btn').click()
  await expect(page.getByTestId('result-video')).toBeVisible({ timeout: 30_000 })
})

test('models view shows the registry and licences', async ({ page }) => {
  await page.goto('/#/models')
  await expect(page.getByText('Qwen-Image 2.1').first()).toBeVisible()
  // the licence name is shown (and links to the upstream terms)
  await expect(page.getByText('Qwen Research License Agreement').first()).toBeVisible()
})

test('generate view offers the component stack', async ({ page }) => {
  await page.goto('/')
  await expect(page.getByText('Components (LoRA / VAE / refiner)')).toBeVisible()
})

test('components view lists registry components', async ({ page }) => {
  await page.goto('/#/components')
  await expect(page.getByTestId('components-table')).toBeVisible()
  await expect(page.getByText('demo-lora-a').first()).toBeVisible()
})

test('model manager view loads without scanning', async ({ page }) => {
  await page.goto('/#/model-manager')
  await expect(page.getByText('Models already on this machine')).toBeVisible()
  await expect(page.getByTestId('scan-btn')).toBeVisible()
  await expect(page.getByText('candidates')).toBeVisible()
})

test('assets view lists a generated asset', async ({ page }) => {
  await page.goto('/')
  await page.locator('textarea').first().fill('asset shelf test')
  await page.getByTestId('generate-btn').click()
  await expect(page.getByTestId('result-image')).toBeVisible({ timeout: 30_000 })
  await page.goto('/#/assets')
  await expect(page.getByTestId('assets-table')).toBeVisible()
  const row = page.getByText('asset shelf test').first()
  await expect(row).toBeVisible({ timeout: 15_000 })
  await row.click()
  await expect(page.getByRole('button', { name: 'Use in Edit' })).toBeVisible()
})