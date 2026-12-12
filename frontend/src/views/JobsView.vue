<script setup lang="ts">
import { onMounted, onUnmounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import Button from 'primevue/button'
import Card from 'primevue/card'
import DataTable from 'primevue/datatable'
import Column from 'primevue/column'
import Tag from 'primevue/tag'
import type { Job, JobStatus } from '../api/types'
import { useJobsStore } from '../stores/jobs'

const jobs = useJobsStore()
const router = useRouter()
const timer = ref<number | null>(null)

function severity(status: JobStatus): string {
  switch (status) {
    case 'done':
      return 'success'
    case 'failed':
      return 'danger'
    case 'cancelled':
      return 'warn'
    case 'running':
      return 'info'
    default:
      return 'secondary'
  }
}

function progressText(job: Job): string {
  if (!job.progress.total) return ''
  return `${job.progress.step}/${job.progress.total}`
}

function assetId(job: Job): string | null {
  const result = job.result as { asset_id?: string; files?: { asset_id?: string }[] } | null
  return result?.asset_id ?? result?.files?.[0]?.asset_id ?? null
}

function viewAsset(job: Job): void {
  const id = assetId(job)
  if (id) router.push({ name: 'assets', query: { asset: id } })
}

onMounted(() => {
  void jobs.refresh()
  timer.value = window.setInterval(() => void jobs.refresh(), 3000)
})
onUnmounted(() => {
  if (timer.value !== null) window.clearInterval(timer.value)
})
</script>

<template>
  <div class="page">
    <Card>
      <template #title>Jobs</template>
      <template #content>
        <div class="row" style="margin-bottom: 0.75rem">
          <Button label="Refresh" icon="pi pi-refresh" severity="secondary" @click="jobs.refresh" />
          <small class="muted">One job runs at a time; the rest queue.</small>
        </div>

        <DataTable :value="jobs.jobs" dataKey="id" size="small" scrollable scrollHeight="60vh" data-testid="jobs-table">
          <Column field="prompt" header="Prompt">
            <template #body="{ data }">
              <span>{{ data.prompt || data.task }}</span>
            </template>
          </Column>
          <Column field="task" header="Task" />
          <Column field="status" header="Status">
            <template #body="{ data }">
              <Tag :value="data.status" :severity="severity(data.status)" />
              <div v-if="data.error" class="mono" style="color: var(--p-red-400); margin-top: 0.2rem">
                {{ data.error }}
              </div>
            </template>
          </Column>
          <Column header="Progress">
            <template #body="{ data }">
              <span class="mono">{{ progressText(data) }}</span>
            </template>
          </Column>
          <Column field="id" header="Job" style="max-width: 10rem">
            <template #body="{ data }">
              <span class="mono">{{ data.id }}</span>
            </template>
          </Column>
          <Column header="Actions">
            <template #body="{ data }">
              <Button
                v-if="data.status === 'done' && assetId(data)"
                label="View asset"
                icon="pi pi-image"
                size="small"
                text
                @click="viewAsset(data)"
              />
              <Button
                v-if="data.status === 'queued' || data.status === 'running'"
                label="Cancel"
                size="small"
                severity="warning"
                text
                @click="jobs.cancel(data.id)"
              />
              <Button
                v-else-if="data.status === 'failed' || data.status === 'cancelled'"
                label="Retry"
                size="small"
                text
                @click="jobs.retry(data.id)"
              />
            </template>
          </Column>
        </DataTable>
      </template>
    </Card>
  </div>
</template>
