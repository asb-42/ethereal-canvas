<script setup lang="ts">
import { computed } from 'vue'
import ProgressBar from 'primevue/progressbar'
import Tag from 'primevue/tag'

const props = defineProps<{
  status: string
  progress: { step: number; total: number }
  error?: string
  logs?: string[]
}>()

const percent = computed(() => {
  const { step, total } = props.progress
  if (!total) return 0
  return Math.min(100, Math.round((step / total) * 100))
})

const severity = computed(() => {
  switch (props.status) {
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
})
</script>

<template>
  <div class="field">
    <div class="row" style="align-items: center; justify-content: space-between">
      <Tag :value="props.status" :severity="severity" />
      <span class="muted" v-if="props.progress.total">
        step {{ props.progress.step }}/{{ props.progress.total }}
      </span>
    </div>
    <ProgressBar :value="percent" :showValue="false" />
    <small v-if="props.error" style="color: var(--p-red-400)">{{ props.error }}</small>
    <ul v-if="props.logs && props.logs.length" class="job-log">
      <li v-for="(line, index) in props.logs" :key="index" class="mono">{{ line }}</li>
    </ul>
  </div>
</template>
