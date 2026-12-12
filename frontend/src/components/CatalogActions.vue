<script setup lang="ts">
import { onMounted, ref, watch } from 'vue'
import Button from 'primevue/button'
import Tag from 'primevue/tag'
import { api } from '../api/client'
import type { LicenseInfo } from '../api/types'

// Shows a model/component's licence and terms, records acceptance, and starts
// a background weight download. Replaces the manual accept script for UI users.
const props = defineProps<{
  itemId: string
  license: LicenseInfo
  allowDownload?: boolean
  checkStatus?: boolean
}>()
const emit = defineEmits<{ (e: 'changed'): void }>()

const present = ref(false)
const accepted = ref(props.license.accepted)
const downloading = ref(false)
const status = ref('')
const error = ref('')
let timer: number | null = null

watch(
  () => props.license.accepted,
  (value) => {
    accepted.value = value
  },
)

onMounted(async () => {
  if (props.checkStatus === false) return
  try {
    const snapshot = await api.catalogDownloadStatus(props.itemId)
    present.value = Boolean(snapshot.present)
    if (snapshot.status === 'downloading') {
      downloading.value = true
      status.value = snapshot.message ?? 'downloading…'
      poll()
    }
  } catch {
    /* offline / not reachable */
  }
})

async function accept(): Promise<void> {
  error.value = ''
  try {
    await api.catalogAccept(props.itemId)
    accepted.value = true
    emit('changed')
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  }
}

async function download(): Promise<void> {
  error.value = ''
  try {
    const snapshot = await api.catalogDownload(props.itemId)
    downloading.value = true
    status.value = snapshot.message ?? 'starting…'
    poll()
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  }
}

function poll(): void {
  if (timer !== null) return
  timer = window.setInterval(async () => {
    try {
      const snapshot = await api.catalogDownloadStatus(props.itemId)
      status.value = snapshot.message ?? snapshot.status
      present.value = Boolean(snapshot.present)
      if (snapshot.status !== 'downloading') {
        downloading.value = false
        if (timer !== null) {
          window.clearInterval(timer)
          timer = null
        }
        emit('changed')
      }
    } catch {
      /* keep polling */
    }
  }, 2000)
}
</script>

<template>
  <div style="min-width: 12rem">
    <div v-if="props.license.name">
      <a :href="props.license.url || undefined" target="_blank" rel="noopener">
        {{ props.license.name }}
      </a>
    </div>
    <div v-else-if="props.license.url">
      <a :href="props.license.url" target="_blank" rel="noopener">upstream model card ↗</a>
    </div>
    <div v-else class="muted">no upstream link known</div>

    <div class="row" style="gap: 0.35rem; margin-top: 0.25rem; align-items: center">
      <Tag v-if="present" value="on disk" severity="success" />
      <Tag
        v-else-if="accepted"
        :value="props.license.requires_review ? 'accepted (unverified)' : 'accepted'"
        :severity="props.license.requires_review ? 'warn' : 'info'"
      />
      <Tag v-else-if="props.license.requires_review" value="terms unverified" severity="warn" />
      <Button
        v-if="!accepted"
        label="Accept"
        size="small"
        @click="accept"
      />
      <Button
        v-if="accepted && !present && props.allowDownload !== false"
        label="Download"
        size="small"
        severity="secondary"
        :loading="downloading"
        @click="download"
      />
    </div>
    <small v-if="props.license.requires_review && !accepted" class="muted">
      This checkout has no verified licence name. Read the upstream card first; accepting
      records that you did, and is marked unverified.
    </small>
    <small v-if="status" class="muted">{{ status }}</small>
    <small v-if="error" style="color: var(--p-red-400)">{{ error }}</small>
  </div>
</template>
