<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import Button from 'primevue/button'
import Card from 'primevue/card'
import InputNumber from 'primevue/inputnumber'
import Message from 'primevue/message'
import SelectButton from 'primevue/selectbutton'
import Textarea from 'primevue/textarea'
import ProgressPanel from '../components/ProgressPanel.vue'
import TextEncoderPicker from '../components/TextEncoderPicker.vue'
import { api } from '../api/client'
import { useJobsStore } from '../stores/jobs'
import { useModelsStore } from '../stores/models'
import { buildBody } from '../utils/params'
import { useJobStream } from '../composables/useJobStream'

const jobs = useJobsStore()
const models = useModelsStore()
const stream = useJobStream()

const modes = [
  { label: 'Text → Video', value: 'text_to_video' },
  { label: 'Image → Video', value: 'image_to_video' },
]
const mode = ref('text_to_video')
const prompt = ref('')
const seed = ref<number | null>(null)
const duration = ref(5)
const encoder = ref('stock')
const file = ref<File | null>(null)
const videoUrl = ref('')
const audioUrl = ref('')
const error = ref('')
const videoEl = ref<HTMLVideoElement | null>(null)

const busy = computed(
  () => stream.status.value === 'queued' || stream.status.value === 'running',
)
const videoModels = computed(() =>
  models.models.filter(
    (m) =>
      m.enabled &&
      m.available &&
      m.tasks.some((t) => t.endsWith('_to_video')),
  ),
)

function onFile(event: Event): void {
  const input = event.target as HTMLInputElement
  file.value = input.files?.[0] ?? null
}

async function submit(): Promise<void> {
  if (!prompt.value.trim()) return
  if (mode.value === 'image_to_video' && !file.value) {
    error.value = 'Image-to-video needs a start image.'
    return
  }
  error.value = ''
  videoUrl.value = ''
  audioUrl.value = ''
  const spec = buildBody(
    { duration_s: duration.value, seed: seed.value },
    { task: mode.value, prompt: prompt.value, text_encoder: encoder.value },
  )
  try {
    let job
    if (mode.value === 'image_to_video' && file.value) {
      const form = new FormData()
      form.append('spec', JSON.stringify(spec))
      form.append('file', file.value)
      job = (await api.submitJobUpload(form)).job
      jobs.upsert(job)
    } else {
      job = await jobs.submit(spec)
    }
    stream.connect(job.id, {
      onEvent: (event) => {
        if (event.type !== 'done') return
        const files = (event.data?.result?.files ?? []) as Array<{
          filename: string
          kind: string
        }>
        const video = files.find((f) => f.kind === 'video')
        const audio = files.find((f) => f.kind === 'audio')
        if (video) {
          api.fileObjectUrl(video.filename).then((url) => {
            videoUrl.value = url
          })
        }
        if (audio) {
          api.fileObjectUrl(audio.filename).then((url) => {
            audioUrl.value = url
          })
        }
      },
      onEnd: () => {
        void jobs.refresh()
      },
    })
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  }
}

function exportFrame(): void {
  const video = videoEl.value
  if (!video) return
  const canvas = document.createElement('canvas')
  canvas.width = video.videoWidth || 160
  canvas.height = video.videoHeight || 120
  const ctx = canvas.getContext('2d')
  if (!ctx) return
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
  const link = document.createElement('a')
  link.href = canvas.toDataURL('image/png')
  link.download = `frame_${Date.now()}.png`
  link.click()
}

onMounted(() => {
  if (!models.loaded) void models.load()
})
</script>

<template>
  <div class="page">
    <Card>
      <template #title>Video</template>
      <template #subtitle>
        <span class="muted">Text-to-video and image-to-video, equal in priority to image generation.</span>
      </template>
      <template #content>
        <Message v-if="!videoModels.length" severity="info" :closable="false" style="margin-bottom: 1rem">
          No video model is enabled in the registry yet (MiniMax H3 is planned). With
          <span class="mono">EC_ENGINE=stub</span> the server returns a deterministic test clip; with an
          H3 runtime installed and enabled, this view uses it.
        </Message>

        <div class="field">
          <label>Mode</label>
          <SelectButton v-model="mode" :options="modes" optionLabel="label" optionValue="value" />
        </div>

        <div class="field">
          <label>Prompt</label>
          <Textarea v-model="prompt" rows="3" autoResize placeholder="Describe the shot, motion and sound…" />
        </div>

        <div v-if="mode === 'image_to_video'" class="field">
          <label>Start image</label>
          <input type="file" accept="image/png,image/jpeg" @change="onFile" />
        </div>

        <div class="row" style="margin-bottom: 1rem">
          <div class="field" style="margin: 0">
            <label>Duration (s)</label>
            <InputNumber v-model="duration" :min="4" :max="15" :showButtons="true" />
          </div>
          <div class="field" style="margin: 0">
            <label>Seed (optional)</label>
            <InputNumber v-model="seed" :useGrouping="false" placeholder="random" />
          </div>
          <div class="field" style="margin: 0">
            <label>Text encoder</label>
            <TextEncoderPicker v-model="encoder" />
          </div>
        </div>

        <div class="row">
          <Button
            label="Generate video"
            icon="pi pi-video"
            data-testid="generate-video-btn"
            :disabled="busy || !prompt.trim()"
            @click="submit"
          />
        </div>

        <ProgressPanel
          v-if="stream.status.value !== 'idle'"
          :status="stream.status.value"
          :progress="stream.progress.value"
          :error="error"
          :logs="stream.logs.value"
        />
        <Message v-else-if="error" severity="error" :closable="false">{{ error }}</Message>

        <div v-if="videoUrl" class="result">
          <video ref="videoEl" :src="videoUrl" controls crossOrigin="anonymous" data-testid="result-video" />
          <div class="row" style="margin-top: 0.5rem">
            <Button label="Export frame as PNG" icon="pi pi-camera" severity="secondary" @click="exportFrame" />
          </div>
        </div>
        <div v-if="audioUrl" style="margin-top: 0.75rem">
          <div class="muted">Generated audio</div>
          <audio :src="audioUrl" controls />
        </div>
      </template>
    </Card>
  </div>
</template>