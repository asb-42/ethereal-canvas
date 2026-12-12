<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import Button from 'primevue/button'
import Card from 'primevue/card'
import Textarea from 'primevue/textarea'
import Message from 'primevue/message'
import DynamicParameterForm from '../components/DynamicParameterForm.vue'
import ComponentStackEditor from '../components/ComponentStackEditor.vue'
import ModelPicker from '../components/ModelPicker.vue'
import TextEncoderPicker from '../components/TextEncoderPicker.vue'
import ProgressPanel from '../components/ProgressPanel.vue'
import { api } from '../api/client'
import type { AppliedComponent } from '../api/types'
import { useModelsStore } from '../stores/models'
import { useJobsStore } from '../stores/jobs'
import { useAssetsStore } from '../stores/assets'
import { buildBody, defaultParameters, firstTask } from '../utils/params'
import { useJobStream } from '../composables/useJobStream'

const models = useModelsStore()
const jobs = useJobsStore()
const assetsStore = useAssetsStore()
const stream = useJobStream()

// Parameters carried over from the asset library ("Modify in Generate").
const pending = ref<Record<string, unknown> | null>(null)
const applied = ref<AppliedComponent[]>([])

const modelId = ref('')
const prompt = ref('')
const encoder = ref('stock')
const parameters = ref<Record<string, unknown>>({})
const imageUrl = ref('')
const error = ref('')

const model = computed(() => models.byId(modelId.value))
const schema = computed(() => model.value?.parameters_schema ?? [])
const busy = computed(() => stream.status.value === 'queued' || stream.status.value === 'running')

// Components belong to a family, so they reset when the model changes —
// except when a carried composition sets the model deliberately.
let skipModelReset = false
watch(modelId, () => {
  if (skipModelReset) {
    skipModelReset = false
    return
  }
  applied.value = []
})

function applyPending(fields: typeof schema.value): void {
  const base = defaultParameters(fields)
  parameters.value = pending.value ? { ...base, ...pending.value } : base
}

watch(schema, applyPending)

watch(
  () => models.usable,
  (list) => {
    if (!modelId.value && list.length) modelId.value = list[0].id
  },
)

onMounted(async () => {
  const carried = assetsStore.takePending()
  if (carried) {
    if (typeof carried.prompt === 'string') prompt.value = carried.prompt
    if (typeof carried.text_encoder === 'string') encoder.value = carried.text_encoder
    const rest = { ...carried }
    delete rest.task
    delete rest.prompt
    delete rest.engine
    delete rest.model_id
    if (Array.isArray(carried.components)) {
      applied.value = carried.components as AppliedComponent[]
    }
    delete rest.components
    pending.value = rest
    if (typeof carried.model_id === 'string') {
      skipModelReset = true
      modelId.value = carried.model_id
    }
  }
  if (!models.loaded) await models.load()
  if (!modelId.value && models.usable.length) modelId.value = models.usable[0].id
  applyPending(schema.value)
})

async function submit(): Promise<void> {
  if (!model.value || !prompt.value.trim()) return
  error.value = ''
  imageUrl.value = ''
  const task = firstTask(model.value.tasks, ['text_to_image', 'compose', 'edit'])
  const extras: Record<string, unknown> = {
    task,
    prompt: prompt.value,
    text_encoder: encoder.value,
    model: model.value.id,
  }
  if (applied.value.length) extras.components = applied.value
  const body = buildBody(parameters.value, extras)
  try {
    const job = await jobs.submit(body)
    stream.connect(job.id, {
      onEvent: (event) => {
        if (event.type === 'done') {
          const filename = event.data?.result?.filename as string | undefined
          if (filename) {
            api
              .fileObjectUrl(filename)
              .then((url) => {
                imageUrl.value = url
              })
              .catch((err) => {
                error.value = String(err)
              })
          }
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
</script>

<template>
  <div class="page">
    <Card>
      <template #title>Generate</template>
      <template #content>
        <div class="field">
          <label>Model</label>
          <ModelPicker v-model="modelId" />
          <small v-if="model" class="muted">{{ model.notes }}</small>
        </div>

        <div class="field">
          <label>Prompt</label>
          <Textarea v-model="prompt" rows="3" autoResize placeholder="Describe the image…" />
        </div>

        <div class="row" style="margin-bottom: 0.85rem">
          <div class="field" style="margin: 0">
            <label>Text encoder</label>
            <TextEncoderPicker v-model="encoder" />
          </div>
        </div>

        <DynamicParameterForm v-model="parameters" :schema="schema" :disabled="busy" />

        <ComponentStackEditor v-if="model" v-model="applied" :family="model.family" />

        <div class="row" style="margin-top: 1rem">
          <Button
            label="Generate"
            icon="pi pi-sparkles"
            data-testid="generate-btn"
            :disabled="busy || !prompt.trim()"
            @click="submit"
          />
          <small class="muted" v-if="models.error">{{ models.error }}</small>
        </div>

        <ProgressPanel
          v-if="stream.status.value !== 'idle'"
          :status="stream.status.value"
          :progress="stream.progress.value"
          :error="error"
          :logs="stream.logs.value"
        />
        <Message v-else-if="error" severity="error" :closable="false">{{ error }}</Message>

        <div class="result">
          <img v-if="imageUrl" :src="imageUrl" alt="generated image" data-testid="result-image" />
        </div>
      </template>
    </Card>
  </div>
</template>
