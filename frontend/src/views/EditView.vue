<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import Button from 'primevue/button'
import Card from 'primevue/card'
import Textarea from 'primevue/textarea'
import InputNumber from 'primevue/inputnumber'
import Select from 'primevue/select'
import Message from 'primevue/message'
import TextEncoderPicker from '../components/TextEncoderPicker.vue'
import { api } from '../api/client'
import { useModelsStore } from '../stores/models'
import { useJobsStore } from '../stores/jobs'
import { useAssetsStore } from '../stores/assets'

const models = useModelsStore()
const jobs = useJobsStore()
const assetsStore = useAssetsStore()

const file = ref<File | null>(null)
const fromAsset = ref<string | null>(null)
const lineageId = ref<string | null>(null)
const prompt = ref('')
const seed = ref<number | null>(null)
const encoder = ref('stock')
const resolution = ref(2048)
const busy = ref(false)
const error = ref('')
const imageUrl = ref('')

const resolutions = [
  { label: '1024 (faster)', value: 1024 },
  { label: '2048 (card recommended)', value: 2048 },
]

const model = computed(() => models.usable.find((m) => m.tasks.includes('edit')))

function onFile(event: Event): void {
  const input = event.target as HTMLInputElement
  file.value = input.files?.[0] ?? null
  // A manually chosen file is no longer the library asset, so drop the link.
  lineageId.value = null
  fromAsset.value = null
}

async function submit(): Promise<void> {
  if (!file.value || !prompt.value.trim()) return
  busy.value = true
  error.value = ''
  imageUrl.value = ''
  const form = new FormData()
  form.append('image', file.value)
  form.append('prompt', prompt.value)
  form.append('text_encoder', encoder.value)
  form.append('output_resolution', String(resolution.value))
  if (seed.value !== null) form.append('seed', String(seed.value))
  if (lineageId.value) form.append('lineage', lineageId.value)
  try {
    const result = await api.edit(form)
    imageUrl.value = await api.fileObjectUrl(result.filename)
    void jobs.refresh()
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  } finally {
    busy.value = false
  }
}

onMounted(async () => {
  if (!models.loaded) await models.load()
  const carried = assetsStore.takeEditAsset()
  if (!carried) return
  try {
    const blob = await api.assetBlob(carried.id)
    file.value = new File([blob], carried.filename)
    lineageId.value = carried.id
    fromAsset.value = carried.filename
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  }
})
</script>

<template>
  <div class="page">
    <Card>
      <template #title>Edit</template>
      <template #subtitle>
        <span v-if="model">Editing with {{ model.name }}</span>
        <span v-else class="muted">No edit-capable model available</span>
      </template>
      <template #content>
        <div class="field">
          <label>Input image</label>
          <input type="file" accept="image/png,image/jpeg" @change="onFile" />
          <small v-if="fromAsset" class="muted">
            Using asset {{ fromAsset }} as the source (recorded in lineage).
          </small>
        </div>

        <div class="field">
          <label>Edit prompt</label>
          <Textarea v-model="prompt" rows="3" autoResize placeholder="Describe the change…" />
        </div>

        <div class="row" style="margin-bottom: 1rem">
          <div class="field" style="margin: 0">
            <label>Seed (optional)</label>
            <InputNumber v-model="seed" :useGrouping="false" placeholder="random" />
          </div>
          <div class="field" style="margin: 0">
            <label>Text encoder</label>
            <TextEncoderPicker v-model="encoder" />
          </div>
          <div class="field" style="margin: 0">
            <label>Output resolution</label>
            <Select v-model="resolution" :options="resolutions" optionLabel="label" optionValue="value" />
          </div>
        </div>

        <Button
          label="Edit image"
          icon="pi pi-pencil"
          :disabled="busy || !file || !prompt.trim()"
          :loading="busy"
          @click="submit"
        />

        <Message v-if="error" severity="error" :closable="false" style="margin-top: 1rem">
          {{ error }}
        </Message>

        <div class="result">
          <img v-if="imageUrl" :src="imageUrl" alt="edited image" />
        </div>
      </template>
    </Card>
  </div>
</template>
