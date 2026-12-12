<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import Button from 'primevue/button'
import Card from 'primevue/card'
import Column from 'primevue/column'
import DataTable from 'primevue/datatable'
import InputText from 'primevue/inputtext'
import Message from 'primevue/message'
import Tag from 'primevue/tag'
import CatalogActions from '../components/CatalogActions.vue'
import { api } from '../api/client'
import type { FoundModel, ModelManagerState, ModelScanResult } from '../api/types'

const state = ref<ModelManagerState | null>(null)
const scan = ref<ModelScanResult | null>(null)
const filter = ref('')
const rootInput = ref('')
const scanning = ref(false)
const error = ref('')
const notice = ref('')

const adoptedList = computed(() => Object.values(state.value?.adopted ?? {}))

const visibleModels = computed(() => {
  const needle = filter.value.trim().toLowerCase()
  const models = scan.value?.models ?? []
  if (!needle) return models
  return models.filter(
    (m) => m.id.toLowerCase().includes(needle) || m.path.toLowerCase().includes(needle),
  )
})

function humanSize(bytes: number): string {
  if (!bytes) return '—'
  const units = ['B', 'KB', 'MB', 'GB', 'TB']
  let value = bytes
  let unit = 0
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024
    unit += 1
  }
  return `${value.toFixed(value >= 10 || unit === 0 ? 0 : 1)} ${units[unit]}`
}

function shortPath(path: string): string {
  return path.replace(/^\/home\/[^/]+/, '~')
}

async function load(): Promise<void> {
  try {
    state.value = await api.modelManager()
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  }
}

async function runScan(): Promise<void> {
  scanning.value = true
  error.value = ''
  notice.value = ''
  try {
    scan.value = await api.modelManagerScan()
    if (scan.value.truncated) {
      notice.value =
        'The scan hit its entry/time budget; narrow the roots or scan one location at a time.'
    }
    await load()
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  } finally {
    scanning.value = false
  }
}

async function addRoot(): Promise<void> {
  if (!rootInput.value.trim()) return
  error.value = ''
  try {
    await api.modelManagerAddRoot(rootInput.value.trim())
    rootInput.value = ''
    await load()
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  }
}

async function removeRoot(path: string): Promise<void> {
  error.value = ''
  try {
    await api.modelManagerRemoveRoot(path)
    await load()
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  }
}

async function adopt(model: FoundModel): Promise<void> {
  error.value = ''
  notice.value = ''
  try {
    await api.modelManagerAdopt({ id: model.id, path: model.path, layout: model.layout, kind: model.kind })
    model.adopted = true
    notice.value = `Linked ${model.id} → ${shortPath(model.path)} (symlink, nothing copied)`
    await load()
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  }
}

async function unadopt(id: string): Promise<void> {
  error.value = ''
  try {
    await api.modelManagerUnadopt(id)
    for (const model of scan.value?.models ?? []) {
      if (model.id === id) model.adopted = false
    }
    await load()
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  }
}

onMounted(load)
</script>

<template>
  <div class="page">
    <Card>
      <template #title>Model Manager</template>
      <template #content>
        <p class="muted" style="margin-top: 0">
          Models already on this machine are linked into the app store by <strong>symlink</strong>
          — nothing is copied or downloaded. The other apps keep their files; this app reads them
          in place. Acceptance of upstream terms is a separate one-click action per model.
        </p>
        <p class="mono" style="font-size: 0.8rem">store: {{ state?.store || '…' }}</p>

        <div class="row" style="margin-bottom: 0.75rem">
          <InputText
            v-model="rootInput"
            placeholder="/path/to/existing/models (HF cache, ComfyUI, …)"
            style="min-width: 22rem"
            @keyup.enter="addRoot"
          />
          <Button label="Add root" icon="pi pi-plus" size="small" @click="addRoot" />
          <Button
            label="Scan"
            icon="pi pi-search"
            size="small"
            severity="secondary"
            :loading="scanning"
            data-testid="scan-btn"
            @click="runScan"
          />
          <Button label="Refresh" icon="pi pi-refresh" size="small" text @click="load" />
        </div>

        <div class="row" style="gap: 0.4rem; flex-wrap: wrap; margin-bottom: 0.75rem">
          <span v-for="root in state?.roots || []" :key="root" class="root-chip mono">
            {{ shortPath(root) }}
            <button class="link-btn" title="remove root" @click="removeRoot(root)">×</button>
          </span>
        </div>

        <Message v-if="error" severity="error" :closable="false">{{ error }}</Message>
        <Message v-if="notice" severity="info" :closable="false">{{ notice }}</Message>

        <div class="row" style="margin: 0.75rem 0">
          <InputText v-model="filter" placeholder="filter by id or path…" style="min-width: 20rem" />
          <small class="muted">{{ visibleModels.length }} candidates</small>
        </div>

        <DataTable
          :value="visibleModels"
          dataKey="path"
          size="small"
          scrollable
          scrollHeight="50vh"
          data-testid="model-manager-table"
        >
          <Column header="Model">
            <template #body="{ data }">
              <div class="mono">{{ data.id }}</div>
              <Tag :value="data.kind" severity="secondary" />
              <Tag v-if="data.adopted" value="linked" severity="success" />
            </template>
          </Column>
          <Column header="Source">
            <template #body="{ data }">
              <span class="mono" style="font-size: 0.76rem">{{ shortPath(data.path) }}</span>
              <div class="muted" style="font-size: 0.72rem">{{ data.layout }}</div>
            </template>
          </Column>
          <Column header="Size">
            <template #body="{ data }">
              <span class="mono">{{ humanSize(data.size) }}</span>
            </template>
          </Column>
          <Column header="Terms">
            <template #body="{ data }">
              <CatalogActions
                v-if="data.license"
                :item-id="data.id"
                :license="data.license"
                :allow-download="false"
                :check-status="false"
                @changed="load"
              />
              <span v-else class="muted">—</span>
            </template>
          </Column>
          <Column header="Actions">
            <template #body="{ data }">
              <Button
                v-if="!data.adopted"
                label="Link"
                icon="pi pi-link"
                size="small"
                text
                @click="adopt(data)"
              />
              <Button
                v-else
                label="Unlink"
                icon="pi pi-times"
                size="small"
                text
                severity="danger"
                @click="unadopt(data.id)"
              />
            </template>
          </Column>
        </DataTable>
      </template>
    </Card>

    <Card v-if="adoptedList.length" style="margin-top: 1rem">
      <template #title>Linked into this app</template>
      <template #content>
        <DataTable :value="adoptedList" dataKey="id" size="small">
          <Column field="id" header="Model" />
          <Column header="Source">
            <template #body="{ data }">
              <span class="mono" style="font-size: 0.76rem">{{ shortPath(data.source) }}</span>
            </template>
          </Column>
          <Column field="layout" header="Layout" />
          <Column header="">
            <template #body="{ data }">
              <Button label="Unlink" size="small" text severity="danger" @click="unadopt(data.id)" />
            </template>
          </Column>
        </DataTable>
      </template>
    </Card>

    <Card v-if="scan?.duplicates?.length" style="margin-top: 1rem">
      <template #title>Duplicate candidates</template>
      <template #content>
        <div v-for="group in scan.duplicates" :key="group.id" style="margin-bottom: 0.5rem">
          <div class="mono">{{ group.id }}</div>
          <div
            v-for="path in group.paths"
            :key="path"
            class="muted mono"
            style="font-size: 0.76rem"
          >{{ shortPath(path) }}</div>
        </div>
      </template>
    </Card>
  </div>
</template>

<style scoped>
.link-btn {
  border: 0;
  background: transparent;
  color: inherit;
  cursor: pointer;
  margin-left: 0.35rem;
  font-size: 0.9rem;
}

.root-chip {
  display: inline-flex;
  align-items: center;
  padding: 0.15rem 0.45rem;
  border-radius: 4px;
  background: rgba(127, 127, 127, 0.14);
  font-size: 0.78rem;
}
</style>
