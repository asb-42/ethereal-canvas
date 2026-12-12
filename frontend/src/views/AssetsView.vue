<script setup lang="ts">
import { onMounted, reactive, ref, watch } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import AutoComplete from 'primevue/autocomplete'
import Button from 'primevue/button'
import Card from 'primevue/card'
import Column from 'primevue/column'
import DataTable from 'primevue/datatable'
import Dialog from 'primevue/dialog'
import InputText from 'primevue/inputtext'
import Message from 'primevue/message'
import Select from 'primevue/select'
import Tag from 'primevue/tag'
import { api } from '../api/client'
import type { Asset } from '../api/types'
import { useAssetsStore } from '../stores/assets'

const router = useRouter()
const route = useRoute()
const assetsStore = useAssetsStore()

const tagSuggestions = ref<string[]>([])
async function onTagComplete(event: { query: string }): Promise<void> {
  tagSuggestions.value = (await api.assetTags(event.query)).tags
}

const assets = ref<Asset[]>([])
const cursor = ref<string | null>(null)
const loading = ref(false)
const error = ref('')
const stats = ref<{ count: number; bytes: number } | null>(null)

const query = ref('')
const kind = ref('')
const tag = ref('')
const sort = ref('created_at:desc')

const kinds = [
  { label: 'All kinds', value: '' },
  { label: 'image', value: 'image' },
  { label: 'video', value: 'video' },
  { label: 'audio', value: 'audio' },
]
const sorts = [
  { label: 'Newest first', value: 'created_at:desc' },
  { label: 'Oldest first', value: 'created_at:asc' },
  { label: 'Largest first', value: 'bytes:desc' },
  { label: 'Smallest first', value: 'bytes:asc' },
  { label: 'Longest first', value: 'duration_s:desc' },
]

const thumbs = reactive<Record<string, string>>({})

async function loadThumbs(): Promise<void> {
  for (const asset of assets.value) {
    if (asset.kind !== 'image' || thumbs[asset.id]) continue
    try {
      thumbs[asset.id] = await api.assetThumbObjectUrl(asset.id)
    } catch {
      /* asset without a thumbnail (e.g. no WebP support) */
    }
  }
}

watch(assets, () => {
  void loadThumbs()
})

const selected = ref<Asset | null>(null)
const detailVisible = ref(false)
const mediaUrl = ref('')
const lineage = ref<{ ancestors: string[][]; descendants: string[][] } | null>(null)
const newTag = ref('')

async function load(reset = true): Promise<void> {
  loading.value = true
  error.value = ''
  try {
    const page = await api.listAssets({
      q: query.value || undefined,
      kind: kind.value || undefined,
      tag: tag.value || undefined,
      sort: sort.value,
      limit: 50,
      cursor: reset ? undefined : cursor.value ?? undefined,
    })
    assets.value = reset ? page.assets : [...assets.value, ...page.assets]
    cursor.value = page.next_cursor
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  } finally {
    loading.value = false
  }
}

async function refreshStats(): Promise<void> {
  try {
    stats.value = await api.assetStats()
  } catch {
    /* header stats are optional */
  }
}

function resetFilters(): void {
  query.value = ''
  kind.value = ''
  tag.value = ''
  sort.value = 'created_at:desc'
  cursor.value = null
  void load(true)
}

function humanSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`
}

function summary(asset: Asset): string {
  if (asset.width && asset.height) return `${asset.width}×${asset.height}`
  if (asset.duration_s) return `${asset.duration_s.toFixed(1)}s`
  return '—'
}

async function openDetail(asset: Asset): Promise<void> {
  selected.value = asset
  detailVisible.value = true
  mediaUrl.value = ''
  lineage.value = null
  if (asset.kind === 'image' || asset.kind === 'video' || asset.kind === 'audio') {
    api.assetFileObjectUrl(asset.id).then((url) => {
      mediaUrl.value = url
    }).catch(() => undefined)
  }
  api.assetLineage(asset.id).then((l) => {
    lineage.value = { ancestors: l.ancestors, descendants: l.descendants }
  }).catch(() => undefined)
}

async function reproduce(): Promise<void> {
  if (!selected.value) return
  try {
    await api.reproduceAsset(selected.value.id)
    router.push('/jobs')
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  }
}

function modify(): void {
  if (!selected.value) return
  assetsStore.setPending(selected.value.parameters)
  detailVisible.value = false
  router.push('/')
}

function useInEdit(): void {
  if (!selected.value) return
  assetsStore.setEditAsset({
    id: selected.value.id,
    filename: selected.value.filename,
  })
  detailVisible.value = false
  router.push('/edit')
}

async function togglePin(): Promise<void> {
  if (!selected.value) return
  const next = !selected.value.pinned
  const { asset } = await api.patchAsset(selected.value.id, { pinned: next })
  replace(asset)
}

async function addTag(): Promise<void> {
  if (!selected.value || !newTag.value.trim()) return
  const { asset } = await api.patchAsset(selected.value.id, { add_tags: [newTag.value.trim()] })
  newTag.value = ''
  replace(asset)
}

async function removeTag(value: string): Promise<void> {
  if (!selected.value) return
  const { asset } = await api.patchAsset(selected.value.id, { remove_tags: [value] })
  replace(asset)
}

async function remove(): Promise<void> {
  if (!selected.value) return
  await api.deleteAsset(selected.value.id)
  detailVisible.value = false
  await load(true)
}

function replace(asset: Asset): void {
  selected.value = asset
  const index = assets.value.findIndex((a) => a.id === asset.id)
  if (index >= 0) assets.value[index] = asset
}

function download(): void {
  if (!selected.value || !mediaUrl.value) return
  const link = document.createElement('a')
  link.href = mediaUrl.value
  link.download = selected.value.filename
  link.click()
}

async function openById(id: string): Promise<void> {
  const { asset } = await api.getAsset(id)
  await openDetail(asset)
}

function clearAssetQuery(): void {
  if (route.query.asset) void router.replace({ name: 'assets', query: {} })
}

onMounted(async () => {
  await load(true)
  void refreshStats()
})

watch(
  () => route.query.asset,
  async (wanted) => {
    if (typeof wanted !== 'string' || !wanted) return
    try {
      await openById(wanted)
    } catch {
      /* a stale link is not an error worth showing */
    }
  },
  { immediate: true },
)
</script>

<template>
  <div class="page">
    <Card>
      <template #title>
        Assets
        <span v-if="stats" class="muted" style="font-size: 0.8rem; margin-left: 0.5rem">
          {{ stats.count }} items · {{ humanSize(stats.bytes) }}
        </span>
      </template>
      <template #content>
        <div class="row" style="margin-bottom: 0.75rem">
          <div class="field" style="margin: 0">
            <label>Search (prompt or tag)</label>
            <InputText v-model="query" placeholder="prompt or tag…" @keyup.enter="load(true)" />
          </div>
          <div class="field" style="margin: 0">
            <label>Kind</label>
            <Select v-model="kind" :options="kinds" optionLabel="label" optionValue="value" />
          </div>
          <div class="field" style="margin: 0">
            <label>Tag</label>
            <AutoComplete
              v-model="tag"
              :suggestions="tagSuggestions"
              placeholder="tag (substring ok)"
              @complete="onTagComplete"
              @item-select="load(true)"
              @keyup.enter="load(true)"
            />
          </div>
          <div class="field" style="margin: 0">
            <label>Sort</label>
            <Select v-model="sort" :options="sorts" optionLabel="label" optionValue="value" />
          </div>
          <Button label="Apply" icon="pi pi-search" @click="load(true)" />
          <Button label="Reset" icon="pi pi-filter-slash" severity="secondary" @click="resetFilters" />
        </div>

        <Message v-if="error" severity="error" :closable="false">{{ error }}</Message>

        <DataTable
          :value="assets"
          dataKey="id"
          size="small"
          scrollable
          scrollHeight="55vh"
          data-testid="assets-table"
          @rowClick="(event) => openDetail(event.data)"
        >
          <Column header="Preview" style="width: 6rem">
            <template #body="{ data }">
              <img v-if="thumbs[data.id]" :src="thumbs[data.id]" class="thumb" alt="" />
              <Tag v-else :value="data.kind" :severity="data.kind === 'image' ? 'info' : 'warn'" />
            </template>
          </Column>
          <Column header="Prompt">
            <template #body="{ data }">
              <span>{{ data.parameters?.prompt || data.filename }}</span>
            </template>
          </Column>
          <Column header="Model">
            <template #body="{ data }">
              <span class="mono">{{ data.parameters?.model_id || '—' }}</span>
            </template>
          </Column>
          <Column header="Seed">
            <template #body="{ data }">
              <span class="mono">{{ data.parameters?.seed ?? '—' }}</span>
            </template>
          </Column>
          <Column header="Size">
            <template #body="{ data }">
              <span class="mono">{{ summary(data) }}</span>
            </template>
          </Column>
          <Column field="created_at" header="Created" />
        </DataTable>

        <div class="row" style="margin-top: 0.75rem">
          <Button v-if="cursor" label="Load more" severity="secondary" :loading="loading" @click="load(false)" />
          <small v-if="!assets.length && !loading" class="muted">No assets yet — generate something first.</small>
        </div>
      </template>
    </Card>

    <Dialog v-model:visible="detailVisible" modal :header="selected?.filename || 'Asset'" style="width: 46rem" @hide="clearAssetQuery">
      <div v-if="selected">
        <div v-if="mediaUrl" style="margin-bottom: 0.75rem">
          <img v-if="selected.kind === 'image'" :src="mediaUrl" style="max-width: 100%" />
          <video v-else-if="selected.kind === 'video'" :src="mediaUrl" controls style="max-width: 100%" />
          <audio v-else :src="mediaUrl" controls />
        </div>

        <div class="row" style="gap: 1rem; margin-bottom: 0.5rem">
          <span class="mono">id: {{ selected.id }}</span>
          <span class="mono">{{ humanSize(selected.bytes) }}</span>
          <span class="mono">{{ summary(selected) }}</span>
          <Tag v-if="selected.pinned" value="pinned" severity="success" />
        </div>

        <div class="row" style="margin-bottom: 0.5rem">
          <Button label="Reproduce" icon="pi pi-replay" size="small" @click="reproduce" />
          <Button label="Use in Edit" icon="pi pi-images" size="small" severity="secondary" @click="useInEdit" />
          <Button label="Modify in Generate" icon="pi pi-pencil" size="small" severity="secondary" @click="modify" />
          <Button :label="selected.pinned ? 'Unpin' : 'Pin'" icon="pi pi-star" size="small" severity="secondary" @click="togglePin" />
          <Button label="Download" icon="pi pi-download" size="small" severity="secondary" :disabled="!mediaUrl" @click="download" />
          <Button label="Delete" icon="pi pi-trash" size="small" severity="danger" @click="remove" />
        </div>

        <h4>Tags</h4>
        <div class="row" style="margin-bottom: 0.35rem">
          <span v-for="t in selected.tags" :key="t">
            <Tag :value="t" />
            <Button icon="pi pi-times" text size="small" @click="removeTag(t)" />
          </span>
        </div>
        <div class="row">
          <InputText v-model="newTag" placeholder="new tag" />
          <Button label="Add" size="small" @click="addTag" />
        </div>

        <h4 style="margin-top: 1rem">Parameters</h4>
        <pre class="mono" style="max-height: 14rem; overflow: auto">{{ JSON.stringify(selected.parameters, null, 2) }}</pre>

        <h4>Lineage</h4>
        <div class="muted">Ancestors</div>
        <div v-for="(level, i) in lineage?.ancestors || []" :key="`a${i}`">
          <Button v-for="id in level" :key="id" :label="id.slice(0, 18) + '…'" text size="small" @click="openById(id)" />
        </div>
        <div class="muted">Descendants</div>
        <div v-for="(level, i) in lineage?.descendants || []" :key="`d${i}`">
          <Button v-for="id in level" :key="id" :label="id.slice(0, 18) + '…'" text size="small" @click="openById(id)" />
        </div>
      </div>
    </Dialog>
  </div>
</template>
