<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import Menubar from 'primevue/menubar'
import Tag from 'primevue/tag'
import { api } from './api/client'
import { useModelsStore } from './stores/models'

const router = useRouter()
const models = useModelsStore()
const health = ref<'unknown' | 'ok' | 'down'>('unknown')

const items = [
  { label: 'Generate', command: () => router.push('/') },
  { label: 'Edit', command: () => router.push('/edit') },
  { label: 'Jobs', command: () => router.push('/jobs') },
  { label: 'Models', command: () => router.push('/models') },
  { label: 'Model Manager', command: () => router.push('/model-manager') },
  { label: 'Assets', command: () => router.push('/assets') },
  { label: 'Components', command: () => router.push('/components') },
  { label: 'Video', command: () => router.push('/video') },
  { label: 'Settings', command: () => router.push('/settings') },
]

onMounted(async () => {
  await models.load()
  try {
    await api.health()
    health.value = 'ok'
  } catch {
    health.value = 'down'
  }
})
</script>

<template>
  <Menubar :model="items">
    <template #start>
      <span style="font-weight: 600; margin-right: 1rem">Ethereal Canvas</span>
    </template>
    <template #end>
      <Tag
        :value="health === 'ok' ? 'API ok' : health === 'down' ? 'API down' : 'API ?'"
        :severity="health === 'ok' ? 'success' : health === 'down' ? 'danger' : 'secondary'"
      />
    </template>
  </Menubar>
  <RouterView />
</template>
