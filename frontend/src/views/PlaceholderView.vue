<script setup lang="ts">
import Card from 'primevue/card'
import Tag from 'primevue/tag'

const props = defineProps<{ title: string; milestone: string; detail: string }>()
</script>

<template>
  <div class="page">
    <Card>
      <template #title>
        {{ props.title }}
        <Tag :value="props.milestone" severity="secondary" style="margin-left: 0.5rem" />
      </template>
      <template #content>
        <p>{{ props.detail }}</p>
        <p class="muted">
          This screen is planned for {{ props.milestone }}; the route exists so navigation and
          layout are already in place.
        </p>
      </template>
    </Card>
  </div>
</template>
