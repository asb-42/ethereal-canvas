<script setup lang="ts">
import { onMounted } from 'vue'
import Button from 'primevue/button'
import Card from 'primevue/card'
import DataTable from 'primevue/datatable'
import Column from 'primevue/column'
import Tag from 'primevue/tag'
import CatalogActions from '../components/CatalogActions.vue'
import { useModelsStore } from '../stores/models'

const models = useModelsStore()

onMounted(() => {
  void models.load()
})
</script>

<template>
  <div class="page">
    <Card>
      <template #title>Models</template>
      <template #content>
        <div class="row" style="margin-bottom: 0.75rem">
          <Button label="Reload registry" icon="pi pi-refresh" severity="secondary" @click="models.load" />
          <small class="muted">Registry is the source of truth; availability depends on the licence gate.</small>
        </div>

        <DataTable :value="models.models" dataKey="id" size="small">
          <Column field="name" header="Model" />
          <Column field="family" header="Family" />
          <Column header="Tasks">
            <template #body="{ data }">
              <span class="mono">{{ data.tasks.join(', ') }}</span>
            </template>
          </Column>
          <Column field="engine" header="Engine" />
          <Column header="Available">
            <template #body="{ data }">
              <Tag
                :value="data.available ? 'available' : data.enabled ? 'licence?' : 'planned'"
                :severity="data.available ? 'success' : 'secondary'"
              />
            </template>
          </Column>
          <Column header="Licence / Download">
            <template #body="{ data }">
              <CatalogActions :itemId="data.id" :license="data.license" @changed="models.load" />
            </template>
          </Column>
        </DataTable>

        <h3 style="margin-top: 1.5rem">Components</h3>
        <DataTable :value="models.components" dataKey="id" size="small">
          <Column field="id" header="Component">
            <template #body="{ data }">
              <span class="mono">{{ data.id }}</span>
            </template>
          </Column>
          <Column field="kind" header="Kind" />
          <Column header="Safety variant">
            <template #body="{ data }">
              <Tag v-if="data.safety_variant" value="abliterated" severity="warn" />
              <span v-else class="muted">stock</span>
            </template>
          </Column>
          <Column header="Available">
            <template #body="{ data }">
              <Tag :value="data.available ? 'available' : 'planned'" :severity="data.available ? 'success' : 'secondary'" />
            </template>
          </Column>
        </DataTable>
      </template>
    </Card>
  </div>
</template>
