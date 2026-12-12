<script setup lang="ts">
import { onMounted } from 'vue'
import Button from 'primevue/button'
import Card from 'primevue/card'
import Column from 'primevue/column'
import DataTable from 'primevue/datatable'
import Tag from 'primevue/tag'
import CatalogActions from '../components/CatalogActions.vue'
import { useModelsStore } from '../stores/models'

const store = useModelsStore()

onMounted(() => {
  void store.load()
})
</script>

<template>
  <div class="page">
    <Card>
      <template #title>Components</template>
      <template #content>
        <div class="row" style="margin-bottom: 0.75rem">
          <Button label="Reload registry" icon="pi pi-refresh" severity="secondary" @click="store.load" />
          <small class="muted">
            LoRA / LyCORIS / VAE / refiner / encoders. Availability follows the licence gate;
            abliterated variants are marked.
          </small>
        </div>

        <DataTable :value="store.components" dataKey="id" size="small" data-testid="components-table">
          <Column header="Component">
            <template #body="{ data }">
              <span class="mono">{{ data.id }}</span>
            </template>
          </Column>
          <Column field="kind" header="Kind" />
          <Column header="Families">
            <template #body="{ data }">
              <span class="mono">{{ data.compatible_families.join(', ') }}</span>
            </template>
          </Column>
          <Column header="Ab-literated">
            <template #body="{ data }">
              <Tag v-if="data.safety_variant" value="abliterated" severity="warn" />
              <span v-else class="muted">stock</span>
            </template>
          </Column>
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
              <CatalogActions :itemId="data.id" :license="data.license" @changed="store.load" />
            </template>
          </Column>
        </DataTable>
      </template>
    </Card>
  </div>
</template>
