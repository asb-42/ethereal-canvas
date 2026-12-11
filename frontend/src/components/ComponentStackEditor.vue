<script setup lang="ts">
import { computed, ref } from 'vue'
import Button from 'primevue/button'
import InputNumber from 'primevue/inputnumber'
import Select from 'primevue/select'
import Tag from 'primevue/tag'
import { useModelsStore } from '../stores/models'
import type { AppliedComponent, ComponentDescriptor } from '../api/types'
import {
  addComponent,
  moveComponent,
  ordered,
  removeComponent,
  setWeight,
} from '../utils/components'

const props = defineProps<{ family: string; modelValue: AppliedComponent[] }>()
const emit = defineEmits<{ (e: 'update:modelValue', value: AppliedComponent[]): void }>()

const store = useModelsStore()
const pickId = ref<string | null>(null)

const available = computed<ComponentDescriptor[]>(() =>
  store.components.filter(
    (c) =>
      c.enabled &&
      c.available &&
      (c.compatible_families ?? []).includes(props.family),
  ),
)

const options = computed(() =>
  available.value
    .filter((c) => !props.modelValue.some((a) => a.id === c.id))
    .map((c) => ({ label: `${c.kind}: ${c.id}`, value: c.id })),
)

const rows = computed(() => ordered(props.modelValue))

function descriptor(id: string): ComponentDescriptor | undefined {
  return available.value.find((c) => c.id === id)
}

function isWeighted(id: string): boolean {
  const kind = descriptor(id)?.kind
  return kind === 'lora' || kind === 'lycoris'
}

function add(): void {
  if (!pickId.value) return
  emit('update:modelValue', addComponent(props.modelValue, pickId.value))
  pickId.value = null
}
</script>

<template>
  <div class="field">
    <label>Components (LoRA / VAE / refiner)</label>
    <div class="row" style="margin-bottom: 0.4rem">
      <Select
        v-model="pickId"
        :options="options"
        optionLabel="label"
        optionValue="value"
        placeholder="Add a component…"
        class="grow"
        :disabled="!options.length"
      />
      <Button label="Add" icon="pi pi-plus" :disabled="!pickId" @click="add" />
    </div>

    <div v-if="!rows.length" class="muted">
      No components selected. Available for this family: {{ available.length }}.
    </div>

    <div v-for="row in rows" :key="row.id" class="row" style="align-items: center; margin-bottom: 0.25rem">
      <Tag :value="descriptor(row.id)?.kind || 'component'" severity="secondary" />
      <span class="mono grow">{{ row.id }}</span>
      <InputNumber
        v-if="isWeighted(row.id)"
        :modelValue="row.weight ?? 1"
        :min="descriptor(row.id)?.scale_range?.[0] ?? 0"
        :max="descriptor(row.id)?.scale_range?.[1] ?? 1"
        :step="0.05"
        :showButtons="true"
        style="width: 8rem"
        @update:modelValue="(v: number | null) => emit('update:modelValue', setWeight(props.modelValue, row.id, v))"
      />
      <Button icon="pi pi-arrow-up" text size="small" @click="emit('update:modelValue', moveComponent(props.modelValue, row.id, -1))" />
      <Button icon="pi pi-arrow-down" text size="small" @click="emit('update:modelValue', moveComponent(props.modelValue, row.id, 1))" />
      <Button icon="pi pi-times" text size="small" severity="danger" @click="emit('update:modelValue', removeComponent(props.modelValue, row.id))" />
    </div>
  </div>
</template>
