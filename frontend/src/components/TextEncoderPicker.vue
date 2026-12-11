<script setup lang="ts">
import Select from 'primevue/select'

const props = defineProps<{ modelValue: string }>()
const emit = defineEmits<{ (e: 'update:modelValue', value: string): void }>()

// Generalises the current stock/heretic switch (docs/plans/06-abliterated-support.md).
const options = [
  { label: 'Stock', value: 'stock' },
  { label: 'Heretic (abliterated)', value: 'heretic' },
]
</script>

<template>
  <Select
    :modelValue="props.modelValue"
    :options="options"
    optionLabel="label"
    optionValue="value"
    @update:modelValue="(v: string) => emit('update:modelValue', v)"
  />
</template>
