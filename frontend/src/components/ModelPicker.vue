<script setup lang="ts">
import { computed } from 'vue'
import Select from 'primevue/select'
import { useModelsStore } from '../stores/models'

const props = defineProps<{ modelValue: string; filterTasks?: string[] }>()
const emit = defineEmits<{ (e: 'update:modelValue', value: string): void }>()

const store = useModelsStore()
const options = computed(() =>
  store.usable
    .filter((m) => !props.filterTasks || props.filterTasks.some((t) => m.tasks.includes(t)))
    .map((m) => ({ label: `${m.name}  ·  ${m.id}`, value: m.id })),
)
</script>

<template>
  <Select
    :modelValue="props.modelValue"
    :options="options"
    optionLabel="label"
    optionValue="value"
    placeholder="Select a model"
    class="grow"
    @update:modelValue="(v: string) => emit('update:modelValue', v)"
  />
</template>
