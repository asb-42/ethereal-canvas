<script setup lang="ts">
import InputNumber from 'primevue/inputnumber'
import InputText from 'primevue/inputtext'
import Select from 'primevue/select'
import Textarea from 'primevue/textarea'
import ToggleSwitch from 'primevue/toggleswitch'
import type { ParameterField } from '../api/types'

const props = defineProps<{
  schema: ParameterField[]
  modelValue: Record<string, unknown>
  disabled?: boolean
}>()
const emit = defineEmits<{ (e: 'update:modelValue', value: Record<string, unknown>): void }>()

function value(field: ParameterField): unknown {
  return props.modelValue[field.key]
}

function set(field: ParameterField, next: unknown): void {
  emit('update:modelValue', { ...props.modelValue, [field.key]: next })
}

function options(field: ParameterField) {
  return (field.enum ?? []).map((v) => ({ label: String(v), value: v }))
}

function label(field: ParameterField): string {
  return field.label ?? field.key.replace(/_/g, ' ')
}
</script>

<template>
  <div class="param-grid">
    <div v-for="field in schema" :key="field.key" class="param-field">
      <label :for="`p-${field.key}`">{{ label(field) }}</label>

      <Select
        v-if="field.enum"
        :inputId="`p-${field.key}`"
        :modelValue="value(field)"
        :options="options(field)"
        optionLabel="label"
        optionValue="value"
        :disabled="props.disabled"
        @update:modelValue="(v: unknown) => set(field, v)"
      />
      <ToggleSwitch
        v-else-if="field.type === 'bool'"
        :inputId="`p-${field.key}`"
        :modelValue="Boolean(value(field))"
        :disabled="props.disabled"
        @update:modelValue="(v: boolean) => set(field, v)"
      />
      <InputNumber
        v-else-if="field.type === 'int' || field.type === 'float'"
        :inputId="`p-${field.key}`"
        :modelValue="value(field) as number"
        :min="field.min"
        :max="field.max"
        :disabled="props.disabled"
        @update:modelValue="(v: number | null) => set(field, v)"
      />
      <Textarea
        v-else-if="field.type === 'text'"
        :inputId="`p-${field.key}`"
        :modelValue="value(field) as string"
        rows="2"
        autoResize
        :disabled="props.disabled"
        @update:modelValue="(v: string | undefined) => set(field, v ?? '')"
      />
      <InputText
        v-else
        :inputId="`p-${field.key}`"
        :modelValue="value(field) as string"
        :disabled="props.disabled"
        :placeholder="field.type"
        @update:modelValue="(v: string | undefined) => set(field, v ?? '')"
      />
    </div>
  </div>
</template>
