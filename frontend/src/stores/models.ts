import { defineStore } from 'pinia'
import { api } from '../api/client'
import type { ComponentDescriptor, ModelDescriptor } from '../api/types'

export const useModelsStore = defineStore('models', {
  state: () => ({
    models: [] as ModelDescriptor[],
    components: [] as ComponentDescriptor[],
    loaded: false,
    error: '',
  }),
  getters: {
    usable: (state): ModelDescriptor[] =>
      state.models.filter((m) => m.enabled && m.available),
    byId: (state) => (id: string): ModelDescriptor | undefined =>
      state.models.find((m) => m.id === id),
  },
  actions: {
    async load(): Promise<void> {
      try {
        const registry = await api.registry()
        this.models = registry.models ?? []
        this.components = registry.components ?? []
        this.error = ''
      } catch (err) {
        this.error = err instanceof Error ? err.message : String(err)
      } finally {
        this.loaded = true
      }
    },
  },
})
