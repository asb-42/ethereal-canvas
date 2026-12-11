import { defineStore } from 'pinia'

// Carries an asset's generation parameters from the library into an editor
// ("Modify in Generate"), so a generation can be reproduced and then changed.
export const useAssetsStore = defineStore('assets', {
  state: () => ({
    pending: null as Record<string, unknown> | null,
  }),
  actions: {
    setPending(parameters: Record<string, unknown>): void {
      this.pending = { ...parameters }
    },
    takePending(): Record<string, unknown> | null {
      const pending = this.pending
      this.pending = null
      return pending
    },
  },
})
