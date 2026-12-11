import { defineStore } from 'pinia'
import { api } from '../api/client'
import type { Job } from '../api/types'

export const useJobsStore = defineStore('jobs', {
  state: () => ({
    jobs: [] as Job[],
    activeId: null as string | null,
    error: '',
  }),
  getters: {
    active(state): Job | undefined {
      return state.jobs.find((j) => j.id === state.activeId)
    },
  },
  actions: {
    upsert(job: Job): void {
      const index = this.jobs.findIndex((j) => j.id === job.id)
      if (index >= 0) this.jobs[index] = job
      else this.jobs.unshift(job)
    },
    async refresh(): Promise<void> {
      try {
        this.jobs = (await api.listJobs()).jobs
        this.error = ''
      } catch (err) {
        this.error = err instanceof Error ? err.message : String(err)
      }
    },
    async submit(body: Record<string, unknown>): Promise<Job> {
      const { job } = await api.submitJob(body)
      this.upsert(job)
      this.activeId = job.id
      return job
    },
    async cancel(id: string): Promise<void> {
      this.upsert((await api.cancelJob(id)).job)
    },
    async retry(id: string): Promise<Job> {
      const { job } = await api.retryJob(id)
      this.upsert(job)
      this.activeId = job.id
      return job
    },
  },
})
