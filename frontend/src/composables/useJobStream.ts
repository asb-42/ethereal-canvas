import { onUnmounted, ref } from 'vue'
import { api } from '../api/client'
import type { JobEvent, JobStatus } from '../api/types'

const TERMINAL: JobStatus[] = ['done', 'failed', 'cancelled']

interface StreamHandlers {
  onEvent?: (event: JobEvent) => void
  onEnd?: (status: JobStatus) => void
}

// Subscribes to a job's SSE stream. EventSource cannot send an Authorization
// header, so the token travels as a query parameter (see api.eventsUrl).
export function useJobStream() {
  const status = ref<JobStatus | 'idle'>('idle')
  const progress = ref({ step: 0, total: 0 })
  const lastEvent = ref<JobEvent | null>(null)
  let source: EventSource | null = null

  function close(): void {
    if (source) {
      source.close()
      source = null
    }
  }

  function connect(jobId: string, handlers: StreamHandlers = {}): void {
    close()
    status.value = 'queued'
    source = new EventSource(api.eventsUrl(jobId))

    const finish = (terminal: JobStatus) => {
      status.value = terminal
      close()
      handlers.onEnd?.(terminal)
    }

    for (const type of ['snapshot', 'queued', 'started', 'progress', 'done', 'error', 'cancelled']) {
      source.addEventListener(type, (message: MessageEvent) => {
        const event = JSON.parse(message.data) as JobEvent
        lastEvent.value = event
        handlers.onEvent?.(event)
        if (type === 'snapshot') {
          const jobStatus = (event.data?.job?.status ?? '') as JobStatus
          if (TERMINAL.includes(jobStatus)) finish(jobStatus)
        } else if (type === 'started') {
          status.value = 'running'
        } else if (type === 'progress') {
          progress.value = { step: event.data.step, total: event.data.total }
        } else if (type === 'done') {
          finish('done')
        } else if (type === 'error') {
          finish('failed')
        } else if (type === 'cancelled') {
          finish('cancelled')
        }
      })
    }

    source.onerror = () => {
      if (source) finish((status.value === 'idle' ? 'failed' : status.value) as JobStatus)
    }
  }

  onUnmounted(close)
  return { status, progress, lastEvent, connect, close }
}
