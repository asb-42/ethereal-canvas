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
  const logs = ref<string[]>([])
  let source: EventSource | null = null
  let ended = false
  let currentJob = ''

  function close(): void {
    if (source) {
      source.close()
      source = null
    }
  }

  function normalizeTerminal(job: {
    id?: string
    status: JobStatus
    result?: unknown
  }): JobEvent {
    return {
      type:
        job.status === 'failed'
          ? 'error'
          : job.status === 'cancelled'
            ? 'cancelled'
            : 'done',
      job: job.id ?? currentJob,
      ts: Date.now(),
      data: { result: job.result },
    }
  }

  function connect(jobId: string, handlers: StreamHandlers = {}): void {
    close()
    ended = false
    currentJob = jobId
    logs.value = []
    status.value = 'queued'
    source = new EventSource(api.eventsUrl(jobId))

    const finish = (terminal: JobStatus) => {
      if (ended) return
      ended = true
      status.value = terminal
      close()
      handlers.onEnd?.(terminal)
    }

    const handleSnapshot = (event: JobEvent): boolean => {
      // A job that finished before the stream connected arrives as a terminal
      // snapshot. Normalise it to the done/error/cancelled event views handle.
      const job = event.data?.job as
        | { id?: string; status?: JobStatus; result?: unknown }
        | undefined
      const jobStatus = (job?.status ?? '') as JobStatus
      if (!TERMINAL.includes(jobStatus)) return false
      handlers.onEvent?.(
        normalizeTerminal({ id: job?.id, status: jobStatus, result: job?.result }),
      )
      finish(jobStatus)
      return true
    }

    for (const type of ['snapshot', 'queued', 'started', 'progress', 'log', 'done', 'error', 'cancelled']) {
      source.addEventListener(type, (message: MessageEvent) => {
        if (ended) return
        const event = JSON.parse(message.data) as JobEvent
        lastEvent.value = event

        if (type === 'snapshot') {
          if (!handleSnapshot(event)) handlers.onEvent?.(event)
          return
        }

        handlers.onEvent?.(event)
        if (type === 'started') {
          status.value = 'running'
        } else if (type === 'progress') {
          progress.value = { step: event.data.step, total: event.data.total }
        } else if (type === 'log') {
          logs.value.push(String(event.data?.message ?? ''))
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
      // A finished job's stream closes immediately; the browser may surface an
      // error before (or instead of) dispatching the snapshot. Ask REST for the
      // authoritative state and process it when terminal.
      if (ended) return
      void api
        .getJob(jobId)
        .then(({ job }) => {
          if (ended) return
          if (TERMINAL.includes(job.status)) {
            handlers.onEvent?.(
              normalizeTerminal({ id: job.id, status: job.status, result: job.result }),
            )
            finish(job.status)
          }
          // Non-terminal: leave reconnection to the browser.
        })
        .catch(() => {
          // API unreachable; let EventSource retry.
        })
    }
  }

  onUnmounted(close)
  return { status, progress, lastEvent, logs, connect, close }
}
