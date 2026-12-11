import type {
  ImageResult,
  Job,
  Registry,
} from './types'

const TOKEN_KEY = 'ec.token'

export function getToken(): string {
  return localStorage.getItem(TOKEN_KEY) ?? ''
}

export function setToken(token: string): void {
  if (token) localStorage.setItem(TOKEN_KEY, token)
  else localStorage.removeItem(TOKEN_KEY)
}

function authHeaders(extra: Record<string, string> = {}): Record<string, string> {
  const headers: Record<string, string> = { ...extra }
  const token = getToken()
  if (token) headers.Authorization = `Bearer ${token}`
  return headers
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: authHeaders((init.headers as Record<string, string>) ?? {}),
  })
  if (!res.ok) {
    let detail = res.statusText
    try {
      const body = await res.json()
      detail = body.detail ?? detail
    } catch {
      /* not JSON */
    }
    throw new Error(`${res.status}: ${detail}`)
  }
  return (await res.json()) as T
}

export const api = {
  health: () => request<{ status: string }>('/health'),

  async registry(): Promise<Registry> {
    const payload = await request<{ registry?: Registry }>('/v1/models')
    return payload.registry ?? { models: [], components: [], sources: [] }
  },

  submitJob: (body: Record<string, unknown>) =>
    request<{ job: Job }>('/v1/jobs', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  // Jobs that need a reference image (I2V, edit, compose): multipart with a
  // JSON `spec` field and an optional `file`.
  async submitJobUpload(form: FormData): Promise<{ job: Job }> {
    const res = await fetch('/v1/jobs/upload', {
      method: 'POST',
      headers: authHeaders(),
      body: form,
    })
    if (!res.ok) {
      let detail = res.statusText
      try {
        detail = (await res.json()).detail ?? detail
      } catch {
        /* not JSON */
      }
      throw new Error(`${res.status}: ${detail}`)
    }
    return (await res.json()) as { job: Job }
  },

  listJobs: (status?: string) =>
    request<{ jobs: Job[] }>(`/v1/jobs${status ? `?status=${status}` : ''}`),

  getJob: (id: string) => request<{ job: Job }>(`/v1/jobs/${id}`),

  cancelJob: (id: string) =>
    request<{ job: Job }>(`/v1/jobs/${id}/cancel`, { method: 'POST' }),

  retryJob: (id: string) =>
    request<{ job: Job }>(`/v1/jobs/${id}/retry`, { method: 'POST' }),

  generate: (body: Record<string, unknown>, inline = false) =>
    request<ImageResult>(`/v1/generate${inline ? '?inline=true' : ''}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    }),

  async edit(form: FormData): Promise<ImageResult> {
    const res = await fetch('/v1/edit', { method: 'POST', headers: authHeaders(), body: form })
    if (!res.ok) {
      let detail = res.statusText
      try {
        detail = (await res.json()).detail ?? detail
      } catch {
        /* not JSON */
      }
      throw new Error(`${res.status}: ${detail}`)
    }
    return (await res.json()) as ImageResult
  },

  // `/v1/files` requires the Bearer header, which an <img> cannot send, so the
  // image is fetched and turned into an object URL.
  async fileObjectUrl(name: string): Promise<string> {
    const res = await fetch(`/v1/files/${encodeURIComponent(name)}`, { headers: authHeaders() })
    if (!res.ok) throw new Error(`${res.status}: unable to load ${name}`)
    return URL.createObjectURL(await res.blob())
  },

  eventsUrl: (id: string): string => {
    const token = getToken()
    const suffix = token ? `?token=${encodeURIComponent(token)}` : ''
    return `/v1/jobs/${id}/events${suffix}`
  },
}
