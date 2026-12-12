import type {
  Asset,
  AssetLineage,
  AssetList,
  DownloadStatus,
  ImageResult,
  Job,
  LicenseInfo,
  ModelManagerState,
  ModelScanResult,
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

async function objectUrl(path: string): Promise<string> {
  const res = await fetch(path, { headers: authHeaders() })
  if (!res.ok) throw new Error(`${res.status}: unable to load ${path}`)
  return URL.createObjectURL(await res.blob())
}

function query(
  params: Record<string, string | number | boolean | null | undefined>,
): string {
  const search = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== '') {
      search.set(key, String(value))
    }
  }
  const encoded = search.toString()
  return encoded ? `?${encoded}` : ''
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

  // Media endpoints require the Bearer header, which <img>/<video> cannot
  // send, so files are fetched and turned into object URLs.
  fileObjectUrl: (name: string) => objectUrl(`/v1/files/${encodeURIComponent(name)}`),
  assetFileObjectUrl: (id: string) =>
    objectUrl(`/v1/assets/${encodeURIComponent(id)}/file`),
  assetThumbObjectUrl: (id: string) =>
    objectUrl(`/v1/assets/${encodeURIComponent(id)}/thumb`),

  async assetBlob(id: string): Promise<Blob> {
    const res = await fetch(`/v1/assets/${encodeURIComponent(id)}/file`, {
      headers: authHeaders(),
    })
    if (!res.ok) throw new Error(`${res.status}: unable to load asset ${id}`)
    return res.blob()
  },

  // ------------------------------------------------------------- assets
  listAssets: (params: Record<string, string | number | boolean | undefined> = {}) =>
    request<AssetList>(`/v1/assets${query(params)}`),

  getAsset: (id: string) => request<{ asset: Asset }>(`/v1/assets/${id}`),

  assetStats: () =>
    request<{ count: number; bytes: number; kinds: Record<string, number> }>(
      '/v1/assets/stats'),

  assetTags: (q?: string) =>
    request<{ tags: string[] }>(`/v1/assets/tags${query({ q })}`),

  // ------------------------------------------------------------- catalog
  catalogLicense: (id: string) =>
    request<{ id: string; license: LicenseInfo; describe: string | null }>(
      `/v1/catalog/license${query({ id })}`),

  catalogAccept: (id: string) =>
    request<{ id: string; accepted: Record<string, unknown> }>(
      '/v1/catalog/accept', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ id }),
      }),

  catalogDownload: (id: string) =>
    request<DownloadStatus>('/v1/catalog/download', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id }),
    }),

  catalogDownloadStatus: (id: string) =>
    request<DownloadStatus>(`/v1/catalog/download${query({ id })}`),

  // --------------------------------------------------------- model manager
  modelManager: () => request<ModelManagerState>('/v1/model-manager'),

  modelManagerAddRoot: (path: string) =>
    request<{ roots: string[] }>('/v1/model-manager/roots', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ path }),
    }),

  modelManagerRemoveRoot: (path: string) =>
    request<{ roots: string[] }>(`/v1/model-manager/roots${query({ path })}`, {
      method: 'DELETE',
    }),

  modelManagerScan: () =>
    request<ModelScanResult>('/v1/model-manager/scan', { method: 'POST' }),

  modelManagerAdopt: (item: { id: string; path: string; layout?: string; kind?: string }) =>
    request<{ adopted: Record<string, unknown>; status: Record<string, unknown> }>(
      '/v1/model-manager/adopt',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(item),
      },
    ),

  modelManagerUnadopt: (id: string) =>
    request<{ id: string; removed: boolean }>('/v1/model-manager/unadopt', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id }),
    }),

  assetLineage: (id: string) =>
    request<AssetLineage>(`/v1/assets/${id}/lineage`),

  patchAsset: (
    id: string,
    body: { add_tags?: string[]; remove_tags?: string[]; pinned?: boolean },
  ) => request<{ asset: Asset }>(`/v1/assets/${id}`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  }),

  deleteAsset: (id: string, hard = false) =>
    request<{ deleted: string; hard: boolean }>(
      `/v1/assets/${id}${query({ hard })}`, { method: 'DELETE' }),

  reproduceAsset: (id: string) =>
    request<{ job: Job; reproduced_from: string }>(
      `/v1/assets/${id}/reproduce`, { method: 'POST' }),

  eventsUrl: (id: string): string => {
    const token = getToken()
    const suffix = token ? `?token=${encodeURIComponent(token)}` : ''
    return `/v1/jobs/${id}/events${suffix}`
  },
}
