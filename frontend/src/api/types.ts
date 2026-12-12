// Types mirroring the FastAPI schemas (modules/api). These are written by hand
// for now; `openapi-typescript` can generate them from /openapi.json later,
// which the CI drift check (docs/plans/02-frontend-migration.md §8) will use.

export type JobStatus = 'queued' | 'running' | 'done' | 'failed' | 'cancelled'

export interface JobProgress {
  step: number
  total: number
}

export interface JobResult {
  path?: string
  filename?: string
  asset_id?: string
  files?: { filename: string; kind: string; mime: string; asset_id?: string }[]
}

export interface FoundModel {
  id: string
  path: string
  layout: string
  size: number
  kind: string
  adopted: boolean
  duplicate_of: string | null
  license?: LicenseInfo | null
}

export interface AdoptedModel {
  id: string
  source: string
  link: string
  layout: string
  kind: string
}

export interface ModelManagerState {
  store: string
  roots: string[]
  adopted: Record<string, AdoptedModel>
}

export interface ModelScanResult {
  roots: string[]
  models: FoundModel[]
  duplicates: { id: string; paths: string[]; size?: number }[]
  truncated: boolean
}

export interface Job {
  id: string
  task: string
  status: JobStatus
  prompt?: string | null
  priority: number
  progress: JobProgress
  created_at: number
  started_at: number | null
  finished_at: number | null
  result: JobResult | null
  error: string | null
  retry_of: string | null
}

export interface JobEvent {
  type: string
  job: string
  ts: number
  data: Record<string, any>
}

export interface ParameterField {
  key: string
  type: string
  min?: number
  max?: number
  enum?: (string | number)[]
  default?: unknown
  label?: string
}

export interface LicenseInfo {
  key?: string
  name?: string | null
  url?: string | null
  known: boolean
  requires_review: boolean
  accepted: boolean
}

export interface DownloadStatus {
  id: string
  status: 'idle' | 'downloading' | 'done' | 'error'
  message?: string
  present?: boolean
}

export interface ModelDescriptor {
  id: string
  name: string
  family: string
  tasks: string[]
  modalities: string[]
  engine: string
  enabled: boolean
  available: boolean
  safety_variants: Record<string, string[]>
  parameters_schema: ParameterField[]
  ui: Record<string, unknown>
  notes: string
  license_key: string
  license: LicenseInfo
}

export interface ComponentDescriptor {
  id: string
  kind: string
  compatible_families: string[]
  safety_variant: boolean
  format: string
  enabled: boolean
  available: boolean
  scale_range: [number, number] | null
  notes: string
  license_key: string
  license: LicenseInfo
  source: string
}

export interface Registry {
  models: ModelDescriptor[]
  components: ComponentDescriptor[]
  sources: string[]
}

export interface AppliedComponent {
  id: string
  weight?: number | null
  order: number
  enabled?: boolean
}

export interface Asset {
  id: string
  kind: string
  filename: string
  bytes: number
  mime: string
  created_at: string
  width: number | null
  height: number | null
  duration_s: number | null
  fps: number | null
  sample_rate: number | null
  channels: number | null
  parameters: Record<string, any>
  metadata: Record<string, any>
  tags: string[]
  lineage: string[]
  pinned: boolean
  deleted_at: string | null
  source: string
}

export interface AssetList {
  assets: Asset[]
  next_cursor: string | null
}

export interface AssetLineage {
  id: string
  ancestors: string[][]
  descendants: string[][]
}

export interface ImageResult {
  status: string
  filename: string
  download_url: string
  prompt: string
  seed: number | null
  width: number | null
  height: number | null
  model: string | null
  elapsed_s: number
  image_base64?: string | null
}
