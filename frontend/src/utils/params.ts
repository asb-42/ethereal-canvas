import type { ParameterField } from '../api/types'

// Turn a registry `parameters_schema` into a generic form model. This is what
// makes "no new UI per model" real (docs/plans/02-frontend-migration.md §4.1).

export function defaultParameters(schema: ParameterField[]): Record<string, unknown> {
  const out: Record<string, unknown> = {}
  for (const field of schema) {
    if (field.default !== undefined) out[field.key] = field.default
  }
  return out
}

// Build a job/generate payload: start from parameters, drop nullish and empty
// values, then let explicit extras (task, prompt, text_encoder) win.
export function buildBody(
  parameters: Record<string, unknown>,
  extras: Record<string, unknown> = {},
): Record<string, unknown> {
  const body: Record<string, unknown> = {}
  for (const [key, value] of Object.entries(parameters)) {
    if (value === null || value === undefined || value === '') continue
    body[key] = value
  }
  for (const [key, value] of Object.entries(extras)) {
    if (value === null || value === undefined || value === '') continue
    body[key] = value
  }
  return body
}

// Which task should a model run by default for a given screen.
export function firstTask(tasks: string[], preferred: string[]): string {
  for (const candidate of preferred) {
    if (tasks.includes(candidate)) return candidate
  }
  return tasks[0] ?? 'text_to_image'
}
