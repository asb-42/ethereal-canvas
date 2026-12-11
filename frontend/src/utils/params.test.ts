import { describe, expect, it } from 'vitest'
import { buildBody, defaultParameters, firstTask } from './params'
import type { ParameterField } from '../api/types'

const schema: ParameterField[] = [
  { key: 'num_steps', type: 'int', default: 40 },
  { key: 'width', type: 'int', enum: [512, 1024] },
  { key: 'prompt_rewrite', type: 'bool', default: false },
]

describe('defaultParameters', () => {
  it('keeps only fields that declare a default', () => {
    expect(defaultParameters(schema)).toEqual({ num_steps: 40, prompt_rewrite: false })
  })
})

describe('buildBody', () => {
  it('drops empty values and lets extras win', () => {
    const body = buildBody(
      { num_steps: 40, width: null, height: undefined, negative_prompt: '' },
      { prompt: 'a fox', text_encoder: '' },
    )
    expect(body).toEqual({ num_steps: 40, prompt: 'a fox' })
  })
})

describe('firstTask', () => {
  it('prefers the requested task when present', () => {
    expect(firstTask(['edit', 'text_to_image'], ['text_to_image', 'edit'])).toBe('text_to_image')
  })
  it('falls back to a known task', () => {
    expect(firstTask(['edit'], ['text_to_image'])).toBe('edit')
  })
})
