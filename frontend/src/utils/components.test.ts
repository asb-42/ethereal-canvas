import { describe, expect, it } from 'vitest'
import {
  addComponent,
  moveComponent,
  ordered,
  removeComponent,
  setWeight,
} from './components'

describe('component stack helpers', () => {
  it('adds with increasing order and ignores duplicates', () => {
    let list = addComponent([], 'a')
    list = addComponent(list, 'b')
    list = addComponent(list, 'a')
    expect(ordered(list).map((c) => c.id)).toEqual(['a', 'b'])
    expect(ordered(list).map((c) => c.order)).toEqual([0, 1])
  })

  it('removes and renumbers', () => {
    let list = addComponent(addComponent([], 'a'), 'b')
    list = removeComponent(list, 'a')
    expect(list).toEqual([{ id: 'b', weight: 1, order: 0 }])
  })

  it('sets weight for one component only', () => {
    const list = setWeight(addComponent([], 'a'), 'a', 0.75)
    expect(list[0].weight).toBe(0.75)
  })

  it('moves a component and normalises order', () => {
    let list = addComponent(addComponent([], 'a'), 'b')
    list = addComponent(list, 'c')
    list = moveComponent(list, 'c', -1)
    expect(ordered(list).map((c) => c.id)).toEqual(['a', 'c', 'b'])
    expect(ordered(list).map((c) => c.order)).toEqual([0, 1, 2])
  })
})
