import type { AppliedComponent } from '../api/types'

// Pure helpers for the composition stack editor. Kept framework-free so they
// are easy to unit test.

export function ordered(list: AppliedComponent[]): AppliedComponent[] {
  return [...list].sort((a, b) => a.order - b.order)
}

export function addComponent(
  list: AppliedComponent[],
  id: string,
  weight: number | null = 1,
): AppliedComponent[] {
  if (list.some((c) => c.id === id)) return list
  const order = list.reduce((max, c) => Math.max(max, c.order), -1) + 1
  return [...list, { id, weight, order }]
}

export function removeComponent(
  list: AppliedComponent[],
  id: string,
): AppliedComponent[] {
  return list
    .filter((c) => c.id !== id)
    .map((c, index) => ({ ...c, order: index }))
}

export function setWeight(
  list: AppliedComponent[],
  id: string,
  weight: number | null,
): AppliedComponent[] {
  return list.map((c) => (c.id === id ? { ...c, weight } : c))
}

export function moveComponent(
  list: AppliedComponent[],
  id: string,
  delta: number,
): AppliedComponent[] {
  const current = ordered(list)
  const index = current.findIndex((c) => c.id === id)
  const target = index + delta
  if (index < 0 || target < 0 || target >= current.length) return list
  const [item] = current.splice(index, 1)
  current.splice(target, 0, item)
  return current.map((c, order) => ({ ...c, order }))
}
