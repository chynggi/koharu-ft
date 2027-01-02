import { expect, it, vi } from 'vitest'

import { hear } from '@/lib/events'
import { useKoharuStore } from '@/lib/store'
import { commands, events } from '@koharu/ipc/protocol'

it('publishes the latest resize once per frame without reviving a cleared selection', async () => {
  for (const key of Object.keys(events) as (keyof typeof events)[]) {
    vi.spyOn(events, key).mockResolvedValue(() => {})
  }
  vi.spyOn(commands, 'getPipelineEvents').mockResolvedValue([])
  await hear(() => true)
  const move = vi.mocked(events.selectionBounds).mock.calls[0][0]
  const scale = vi.mocked(events.fitScale).mock.calls[0][0]
  const bounds = { x: 10, y: 20, width: 100, height: 80 }
  const changed = vi.fn()
  const unsubscribe = useKoharuStore.subscribe(changed)
  vi.useFakeTimers()
  try {
    move({ ...bounds, height: 90 })
    scale(0.9)
    move(bounds)
    scale(0.8)
    expect(changed).not.toHaveBeenCalled()
    vi.advanceTimersToNextFrame()
    expect(changed).toHaveBeenCalledTimes(1)
    expect(useKoharuStore.getState()).toMatchObject({ selectionBounds: bounds, fitScale: 0.8 })

    move({ ...bounds, height: 60 })
    move(null)
    expect(useKoharuStore.getState().selectionBounds).toBeNull()
    vi.advanceTimersToNextFrame()
    expect(useKoharuStore.getState().selectionBounds).toBeNull()
  } finally {
    unsubscribe()
    vi.useRealTimers()
  }
})
