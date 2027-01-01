import { beforeEach, describe, expect, it } from 'vitest'
import {
  clearThreadTelemetry,
  consumeInspectTurn,
  contextRatio,
  createStrixMetadataExtractor,
  formatCtx,
  formatTps,
  isInspectTurnPending,
  markInspectTurn,
  useTelemetryStore,
} from './telemetry'
import { parseLoadProgressFromLog } from './status'

describe('telemetry formatters', () => {
  it('formats TPS to 1 decimal or em dash', () => {
    expect(formatTps(null)).toBe('—')
    expect(formatTps(undefined)).toBe('—')
    expect(formatTps(0)).toBe('—')
    expect(formatTps(-5)).toBe('—')
    expect(formatTps(Number.NaN)).toBe('—')
    expect(formatTps(8.44)).toBe('8.4')
    expect(formatTps(69.26)).toBe('69.3')
    expect(formatTps(1412.5)).toBe('1412.5')
  })

  it('formats context sizes compactly', () => {
    expect(formatCtx(0)).toBe('0')
    expect(formatCtx(450)).toBe('450')
    expect(formatCtx(12400)).toBe('12.4K')
    expect(formatCtx(262144)).toBe('262K')
    expect(formatCtx(1_048_576)).toBe('1.0M')
  })

  it('computes clamped context ratios', () => {
    expect(contextRatio(100, undefined)).toBe(0)
    expect(contextRatio(100, 0)).toBe(0)
    expect(contextRatio(-5, 100)).toBe(0)
    expect(contextRatio(80, 100)).toBe(0.8)
    expect(contextRatio(200, 100)).toBe(1)
  })
})

describe('createStrixMetadataExtractor', () => {
  beforeEach(() => {
    clearThreadTelemetry('t1')
    clearThreadTelemetry('t2')
  })

  it('tracks prefill and decode per thread, throttles updates, and flushes on buildMetadata', () => {
    let clock = 0
    const extractor = createStrixMetadataExtractor('t1', 150, () => clock)
    const stream = extractor.createStreamExtractor()

    // First prefill chunk flushes immediately
    stream.processChunk({
      prompt_progress: { total: 2000, processed: 1000, cache: 200, time_ms: 500 },
    })
    let s = useTelemetryStore.getState().liveByThread['t1']
    expect(s?.phase).toBe('prefill')
    expect(s?.promptTokens).toBe(2000)
    expect(s?.promptTps).toBeCloseTo(1600, 1)
    expect(useTelemetryStore.getState().liveByThread['t2']).toBeUndefined()

    // Within throttle window: skipped
    clock = 50
    stream.processChunk({
      timings: {
        prompt_n: 1800,
        cache_n: 200,
        predicted_n: 10,
        prompt_per_second: 1500,
        predicted_per_second: 65.2,
      },
    })
    expect(useTelemetryStore.getState().liveByThread['t1']?.phase).toBe('prefill')

    // After throttle window: updated to decode
    clock = 200
    stream.processChunk({
      timings: {
        prompt_n: 1800,
        cache_n: 200,
        predicted_n: 42,
        prompt_per_second: 1500,
        predicted_per_second: 70.4,
      },
    })
    s = useTelemetryStore.getState().liveByThread['t1']
    expect(s?.phase).toBe('decode')
    expect(s?.decodeTps).toBeCloseTo(70.4, 1)
    expect(s?.promptTps).toBeCloseTo(1500, 1)
    expect(s?.promptTokens).toBe(2000)
    expect(s?.completionTokens).toBe(42)

    // Final chunk inside throttle window is flushed by buildMetadata()
    clock = 210
    stream.processChunk({
      timings: {
        prompt_n: 1800,
        cache_n: 200,
        predicted_n: 55,
        prompt_per_second: 1500,
        predicted_per_second: 72.1,
      },
    })
    const meta = stream.buildMetadata()
    expect(meta?.providerMetadata?.tokensPerSecond).toBeCloseTo(72.1, 1)
    expect(meta?.providerMetadata?.promptPerSecond).toBeCloseTo(1500, 1)
    expect(useTelemetryStore.getState().liveByThread['t1']?.completionTokens).toBe(55)
  })
})

describe('Wall 3 inspect web-tool suppression', () => {
  it('consumes the flag once per marked turn and isolates threads', () => {
    expect(isInspectTurnPending('t-wall')).toBe(false)
    markInspectTurn('t-wall')
    expect(isInspectTurnPending('t-wall')).toBe(true)
    expect(isInspectTurnPending('t-other')).toBe(false)
    expect(consumeInspectTurn('t-other')).toBe(false)
    expect(consumeInspectTurn('t-wall')).toBe(true)
    expect(consumeInspectTurn('t-wall')).toBe(false)
    expect(isInspectTurnPending('t-wall')).toBe(false)
  })
})

describe('parseLoadProgressFromLog', () => {
  it('parses loading weights ratio and later startup milestones monotonically', () => {
    expect(parseLoadProgressFromLog('')).toBeNull()
    expect(parseLoadProgressFromLog('starting server')).toBeNull()
    expect(parseLoadProgressFromLog('load_tensors: foo')).toBe(20)
    expect(parseLoadProgressFromLog('loading weights: 10.0 of 20.0 GiB')).toBeCloseTo(42.5, 1)
    expect(parseLoadProgressFromLog('loading weights: 20.0 of 20.0 GiB\nwarming up')).toBe(94)
    expect(parseLoadProgressFromLog('loading weights: 20.0 of 20.0 GiB\nserver is listening')).toBe(98)
  })
})
