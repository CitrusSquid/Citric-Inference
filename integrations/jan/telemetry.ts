import { create } from 'zustand'
import type { MetadataExtractor } from '@ai-sdk/openai-compatible'
import { useAppState } from '@/hooks/useAppState'

export type TelemetryPhase = 'idle' | 'prefill' | 'decode'

export type ThreadTelemetry = {
  decodeTps: number | null
  promptTps: number | null
  promptTokens: number
  completionTokens: number
  phase: TelemetryPhase
}

type TelemetryState = {
  liveByThread: Record<string, ThreadTelemetry>
  setThread: (threadId: string, stats: ThreadTelemetry) => void
  clearLive: (threadId: string) => void
}

const THROTTLE_MS = 150

export const useTelemetryStore = create<TelemetryState>((set) => ({
  liveByThread: {},
  setThread: (threadId, stats) =>
    set((s) => ({
      liveByThread: {
        ...s.liveByThread,
        [threadId]: stats,
      },
    })),
  clearLive: (threadId) =>
    set((s) => {
      if (!(threadId in s.liveByThread)) return s
      const next = { ...s.liveByThread }
      delete next[threadId]
      return { liveByThread: next }
    }),
}))

export function clearThreadTelemetry(threadId: string | undefined) {
  if (!threadId) return
  useTelemetryStore.getState().clearLive(threadId)
}

/**
 * Pure formatting helpers used by the fixed-width T/S and CTX HUD.
 */
export function formatTps(n: number | null | undefined): string {
  if (typeof n !== 'number' || !Number.isFinite(n) || n <= 0) return '—'
  return n.toFixed(1)
}

export function formatCtx(n: number): string {
  if (!Number.isFinite(n) || n <= 0) return '0'
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`
  if (n >= 100_000) return `${Math.round(n / 1000)}K`
  if (n >= 1_000) return `${(n / 1000).toFixed(1)}K`
  return String(Math.round(n))
}

export function contextRatio(used: number, max: number | undefined): number {
  if (!max || !Number.isFinite(max) || max <= 0) return 0
  if (!Number.isFinite(used) || used <= 0) return 0
  return Math.min(1, used / max)
}

interface LlamaCppTimings {
  prompt_n?: number
  predicted_n?: number
  predicted_per_second?: number
  prompt_per_second?: number
  cache_n?: number
}

interface LlamaCppPromptProgress {
  total?: number
  cache?: number
  processed?: number
  time_ms?: number
}

interface LlamaCppChunk {
  timings?: LlamaCppTimings
  prompt_progress?: LlamaCppPromptProgress
}

const totalPromptTokens = (t: LlamaCppTimings): number =>
  (t.prompt_n ?? 0) + (t.cache_n ?? 0)

/**
 * Extracts per-conversation decode/prefill throughput and token counts from
 * llama-server's SSE chunks (already requested via `timings_per_token: true`
 * and `return_progress: true`), bound strictly to `boundThreadId` so
 * concurrent conversations never overwrite each other's metrics.
 *
 * Store writes are throttled to ~150 ms during streaming and always flushed on
 * `buildMetadata()`.
 */
export function createStrixMetadataExtractor(
  boundThreadId?: string,
  throttleMs = THROTTLE_MS,
  nowFn: () => number = () => performance.now()
): MetadataExtractor {
  const buildFromTimings = (t: LlamaCppTimings) => ({
    providerMetadata: {
      promptTokens: totalPromptTokens(t),
      completionTokens: t.predicted_n ?? null,
      tokensPerSecond: t.predicted_per_second ?? null,
      promptPerSecond: t.prompt_per_second ?? null,
    },
  })

  return {
    extractMetadata: async ({ parsedBody }: { parsedBody: unknown }) => {
      const body = parsedBody as LlamaCppChunk
      return body?.timings ? buildFromTimings(body.timings) : undefined
    },
    createStreamExtractor: () => {
      let lastTimings: LlamaCppTimings | undefined
      let lastPromptTps: number | null = null
      let lastFlush = -Infinity
      let pending: ThreadTelemetry | null = null

      const resolveThreadId = () =>
        boundThreadId || useAppState.getState().currentStreamThreadId

      const flush = (force: boolean) => {
        if (!pending) return
        const tid = resolveThreadId()
        if (!tid) return
        const now = nowFn()
        if (!force && now - lastFlush < throttleMs) return
        lastFlush = now
        useTelemetryStore.getState().setThread(tid, pending)
        useAppState.getState().updateThreadLiveTokenStats?.(tid, {
          promptTokens: pending.promptTokens,
          completionTokens: pending.completionTokens,
          tokensPerSecond: pending.decodeTps,
          promptPerSecond: pending.promptTps,
        })
        useAppState.getState().updateLiveTokenStats?.({
          promptTokens: pending.promptTokens,
          completionTokens: pending.completionTokens,
          tokensPerSecond: pending.decodeTps,
          promptPerSecond: pending.promptTps,
        })
      }

      return {
        processChunk: (parsedChunk: unknown) => {
          const chunk = parsedChunk as LlamaCppChunk
          const state = useAppState.getState()
          const tid = resolveThreadId()
          if (state.loadingModel) state.updateLoadingModel?.(false)
          if (tid) state.updateThreadLoadingModel?.(tid, false)

          const pp = chunk?.prompt_progress
          if (
            pp &&
            typeof pp.total === 'number' &&
            typeof pp.processed === 'number'
          ) {
            const cache = pp.cache ?? 0
            const timeMs = pp.time_ms ?? 0
            const progress = {
              total: pp.total,
              processed: pp.processed,
              cache,
              time_ms: timeMs,
            }
            state.updatePromptProgress?.(progress)
            if (tid) state.updateThreadPromptProgress?.(tid, progress)
            const fresh = Math.max(0, pp.processed - cache)
            if (timeMs > 0 && fresh > 0) {
              lastPromptTps = fresh / (timeMs / 1000)
            }
            pending = {
              decodeTps: pending?.decodeTps ?? null,
              promptTps: lastPromptTps,
              promptTokens: pp.total,
              completionTokens: pending?.completionTokens ?? 0,
              phase: 'prefill',
            }
            flush(false)
          }

          if (chunk?.timings) {
            lastTimings = chunk.timings
            const promptN = chunk.timings.prompt_n ?? 0
            const rawPromptTps = chunk.timings.prompt_per_second
            if (
              typeof rawPromptTps === 'number' &&
              Number.isFinite(rawPromptTps) &&
              rawPromptTps > 0 &&
              promptN > 0
            ) {
              lastPromptTps = rawPromptTps
            } else if (
              lastPromptTps == null &&
              typeof rawPromptTps === 'number' &&
              Number.isFinite(rawPromptTps) &&
              rawPromptTps > 0
            ) {
              lastPromptTps = rawPromptTps
            }
            const rawDecodeTps = chunk.timings.predicted_per_second
            const decodeTps =
              typeof rawDecodeTps === 'number' &&
              Number.isFinite(rawDecodeTps) &&
              rawDecodeTps > 0
                ? rawDecodeTps
                : null
            pending = {
              decodeTps,
              promptTps: lastPromptTps,
              promptTokens: totalPromptTokens(chunk.timings),
              completionTokens: chunk.timings.predicted_n ?? 0,
              phase: decodeTps != null || (chunk.timings.predicted_n ?? 0) > 0
                ? 'decode'
                : 'prefill',
            }
            flush(false)
          }
        },
        buildMetadata: () => {
          flush(true)
          if (lastTimings) return buildFromTimings(lastTimings)
          return undefined
        },
      }
    },
  }
}

// Anti-Exfiltration Wall 3: one-shot per-thread flag that suppresses outbound
// web tools (`web_search`, `web_fetch`) during Visual Inspect & Fix turns.
const suppressedInspectThreads = new Map<string, number>()

export function markInspectTurn(threadId: string) {
  suppressedInspectThreads.set(
    threadId,
    (suppressedInspectThreads.get(threadId) ?? 0) + 1
  )
}

export function consumeInspectTurn(threadId: string | undefined): boolean {
  if (!threadId) return false
  const count = suppressedInspectThreads.get(threadId) ?? 0
  if (count <= 0) return false
  if (count === 1) suppressedInspectThreads.delete(threadId)
  else suppressedInspectThreads.set(threadId, count - 1)
  return true
}

export function isInspectTurnPending(threadId: string | undefined): boolean {
  if (!threadId) return false
  return (suppressedInspectThreads.get(threadId) ?? 0) > 0
}
