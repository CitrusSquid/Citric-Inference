import { memo, useMemo } from 'react'
import { ArrowRight } from 'lucide-react'
import { IconPlayerStopFilled } from '@tabler/icons-react'
import type { ThreadMessage } from '@janhq/core'
import {
  Tooltip,
  TooltipContent,
  TooltipTrigger,
} from '@/components/ui/tooltip'
import { useTokensCount } from '@/hooks/useTokensCount'
import { cn } from '@/lib/utils'
import { useStrixLlamaStatus } from './status'
import {
  contextRatio,
  formatCtx,
  formatTps,
  useTelemetryStore,
} from './telemetry'
import { useTr } from './parts'

interface PersistedSpeed {
  tokenSpeed?: number
  promptSpeed?: number
}

function lastTurnSpeed(messages: ThreadMessage[]): PersistedSpeed | undefined {
  for (let i = messages.length - 1; i >= 0; i--) {
    const meta = messages[i]?.metadata as { tokenSpeed?: PersistedSpeed } | undefined
    if (
      meta?.tokenSpeed &&
      ((meta.tokenSpeed.tokenSpeed ?? 0) > 0 || (meta.tokenSpeed.promptSpeed ?? 0) > 0)
    ) {
      return meta.tokenSpeed
    }
  }
  return undefined
}

export const ChatTelemetryHud = memo(function ChatTelemetryHud({
  threadId,
  messages,
  availableWidth,
}: {
  threadId?: string
  messages: ThreadMessage[]
  availableWidth?: number
}) {
  const tr = useTr()
  const live = useTelemetryStore((s) =>
    threadId ? s.liveByThread[threadId] : undefined
  )
  const tokenData = useTokensCount(messages)
  const statusContext = useStrixLlamaStatus((s) => s.status?.profile?.context)

  const persisted = useMemo(() => lastTurnSpeed(messages), [messages])

  const decodeTps = live?.decodeTps ?? persisted?.tokenSpeed ?? null
  const promptTps = live?.promptTps ?? persisted?.promptSpeed ?? null
  const phase = live?.phase ?? 'idle'

  const maxCtx = tokenData.maxTokens ?? statusContext
  const usedCtx = Math.max(
    0,
    live
      ? live.promptTokens + live.completionTokens
      : tokenData.tokenCount
  )
  const pct = maxCtx && maxCtx > 0 ? Math.min(100, (usedCtx / maxCtx) * 100) : 0
  const remaining = maxCtx ? Math.max(0, maxCtx - usedCtx) : undefined

  const pctColor =
    pct >= 90
      ? 'text-destructive'
      : pct >= 75
        ? 'text-[var(--rl-amber)]'
        : 'text-muted-foreground'

  // Progressive compression order as space shrinks:
  // 1st drop prefill speed (PP), 2nd drop CTX, 3rd drop decode speed (Tg).
  const width = availableWidth ?? Number.POSITIVE_INFINITY
  const showTg = width >= 74
  const showCtx = width >= 132
  const showPp = width >= 198

  if (!showTg) return null

  return (
    <div
      className="flex shrink-0 items-center gap-2 pr-0.5 pb-1 font-mono text-[11px] leading-none tabular-nums text-muted-foreground select-none whitespace-nowrap"
      data-testid="chat-telemetry-hud"
    >
      <Tooltip>
        <TooltipTrigger asChild>
          <span className="inline-flex items-baseline whitespace-nowrap cursor-default">
            <span
              className={cn(
                'inline-block w-[5ch] text-right transition-colors',
                phase === 'decode' && 'text-foreground'
              )}
              data-testid="telemetry-decode-tps"
            >
              {formatTps(decodeTps)}
            </span>
            {showPp && (
              <>
                <span className="mx-0.5 opacity-50">/</span>
                <span
                  className={cn(
                    'inline-block w-[6ch] text-right transition-colors',
                    phase === 'prefill' && 'text-[var(--rl-amber)]'
                  )}
                  data-testid="telemetry-prompt-tps"
                >
                  {formatTps(promptTps)}
                </span>
              </>
            )}
            <span className="ml-1 opacity-60">t/s</span>
          </span>
        </TooltipTrigger>
        <TooltipContent side="top" align="end">
          <div className="space-y-0.5 font-mono text-[11px] tabular-nums">
            <div>
              {tr('telemetry.decode')}: {formatTps(decodeTps)} t/s
            </div>
            <div>
              {tr('telemetry.prefill')}: {formatTps(promptTps)} t/s
            </div>
          </div>
        </TooltipContent>
      </Tooltip>

      {showCtx && usedCtx > 0 && (
        <Tooltip>
          <TooltipTrigger asChild>
            <span
              className={cn(
                'inline-flex items-baseline whitespace-nowrap cursor-default',
                pctColor
              )}
              data-testid="telemetry-ctx"
            >
              <span className="inline-block w-[5ch] text-right">
                {formatCtx(usedCtx)}
              </span>
            </span>
          </TooltipTrigger>
          <TooltipContent side="top" align="end">
            <div className="space-y-0.5 font-mono text-[11px] tabular-nums">
              <div className="font-sans text-xs font-medium text-foreground">
                {tr('telemetry.context')}
                {maxCtx && maxCtx > 0 ? ` · ${pct.toFixed(1)}%` : ''}
              </div>
              <div>
                {tr('telemetry.used')}: {usedCtx.toLocaleString()}
                {maxCtx && maxCtx > 0 ? ` / ${maxCtx.toLocaleString()}` : ''}
              </div>
              {remaining !== undefined && (
                <div>
                  {tr('telemetry.remaining')}: {remaining.toLocaleString()}
                </div>
              )}
              {typeof tokenData.inputTokens === 'number' &&
                tokenData.inputTokens > 0 && (
                  <div>
                    {tr('telemetry.prompt')}:{' '}
                    {tokenData.inputTokens.toLocaleString()}
                  </div>
                )}
              {typeof tokenData.outputTokens === 'number' &&
                tokenData.outputTokens > 0 && (
                  <div>
                    {tr('telemetry.completion')}:{' '}
                    {tokenData.outputTokens.toLocaleString()}
                  </div>
                )}
              <div className="pt-0.5 font-sans text-[10px] text-muted-foreground">
                {tr('telemetry.compactNote')}
              </div>
            </div>
          </TooltipContent>
        </Tooltip>
      )}
    </div>
  )
})

const RING_RADIUS = 17.5
const RING_CIRCUMFERENCE = 2 * Math.PI * RING_RADIUS
// 80% compaction tick position on the outer circle (0 rad = 12 o'clock, clockwise)
const TICK_ANGLE = 0.8 * Math.PI * 2 - Math.PI / 2
const TICK_X1 = 20 + Math.cos(TICK_ANGLE) * 15.2
const TICK_Y1 = 20 + Math.sin(TICK_ANGLE) * 15.2
const TICK_X2 = 20 + Math.cos(TICK_ANGLE) * 19.6
const TICK_Y2 = 20 + Math.sin(TICK_ANGLE) * 19.6

export const ContextRingActionButton = memo(function ContextRingActionButton({
  threadId,
  messages,
  isStreaming,
  disabled,
  queueLength,
  onSend,
  onStop,
}: {
  threadId?: string
  messages: ThreadMessage[]
  isStreaming: boolean
  disabled: boolean
  queueLength: number
  onSend: () => void
  onStop: () => void
}) {
  const tr = useTr()
  const live = useTelemetryStore((s) =>
    threadId ? s.liveByThread[threadId] : undefined
  )
  const tokenData = useTokensCount(messages)
  const statusContext = useStrixLlamaStatus((s) => s.status?.profile?.context)

  const maxCtx = tokenData.maxTokens ?? statusContext
  const usedCtx = Math.max(
    0,
    live
      ? live.promptTokens + live.completionTokens
      : tokenData.tokenCount
  )
  const ratio = contextRatio(usedCtx, maxCtx)
  const pct = ratio * 100
  const dashOffset = RING_CIRCUMFERENCE * (1 - ratio)

  const strokeCls =
    pct >= 90
      ? 'stroke-destructive'
      : pct >= 75
        ? 'stroke-[var(--rl-amber)]'
        : 'stroke-[var(--rl-green)]/75'

  const tooltipText = isStreaming
    ? queueLength > 0
      ? tr('telemetry.clearQueue', { count: queueLength })
      : tr('telemetry.stop')
    : maxCtx && maxCtx > 0
      ? tr('telemetry.sendWithCtx', { pct: pct.toFixed(1) })
      : tr('telemetry.send')

  return (
    <Tooltip>
      <TooltipTrigger asChild>
        <div className="relative inline-flex size-10 shrink-0 items-center justify-center mr-0.5 mb-0">
          <svg
            aria-hidden="true"
            viewBox="0 0 40 40"
            className="pointer-events-none absolute inset-0 size-10"
          >
            <circle
              cx="20"
              cy="20"
              r={RING_RADIUS}
              fill="none"
              strokeWidth="2"
              className="stroke-muted-foreground/20"
            />
            {ratio > 0 && (
              <circle
                cx="20"
                cy="20"
                r={RING_RADIUS}
                fill="none"
                strokeWidth="2"
                strokeLinecap="round"
                strokeDasharray={RING_CIRCUMFERENCE}
                strokeDashoffset={dashOffset}
                transform="rotate(-90 20 20)"
                className={cn(
                  'transition-[stroke-dashoffset,stroke] duration-300 ease-out',
                  strokeCls
                )}
              />
            )}
            <line
              x1={TICK_X1}
              y1={TICK_Y1}
              x2={TICK_X2}
              y2={TICK_Y2}
              strokeWidth="1.5"
              strokeLinecap="round"
              className="stroke-muted-foreground/55"
            />
          </svg>

          {isStreaming ? (
            <button
              type="button"
              aria-label={tooltipText}
              onClick={onStop}
              className="relative z-10 inline-flex size-7 items-center justify-center rounded-full border border-border/70 bg-secondary/90 text-foreground/80 transition-colors hover:border-destructive/40 hover:bg-destructive/15 hover:text-destructive cursor-pointer"
            >
              <IconPlayerStopFilled className="size-3.5" />
            </button>
          ) : (
            <button
              type="button"
              aria-label={tooltipText}
              data-test-id="send-message-button"
              disabled={disabled}
              onClick={onSend}
              className="relative z-10 inline-flex size-7 items-center justify-center rounded-full border border-border/70 bg-secondary text-foreground transition-colors hover:bg-accent disabled:cursor-not-allowed disabled:opacity-40 cursor-pointer"
            >
              <ArrowRight className="size-3.5" />
            </button>
          )}
        </div>
      </TooltipTrigger>
      <TooltipContent side="top" align="end">
        <p>{tooltipText}</p>
      </TooltipContent>
    </Tooltip>
  )
})
