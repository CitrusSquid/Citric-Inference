import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { invoke } from '@tauri-apps/api/core'
import {
  AlertTriangle,
  Code2,
  Download,
  Eye,
  RotateCw,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import type { BundledLanguage } from 'shiki'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { CodeBlock } from '@/components/ai-elements/code-block'
import { useChatAttachments } from '@/hooks/useChatAttachments'
import { createImageAttachment } from '@/types/attachment'
import { cn } from '@/lib/utils'
import {
  captureHtmlToPngDataUrl,
  captureSvgToPngDataUrl,
  extractArtifactsFromText,
  isTauriRuntime,
  registerPreviewCapture,
  usePreviewStore,
  type LayoutDiagnostics,
  type PreviewCaptureResult,
  type PreviewDiagnostics,
  type ThreadArtifact,
} from './previewStore'
import { useTr } from './parts'

type Backdrop = 'light' | 'dark' | 'checker'

const ZOOM_STEPS = [0.5, 0.75, 1, 1.25, 1.5]
const MAX_DIAG_ERRORS = 20

const CHECKER_STYLE = {
  backgroundImage:
    'linear-gradient(45deg, rgba(128,128,128,0.16) 25%, transparent 25%), ' +
    'linear-gradient(-45deg, rgba(128,128,128,0.16) 25%, transparent 25%), ' +
    'linear-gradient(45deg, transparent 75%, rgba(128,128,128,0.16) 75%), ' +
    'linear-gradient(-45deg, transparent 75%, rgba(128,128,128,0.16) 75%)',
  backgroundSize: '16px 16px',
  backgroundPosition: '0 0, 0 8px, 8px -8px, -8px 0px',
} as const

/**
 * Compact preview buttons shown beneath completed assistant messages that contain
 * HTML or SVG blocks. Keeps RenderMarkdown untouched and avoids auto-mounting
 * iframes inline in the conversation stream.
 */
export const MessageArtifactButtons = memo(function MessageArtifactButtons({
  threadId,
  messageId,
  text,
}: {
  threadId?: string
  messageId: string
  text: string
}) {
  const tr = useTr()
  const openArtifact = usePreviewStore((s) => s.openArtifact)
  const selectedKey = usePreviewStore((s) => s.selectedKey)
  const openThreadId = usePreviewStore((s) => s.openThreadId)

  const artifacts = useMemo(
    () => (text ? extractArtifactsFromText(messageId, text) : []),
    [messageId, text]
  )

  if (!threadId || artifacts.length === 0) return null

  return (
    <div className="mt-2 flex flex-wrap gap-1.5" data-testid="message-artifact-buttons">
      {artifacts.map((art, idx) => {
        const active = openThreadId === threadId && selectedKey === art.key
        return (
          <button
            key={art.key}
            type="button"
            onClick={() => openArtifact(threadId, art.key)}
            className={cn(
              'inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-xs transition-colors cursor-pointer',
              active
                ? 'border-[var(--rl-green)]/50 bg-[var(--rl-green-soft)] text-foreground'
                : 'border-border bg-secondary/60 text-muted-foreground hover:bg-accent hover:text-foreground'
            )}
          >
            <Eye className="size-3.5" />
            <span>
              {tr('preview.openLabel', {
                type: art.label,
                num: artifacts.length > 1 ? ` #${idx + 1}` : '',
              })}
            </span>
          </button>
        )
      })}
    </div>
  )
})

function buildDevPreviewSrcDoc(code: string, isSvg: boolean): string {
  const csp = isSvg
    ? "default-src 'none'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; connect-src 'none'; form-action 'none'"
    : "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; connect-src 'none'; form-action 'none'"
  const meta = `<meta http-equiv="Content-Security-Policy" content="${csp}"><meta name="referrer" content="no-referrer">`
  if (isSvg) {
    return `<!doctype html><html><head>${meta}<style>html,body{margin:0;padding:12px;width:100%;height:100%;display:flex;align-items:center;justify-content:center;background:transparent;box-sizing:border-box;}svg{max-width:100%;max-height:100%;height:auto;width:auto;}</style></head><body>${code}</body></html>`
  }
  return `<!doctype html><html><head>${meta}</head><body>${code}</body></html>`
}

export const ArtifactPreviewPane = memo(function ArtifactPreviewPane({
  threadId,
  artifacts,
  isStreaming,
}: {
  threadId: string
  artifacts: ThreadArtifact[]
  isStreaming: boolean
}) {
  const tr = useTr()
  const selectedKey = usePreviewStore((s) => s.selectedKey)
  const selectArtifact = usePreviewStore((s) => s.selectArtifact)
  const close = usePreviewStore((s) => s.close)
  const liveArtifact = usePreviewStore((s) => s.liveArtifactsByThread[threadId])

  const mergedArtifacts = useMemo(() => {
    if (!liveArtifact) return artifacts
    return [...artifacts, liveArtifact]
  }, [artifacts, liveArtifact])

  const [tab, setTab] = useState<'preview' | 'code'>('preview')
  const [backdrop, setBackdrop] = useState<Backdrop>('light')
  const [zoom, setZoom] = useState<number>(1)
  const [reloadNonce, setReloadNonce] = useState(0)
  const [showErrors, setShowErrors] = useState(false)
  const [capturing, setCapturing] = useState(false)
  const [diagnostics, setDiagnostics] = useState<PreviewDiagnostics>({
    errors: [],
    layout: null,
  })
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [fallbackSrcDoc, setFallbackSrcDoc] = useState<string>('')
  const previewIdRef = useRef<string | null>(null)
  const iframeRef = useRef<HTMLIFrameElement | null>(null)
  const diagnosticsRef = useRef<PreviewDiagnostics>(diagnostics)
  const loadedTokenRef = useRef<string>('')
  const prevArtifactCountRef = useRef(mergedArtifacts.length)

  diagnosticsRef.current = diagnostics

  const activeArtifact = useMemo(() => {
    if (mergedArtifacts.length === 0) return undefined
    return (
      mergedArtifacts.find((a) => a.key === selectedKey) ??
      mergedArtifacts[mergedArtifacts.length - 1]
    )
  }, [mergedArtifacts, selectedKey])

  const activeRevision =
    activeArtifact && liveArtifact && activeArtifact.key === liveArtifact.key
      ? liveArtifact.revision
      : 0
  const expectedLoadToken = activeArtifact
    ? `${activeArtifact.key}:${activeRevision}:${reloadNonce}`
    : ''
  const expectedLoadTokenRef = useRef(expectedLoadToken)
  expectedLoadTokenRef.current = expectedLoadToken

  // Switch backdrop default nicely for SVG vs HTML when artifact type changes
  useEffect(() => {
    if (!activeArtifact) return
    setBackdrop(activeArtifact.type === 'svg' ? 'checker' : 'light')
  }, [activeArtifact?.key, activeArtifact?.type])

  // Auto-advance to the newest artifact when a new reply finishes while pane is open
  useEffect(() => {
    if (mergedArtifacts.length > prevArtifactCountRef.current && mergedArtifacts.length > 0) {
      selectArtifact(mergedArtifacts[mergedArtifacts.length - 1].key)
    }
    prevArtifactCountRef.current = mergedArtifacts.length
  }, [mergedArtifacts, selectArtifact])

  // Register active artifact with the isolated offline strixpreview:// scheme
  useEffect(() => {
    let cancelled = false
    setDiagnostics({ errors: [], layout: null })
    setShowErrors(false)

    const releasePrevious = () => {
      const oldId = previewIdRef.current
      previewIdRef.current = null
      if (oldId && isTauriRuntime()) {
        void invoke('strixllama_preview_clear', { id: oldId }).catch(() => {})
      }
    }

    if (!activeArtifact) {
      releasePrevious()
      setPreviewUrl(null)
      setFallbackSrcDoc('')
      return
    }

    if (!isTauriRuntime()) {
      setPreviewUrl(null)
      setFallbackSrcDoc(
        buildDevPreviewSrcDoc(activeArtifact.code, activeArtifact.type === 'svg')
      )
      return
    }

    void invoke<string>('strixllama_preview_register', {
      code: activeArtifact.code,
      isSvg: activeArtifact.type === 'svg',
    })
      .then((id) => {
        if (cancelled) {
          void invoke('strixllama_preview_clear', { id }).catch(() => {})
          return
        }
        releasePrevious()
        previewIdRef.current = id
        setPreviewUrl(`http://strixpreview.localhost/${id}?r=${reloadNonce}&v=${activeRevision}`)
      })
      .catch((err) => {
        if (!cancelled) {
          toast.error(String(err))
        }
      })

    return () => {
      cancelled = true
    }
  }, [activeArtifact?.key, activeArtifact?.code, activeArtifact?.type, activeRevision, reloadNonce])

  // Free the Rust preview buffer cleanly on unmount
  useEffect(() => {
    return () => {
      const oldId = previewIdRef.current
      previewIdRef.current = null
      if (oldId && isTauriRuntime()) {
        void invoke('strixllama_preview_clear', { id: oldId }).catch(() => {})
      }
    }
  }, [])

  // Receive rate-limited diagnostics strictly from our own preview iframe
  useEffect(() => {
    const onMessage = (event: MessageEvent) => {
      if (!iframeRef.current || event.source !== iframeRef.current.contentWindow) {
        return
      }
      const data = event.data as Record<string, unknown> | null
      if (!data || data.__strixPreview !== true) return
      if (data.kind === 'error' && typeof data.message === 'string') {
        const msg = data.message.slice(0, 300)
        setDiagnostics((prev) => {
          if (prev.errors.length >= MAX_DIAG_ERRORS) return prev
          return { ...prev, errors: [...prev.errors, msg] }
        })
      } else if (data.kind === 'layout') {
        const layout: LayoutDiagnostics = {
          scrollWidth: Number(data.scrollWidth) || 0,
          scrollHeight: Number(data.scrollHeight) || 0,
          innerWidth: Number(data.innerWidth) || 0,
          innerHeight: Number(data.innerHeight) || 0,
          overflowX: Boolean(data.overflowX),
          overflowY: Boolean(data.overflowY),
          brokenImages: Number(data.brokenImages) || 0,
        }
        setDiagnostics((prev) => ({ ...prev, layout }))
      }
    }
    window.addEventListener('message', onMessage)
    return () => window.removeEventListener('message', onMessage)
  }, [])

  const captureCurrentPreview = useCallback(async (): Promise<PreviewCaptureResult> => {
    if (!activeArtifact) {
      return { dataUrl: null, diagnostics: diagnosticsRef.current }
    }
    if (activeArtifact.type === 'svg') {
      const dataUrl = await captureSvgToPngDataUrl(activeArtifact.code)
      return { dataUrl, diagnostics: diagnosticsRef.current }
    }
    // Wait for the current revision iframe load event + paint settle
    const deadline = Date.now() + 3000
    while (
      Date.now() < deadline &&
      loadedTokenRef.current !== expectedLoadTokenRef.current
    ) {
      await new Promise((resolve) => setTimeout(resolve, 40))
    }
    await new Promise<void>((resolve) =>
      requestAnimationFrame(() => requestAnimationFrame(() => resolve()))
    )
    await new Promise((resolve) => setTimeout(resolve, 120))
    const dataUrl = iframeRef.current
      ? await captureHtmlToPngDataUrl(iframeRef.current)
      : null
    return { dataUrl, diagnostics: diagnosticsRef.current }
  }, [activeArtifact])

  // Expose live capture callback to the agentic preview_screenshot tool
  useEffect(() => {
    return registerPreviewCapture(threadId, captureCurrentPreview)
  }, [threadId, captureCurrentPreview])

  // Eyeball icon: capture screenshot and attach it to the chat composer (no auto-send)
  const handleSendScreenshotToChat = useCallback(async () => {
    if (!activeArtifact || capturing) return
    setCapturing(true)
    try {
      const { dataUrl } = await captureCurrentPreview()
      if (!dataUrl) {
        toast.error('Could not capture preview screenshot.')
        return
      }
      const commaIdx = dataUrl.indexOf(',')
      const base64 = commaIdx >= 0 ? dataUrl.slice(commaIdx + 1) : ''
      const approxSize = Math.floor((base64.length * 3) / 4)
      const contentHash = `${activeArtifact.key}:${activeRevision}:${base64.length}:${base64.slice(0, 32)}`
      const att = createImageAttachment({
        name: `preview-${activeArtifact.index + 1}.png`,
        size: approxSize,
        mimeType: 'image/png',
        base64,
        dataUrl,
      })
      att.contentHash = contentHash
      useChatAttachments.getState().setAttachments(threadId, (prev) => {
        if (prev.some((a) => a.type === 'image' && a.contentHash === contentHash)) {
          return prev
        }
        return [...prev, att]
      })
      toast.success(tr('preview.sentToChat'))
      const input = document.querySelector<HTMLTextAreaElement>('[data-testid="chat-input"]')
      input?.focus()
    } catch (err) {
      toast.error(err instanceof Error ? err.message : String(err))
    } finally {
      setCapturing(false)
    }
  }, [activeArtifact, activeRevision, capturing, captureCurrentPreview, threadId, tr])

  const handleDownload = () => {
    if (!activeArtifact) return
    const isSvg = activeArtifact.type === 'svg'
    const mime = isSvg ? 'image/svg+xml;charset=utf-8' : 'text/html;charset=utf-8'
    const url = URL.createObjectURL(new Blob([activeArtifact.code], { type: mime }))
    const a = document.createElement('a')
    a.href = url
    a.download = `preview-${activeArtifact.index + 1}.${isSvg ? 'svg' : 'html'}`
    a.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  const handleZoomOut = () => {
    const prev = [...ZOOM_STEPS].reverse().find((z) => z < zoom) ?? ZOOM_STEPS[0]
    setZoom(prev)
  }

  const handleZoomIn = () => {
    const next = ZOOM_STEPS.find((z) => z > zoom) ?? ZOOM_STEPS[ZOOM_STEPS.length - 1]
    setZoom(next)
  }

  if (!activeArtifact) {
    return (
      <div className="flex h-full flex-col border-l bg-background">
        <div className="flex items-center justify-between border-b px-3 py-2">
          <span className="text-xs font-medium text-muted-foreground">
            {tr('preview.title')}
          </span>
          <Button variant="ghost" size="icon-xs" onClick={close} aria-label={tr('preview.close')}>
            <X className="size-3.5" />
          </Button>
        </div>
        <div className="flex flex-1 items-center justify-center p-6 text-xs text-muted-foreground">
          {tr('preview.empty')}
        </div>
      </div>
    )
  }

  const errorCount = diagnostics.errors.length
  const hasOverflow =
    Boolean(diagnostics.layout?.overflowX) ||
    Boolean(diagnostics.layout?.overflowY) ||
    (diagnostics.layout?.brokenImages ?? 0) > 0

  return (
    <div
      className="flex h-full min-w-0 flex-col border-l bg-background"
      data-testid="artifact-preview-pane"
    >
      {/* Top bar */}
      <div className="flex flex-wrap items-center gap-1.5 border-b px-2.5 py-2">
        <div className="flex items-center rounded-md border bg-secondary/40 p-0.5 text-xs">
          <button
            type="button"
            onClick={() => setTab('preview')}
            className={cn(
              'flex items-center gap-1 rounded px-2 py-0.5 transition-colors cursor-pointer',
              tab === 'preview'
                ? 'bg-background text-foreground shadow-xs'
                : 'text-muted-foreground hover:text-foreground'
            )}
          >
            <Eye className="size-3" />
            {tr('preview.tabPreview')}
          </button>
          <button
            type="button"
            onClick={() => setTab('code')}
            className={cn(
              'flex items-center gap-1 rounded px-2 py-0.5 transition-colors cursor-pointer',
              tab === 'code'
                ? 'bg-background text-foreground shadow-xs'
                : 'text-muted-foreground hover:text-foreground'
            )}
          >
            <Code2 className="size-3" />
            {tr('preview.tabCode')}
          </button>
        </div>

        {mergedArtifacts.length > 1 && (
          <select
            aria-label={tr('preview.version')}
            value={activeArtifact.key}
            onChange={(e) => selectArtifact(e.target.value)}
            className="h-6 rounded-md border bg-background px-1.5 font-mono text-[11px] text-foreground"
          >
            {mergedArtifacts.map((art, i) => (
              <option key={art.key} value={art.key}>
                v{i + 1} · {art.label}
              </option>
            ))}
          </select>
        )}

        <span className="rounded border border-[var(--rl-green)]/30 bg-[var(--rl-green-soft)] px-1.5 py-0.5 font-mono text-[10px] text-[var(--rl-green)]">
          {tr('preview.offline')}
        </span>

        <div className="ml-auto flex items-center gap-1">
          <Button
            variant="ghost"
            size="icon-xs"
            onClick={() => setReloadNonce((n) => n + 1)}
            title={tr('preview.reload')}
          >
            <RotateCw className="size-3.5" />
          </Button>
          <Button
            variant="ghost"
            size="icon-xs"
            onClick={handleDownload}
            title={tr('preview.download')}
          >
            <Download className="size-3.5" />
          </Button>
          <Button
            variant="ghost"
            size="icon-xs"
            onClick={close}
            aria-label={tr('preview.close')}
          >
            <X className="size-3.5" />
          </Button>
        </div>
      </div>

      {/* Secondary controls: backdrop, zoom, diagnostics, Eyeball send-to-chat */}
      <div className="flex flex-wrap items-center gap-1.5 border-b bg-muted/20 px-2.5 py-1.5 text-[11px]">
        <div className="flex items-center rounded border bg-background p-0.5">
          {(['light', 'dark', 'checker'] as const).map((b) => (
            <button
              key={b}
              type="button"
              onClick={() => setBackdrop(b)}
              className={cn(
                'rounded px-1.5 py-0.5 capitalize transition-colors cursor-pointer',
                backdrop === b
                  ? 'bg-secondary text-foreground'
                  : 'text-muted-foreground hover:text-foreground'
              )}
            >
              {tr(`preview.backdrop.${b}`)}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-0.5 font-mono tabular-nums text-muted-foreground">
          <Button variant="ghost" size="icon-xs" onClick={handleZoomOut} aria-label="Zoom out">
            <ZoomOut className="size-3" />
          </Button>
          <button
            type="button"
            onClick={() => setZoom(1)}
            className="w-[4ch] text-center hover:text-foreground cursor-pointer"
          >
            {Math.round(zoom * 100)}%
          </button>
          <Button variant="ghost" size="icon-xs" onClick={handleZoomIn} aria-label="Zoom in">
            <ZoomIn className="size-3" />
          </Button>
        </div>

        {(errorCount > 0 || hasOverflow) && (
          <button
            type="button"
            onClick={() => setShowErrors((v) => !v)}
            className={cn(
              'inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[10px] cursor-pointer',
              errorCount > 0
                ? 'border-destructive/40 bg-destructive/10 text-destructive'
                : 'border-[var(--rl-amber)]/40 bg-[var(--rl-amber-soft)] text-[var(--rl-amber)]'
            )}
          >
            <AlertTriangle className="size-3" />
            {errorCount > 0 ? `${errorCount} err` : 'overflow'}
          </button>
        )}

        <div className="ml-auto flex items-center gap-1">
          <Button
            variant="ghost"
            size="icon-xs"
            disabled={isStreaming || capturing}
            onClick={() => void handleSendScreenshotToChat()}
            aria-label={tr('preview.sendToChat')}
            title={tr('preview.sendToChat')}
          >
            <Eye className="size-3.5" />
          </Button>
        </div>
      </div>

      {/* Expandable diagnostics drawer */}
      {showErrors && (errorCount > 0 || hasOverflow) && (
        <div className="max-h-32 overflow-auto border-b bg-secondary/40 px-3 py-2 font-mono text-[11px] text-muted-foreground">
          {diagnostics.errors.map((err, i) => (
            <div key={i} className="truncate text-destructive" title={err}>
              {err}
            </div>
          ))}
          {diagnostics.layout?.overflowX && (
            <div className="text-[var(--rl-amber)]">
              Horizontal overflow: {diagnostics.layout.scrollWidth}px &gt;{' '}
              {diagnostics.layout.innerWidth}px
            </div>
          )}
          {diagnostics.layout?.overflowY && (
            <div className="text-[var(--rl-amber)]">
              Vertical overflow: {diagnostics.layout.scrollHeight}px &gt;{' '}
              {diagnostics.layout.innerHeight}px
            </div>
          )}
          {(diagnostics.layout?.brokenImages ?? 0) > 0 && (
            <div className="text-[var(--rl-amber)]">
              Broken images: {diagnostics.layout?.brokenImages}
            </div>
          )}
        </div>
      )}

      {/* Viewport */}
      <div
        className={cn(
          'relative min-h-0 flex-1 overflow-auto',
          backdrop === 'light' && 'bg-white',
          backdrop === 'dark' && 'bg-[#111111]'
        )}
        style={backdrop === 'checker' ? CHECKER_STYLE : undefined}
      >
        {tab === 'preview' ? (
          <div
            className="h-full w-full origin-top-left"
            style={
              zoom === 1
                ? undefined
                : {
                    transform: `scale(${zoom})`,
                    width: `${100 / zoom}%`,
                    height: `${100 / zoom}%`,
                  }
            }
          >
            {(previewUrl || fallbackSrcDoc) && (
              <iframe
                ref={iframeRef}
                key={expectedLoadToken}
                onLoad={() => {
                  loadedTokenRef.current = expectedLoadToken
                }}
                title={tr('preview.title')}
                data-testid="artifact-preview-iframe"
                className="h-full w-full border-0 bg-transparent"
                sandbox={activeArtifact.type === 'html' ? 'allow-scripts' : ''}
                referrerPolicy="no-referrer"
                {...(previewUrl ? { src: previewUrl } : { srcDoc: fallbackSrcDoc })}
              />
            )}
          </div>
        ) : (
          <div className="h-full overflow-auto bg-background">
            <CodeBlock
              code={activeArtifact.code}
              language={(activeArtifact.type === 'svg' ? 'xml' : 'html') as BundledLanguage}
            />
          </div>
        )}
      </div>
    </div>
  )
})
