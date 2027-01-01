import { create } from 'zustand'
import { invoke } from '@tauri-apps/api/core'
import type { UIMessage } from 'ai'

export type ArtifactType = 'html' | 'svg'

// Self-contained copy of Jan's html/svg fence splitter so previewStore works
// even in unit tests that partially mock `@/lib/utils`.
const ARTIFACT_RE =
  /(^|\n)(`{3,})[ \t]*([^\n]*)\n([\s\S]*?)\n\2[ \t]*(?=\n|$)|(<svg\b[\s\S]*?<\/svg>)/gi

const bodyIsLoneSvg = (body: string) => {
  const t = body.trim()
  return /^<svg\b/i.test(t) && /<\/svg>$/i.test(t)
}

function splitArtifactSegments(
  content: string
): Array<{ type: ArtifactType; content: string }> {
  const out: Array<{ type: ArtifactType; content: string }> = []
  let match: RegExpExecArray | null
  ARTIFACT_RE.lastIndex = 0
  while ((match = ARTIFACT_RE.exec(content)) !== null) {
    const isFence = match[2] !== undefined
    if (isFence) {
      const lang = match[3].trim().split(/\s+/)[0].toLowerCase()
      const body = match[4]
      if (lang === 'svg' || lang === 'html') {
        out.push({ type: lang, content: body })
      } else if (bodyIsLoneSvg(body)) {
        out.push({ type: 'svg', content: body })
      }
    } else {
      out.push({ type: 'svg', content: match[5] })
    }
  }
  return out
}

export type ThreadArtifact = {
  key: string
  messageId: string
  index: number
  type: ArtifactType
  code: string
  label: string
}

export type LiveArtifact = ThreadArtifact & {
  revision: number
}

export type LayoutDiagnostics = {
  scrollWidth: number
  scrollHeight: number
  innerWidth: number
  innerHeight: number
  overflowX: boolean
  overflowY: boolean
  brokenImages: number
}

export type PreviewDiagnostics = {
  errors: string[]
  layout: LayoutDiagnostics | null
}

export type PreviewCaptureResult = {
  dataUrl: string | null
  diagnostics: PreviewDiagnostics
}

export type PreviewPatchEdit = {
  old_text: string
  new_text: string
}

export type PreviewEditResult =
  | { ok: true; applied: number; totalLines: number; revision: number }
  | { ok: false; error: string }

type PreviewCaptureFn = () => Promise<PreviewCaptureResult>
const captureRegistry = new Map<string, PreviewCaptureFn>()

export function registerPreviewCapture(threadId: string, fn: PreviewCaptureFn): () => void {
  captureRegistry.set(threadId, fn)
  return () => {
    if (captureRegistry.get(threadId) === fn) {
      captureRegistry.delete(threadId)
    }
  }
}

export async function waitForPreviewCapture(
  threadId: string,
  timeoutMs = 4000
): Promise<PreviewCaptureResult> {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    const fn = captureRegistry.get(threadId)
    if (fn) {
      return fn()
    }
    await new Promise((resolve) => setTimeout(resolve, 60))
  }
  throw new Error('Preview pane did not become ready in time to capture screenshot.')
}

const LIVE_KEY_PREFIX = 'live:'

type PreviewStoreState = {
  openThreadId: string | null
  selectedKey: string | null
  visualLoopByThread: Record<string, boolean>
  liveArtifactsByThread: Record<string, LiveArtifact>
  openArtifact: (threadId: string, key: string) => void
  selectArtifact: (key: string) => void
  close: () => void
  resetForThread: (threadId: string) => void
  setVisualLoop: (threadId: string, enabled: boolean) => void
  writeLiveArtifact: (threadId: string, type: ArtifactType, code: string) => LiveArtifact
  editLiveArtifact: (
    threadId: string,
    edits: PreviewPatchEdit[],
    fallbackArtifact?: ThreadArtifact
  ) => PreviewEditResult
  clearLiveArtifact: (threadId: string) => void
}

export const usePreviewStore = create<PreviewStoreState>((set, get) => ({
  openThreadId: null,
  selectedKey: null,
  visualLoopByThread: {},
  liveArtifactsByThread: {},
  openArtifact: (threadId, key) =>
    set({ openThreadId: threadId, selectedKey: key }),
  selectArtifact: (key) => set({ selectedKey: key }),
  close: () =>
    set({
      openThreadId: null,
      selectedKey: null,
    }),
  resetForThread: (threadId) =>
    set((s) => {
      if (s.openThreadId === threadId) return s
      return {
        openThreadId: null,
        selectedKey: null,
      }
    }),
  setVisualLoop: (threadId, enabled) =>
    set((s) => ({
      visualLoopByThread: {
        ...s.visualLoopByThread,
        [threadId]: enabled,
      },
    })),
  writeLiveArtifact: (threadId, type, code) => {
    const prev = get().liveArtifactsByThread[threadId]
    const revision = (prev?.revision ?? 0) + 1
    const key = `${LIVE_KEY_PREFIX}${threadId}`
    const artifact: LiveArtifact = {
      key,
      messageId: key,
      index: 0,
      type,
      code,
      label: `${type.toUpperCase()} (live)`,
      revision,
    }
    set((s) => ({
      openThreadId: threadId,
      selectedKey: key,
      liveArtifactsByThread: {
        ...s.liveArtifactsByThread,
        [threadId]: artifact,
      },
    }))
    return artifact
  },
  editLiveArtifact: (threadId, edits, fallbackArtifact) => {
    if (!edits.length) {
      return { ok: false, error: 'No edits provided.' }
    }
    const existing = get().liveArtifactsByThread[threadId]
    const baseType: ArtifactType | undefined = existing?.type ?? fallbackArtifact?.type
    let content = existing?.code ?? fallbackArtifact?.code
    if (content === undefined || !baseType) {
      return {
        ok: false,
        error: 'No working HTML or SVG document exists yet. Call preview_write first.',
      }
    }
    for (let i = 0; i < edits.length; i++) {
      const edit = edits[i]
      if (!edit.old_text) {
        return {
          ok: false,
          error: `Edit #${i + 1} has empty old_text.`,
        }
      }
      const idx = content.indexOf(edit.old_text)
      if (idx === -1) {
        const totalLines = content.split(/\r?\n/).length
        return {
          ok: false,
          error: `Edit #${i + 1} failed: old_text not found in current document (${totalLines} lines). Call preview_read to inspect the exact text before retrying.`,
        }
      }
      content =
        content.slice(0, idx) +
        edit.new_text +
        content.slice(idx + edit.old_text.length)
    }
    const revision = (existing?.revision ?? 0) + 1
    const key = `${LIVE_KEY_PREFIX}${threadId}`
    const artifact: LiveArtifact = {
      key,
      messageId: key,
      index: 0,
      type: baseType,
      code: content,
      label: `${baseType.toUpperCase()} (live)`,
      revision,
    }
    set((s) => ({
      openThreadId: threadId,
      selectedKey: key,
      liveArtifactsByThread: {
        ...s.liveArtifactsByThread,
        [threadId]: artifact,
      },
    }))
    return {
      ok: true,
      applied: edits.length,
      totalLines: content.split(/\r?\n/).length,
      revision,
    }
  },
  clearLiveArtifact: (threadId) =>
    set((s) => {
      if (!(threadId in s.liveArtifactsByThread)) return s
      const next = { ...s.liveArtifactsByThread }
      delete next[threadId]
      return { liveArtifactsByThread: next }
    }),
}))

export function isVisualLoopEnabled(threadId?: string): boolean {
  if (!threadId) return false
  return Boolean(usePreviewStore.getState().visualLoopByThread[threadId])
}

export function extractArtifactsFromText(
  messageId: string,
  text: string
): ThreadArtifact[] {
  if (!text) return []
  return splitArtifactSegments(text).map((seg, idx) => ({
    key: `${messageId}:${idx}`,
    messageId,
    index: idx,
    type: seg.type,
    code: seg.content,
    label: seg.type.toUpperCase(),
  }))
}

export function extractThreadArtifacts(messages: UIMessage[]): ThreadArtifact[] {
  const out: ThreadArtifact[] = []
  for (const m of messages) {
    if (m.role !== 'assistant') continue
    const text = (m.parts ?? [])
      .filter(
        (p): p is { type: 'text'; text: string } =>
          p.type === 'text' && typeof (p as { text?: string }).text === 'string'
      )
      .map((p) => p.text)
      .join('\n')
    out.push(...extractArtifactsFromText(m.id, text))
  }
  return out
}

const MAX_DIAG_ERRORS = 20
const MAX_DIAG_CHARS = 500

export function sanitizeDiagnosticsText(diagnostics: PreviewDiagnostics): string {
  const parts: string[] = []
  if (diagnostics.errors.length > 0) {
    const trimmed = diagnostics.errors
      .slice(0, MAX_DIAG_ERRORS)
      .map((e) => e.replace(/[\r\n]+/g, ' ').trim().slice(0, 200))
      .filter(Boolean)
    if (trimmed.length > 0) {
      parts.push(`Console/JS errors (${trimmed.length}):\n- ${trimmed.join('\n- ')}`)
    }
  }
  if (diagnostics.layout) {
    const l = diagnostics.layout
    const issues: string[] = []
    if (l.overflowX) issues.push(`horizontal overflow (${l.scrollWidth}px > ${l.innerWidth}px)`)
    if (l.overflowY) issues.push(`vertical overflow (${l.scrollHeight}px > ${l.innerHeight}px)`)
    if (l.brokenImages > 0) issues.push(`${l.brokenImages} broken image(s)`)
    if (issues.length > 0) {
      parts.push(`Layout issues: ${issues.join(', ')}`)
    } else {
      parts.push(`Viewport: ${l.innerWidth}x${l.innerHeight}px, no overflow detected`)
    }
  }
  const joined = parts.join('\n')
  if (joined.length > MAX_DIAG_CHARS) {
    return joined.slice(0, MAX_DIAG_CHARS) + '...'
  }
  return joined || 'No runtime or layout errors reported.'
}

export const isTauriRuntime = (): boolean =>
  typeof window !== 'undefined' &&
  typeof (window as unknown as { __TAURI_INTERNALS__?: unknown }).__TAURI_INTERNALS__ !== 'undefined'

/**
 * Pure-JS offscreen canvas rasterization for SVG artifacts (never captures the main app window).
 */
export async function captureSvgToPngDataUrl(svgCode: string): Promise<string> {
  const blob = new Blob([svgCode], { type: 'image/svg+xml;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  try {
    const img = new Image()
    img.decoding = 'async'
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve()
      img.onerror = () => reject(new Error('Failed to load SVG into image element'))
      img.src = url
    })
    const maxW = 1280
    const maxH = 960
    const natW = img.naturalWidth || 800
    const natH = img.naturalHeight || 600
    const scale = Math.min(1, maxW / natW, maxH / natH)
    const w = Math.max(1, Math.round(natW * scale))
    const h = Math.max(1, Math.round(natH * scale))
    const canvas = document.createElement('canvas')
    canvas.width = w
    canvas.height = h
    const ctx = canvas.getContext('2d')
    if (!ctx) throw new Error('Canvas 2D context unavailable')
    ctx.fillStyle = '#ffffff'
    ctx.fillRect(0, 0, w, h)
    ctx.drawImage(img, 0, 0, w, h)
    return canvas.toDataURL('image/png')
  } finally {
    URL.revokeObjectURL(url)
  }
}

/**
 * Captures the rendered HTML preview iframe via native WebView2 CDP `Page.captureScreenshot`
 * clipped strictly to the iframe's bounding rectangle.
 */
export async function captureHtmlToPngDataUrl(
  iframeEl: HTMLIFrameElement
): Promise<string | null> {
  if (!isTauriRuntime()) return null
  const rect = iframeEl.getBoundingClientRect()
  if (rect.width < 2 || rect.height < 2) return null
  return invoke<string>('strixllama_capture_preview', {
    x: Math.max(0, rect.left),
    y: Math.max(0, rect.top),
    width: rect.width,
    height: rect.height,
  })
}
