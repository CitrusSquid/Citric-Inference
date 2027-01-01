import { useModelProvider } from '@/hooks/useModelProvider'
import {
  sanitizeDiagnosticsText,
  usePreviewStore,
  waitForPreviewCapture,
  type ArtifactType,
  type PreviewPatchEdit,
  type ThreadArtifact,
} from './previewStore'

export const PREVIEW_TOOL_NAMES = new Set([
  'preview_write',
  'preview_edit',
  'preview_read',
  'preview_screenshot',
])

export const PREVIEW_LOOP_SYSTEM_INSTRUCTION = [
  'Visual Preview Loop is active (offline-only sandbox; no external CDN URLs or network access).',
  'You have local preview tools to build and visually verify HTML or SVG directly without rewriting the whole file on every tweak:',
  '- `preview_write`: create or replace the live HTML/SVG document in the preview pane.',
  '- `preview_edit`: apply targeted search-and-replace patch(es) in place to fix specific issues.',
  '- `preview_read`: read the current live HTML/SVG source with line numbers.',
  '- `preview_screenshot`: open/refresh the offline preview pane, capture a screenshot (when vision is enabled) plus JS/console/layout diagnostics.',
  'Workflow: write the initial document with `preview_write`, call `preview_screenshot` to inspect it, fix any clipping, overlap, alignment, contrast, or runtime issues using `preview_edit`, and call `preview_screenshot` again until it looks right. Keep everything fully self-contained.',
].join('\n')

export const PREVIEW_WRITE_DESCRIPTION =
  'Create or replace the live HTML or SVG document shown in the offline side preview pane.'

export const PREVIEW_WRITE_INPUT_SCHEMA = {
  type: 'object',
  properties: {
    type: {
      type: 'string',
      enum: ['html', 'svg'],
      description: 'Document type: "html" or "svg".',
    },
    code: {
      type: 'string',
      description: 'Complete self-contained HTML or SVG source (no external network/CDN URLs).',
    },
  },
  required: ['type', 'code'],
} as const

export const PREVIEW_EDIT_DESCRIPTION =
  'Apply targeted search-and-replace patch(es) in place to the current live HTML or SVG document in the preview pane without rewriting the whole file.'

export const PREVIEW_EDIT_INPUT_SCHEMA = {
  type: 'object',
  properties: {
    old_text: {
      type: 'string',
      description: 'Exact substring to replace (when making a single edit).',
    },
    new_text: {
      type: 'string',
      description: 'Replacement substring (when making a single edit).',
    },
    edits: {
      type: 'array',
      description: 'Optional list of sequential { old_text, new_text } replacements.',
      items: {
        type: 'object',
        properties: {
          old_text: { type: 'string' },
          new_text: { type: 'string' },
        },
        required: ['old_text', 'new_text'],
      },
    },
  },
} as const

export const PREVIEW_READ_DESCRIPTION =
  'Read the current live HTML or SVG document with line numbers (optionally sliced by start_line and end_line).'

export const PREVIEW_READ_INPUT_SCHEMA = {
  type: 'object',
  properties: {
    start_line: {
      type: 'integer',
      description: '1-based start line (default 1).',
    },
    end_line: {
      type: 'integer',
      description: '1-based inclusive end line (optional).',
    },
  },
} as const

export const PREVIEW_SCREENSHOT_DESCRIPTION =
  'Render the current live HTML or SVG in the offline preview pane and return a PNG screenshot (when vision is enabled) plus console/JS and layout diagnostics.'

export const PREVIEW_SCREENSHOT_INPUT_SCHEMA = {
  type: 'object',
  properties: {},
} as const

const MAX_READ_CHARS = 24000

export async function executePreviewTool(
  threadId: string,
  toolName: string,
  input: Record<string, unknown> | undefined,
  threadArtifacts: ThreadArtifact[]
): Promise<{ content?: unknown; error?: string }> {
  const args = input ?? {}
  const store = usePreviewStore.getState()
  const fallbackArtifact = threadArtifacts.length > 0
    ? threadArtifacts[threadArtifacts.length - 1]
    : undefined

  try {
    if (toolName === 'preview_write') {
      const rawType = typeof args.type === 'string' ? args.type.toLowerCase() : ''
      const type: ArtifactType = rawType === 'svg' ? 'svg' : 'html'
      const code = typeof args.code === 'string' ? args.code : ''
      if (!code.trim()) {
        return { error: 'code must be a non-empty string.' }
      }
      const artifact = store.writeLiveArtifact(threadId, type, code)
      const totalLines = code.split(/\r?\n/).length
      return {
        content: `Saved ${type.toUpperCase()} preview (revision ${artifact.revision}, ${totalLines} lines). Call preview_screenshot to inspect it.`,
      }
    }

    if (toolName === 'preview_edit') {
      const edits: PreviewPatchEdit[] = []
      if (Array.isArray(args.edits)) {
        for (const item of args.edits) {
          if (item && typeof item === 'object') {
            const rec = item as Record<string, unknown>
            if (typeof rec.old_text === 'string' && typeof rec.new_text === 'string') {
              edits.push({ old_text: rec.old_text, new_text: rec.new_text })
            }
          }
        }
      } else if (typeof args.old_text === 'string' && typeof args.new_text === 'string') {
        edits.push({ old_text: args.old_text, new_text: args.new_text })
      }
      const res = store.editLiveArtifact(threadId, edits, fallbackArtifact)
      if (!res.ok) return { error: res.error }
      return {
        content: `Applied ${res.applied} edit(s) (revision ${res.revision}, ${res.totalLines} lines). Call preview_screenshot to inspect the updated render.`,
      }
    }

    if (toolName === 'preview_read') {
      const live = store.liveArtifactsByThread[threadId] ?? fallbackArtifact
      if (!live) {
        return { error: 'No working HTML or SVG document exists yet. Call preview_write first.' }
      }
      const lines = live.code.split(/\r?\n/)
      const startLine = Math.max(1, Number.isFinite(Number(args.start_line)) ? Math.floor(Number(args.start_line)) : 1)
      const rawEnd = Number.isFinite(Number(args.end_line)) ? Math.floor(Number(args.end_line)) : lines.length
      const endLine = Math.min(lines.length, Math.max(startLine, rawEnd))
      const numbered = lines
        .slice(startLine - 1, endLine)
        .map((line, i) => `${startLine + i}: ${line}`)
        .join('\n')
      const truncated = numbered.length > MAX_READ_CHARS
        ? numbered.slice(0, MAX_READ_CHARS) + '\n... [truncated; pass start_line/end_line to read more]'
        : numbered
      return {
        content: `Type: ${live.type.toUpperCase()} (${lines.length} lines total, showing ${startLine}-${endLine})\n${truncated}`,
      }
    }

    if (toolName === 'preview_screenshot') {
      const live = store.liveArtifactsByThread[threadId]
      if (live) {
        store.openArtifact(threadId, live.key)
      } else if (fallbackArtifact) {
        store.openArtifact(threadId, fallbackArtifact.key)
      } else {
        return { error: 'No HTML or SVG artifact exists to screenshot. Call preview_write first.' }
      }

      const capture = await waitForPreviewCapture(threadId, 4500)
      const diagText = sanitizeDiagnosticsText(capture.diagnostics)
      const hasVision = Boolean(useModelProvider.getState().selectedModel?.capabilities?.includes('vision'))

      if (hasVision && capture.dataUrl) {
        return {
          content: {
            __strixPreviewScreenshot: true,
            content: [
              {
                type: 'text',
                text: `Rendered offline preview screenshot captured.\n<preview_diagnostics>\n${diagText}\n</preview_diagnostics>`,
              },
              {
                type: 'image',
                data: capture.dataUrl,
                mimeType: 'image/png',
              },
            ],
          },
        }
      }

      const reason = hasVision
        ? 'Screenshot capture was unavailable in this environment.'
        : 'Vision is not enabled (enable Accept images in Model › Configuration).'
      return {
        content: {
          content: [
            {
              type: 'text',
              text: `${reason}\n<preview_diagnostics>\n${diagText}\n</preview_diagnostics>`,
            },
          ],
        },
      }
    }

    return { error: `Unknown preview tool '${toolName}'` }
  } catch (err) {
    return { error: err instanceof Error ? err.message : String(err) }
  }
}
