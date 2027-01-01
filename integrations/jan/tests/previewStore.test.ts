import { beforeEach, describe, expect, it } from 'vitest'
import type { UIMessage } from 'ai'
import {
  extractThreadArtifacts,
  isVisualLoopEnabled,
  sanitizeDiagnosticsText,
  usePreviewStore,
} from './previewStore'

describe('extractThreadArtifacts', () => {
  it('extracts html and svg blocks in order across assistant messages only', () => {
    const messages = [
      {
        id: 'u1',
        role: 'user',
        parts: [{ type: 'text', text: '```html\n<p>ignored user</p>\n```' }],
      },
      {
        id: 'a1',
        role: 'assistant',
        parts: [
          {
            type: 'text',
            text: 'Here is a page:\n```html\n<h1>Hello</h1>\n```\nAnd an icon:\n```svg\n<svg><circle r="5"/></svg>\n```',
          },
        ],
      },
      {
        id: 'a2',
        role: 'assistant',
        parts: [{ type: 'text', text: '```js\nconst x = 1\n```' }],
      },
    ] as UIMessage[]

    const artifacts = extractThreadArtifacts(messages)
    expect(artifacts).toHaveLength(2)
    expect(artifacts[0]).toMatchObject({
      key: 'a1:0',
      messageId: 'a1',
      index: 0,
      type: 'html',
      label: 'HTML',
    })
    expect(artifacts[1]).toMatchObject({
      key: 'a1:1',
      messageId: 'a1',
      index: 1,
      type: 'svg',
      label: 'SVG',
    })
  })
})

describe('diagnostics sanitization', () => {
  it('truncates long error floods cleanly', () => {
    const errors = Array.from({ length: 30 }, (_, i) => `Error ${i}: ${'x'.repeat(120)}`)
    const text = sanitizeDiagnosticsText({
      errors,
      layout: {
        scrollWidth: 1000,
        scrollHeight: 800,
        innerWidth: 500,
        innerHeight: 600,
        overflowX: true,
        overflowY: true,
        brokenImages: 2,
      },
    })
    expect(text.length).toBeLessThanOrEqual(503)
  })
})

describe('usePreviewStore live artifacts & visual loop', () => {
  beforeEach(() => {
    usePreviewStore.getState().close()
    usePreviewStore.getState().clearLiveArtifact('t1')
    usePreviewStore.getState().setVisualLoop('t1', false)
  })

  it('toggles visual loop per thread', () => {
    expect(isVisualLoopEnabled('t1')).toBe(false)
    usePreviewStore.getState().setVisualLoop('t1', true)
    expect(isVisualLoopEnabled('t1')).toBe(true)
    expect(isVisualLoopEnabled('t2')).toBe(false)
  })

  it('writes and patches live artifacts in place and reports missing matches', () => {
    const written = usePreviewStore.getState().writeLiveArtifact(
      't1',
      'html',
      '<h1>Hello</h1>\n<p>World</p>'
    )
    expect(written.revision).toBe(1)
    expect(usePreviewStore.getState().openThreadId).toBe('t1')

    const editOk = usePreviewStore.getState().editLiveArtifact('t1', [
      { old_text: 'Hello', new_text: 'Hi' },
      { old_text: 'World', new_text: 'Citric' },
    ])
    expect(editOk).toMatchObject({ ok: true, applied: 2, totalLines: 2, revision: 2 })
    expect(usePreviewStore.getState().liveArtifactsByThread['t1']?.code).toBe(
      '<h1>Hi</h1>\n<p>Citric</p>'
    )

    const editFail = usePreviewStore.getState().editLiveArtifact('t1', [
      { old_text: 'DOES_NOT_EXIST', new_text: 'x' },
    ])
    expect(editFail.ok).toBe(false)
    if (!editFail.ok) {
      expect(editFail.error).toContain('preview_read')
    }
  })

  it('seeds from fallback artifact when editing before preview_write', () => {
    const res = usePreviewStore.getState().editLiveArtifact(
      't1',
      [{ old_text: 'r="5"', new_text: 'r="12"' }],
      { key: 'a1:0', messageId: 'a1', index: 0, type: 'svg', code: '<svg><circle r="5"/></svg>', label: 'SVG' }
    )
    expect(res).toMatchObject({ ok: true, applied: 1, revision: 1 })
    expect(usePreviewStore.getState().liveArtifactsByThread['t1']?.code).toBe(
      '<svg><circle r="12"/></svg>'
    )
  })
})
