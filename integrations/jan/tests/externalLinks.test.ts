import { afterEach, describe, expect, it, vi } from 'vitest'

const { mockOpenUrl } = vi.hoisted(() => ({
  mockOpenUrl: vi.fn().mockResolvedValue(undefined),
}))

vi.mock('@tauri-apps/plugin-opener', () => ({
  openUrl: mockOpenUrl,
}))

import {
  isFragmentHref,
  openSafeExternalUrl,
  safeExternalHref,
  safeHttpHref,
} from './externalLinks'

describe('externalLinks', () => {
  afterEach(() => {
    vi.clearAllMocks()
    vi.restoreAllMocks()
    delete (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__
    delete (window as unknown as Record<string, unknown>).__TAURI__
  })

  it('allows http, https, and mailto URLs in safeExternalHref', () => {
    expect(safeExternalHref('https://example.com/path?a=1')).toBe('https://example.com/path?a=1')
    expect(safeExternalHref('http://127.0.0.1:8080/v1')).toBe('http://127.0.0.1:8080/v1')
    expect(safeExternalHref('mailto:test@example.com')).toBe('mailto:test@example.com')
    expect(safeExternalHref('  https://example.com  ')).toBe('https://example.com/')
  })

  it('rejects dangerous schemes, control chars, empty, and relative URLs', () => {
    for (const bad of [
      undefined,
      '',
      '   ',
      '/relative/path',
      'example.com',
      'javascript:alert(1)',
      'JAVASCRIPT:alert(1)',
      'file:///etc/passwd',
      'data:text/html,<script>alert(1)</script>',
      'vbscript:msgbox(1)',
      'ms-msdt:/id PCWDiagnostic',
      'https://example.com/\nfoo',
      'https://example.com/\x00foo',
      'https://example.com/\x7ffoo',
    ]) {
      expect(safeExternalHref(bad)).toBeNull()
    }
  })

  it('restricts safeHttpHref to http and https only', () => {
    expect(safeHttpHref('https://example.com')).toBe('https://example.com/')
    expect(safeHttpHref('http://example.com')).toBe('http://example.com/')
    expect(safeHttpHref('mailto:test@example.com')).toBeNull()
    expect(safeHttpHref('javascript:alert(1)')).toBeNull()
  })

  it('detects fragment hrefs', () => {
    expect(isFragmentHref('#section-1')).toBe(true)
    expect(isFragmentHref('  #top')).toBe(true)
    expect(isFragmentHref('https://example.com#top')).toBe(false)
    expect(isFragmentHref(undefined)).toBe(false)
  })

  it('ignores unsafe schemes without invoking openUrl or window.open', () => {
    const windowOpen = vi.spyOn(window, 'open').mockImplementation(() => null)
    ;(window as unknown as Record<string, unknown>).__TAURI_INTERNALS__ = {}

    expect(openSafeExternalUrl('javascript:alert(1)')).toBe(false)
    expect(openSafeExternalUrl('file:///C:/Windows/System32/cmd.exe')).toBe(false)
    expect(mockOpenUrl).not.toHaveBeenCalled()
    expect(windowOpen).not.toHaveBeenCalled()
  })

  it('uses Tauri openUrl without falling back to window.open in Tauri runtime', () => {
    const windowOpen = vi.spyOn(window, 'open').mockImplementation(() => null)
    ;(window as unknown as Record<string, unknown>).__TAURI_INTERNALS__ = {}

    expect(openSafeExternalUrl('https://example.com/docs')).toBe(true)
    expect(mockOpenUrl).toHaveBeenCalledWith('https://example.com/docs')
    expect(windowOpen).not.toHaveBeenCalled()
  })

  it('opens safe URLs via window.open with noopener,noreferrer outside Tauri', () => {
    const windowOpen = vi.spyOn(window, 'open').mockImplementation(() => null)

    expect(openSafeExternalUrl('https://example.com/docs')).toBe(true)
    expect(mockOpenUrl).not.toHaveBeenCalled()
    expect(windowOpen).toHaveBeenCalledWith('https://example.com/docs', '_blank', 'noopener,noreferrer')
  })
})
