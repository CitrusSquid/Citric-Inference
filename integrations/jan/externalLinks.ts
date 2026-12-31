import { openUrl } from '@tauri-apps/plugin-opener'

// eslint-disable-next-line no-control-regex
const CONTROL_CHARS = /[\u0000-\u001f\u007f]/
const SAFE_EXTERNAL_PROTOCOLS = new Set(['http:', 'https:', 'mailto:'])
const SAFE_HTTP_PROTOCOLS = new Set(['http:', 'https:'])

function parseSafeHref(href: string | undefined, allowed: Set<string>): string | null {
  if (!href || CONTROL_CHARS.test(href)) return null
  const trimmed = href.trim()
  if (!trimmed) return null
  try {
    const parsed = new URL(trimmed)
    return allowed.has(parsed.protocol) ? parsed.href : null
  } catch {
    return null
  }
}

export function safeExternalHref(href?: string): string | null {
  return parseSafeHref(href, SAFE_EXTERNAL_PROTOCOLS)
}

export function safeHttpHref(href?: string): string | null {
  return parseSafeHref(href, SAFE_HTTP_PROTOCOLS)
}

export function isFragmentHref(href?: string): boolean {
  return typeof href === 'string' && href.trim().startsWith('#')
}

function isTauriRuntime(): boolean {
  return typeof window !== 'undefined' && ('__TAURI_INTERNALS__' in window || '__TAURI__' in window)
}

export function openSafeExternalUrl(rawUrl: string): boolean {
  const safe = safeExternalHref(rawUrl)
  if (!safe) return false
  if (isTauriRuntime()) {
    void openUrl(safe)
  } else {
    window.open(safe, '_blank', 'noopener,noreferrer')
  }
  return true
}
