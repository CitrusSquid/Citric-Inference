// The request already includes date notes and inline documents. Keep each turn
// intact and apply the same ordering on its first send and every replay.
// Also unpacks our explicit `__strixPreviewScreenshot` tool result sentinel into
// multipart OpenAI-compatible `[image_url, text]` content so llama-server's
// vision encoder sees screenshots returned by `preview_screenshot`.
export function picturesFirst(body: Record<string, unknown>) {
  if (!Array.isArray(body.messages)) return body

  const messages = body.messages.map((message) => {
    const { role, content } = message
    if (role === 'tool' && typeof content === 'string' && content.includes('"__strixPreviewScreenshot":true')) {
      try {
        const parsed = JSON.parse(content) as {
          __strixPreviewScreenshot?: unknown
          content?: Array<{ type?: string; data?: string; text?: string }>
        }
        if (parsed?.__strixPreviewScreenshot === true && Array.isArray(parsed.content)) {
          const images = parsed.content
            .filter((p) => p?.type === 'image' && typeof p.data === 'string' && p.data.startsWith('data:image/'))
            .map((p) => ({ type: 'image_url', image_url: { url: p.data as string } }))
          const texts = parsed.content
            .filter((p) => p?.type === 'text' && typeof p.text === 'string')
            .map((p) => ({ type: 'text', text: p.text as string }))
          if (images.length > 0) {
            return { ...message, content: [...images, ...texts] }
          }
        }
      } catch {
        // leave unparseable tool output untouched
      }
    }
    if ((role !== 'user' && role !== 'tool') || !Array.isArray(content)) return message
    const pictures = content.filter((part) => part.type === 'image_url')
    if (!pictures.length) return message
    const rest = content.filter((part) => part.type !== 'image_url')
    return { ...message, content: [...pictures, ...rest] }
  })
  return { ...body, messages }
}
