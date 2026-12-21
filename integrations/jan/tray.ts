import type { Status } from './status'

export function trayState(status: Status | undefined, busy: boolean, error: string) {
  if (error) return { phase: 'unavailable', enabled: false }
  if (!status) return { phase: 'checking', enabled: false }
  if (status.failure || status.exited) return { phase: 'failed', enabled: false }
  if (!status.identity) return { phase: 'stopped', enabled: false }
  return {
    phase: status.status === 'ready' ? 'ready' : 'loading',
    enabled: !busy,
  }
}
