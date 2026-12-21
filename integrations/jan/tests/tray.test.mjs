// node --test integrations/jan/tests/tray.test.mjs (no bundler).
import assert from 'node:assert/strict'
import { registerHooks } from 'node:module'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'
import test from 'node:test'
import { startupModel, trayState } from '../tray.ts'

test('startup restores only an opted-in last model on a clean start, independent of visibility', () => {
  const status = { runtime_available: true }
  assert.equal(startupModel(status, true, 'last'), 'last')
  assert.equal(startupModel(status, false, 'last'), null)
  assert.equal(startupModel(status, true, null), null)
  for (const change of [{ identity: {} }, { failure: 'oom' }, { runtime_available: false }]) {
    assert.equal(startupModel({ ...status, ...change }, true, 'last'), null)
  }
})

const ready = { status: 'ready', identity: { pid: 123 } }
const loading = { status: 'loading', identity: ready.identity }
for (const [name, status, busy, error, phase, enabled] of [
  ['startup', undefined, false, '', 'checking', false],
  ['idle', {}, false, '', 'stopped', false],
  ['ready', ready, false, '', 'ready', true],
  ['loading', loading, false, '', 'loading', true],
  ['action in progress', ready, true, '', 'ready', false],
  ['engine crash', { failure: 'exit 1' }, false, '', 'failed', false],
  ['process vanished without logging', { exited: { reason: 'exited' } }, false, '', 'failed', false],
  ['unverified listener', { ...loading, failure: 'status unavailable' }, false, '', 'failed', false],
  ['manager crash after ready', ready, false, 'pipe closed', 'unavailable', false],
]) {
  test(name, () => assert.deepEqual(trayState(status, busy, error), { phase, enabled }))
}

// Exercise the generated General store and Zustand's actual persist/rehydrate
// path. Use the installed Jan packages read-only, substituting only the IPC.
test('General settings survive a fresh store, including an upgrade from older settings', {
  skip: !process.env.TRAY_TEST_JAN && 'set TRAY_TEST_JAN to an applied Jan fixture',
}, async () => {
  const web = resolve(process.env.TRAY_TEST_JAN, 'web-app/src')
  const packages = pathToFileURL(resolve(process.env.JAN_SOURCE || process.env.TRAY_TEST_JAN, 'web-app/package.json')).href
  const files = {
    '@/constants/localStorage': 'constants/localStorage.ts',
    '@/lib/backendStorage': 'lib/backendStorage.ts',
  }
  const mocks = {
    '@/lib/platform/utils': 'export const isPlatformTauri = () => true',
    '@/hooks/useServiceHub': 'export const getServiceHub = () => ({ core: () => ({ invoke: globalThis.settingsIPC }) })',
    '@/lib/extension': 'export const ExtensionManager = {}',
  }
  const hooks = registerHooks({ resolve(id, ctx, next) {
    if (Object.hasOwn(files, id)) return { shortCircuit: true, url: pathToFileURL(resolve(web, files[id])).href }
    if (Object.hasOwn(mocks, id)) return { shortCircuit: true, url: 'data:text/javascript,' + encodeURIComponent(mocks[id]) }
    return next(id, id.startsWith('zustand') ? { ...ctx, parentURL: packages } : ctx)
  } })
  const disk = new Map()
  globalThis.settingsIPC = async (op, { key, value }) => {
    assert.equal(key, 'setting-general')
    if (op === 'settings_get') return disk.get(key) ?? null
    assert.equal(op, 'settings_set')
    disk.set(key, value)
  }
  const load = async n => {
    const { useGeneralSetting: store } = await import(pathToFileURL(resolve(web, 'hooks/useGeneralSetting.ts')).href + '?boot=' + n)
    await store.persist.rehydrate()
    return store.getState()
  }
  try {
    const defaults = await load(1)
    assert.deepEqual([defaults.closeToTray, defaults.startInTray], [true, false])
    disk.set('setting-general', JSON.stringify({ state: { currentLanguage: 'zh-CN' }, version: 0 }))
    const upgraded = await load(2)
    assert.deepEqual([upgraded.closeToTray, upgraded.startInTray], [true, false])
    upgraded.setCloseToTray(false)
    upgraded.setStartInTray(true)
    const rebooted = await load(3)
    assert.deepEqual([rebooted.closeToTray, rebooted.startInTray, rebooted.currentLanguage], [false, true, 'zh-CN'])
  } finally {
    delete globalThis.settingsIPC
    hooks.deregister()
  }
})
