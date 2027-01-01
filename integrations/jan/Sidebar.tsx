import { useEffect } from 'react'
import { Link, useNavigate, useRouterState } from '@tanstack/react-router'
import { ArrowDownToLine, Check, ChevronsUpDown, Database, ScrollText, SlidersHorizontal, Settings, Play, Square, RotateCw, Star } from 'lucide-react'
import { toast } from 'sonner'
import { SidebarGroup, SidebarMenu, SidebarMenuButton, SidebarMenuItem } from '@/components/ui/sidebar'
import { Button } from '@/components/ui/button'
import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuLabel, DropdownMenuSeparator, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { cn } from '@/lib/utils'
import { useAppUpdater } from '@/hooks/useAppUpdater'
import { gb, modelLabel, serverState, useStrixLlamaStatus, type Model } from './status'
import { useModelStore, useNextModel } from './store'
import { useModelPrefs } from './modelPrefs'
import { StateDot, StatePill, useTr } from './parts'
import { trayState } from './tray'

// Jan's sidebar: brand at the top, New Chat / Search, Model heading with the favourite-model
// selector + fixed-width status/action buttons + Status / Configuration / Library, Chats below,
// and Settings + version/update pinned to the bottom.

export function SidebarBrand() {
  return (
    <div className="flex min-w-0 items-center gap-2.5 pl-1.5">
      <img src="/images/citric-icon.png" alt="Citric Inference" className="size-6 shrink-0" />
      <div className="min-w-0 leading-tight">
        <div className="truncate text-[13px] font-semibold uppercase tracking-wide">Citric Inference</div>
        <div className="truncate text-[11px] text-muted-foreground">by Citrus Squid</div>
      </div>
    </div>
  )
}

export function ModelNav() {
  const tr = useTr()
  const navigate = useNavigate()
  const pathname = useRouterState({ select: s => s.location.pathname })
  const status = useStrixLlamaStatus(s => s.status)
  const catalog = useModelStore(s => s.catalog)
  const loadCatalog = useModelStore(s => s.loadCatalog)
  const modelBusy = useModelStore(s => s.busy)
  const statusError = useStrixLlamaStatus(s => s.error)
  const busy = modelBusy
  const canUnload = trayState(status, modelBusy, statusError).enabled
  const select = useModelStore(s => s.select)
  const load = useModelStore(s => s.load)
  const unload = useModelStore(s => s.unload)
  const favourites = useModelPrefs(s => s.favourites)
  const defaultModelId = useModelPrefs(s => s.defaultModelId)

  useEffect(() => { if (!catalog) void loadCatalog() }, [catalog, loadCatalog])

  const state = serverState(status)
  const next = useNextModel()
  const models = catalog?.models.filter(m => m.role === 'model') ?? []
  const favouriteModels = models.filter(m => favourites.includes(m.id))
  const running = status?.identity ? models.find(m => m.path === status.model_path) : undefined
  const shown = running ?? next
  const label = shown ? modelLabel(shown) : status?.identity ? status.model_name : undefined

  const pick = async (m: Model) => {
    await select(m.id)
    if (running?.id === m.id) return
    if (await load(m.id)) toast(tr(status?.identity ? 'notice.switching' : 'notice.loading', { model: modelLabel(m) }))
  }

  const items = [
    { key: 'logs', to: '/strixllama/logs', icon: ScrollText },
    { key: 'configuration', to: '/strixllama/configuration', icon: SlidersHorizontal },
    { key: 'models', to: '/strixllama/models', icon: Database },
  ] as const

  return (
    <SidebarGroup className="px-0 pb-0">
      <div className="px-2 pb-1 text-xs font-semibold text-muted-foreground">{tr('title')}</div>
      <div className="mb-1.5 px-1.5">
        <DropdownMenu>
          <DropdownMenuTrigger asChild disabled={busy || !models.length}>
            <button
              type="button"
              aria-label={tr('panel.choose')}
              title={label}
              className="flex w-full min-w-0 items-center gap-1 rounded-md px-1.5 py-1 text-left text-xs text-muted-foreground transition-colors hover:bg-sidebar-accent hover:text-foreground disabled:pointer-events-none"
            >
              <span className="truncate font-medium text-foreground/90">{label ?? tr('panel.noModel')}</span>
              {models.length > 0 && <ChevronsUpDown className="ml-auto size-3 shrink-0" />}
            </button>
          </DropdownMenuTrigger>
          <DropdownMenuContent side="bottom" align="start" className="w-72">
            <DropdownMenuLabel className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[var(--rl-label)]">
              {tr('panel.switchLabel')}
            </DropdownMenuLabel>
            {favouriteModels.length > 0 ? (
              favouriteModels.map(m => (
                <DropdownMenuItem key={m.id} className="cursor-pointer items-start" onClick={() => void pick(m)}>
                  <Check className={cn('mt-0.5 size-3.5 shrink-0', m.id === shown?.id ? 'opacity-100' : 'opacity-0')} />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-1.5 truncate text-[13px]">
                      <span className="truncate">{m.name}</span>
                      {m.id === defaultModelId && (
                        <span className="shrink-0 rounded border border-[var(--rl-green)]/40 bg-[var(--rl-green-soft)] px-1 text-[10px] leading-4 text-[var(--rl-green)]">
                          {tr('models.default')}
                        </span>
                      )}
                    </div>
                    <div className="truncate text-xs text-muted-foreground">{[m.quant, gb(m.size)].filter(Boolean).join(' · ')}</div>
                  </div>
                  {m.id === running?.id && <StateDot state={state} className="mt-1.5" />}
                </DropdownMenuItem>
              ))
            ) : (
              <>
                <div className="px-2 py-1.5 text-xs text-muted-foreground">{tr('panel.noFavourites')}</div>
                <DropdownMenuItem className="cursor-pointer" onClick={() => void navigate({ to: '/strixllama/models' })}>
                  <Star className="size-3.5 text-muted-foreground" />
                  <span className="text-xs">{tr('panel.pickInLibrary')}</span>
                </DropdownMenuItem>
              </>
            )}
            {status?.identity && favouriteModels.length > 0 && (
              <>
                <DropdownMenuSeparator />
                <div className="px-2 py-1.5 text-xs text-muted-foreground">{tr('panel.switchNote')}</div>
              </>
            )}
          </DropdownMenuContent>
        </DropdownMenu>

        <div className="mt-1 grid grid-cols-2 gap-1.5 px-0.5">
          <StatePill state={state} className="w-full" />
          {status?.identity ? (
            <Button
              size="xs"
              variant="outline"
              className="h-6 w-full justify-center"
              disabled={!canUnload}
              onClick={() => void unload()}
            >
              <Square className="size-3 shrink-0" />
              <span className="truncate">{tr('actions.unload')}</span>
            </Button>
          ) : (
            <Button
              size="xs"
              variant="outline"
              className="h-6 w-full justify-center"
              disabled={busy || !status?.runtime_available || !next}
              onClick={() => void load(next?.id)}
            >
              {state === 'failed' ? <RotateCw className="size-3 shrink-0" /> : <Play className="size-3 shrink-0" />}
              <span className="truncate">{state === 'failed' ? tr('actions.retry') : tr('actions.loadShort')}</span>
            </Button>
          )}
        </div>
      </div>

      <SidebarMenu>
        {items.map(item => (
          <SidebarMenuItem key={item.key}>
            <SidebarMenuButton asChild isActive={pathname.startsWith(item.to)}>
              <Link to={item.to}>
                <item.icon className="text-foreground/70" />
                <span>{tr(`tabs.${item.key}`)}</span>
              </Link>
            </SidebarMenuButton>
          </SidebarMenuItem>
        ))}
      </SidebarMenu>
    </SidebarGroup>
  )
}

export function ModelPanel() {
  const tr = useTr()
  const pathname = useRouterState({ select: s => s.location.pathname })
  const { updateState, setRemindMeLater } = useAppUpdater()
  return (
    <div className="border-t px-2 pb-2.5 pt-2.5">
      <div className="flex items-center justify-between gap-2 px-1 text-xs">
        <Link to="/settings/general" className={`flex items-center gap-1.5 hover:text-foreground ${pathname.startsWith('/settings') ? 'text-foreground' : 'text-muted-foreground'}`}>
          <Settings className="size-3.5" />{tr('panel.settings')}
        </Link>
        <span className="flex items-center gap-2 text-muted-foreground">
          {updateState.isUpdateAvailable ? (
            <button
              type="button"
              title={tr('panel.updateTitle', { version: updateState.updateInfo?.version ?? '' })}
              disabled={updateState.isDownloading}
              onClick={() => setRemindMeLater(false)}
              className="flex items-center gap-1 rounded-md border border-[var(--rl-blue)]/40 px-1.5 py-0.5 text-[var(--rl-blue)] hover:bg-[var(--rl-blue)]/10 disabled:opacity-80"
            >
              <ArrowDownToLine className="size-3" />
              {updateState.isDownloading ? tr('panel.updating', { pct: Math.round(updateState.downloadProgress * 100) }) : tr('panel.update')}
            </button>
          ) : (
            <span className="text-muted-foreground/60">v{VERSION}</span>
          )}
        </span>
      </div>
    </div>
  )
}
