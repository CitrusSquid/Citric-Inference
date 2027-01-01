import { type DragEvent, useEffect, useMemo, useState } from 'react'
import { Link, useNavigate } from '@tanstack/react-router'
import {
  Search,
  RefreshCw,
  FolderOpen,
  FolderPlus,
  Trash2,
  Circle,
  CircleDot,
  Download,
  GripVertical,
  Plus,
  ChevronDown,
  ChevronRight,
  Star,
} from 'lucide-react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { useServiceHub } from '@/hooks/useServiceHub'
import { cn } from '@/lib/utils'
import { fileName, gb, modelLabel, serverState, useStrixLlamaStatus, type Model } from './status'
import { useModelStore } from './store'
import { useModelPrefs } from './modelPrefs'
import { RowAction, Segments, StatePill, openExternal, useTr } from './parts'

// Where the README lists the model files
export const MODEL_FILES_URL = 'https://github.com/CitrusSquid/Citric-Inference#model-files'

export type ModelCategory = {
  id: string
  name: string
  builtIn?: boolean
}

type CategoryState = {
  categories: ModelCategory[]
  assignments: Record<string, string>
  order: Record<string, string[]>
  collapsed: Record<string, boolean>
}

const STORAGE_KEY = 'citric-model-categories-v1'

export const DEFAULT_CATEGORIES: ModelCategory[] = [
  { id: 'mistral-5-nano', name: 'Mistral 5 Nano', builtIn: true },
  { id: 'gemma-4-26b-a4b', name: 'Gemma 4 26B A4B', builtIn: true },
  { id: 'gemma-4-31b', name: 'Gemma 4 31B', builtIn: true },
  { id: 'qwen-3.8-flash-next', name: 'Qwen', builtIn: true },
  { id: 'other', name: 'Other', builtIn: true },
]

function detectCategoryId(m: Model): string {
  const hay = `${m.name} ${m.filename} ${m.architecture ?? ''} ${m.path}`.toLowerCase()
  if (/mistral[\s_-]*5[\s_-]*nano|nemochonk/.test(hay)) return 'mistral-5-nano'
  if (/med[\s_-]*gemma|orion|gemma[\s_-]*4[\s_-]*26b|26b[\s_-]*a4b/.test(hay)) return 'gemma-4-26b-a4b'
  if (/gemma[\s_-]*4[\s_-]*31b|(gemma.*31b)|(31b.*gemma)/.test(hay)) return 'gemma-4-31b'
  if (/qwen/.test(hay)) return 'qwen-3.8-flash-next'
  return 'other'
}

const BUILTIN_ORDER = DEFAULT_CATEGORIES.map(c => c.id)
const BUILTIN_NAMES = new Map(DEFAULT_CATEGORIES.map(c => [c.id, c.name]))

function loadCategoryState(): CategoryState {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<CategoryState>
      const savedCats = Array.isArray(parsed.categories) ? parsed.categories : []
      const customCats = savedCats.filter(c => !BUILTIN_NAMES.has(c.id))
      const mergedCats: ModelCategory[] = [
        ...DEFAULT_CATEGORIES.filter(c => c.id !== 'other'),
        ...customCats,
        ...DEFAULT_CATEGORIES.filter(c => c.id === 'other'),
      ]
      // Keep built-in names current (e.g. Qwen 3.8 Flash Next -> Qwen)
      for (let i = 0; i < mergedCats.length; i++) {
        const defName = BUILTIN_NAMES.get(mergedCats[i].id)
        if (defName && mergedCats[i].name !== defName) {
          mergedCats[i] = { ...mergedCats[i], name: defName, builtIn: true }
        }
      }
      // Guarantee canonical built-in order stays respected if list is missing entries
      void BUILTIN_ORDER
      return {
        categories: mergedCats,
        assignments: parsed.assignments && typeof parsed.assignments === 'object' ? parsed.assignments : {},
        order: parsed.order && typeof parsed.order === 'object' ? parsed.order : {},
        collapsed: parsed.collapsed && typeof parsed.collapsed === 'object' ? parsed.collapsed : {},
      }
    }
  } catch {
    // ignore corrupt localStorage
  }
  return {
    categories: DEFAULT_CATEGORIES,
    assignments: {},
    order: {},
    collapsed: {},
  }
}

function saveCategoryState(state: CategoryState) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state))
  } catch {
    // ignore storage errors
  }
}

function slugifyCategory(name: string): string {
  return (
    name
      .toLowerCase()
      .trim()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '') || `cat-${Date.now()}`
  )
}

export default function ModelsView() {
  const tr = useTr()
  const navigate = useNavigate()
  const status = useStrixLlamaStatus(s => s.status)
  const { catalog, busy, loadCatalog, select, load } = useModelStore()
  const [query, setQuery] = useState('')
  const [kind, setKind] = useState('model')
  const [folders, setFolders] = useState(false)
  const [scanning, setScanning] = useState(false)
  const [favMode, setFavMode] = useState(false)
  const [favCollapsed, setFavCollapsed] = useState(false)
  const [openAboutIds, setOpenAboutIds] = useState<Record<string, boolean>>({})
  const favourites = useModelPrefs(s => s.favourites)
  const defaultModelId = useModelPrefs(s => s.defaultModelId)
  const toggleFavourite = useModelPrefs(s => s.toggleFavourite)
  const setDefaultModel = useModelPrefs(s => s.setDefaultModel)

  // Clicking outside the star toggle or model rows exits favourite-selecting mode
  useEffect(() => {
    if (!favMode) return
    const onMouseDown = (e: MouseEvent) => {
      const target = e.target as HTMLElement | null
      if (target?.closest('[data-fav-interactive="true"]')) return
      setFavMode(false)
    }
    document.addEventListener('mousedown', onMouseDown)
    return () => document.removeEventListener('mousedown', onMouseDown)
  }, [favMode])

  const [catState, setCatState] = useState<CategoryState>(() => loadCategoryState())
  const [newCatOpen, setNewCatOpen] = useState(false)
  const [newCatName, setNewCatName] = useState('')

  const [dragModelId, setDragModelId] = useState<string | null>(null)
  const [dropTarget, setDropTarget] = useState<{ catId: string; beforeModelId?: string } | null>(null)

  const updateCatState = (updater: (prev: CategoryState) => CategoryState) => {
    setCatState(prev => {
      const next = updater(prev)
      saveCategoryState(next)
      return next
    })
  }

  const rescan = async () => {
    setScanning(true)
    const c = await loadCatalog(true)
    setScanning(false)
    // the one thing on these pages that writes a file: say what was combined
    if (c?.merged?.length) toast.success(tr('notice.headMerged', { files: c.merged.map(fileName).join(', ') }))
    else if (c) toast(tr('notice.rescanned', { count: c.models.length }))
  }
  const configure = async (m: Model) => {
    await select(m.id)
    void navigate({ to: '/strixllama/configuration' })
  }
  // with another model running this switches: load() unloads it first
  const loadModel = async (m: Model) => {
    const switching = !!status?.identity
    await select(m.id)
    if (await load(m.id)) toast(tr(switching ? 'notice.switching' : 'notice.loading', { model: modelLabel(m) }))
  }

  const models = catalog?.models || []
  const count = (k: string) => models.filter(m => k === 'all' || m.role === k).length
  const kinds = [
    { value: 'model', label: tr('models.kindModel'), hint: String(count('model')) },
    { value: 'draft', label: tr('models.kindDraft'), hint: String(count('draft')) },
    { value: 'projection', label: tr('models.kindProjection'), hint: String(count('projection')) },
    { value: 'all', label: tr('models.kindAll'), hint: String(count('all')) },
  ]
  const filtered = useMemo(
    () =>
      models.filter(
        m =>
          (kind === 'all' || m.role === kind) &&
          `${m.name} ${m.filename} ${m.architecture} ${m.quant}`.toLowerCase().includes(query.toLowerCase()),
      ),
    [models, kind, query],
  )
  const running = status?.identity ? status.model_path : undefined

  const validCatIds = useMemo(() => new Set(catState.categories.map(c => c.id)), [catState.categories])

  const grouped = useMemo(() => {
    const map = new Map<string, Model[]>()
    for (const c of catState.categories) map.set(c.id, [])

    for (const m of filtered) {
      const assigned = catState.assignments[m.id]
      const catId = assigned && validCatIds.has(assigned) ? assigned : detectCategoryId(m)
      const safeCatId = map.has(catId) ? catId : 'other'
      if (!map.has(safeCatId)) map.set(safeCatId, [])
      map.get(safeCatId)!.push(m)
    }

    // Sort models within each category using saved order
    for (const [catId, list] of map.entries()) {
      const ord = catState.order[catId] || []
      const rank = new Map<string, number>()
      ord.forEach((id, idx) => rank.set(id, idx))
      list.sort((a, b) => {
        const ra = rank.has(a.id) ? rank.get(a.id)! : Number.MAX_SAFE_INTEGER
        const rb = rank.has(b.id) ? rank.get(b.id)! : Number.MAX_SAFE_INTEGER
        if (ra !== rb) return ra - rb
        return a.name.localeCompare(b.name)
      })
    }

    return map
  }, [catState.categories, catState.assignments, catState.order, filtered, validCatIds])

  const handleCreateCategory = () => {
    const name = newCatName.trim()
    if (!name) return
    if (catState.categories.some(c => c.name.toLowerCase() === name.toLowerCase())) {
      toast.error(tr('models.categoryExists'))
      return
    }
    let id = slugifyCategory(name)
    while (catState.categories.some(c => c.id === id)) {
      id = `${id}-${Math.floor(Math.random() * 1000)}`
    }
    updateCatState(prev => {
      const nextCats = [...prev.categories]
      const otherIdx = nextCats.findIndex(c => c.id === 'other')
      const entry: ModelCategory = { id, name, builtIn: false }
      if (otherIdx >= 0) nextCats.splice(otherIdx, 0, entry)
      else nextCats.push(entry)
      return { ...prev, categories: nextCats }
    })
    setNewCatName('')
    setNewCatOpen(false)
  }

  const handleDeleteCategory = (catId: string) => {
    updateCatState(prev => {
      const nextCats = prev.categories.filter(c => c.id !== catId)
      const nextAssignments = { ...prev.assignments }
      for (const [modelId, assigned] of Object.entries(nextAssignments)) {
        if (assigned === catId) delete nextAssignments[modelId]
      }
      const nextOrder = { ...prev.order }
      delete nextOrder[catId]
      const nextCollapsed = { ...prev.collapsed }
      delete nextCollapsed[catId]
      return { categories: nextCats, assignments: nextAssignments, order: nextOrder, collapsed: nextCollapsed }
    })
  }

  const toggleCollapse = (catId: string) => {
    updateCatState(prev => ({
      ...prev,
      collapsed: { ...prev.collapsed, [catId]: !prev.collapsed[catId] },
    }))
  }

  const handleDragStart = (e: DragEvent<HTMLElement>, modelId: string) => {
    setDragModelId(modelId)
    e.dataTransfer.effectAllowed = 'move'
    e.dataTransfer.setData('text/plain', modelId)
  }

  const handleDragEnd = () => {
    setDragModelId(null)
    setDropTarget(null)
  }

  const handleDrop = (e: DragEvent<HTMLElement>, targetCatId: string, beforeModelId?: string) => {
    e.preventDefault()
    e.stopPropagation()
    const draggedId = dragModelId || e.dataTransfer.getData('text/plain')
    setDragModelId(null)
    setDropTarget(null)
    if (!draggedId) return
    if (draggedId === beforeModelId) return

    updateCatState(prev => {
      const nextAssignments = { ...prev.assignments, [draggedId]: targetCatId }
      const nextOrder: Record<string, string[]> = { ...prev.order }

      // Build current list for each category, removing draggedId from all of them
      for (const c of prev.categories) {
        const currentIds = (grouped.get(c.id) || []).map(m => m.id).filter(id => id !== draggedId)
        nextOrder[c.id] = currentIds
      }

      const targetList = [...(nextOrder[targetCatId] || [])]
      if (beforeModelId) {
        const idx = targetList.indexOf(beforeModelId)
        if (idx >= 0) targetList.splice(idx, 0, draggedId)
        else targetList.push(draggedId)
      } else {
        targetList.push(draggedId)
      }
      nextOrder[targetCatId] = targetList

      const nextCollapsed = { ...prev.collapsed }
      if (nextCollapsed[targetCatId]) nextCollapsed[targetCatId] = false

      return { ...prev, assignments: nextAssignments, order: nextOrder, collapsed: nextCollapsed }
    })
  }

  if (catalog && !models.some(m => m.role === 'model'))
    return (
      <>
        <EmptyCatalog onFolders={() => setFolders(true)} onRescan={() => void rescan()} scanning={scanning} />
        <ModelFolders open={folders} onOpenChange={setFolders} />
      </>
    )

  return (
    <>
      <div className="flex flex-wrap items-center gap-2">
        <div className="relative min-w-48 flex-1">
          <Search className="absolute left-3 top-1/2 size-3.5 -translate-y-1/2 text-muted-foreground" />
          <Input
            aria-label={tr('models.searchLabel')}
            className="h-8 pl-8 text-[13px]"
            placeholder={tr('models.search')}
            value={query}
            onChange={e => setQuery(e.target.value)}
          />
        </div>
        <Button size="sm" variant="outline" className="h-8" onClick={() => setNewCatOpen(true)}>
          <Plus className="size-3.5" />
          {tr('models.newCategory')}
        </Button>
        <Button size="sm" variant="outline" className="h-8" onClick={() => setFolders(true)}>
          <FolderOpen className="size-3.5" />
          {tr('models.folders')}
        </Button>
        <Button
          size="sm"
          variant={favMode ? 'default' : 'outline'}
          className="h-8 w-8 px-0"
          data-fav-interactive="true"
          aria-pressed={favMode}
          aria-label={tr('models.editFavourites')}
          title={tr('models.editFavourites')}
          onClick={() => setFavMode(v => !v)}
        >
          <Star className={cn('size-3.5', favMode && 'fill-current')} />
        </Button>
        <Button size="sm" variant="outline" className="h-8" disabled={scanning} onClick={() => void rescan()}>
          <RefreshCw className={cn('size-3.5', scanning && 'animate-spin')} />
          {tr('models.rescan')}
        </Button>
      </div>
      <Segments ariaLabel={tr('models.kindLabel')} value={kind} options={kinds} onChange={setKind} />

      {!catalog ? (
        <div className="rounded-lg border bg-card px-4 py-8 text-center text-xs text-muted-foreground">
          {tr('models.loadingCatalog')}
        </div>
      ) : (
        <div className="flex flex-col gap-5">
          {(() => {
            const favList = filtered.filter(m => favourites.includes(m.id))
            if (favList.length === 0 && query.trim()) return null
            return (
              <section key="__favourites__">
                <div className="mb-2 flex items-center justify-between gap-4">
                  <button
                    type="button"
                    onClick={() => setFavCollapsed(v => !v)}
                    className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.06em] text-[var(--rl-label)] hover:text-foreground"
                  >
                    {favCollapsed ? <ChevronRight className="size-3.5" /> : <ChevronDown className="size-3.5" />}
                    <Star className="size-3 fill-amber-400 text-amber-400" />
                    <span>{tr('models.favourites')}</span>
                    <span className="ml-1 font-normal opacity-80">{favList.length}</span>
                  </button>
                  {favList.length > 0 && (
                    <span className="text-[11px] text-muted-foreground">{gb(favList.reduce((n, m) => n + m.size, 0))}</span>
                  )}
                </div>
                {!favCollapsed && (
                  <div className="divide-y divide-border rounded-lg border bg-card">
                    {favList.length === 0 ? (
                      <div className="px-4 py-4 text-center text-xs text-muted-foreground">
                        {tr('models.favouritesEmpty')}
                      </div>
                    ) : (
                      favList.map(m => {
                        const broken = !!(m.error || m.missing?.length)
                        const isRunning = running === m.path
                        const isFav = favourites.includes(m.id)
                        const isDefault = defaultModelId === m.id
                        const aboutKey = `fav:${m.id}`
                        const isAboutOpen = !!openAboutIds[aboutKey]
                        return (
                          <div
                            key={aboutKey}
                            data-fav-interactive={favMode && m.role === 'model' ? 'true' : undefined}
                            onClick={favMode && m.role === 'model' ? () => toggleFavourite(m.id) : undefined}
                            className={cn(
                              'flex flex-wrap items-center gap-x-3 gap-y-2 px-3 py-3 transition-colors',
                              favMode && m.role === 'model' && 'cursor-pointer hover:bg-accent/40',
                            )}
                          >
                            {isRunning ? (
                              <CircleDot className="size-3.5 shrink-0 text-[var(--rl-green)]" />
                            ) : (
                              <Circle className={cn('size-3.5 shrink-0', broken ? 'text-destructive' : 'text-muted-foreground/60')} />
                            )}
                            <div className="min-w-48 flex-1">
                              <div className="flex min-w-0 items-center gap-2">
                                <span className="truncate text-[13px] font-medium text-foreground" title={m.name}>
                                  {m.name}
                                </span>
                                {m.quant && (
                                  <span className="shrink-0 rounded border px-1.5 font-mono text-[11px] leading-5 text-muted-foreground">
                                    {m.quant}
                                  </span>
                                )}
                                {isDefault && (
                                  <span className="shrink-0 rounded border border-[var(--rl-green)]/40 bg-[var(--rl-green-soft)] px-1.5 text-[10px] leading-4 text-[var(--rl-green)]">
                                    {tr('models.default')}
                                  </span>
                                )}
                              </div>
                              <div className="mt-0.5 truncate text-xs text-muted-foreground" title={m.path}>
                                {[gb(m.size), (m.shards ?? 1) > 1 ? tr('models.shards', { count: m.shards }) : null, m.filename]
                                  .filter(Boolean)
                                  .join(' · ')}
                              </div>
                              {(m.architecture === 'nemochonk' || m.architecture === 'muse-glimmer') && (
                                <div className="mt-1 text-xs text-muted-foreground">
                                  <button
                                    type="button"
                                    data-fav-interactive="true"
                                    onClick={e => { e.stopPropagation(); setOpenAboutIds(prev => ({ ...prev, [aboutKey]: !prev[aboutKey] })) }}
                                    className="flex w-full items-center justify-between gap-2 text-left hover:text-foreground"
                                  >
                                    <span>{tr('config.about')}</span>
                                    <ChevronDown className={cn('size-3.5 shrink-0 transition-transform', isAboutOpen && 'rotate-180')} />
                                  </button>
                                  {isAboutOpen && (
                                    <p className="mt-1.5 leading-relaxed">
                                      {tr(m.architecture === 'nemochonk' ? 'config.nemo.card' : 'config.glimmer.card')}
                                    </p>
                                  )}
                                </div>
                              )}
                            </div>
                            <div className="ml-auto flex shrink-0 items-center gap-3">
                              {favMode && m.role === 'model' ? (
                                <>
                                  <Button
                                    type="button"
                                    size="xs"
                                    variant={isDefault ? 'default' : 'outline'}
                                    className="h-6"
                                    data-fav-interactive="true"
                                    onClick={e => { e.stopPropagation(); setDefaultModel(m.id) }}
                                  >
                                    {isDefault ? tr('models.default') : tr('models.setDefault')}
                                  </Button>
                                  <Button
                                    type="button"
                                    size="icon-xs"
                                    variant="ghost"
                                    data-fav-interactive="true"
                                    aria-label={tr('models.favourites')}
                                    onClick={e => { e.stopPropagation(); toggleFavourite(m.id) }}
                                  >
                                    <Star className={cn('size-4', isFav ? 'fill-amber-400 text-amber-400' : 'text-muted-foreground')} />
                                  </Button>
                                </>
                              ) : (
                                <>
                                  {broken ? (
                                    <span className="text-xs text-destructive" title={m.error || m.missing?.join(', ')}>
                                      {tr('models.incomplete')}
                                    </span>
                                  ) : isRunning ? (
                                    <StatePill state={serverState(status)} />
                                  ) : null}
                                  {m.role === 'model' && !broken && (
                                    <>
                                      {!isRunning && (
                                        <RowAction
                                          disabled={busy || !status?.runtime_available}
                                          onClick={() => void loadModel(m)}
                                        >
                                          {status?.identity ? tr('models.switch') : tr('actions.load')}
                                        </RowAction>
                                      )}
                                      <RowAction onClick={() => void configure(m)}>{tr('models.configure')}</RowAction>
                                    </>
                                  )}
                                </>
                              )}
                            </div>
                          </div>
                        )
                      })
                    )}
                  </div>
                )}
              </section>
            )
          })()}

          {catState.categories.map(cat => {
            const list = grouped.get(cat.id) || []
            const isCollapsed = !!catState.collapsed[cat.id]
            const isCatDropTarget = dropTarget?.catId === cat.id && !dropTarget?.beforeModelId
            const showEmptyDrop = list.length === 0 && (!!dragModelId || !cat.builtIn)
            if (list.length === 0 && query.trim() && !dragModelId) return null

            return (
              <section
                key={cat.id}
                onDragOver={e => {
                  if (!dragModelId) return
                  e.preventDefault()
                  e.dataTransfer.dropEffect = 'move'
                  if (!dropTarget || dropTarget.catId !== cat.id || dropTarget.beforeModelId) {
                    setDropTarget({ catId: cat.id })
                  }
                }}
                onDragLeave={e => {
                  if (e.currentTarget === e.target) setDropTarget(null)
                }}
                onDrop={e => handleDrop(e, cat.id)}
              >
                <div className="mb-2 flex items-center justify-between gap-4">
                  <button
                    type="button"
                    onClick={() => toggleCollapse(cat.id)}
                    className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-[0.06em] text-[var(--rl-label)] hover:text-foreground"
                  >
                    {isCollapsed ? <ChevronRight className="size-3.5" /> : <ChevronDown className="size-3.5" />}
                    <span>{cat.name}</span>
                    <span className="ml-1 font-normal opacity-80">{list.length}</span>
                  </button>
                  <div className="flex items-center gap-3">
                    {list.length > 0 && (
                      <span className="text-[11px] text-muted-foreground">{gb(list.reduce((n, m) => n + m.size, 0))}</span>
                    )}
                    {!cat.builtIn && (
                      <button
                        type="button"
                        onClick={() => handleDeleteCategory(cat.id)}
                        aria-label={tr('models.deleteCategory')}
                        title={tr('models.deleteCategory')}
                        className="text-muted-foreground/70 hover:text-destructive"
                      >
                        <Trash2 className="size-3.5" />
                      </button>
                    )}
                  </div>
                </div>

                {!isCollapsed && (
                  <div
                    className={cn(
                      'divide-y divide-border rounded-lg border bg-card transition-colors',
                      isCatDropTarget && 'border-[var(--rl-blue)] ring-1 ring-[var(--rl-blue)]/40',
                    )}
                  >
                    {list.length === 0 ? (
                      <div className="px-4 py-4 text-center text-xs text-muted-foreground">
                        {showEmptyDrop && dragModelId ? tr('models.dropHere') : tr('models.categoryEmpty')}
                      </div>
                    ) : (
                      list.map(m => {
                        const broken = !!(m.error || m.missing?.length)
                        const isRunning = running === m.path
                        const isDragging = dragModelId === m.id
                        const isBeforeTarget = dropTarget?.catId === cat.id && dropTarget?.beforeModelId === m.id
                        const isFav = favourites.includes(m.id)
                        const isDefault = defaultModelId === m.id
                        const aboutKey = `${cat.id}:${m.id}`
                        const isAboutOpen = !!openAboutIds[aboutKey]
                        return (
                          <div
                            key={m.id}
                            draggable={!favMode}
                            data-fav-interactive={favMode && m.role === 'model' ? 'true' : undefined}
                            onClick={favMode && m.role === 'model' ? () => toggleFavourite(m.id) : undefined}
                            onDragStart={e => handleDragStart(e, m.id)}
                            onDragEnd={handleDragEnd}
                            onDragOver={e => {
                              if (!dragModelId || dragModelId === m.id) return
                              e.preventDefault()
                              e.stopPropagation()
                              e.dataTransfer.dropEffect = 'move'
                              if (dropTarget?.catId !== cat.id || dropTarget?.beforeModelId !== m.id) {
                                setDropTarget({ catId: cat.id, beforeModelId: m.id })
                              }
                            }}
                            onDrop={e => handleDrop(e, cat.id, m.id)}
                            className={cn(
                              'flex flex-wrap items-center gap-x-3 gap-y-2 px-3 py-3 transition-opacity',
                              favMode && m.role === 'model' && 'cursor-pointer hover:bg-accent/40',
                              isDragging && 'opacity-40',
                              isBeforeTarget && 'border-t-2 border-t-[var(--rl-blue)]',
                            )}
                          >
                            <span
                              title={tr('models.dragToReorder')}
                              className="cursor-grab text-muted-foreground/40 hover:text-muted-foreground active:cursor-grabbing"
                            >
                              <GripVertical className="size-3.5" />
                            </span>
                            {isRunning ? (
                              <CircleDot className="size-3.5 shrink-0 text-[var(--rl-green)]" />
                            ) : (
                              <Circle className={cn('size-3.5 shrink-0', broken ? 'text-destructive' : 'text-muted-foreground/60')} />
                            )}
                            <div className="min-w-48 flex-1">
                              <div className="flex min-w-0 items-center gap-2">
                                <span className="truncate text-[13px] font-medium text-foreground" title={m.name}>
                                  {m.name}
                                </span>
                                {m.quant && (
                                  <span className="shrink-0 rounded border px-1.5 font-mono text-[11px] leading-5 text-muted-foreground">
                                    {m.quant}
                                  </span>
                                )}
                                {isDefault && (
                                  <span className="shrink-0 rounded border border-[var(--rl-green)]/40 bg-[var(--rl-green-soft)] px-1.5 text-[10px] leading-4 text-[var(--rl-green)]">
                                    {tr('models.default')}
                                  </span>
                                )}
                              </div>
                              <div className="mt-0.5 truncate text-xs text-muted-foreground" title={m.path}>
                                {[gb(m.size), (m.shards ?? 1) > 1 ? tr('models.shards', { count: m.shards }) : null, m.filename]
                                  .filter(Boolean)
                                  .join(' · ')}
                              </div>
                              {(m.architecture === 'nemochonk' || m.architecture === 'muse-glimmer') && (
                                <div className="mt-1 text-xs text-muted-foreground">
                                  <button
                                    type="button"
                                    data-fav-interactive="true"
                                    onClick={e => { e.stopPropagation(); setOpenAboutIds(prev => ({ ...prev, [aboutKey]: !prev[aboutKey] })) }}
                                    className="flex w-full items-center justify-between gap-2 text-left hover:text-foreground"
                                  >
                                    <span>{tr('config.about')}</span>
                                    <ChevronDown className={cn('size-3.5 shrink-0 transition-transform', isAboutOpen && 'rotate-180')} />
                                  </button>
                                  {isAboutOpen && (
                                    <p className="mt-1.5 leading-relaxed">
                                      {tr(m.architecture === 'nemochonk' ? 'config.nemo.card' : 'config.glimmer.card')}
                                    </p>
                                  )}
                                </div>
                              )}
                            </div>
                            <div className="ml-auto flex shrink-0 items-center gap-3">
                              {favMode && m.role === 'model' ? (
                                <>
                                  <Button
                                    type="button"
                                    size="xs"
                                    variant={isDefault ? 'default' : 'outline'}
                                    className="h-6"
                                    data-fav-interactive="true"
                                    onClick={e => { e.stopPropagation(); setDefaultModel(m.id) }}
                                  >
                                    {isDefault ? tr('models.default') : tr('models.setDefault')}
                                  </Button>
                                  <Button
                                    type="button"
                                    size="icon-xs"
                                    variant="ghost"
                                    data-fav-interactive="true"
                                    aria-label={tr('models.favourites')}
                                    onClick={e => { e.stopPropagation(); toggleFavourite(m.id) }}
                                  >
                                    <Star className={cn('size-4', isFav ? 'fill-amber-400 text-amber-400' : 'text-muted-foreground')} />
                                  </Button>
                                </>
                              ) : (
                                <>
                                  {broken ? (
                                    <span className="text-xs text-destructive" title={m.error || m.missing?.join(', ')}>
                                      {tr('models.incomplete')}
                                    </span>
                                  ) : isRunning ? (
                                    <StatePill state={serverState(status)} />
                                  ) : (
                                    m.role !== 'model' && (
                                      <span className="text-xs text-muted-foreground">
                                        {tr(m.architecture === 'dflash' ? 'config.glimmer.toggle' : `models.role.${m.role}`)}
                                      </span>
                                    )
                                  )}
                                  {m.role === 'model' && !broken && (
                                    <>
                                      {!isRunning && (
                                        <RowAction
                                          disabled={busy || !status?.runtime_available}
                                          onClick={() => void loadModel(m)}
                                        >
                                          {status?.identity ? tr('models.switch') : tr('actions.load')}
                                        </RowAction>
                                      )}
                                      <RowAction onClick={() => void configure(m)}>{tr('models.configure')}</RowAction>
                                    </>
                                  )}
                                </>
                              )}
                            </div>
                          </div>
                        )
                      })
                    )}
                  </div>
                )}
              </section>
            )
          })}

          {filtered.length === 0 && (
            <div className="rounded-lg border bg-card px-4 py-8 text-center text-xs text-muted-foreground">
              {tr('models.noMatch')}
            </div>
          )}

          <div className="mt-1 flex flex-wrap justify-between gap-2 text-xs text-muted-foreground">
            <span>{tr('models.summary', { count: filtered.length, size: gb(filtered.reduce((n, m) => n + m.size, 0)) })}</span>
            <span>{tr('models.dragToReorder')} · {tr('models.readOnly')}</span>
          </div>
        </div>
      )}

      <Dialog open={newCatOpen} onOpenChange={setNewCatOpen}>
        <DialogContent className="sm:max-w-md">
          <DialogHeader>
            <DialogTitle className="text-[15px]">{tr('models.newCategoryTitle')}</DialogTitle>
            <DialogDescription className="text-xs">{tr('models.newCategoryDescription')}</DialogDescription>
          </DialogHeader>
          <Input
            className="h-8 text-[13px]"
            placeholder={tr('models.categoryNamePlaceholder')}
            value={newCatName}
            autoFocus
            onChange={e => setNewCatName(e.target.value)}
            onKeyDown={e => {
              if (e.key === 'Enter') handleCreateCategory()
            }}
          />
          <DialogFooter>
            <Button size="sm" variant="outline" className="h-8" onClick={() => setNewCatOpen(false)}>
              {tr('actions.cancel')}
            </Button>
            <Button size="sm" className="h-8" disabled={!newCatName.trim()} onClick={handleCreateCategory}>
              {tr('models.createCategory')}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <ModelFolders open={folders} onOpenChange={setFolders} />
    </>
  )
}

// No model file anywhere
function EmptyCatalog({ onFolders, onRescan, scanning }: { onFolders: () => void; onRescan: () => void; scanning: boolean }) {
  const tr = useTr()
  return (
    <section className="rounded-lg border bg-card px-5 py-4">
      <div className="text-[13px] font-semibold text-foreground">{tr('models.emptyTitle')}</div>
      <p className="mt-1 text-xs text-muted-foreground">{tr('models.emptyBody')}</p>
      <div className="mt-3 flex flex-wrap items-center gap-2">
        <Button size="sm" className="h-8" asChild>
          <Link to="/settings/downloads">
            <Download className="size-3.5" />
            {tr('models.download')}
          </Link>
        </Button>
        <Button size="sm" variant="outline" className="h-8" onClick={onFolders}>
          <FolderOpen className="size-3.5" />
          {tr('models.folders')}
        </Button>
        <Button size="sm" variant="outline" className="h-8" disabled={scanning} onClick={onRescan}>
          <RefreshCw className={cn('size-3.5', scanning && 'animate-spin')} />
          {tr('models.rescan')}
        </Button>
      </div>
      <p className="mt-3 text-xs text-muted-foreground">
        {tr('models.getFilesLead')}{' '}
        <button type="button" className="text-[var(--rl-blue)] hover:underline" onClick={() => openExternal(MODEL_FILES_URL)}>
          {tr('models.getFiles')}
        </button>
      </p>
    </section>
  )
}

// The folders the catalog scans, edited as a list: add with the system folder picker (or a typed
// path where there is none, as in the browser preview), remove per row, save to rescan.
export function ModelFolders({ open, onOpenChange }: { open: boolean; onOpenChange: (open: boolean) => void }) {
  const tr = useTr()
  const serviceHub = useServiceHub()
  const setRoots = useModelStore(s => s.setRoots)
  const busy = useModelStore(s => s.busy)
  const [roots, setList] = useState<string[]>([])
  const [typed, setTyped] = useState('')
  // start from the saved list each time the dialog opens
  useEffect(() => {
    if (open) {
      setList(useModelStore.getState().catalog?.roots || [])
      setTyped('')
    }
  }, [open])

  const add = (path: string) => {
    const p = path.trim()
    if (p && !roots.includes(p)) setList([...roots, p])
  }
  const pick = async () => {
    const chosen = await serviceHub.dialog().open({ multiple: false, directory: true })
    if (typeof chosen === 'string') add(chosen)
  }
  const save = async () => {
    if (await setRoots(roots)) {
      onOpenChange(false)
      toast.success(tr('models.foldersSaved'))
    }
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="sm:max-w-xl">
        <DialogHeader>
          <DialogTitle className="text-[15px]">{tr('models.folders')}</DialogTitle>
          <DialogDescription className="text-xs">{tr('models.foldersHelp')}</DialogDescription>
        </DialogHeader>
        <div className="divide-y divide-border rounded-lg border">
          {roots.map(r => (
            <div key={r} className="flex items-center gap-2 px-3 py-2">
              <FolderOpen className="size-3.5 shrink-0 text-muted-foreground" />
              <span className="min-w-0 flex-1 truncate font-mono text-xs" title={r}>
                {r}
              </span>
              <Button
                size="icon-xs"
                variant="ghost"
                aria-label={tr('models.removeFolder')}
                onClick={() => setList(roots.filter(x => x !== r))}
              >
                <Trash2 />
              </Button>
            </div>
          ))}
          {!roots.length && <p className="px-3 py-3 text-xs text-muted-foreground">{tr('models.noFolders')}</p>}
        </div>
        <div className="flex gap-2">
          <Input
            className="h-8 font-mono text-xs"
            placeholder={tr('models.folderPath')}
            value={typed}
            onChange={e => setTyped(e.target.value)}
            onKeyDown={e => {
              if (e.key === 'Enter') {
                add(typed)
                setTyped('')
              }
            }}
          />
          <Button
            size="sm"
            variant="outline"
            className="h-8"
            onClick={() => {
              if (typed.trim()) {
                add(typed)
                setTyped('')
              } else void pick()
            }}
          >
            <FolderPlus className="size-3.5" />
            {typed.trim() ? tr('models.addFolder') : tr('models.browse')}
          </Button>
        </div>
        <DialogFooter>
          <Button size="sm" variant="outline" className="h-8" onClick={() => onOpenChange(false)}>
            {tr('actions.cancel')}
          </Button>
          <Button size="sm" className="h-8" disabled={busy || !roots.length} onClick={() => void save()}>
            {tr('models.foldersSave')}
          </Button>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
