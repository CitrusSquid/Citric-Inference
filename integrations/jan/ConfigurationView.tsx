import { useEffect, useState } from 'react'
import { ArrowLeftRight, ChevronDown, ChevronRight, Eye, EyeOff, Play, RotateCw, Square } from 'lucide-react'
import { toast } from 'sonner'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Switch } from '@/components/ui/switch'
import { Collapsible, CollapsibleContent, CollapsibleTrigger } from '@/components/ui/collapsible'
import { cn } from '@/lib/utils'
import { autoloadEnabled, fileName, gb, modelLabel, request, sameNetwork, serverState, setAutoloadEnabled, useStrixLlamaNetwork, useStrixLlamaStatus, type ContextPlan, type Model, type Profile, type VramBreakdown } from './status'
import { sameProfile, useModelStore } from './store'
import { Choice, NumberField, Notice, Row, Section, StatePill, useTr } from './parts'

// The four levels this model's chat template actually has: it accepts low, medium and xhigh, folds
// 'high' into xhigh, and injects nothing at all for medium. A fifth level would be a duplicate.
const THINKING_LEVELS = ['off', 'low', 'medium', 'high']
// the K/V cache types the manager takes (KV_TYPES in tools/manager.py)
const KV_TYPES = ['f16', 'q8_0']
// trunk_decode_q6k stays in the profile and in the manager: existing profiles keep working and the
// switch is still reachable from the config file. It has no control here - measured prefill-neutral
// and 4% on decode for 2.9 GB, and at the production context it makes long prompts fail to load.

export default function ConfigurationView() {
  const tr = useTr()
  const status = useStrixLlamaStatus(s => s.status)
  const { catalog, selected, profile, saved, companions, gpuBudget, busy, select, setField, discard, save, reload } = useModelStore()
  const [autoload, setAutoload] = useState(autoloadEnabled)
  const [advanced, setAdvanced] = useState(false)
  const [aboutOpen, setAboutOpen] = useState(false)
  // the network setting is the app's, not the model's, but is saved from the same bar as the profile
  const network = useStrixLlamaNetwork(s => s.network)
  const netDraft = useStrixLlamaNetwork(s => s.draft)
  const [netBusy, setNetBusy] = useState(false)
  useEffect(() => { void useStrixLlamaNetwork.getState().refresh() }, [])

  const models = catalog?.models.filter(m => m.role === 'model') || []
  const model = catalog?.models.find(m => m.id === selected)
  const qwen4 = companions?.family === 'Qwen4-35B-A3B'
  const nemo = model?.architecture === 'nemochonk'
  const glimmer = model?.architecture === 'muse-glimmer'
  const planned = nemo || glimmer
  const fullOffload = qwen4 || planned
  const drafting = glimmer ? 'config.glimmer.toggle' : 'config.speculative.mtp'
  const levels = companions?.thinking_levels ?? (qwen4 ? ['off', 'low', 'high', 'xhigh'] : THINKING_LEVELS)
  const projectors = catalog?.models.filter(m => m.role === 'projection' && companions?.projector_paths?.includes(m.path) !== false) || []
  const qsaModel = model?.architecture === 'qwen4exp'
  // a model with its own MTP layer (Nemotron 3.5 Super, Unsloth's Qwen3.6-35B-A3B MTP files) drafts from it: no draft
  // file to pick
  const builtinMtp = !qsaModel && !!companions?.mtp_builtin
  // a Qwen3.6-35B-A3B file without that layer (LM Studio's) drafts from a draft file of the layer alone, as qwen4exp does
  const fileMtp = companions?.mtp_file ?? qsaModel
  // and runs only a draft of its own architecture
  const draftArch = glimmer ? 'dflash' : model?.architecture === 'gemma4' ? 'gemma4-assistant' : model?.architecture
  const drafts = catalog?.models.filter(m => m.role === 'draft' && m.architecture === draftArch && companions?.draft_paths?.includes(m.path) !== false) || []
  const running = !!status?.identity && status.model_path === model?.path
  const profileDirty = !!profile && !sameProfile(profile, saved)
  const [preview, setPreview] = useState<{ id: string; fit: ContextPlan }>()
  const [previewing, setPreviewing] = useState(false)
  useEffect(() => {
    if (!selected || !profile) {
      setPreview(undefined)
      setPreviewing(false)
      return
    }
    if (!profileDirty) {
      setPreview(undefined)
      setPreviewing(false)
      return
    }
    let active = true
    setPreviewing(true)
    const timer = setTimeout(() => {
      request<{ companions: { fit: ContextPlan } }>('profile', { id: selected, preview: profile })
        .then(result => {
          if (active && result.companions?.fit) {
            setPreview({ id: selected, fit: result.companions.fit })
          }
        })
        .catch(() => {})
        .finally(() => { if (active) setPreviewing(false) })
    }, 60)
    return () => { active = false; clearTimeout(timer) }
  }, [
    selected, profileDirty,
    profile?.context, profile?.kv, profile?.parallel, profile?.kv_pool,
    profile?.batch, profile?.ubatch, profile?.mtp, profile?.draft,
    profile?.draft_max, profile?.vision, profile?.mmproj,
    profile?.host_experts, profile?.gpu_layers, profile?.flash_attention,
    profile?.qsa, profile?.ngram_spec, profile?.trunk_decode_q6k,
  ])
  const fit = preview && preview.id === selected ? preview.fit : companions?.fit
  const budget = fit?.gpu_budget ?? gpuBudget
  const breakdown = fit?.breakdown ?? null
  const netDirty = !!network && !!netDraft && !sameNetwork(netDraft, network.saved)
  const dirty = profileDirty || netDirty
  // saved but not in effect: the server runs this model with other settings
  const pending = running && !dirty && !!status?.profile && !sameProfile(saved, status.profile)

  if (!catalog) return <div className="p-10 text-center text-sm text-muted-foreground">{tr('models.loadingCatalog')}</div>
  const startup = (
    <Section label={tr('config.startup.title')}>
      <Row title={tr('config.startup.autoload')} description={tr('config.startup.autoloadHelp')}
        control={<Switch aria-label={tr('config.startup.autoload')} checked={autoload} onCheckedChange={v => { setAutoload(v); setAutoloadEnabled(v) }} />} />
    </Section>
  )
  if (!models.length) return <div className="flex flex-col gap-5"><Notice tone="info">{tr('config.noModel')}</Notice>{startup}</div>

  // false when the manager refused it; its error goes where the page shows the profile's
  const saveNetwork = async () => {
    if (!netDirty) return true
    setNetBusy(true)
    try {
      await useStrixLlamaNetwork.getState().save()
      return true
    } catch (e) {
      useModelStore.setState({ error: String(e) })
      return false
    } finally {
      setNetBusy(false)
    }
  }
  // a network change waits for a reload of whichever model runs, a profile change only when it is this one
  const applyLater = (netDirty && !!status?.identity) || (profileDirty && running)
  const onSave = async () => {
    if (!(await saveNetwork()) || (profileDirty && !(await save()))) return
    toast.success(tr(applyLater ? 'notice.savedRunning' : 'notice.saved'))
  }
  const onReload = async () => { if ((await saveNetwork()) && (await reload())) toast(tr('notice.loading', { model: model?.name })) }
  const onDiscard = () => { discard(); useStrixLlamaNetwork.getState().discard() }
  const set = <K extends keyof Profile>(key: K) => (v: Profile[K]) => setField(key, v)
  const p = profile

  return (
    <div className="flex flex-col gap-5">
      {pending && (
        <Notice tone="info" title={tr('config.pending')}
          action={<Button size="sm" className="h-7" disabled={busy} onClick={() => void onReload()}><RotateCw className="size-3.5" />{tr('actions.reload')}</Button>} />
      )}

      <Section label={tr('config.model.title')}>
        <Row title={model?.name ?? '—'}
          description={model && <span className="block truncate font-mono text-xs" title={model.path}>{model.path.replace(/[\\/][^\\/]*$/, '')}</span>}
          control={<Choice ariaLabel={tr('config.model.file')} className="max-w-72" value={selected} onChange={id => void select(id)}
            options={models.map(m => ({ value: m.id, label: m.filename, hint: [m.quant, gb(m.size)].filter(Boolean).join(' · ') }))} />} />
        {model && <ServerRow model={model} />}
        {planned && (
          <Collapsible open={aboutOpen} onOpenChange={setAboutOpen}>
            <CollapsibleTrigger asChild>
              <button type="button" className="flex w-full items-center justify-between gap-4 px-4 py-3 text-left transition-colors hover:bg-accent/40">
                <span className="text-[13px] font-medium text-foreground">{tr('config.about')}</span>
                <ChevronDown className={cn('size-4 shrink-0 text-muted-foreground transition-transform', aboutOpen && 'rotate-180')} />
              </button>
            </CollapsibleTrigger>
            <CollapsibleContent className="px-4 pb-3 pt-0 text-xs leading-relaxed text-muted-foreground">
              {tr(glimmer ? 'config.glimmer.card' : 'config.nemo.card')}
            </CollapsibleContent>
          </Collapsible>
        )}
        {model && (
          <Row title={tr('config.model.attention')} info={qsaModel && !qwen4 ? tr('config.model.attentionInfo') : undefined}
            description={qwen4 ? tr('config.qwen4.attention') : qsaModel ? tr('config.model.attentionOn') : tr('config.model.attentionDefault')}
            control={<span className="text-sm text-muted-foreground">{tr('config.model.contextMax', { context: model.context?.toLocaleString() ?? '—' })}</span>} />
        )}
      </Section>

      {p && <>
        <Section label={tr('config.generation.title')}>
          <Row title={tr('config.generation.thinking')} info={tr(glimmer ? 'config.glimmer.thinking' : nemo ? 'config.nemo.thinking' : qwen4 ? 'config.qwen4.thinking' : 'config.generation.thinkingInfo')}
            description={fullOffload ? undefined : tr(`config.generation.thinkingHelp.${p.thinking}`)}
            control={<Choice ariaLabel={tr('config.generation.thinking')} value={String(p.thinking)} onChange={set('thinking')}
              options={levels.map(level => ({ value: level, label: tr(`config.generation.thinkingLevel.${level}`) }))} />} />
        </Section>

        <Section label={tr('config.context.title')}>
          {breakdown && <VramBar breakdown={breakdown} updating={previewing} />}
          {fullOffload && <Row title={tr('config.qwen4.budget')} description={tr(glimmer ? 'config.glimmer.budgetHelp' : nemo ? 'config.nemo.budgetHelp' : 'config.qwen4.budgetHelp')}
            note={fit?.error && <Notice tone="warning">{tr(`errors.${fit.error}`, fit.params)}</Notice>}
            control={<span className="text-sm tabular-nums">{budget != null ? gb(budget) : '—'}</span>} />}
          <Row title={tr('config.context.length')} description={tr('config.context.lengthHelp')}
            control={fit?.contexts ? <Choice ariaLabel={tr('config.context.length')} value={String(p.context)} disabled={!fit.contexts.length}
              options={fit.contexts.map(size => ({ value: String(size), label: size.toLocaleString() }))} onChange={value => setField('context', Number(value))} />
              : <NumberField ariaLabel={tr('config.context.length')} value={p.context} onChange={set('context')} min={512} max={Math.min(model?.context || 262144, fullOffload ? 1048576 : 262144)} suffix={tr('units.tokens')} />} />
          <Row title={tr('config.context.kvType')} description={tr(glimmer ? 'config.placement' : nemo && p.kv === 'q8_0' ? 'config.nemo.kvQ8Help' : 'config.context.kvTypeHelp')} info={fullOffload ? undefined : tr('config.context.kvTypeInfo')}
            control={<Choice ariaLabel={tr('config.context.kvType')} disabled={glimmer} value={p.kv || 'f16'} onChange={set('kv')}
              options={KV_TYPES.map(k => ({ value: k, label: tr(`config.context.kvTypeOption.${k}`) }))} />} />
          <Row title={tr('config.context.promptCacheDisk')} description={tr('config.context.promptCacheDiskHelp')} info={fullOffload ? undefined : tr('config.context.promptCacheDiskInfo')}
            control={<Switch aria-label={tr('config.context.promptCacheDisk')} disabled={planned} checked={!!p.prompt_cache_disk} onCheckedChange={set('prompt_cache_disk')} />} />
          {p.prompt_cache_disk && (
            <Row title={tr('config.context.promptCacheDiskMib')} description={tr('config.context.promptCacheDiskMibHelp')}
              control={<NumberField ariaLabel={tr('config.context.promptCacheDiskMib')} value={p.prompt_cache_disk_mib} onChange={set('prompt_cache_disk_mib')} min={1024} max={262144} step={1024} suffix="MB" />} />
          )}
          <Row title={tr('config.context.hostExperts')} description={planned ? undefined : tr(fullOffload ? 'config.qwen4.placement' : 'config.context.hostExpertsHelp')} info={fullOffload ? undefined : tr('config.context.hostExpertsInfo')}
            control={<Switch aria-label={tr('config.context.hostExperts')} disabled={planned} checked={p.host_experts !== false} onCheckedChange={set('host_experts')} />} />
        </Section>

        <Section label={tr('config.concurrency.title')}>
          <Row title={tr('config.concurrency.parallel')} description={tr('config.concurrency.parallelHelp')} info={fullOffload ? undefined : tr('config.concurrency.parallelInfo')}
            control={<NumberField ariaLabel={tr('config.concurrency.parallel')} disabled={glimmer} value={p.parallel} onChange={set('parallel')} min={1} max={16} />} />
          {/* the pool is shared by several conversations: with one, the manager ignores it and the pool is the context */}
          <Row title={tr('config.concurrency.kvPool')} info={fullOffload ? undefined : tr('config.concurrency.kvPoolInfo')} disabled={(p.parallel ?? 1) < 2}
            description={(p.parallel ?? 1) < 2 ? tr('config.concurrency.kvPoolSingle') : tr('config.concurrency.kvPoolHelp')}
            control={<NumberField ariaLabel={tr('config.concurrency.kvPool')} disabled={(p.parallel ?? 1) < 2} value={p.kv_pool} onChange={set('kv_pool')} min={0} max={1048576} step={256} suffix={tr('units.tokens')} />} />
        </Section>

        <Section label={tr('config.speculative.title')}>
          <Row title={tr(drafting)} info={glimmer ? undefined : tr('config.speculative.mtpInfo')}
            description={glimmer ? tr('config.glimmer.draft') : qwen4 ? tr('config.qwen4.mtp') : qsaModel ? tr('config.speculative.mtpHelp') : builtinMtp ? tr('config.speculative.mtpBuiltinHelp')
              : fileMtp ? tr('config.speculative.mtpFileHelp') : tr('config.speculative.mtpUnsupported')}
            control={<Switch aria-label={tr(drafting)} checked={p.mtp} disabled={(!fileMtp && !builtinMtp) || ((qwen4 || glimmer) && !drafts.length)} onCheckedChange={set('mtp')} />}
            note={fileMtp && companions && !companions.draft && <Notice tone="warning">{tr(glimmer ? 'errors.glimmer_draft' : qwen4 ? 'config.qwen4.noDraft' : qsaModel ? 'config.speculative.noDraft' : 'config.speculative.noDraftFile')}</Notice>} />
          <Row title={tr('config.speculative.draftModel')} disabled={!p.mtp || builtinMtp}
            description={glimmer ? tr('config.glimmer.file') : qwen4 ? tr(companions?.embedded_draft_pending ? 'config.qwen4.embedded' : 'config.qwen4.draft') : builtinMtp ? tr('config.speculative.draftBuiltin') : fileMtp && !qsaModel ? tr('config.speculative.draftHelpFile')
              : companions?.draft && !companions.draft_head ? tr('config.speculative.draftHelp') : tr('config.speculative.draftHelpHead')}
            control={<Choice ariaLabel={tr('config.speculative.draftModel')} className="max-w-72" disabled={!p.mtp || builtinMtp} value={p.draft} onChange={set('draft')}
              options={[
                // a saved draft outside the scanned folders would otherwise show as whichever option comes first
                ...(p.draft && !drafts.some(d => d.path === p.draft) ? [{ value: p.draft, label: fileName(p.draft), hint: tr('config.speculative.draftMissing') }] : []),
                ...drafts.map(d => ({ value: d.path, label: d.filename, hint: [d.quant, gb(d.size)].filter(Boolean).join(' · ') })),
              ]} />} />
          <Row title={tr('config.speculative.draftMax')} description={tr(glimmer ? 'config.glimmer.draftMax' : nemo ? 'config.nemo.draftMax' : qwen4 ? 'config.qwen4.draftMax' : 'config.speculative.draftMaxHelp')} disabled={!p.mtp}
            control={<NumberField ariaLabel={tr('config.speculative.draftMax')} disabled={!p.mtp} value={p.draft_max} onChange={set('draft_max')} min={1} max={glimmer ? 15 : nemo ? 2 : 8} suffix={tr('units.tokens')} />} />
          {!glimmer && <Row title={tr('config.speculative.draftMin')} description={tr('config.speculative.draftMinHelp')} disabled={!p.mtp}
            control={<NumberField ariaLabel={tr('config.speculative.draftMin')} disabled={!p.mtp} value={p.draft_min} onChange={set('draft_min')} min={0} max={1} step={0.05} />} />}
        </Section>

        <Section label={tr('config.vision.title')}>
          <Row title={tr('config.vision.toggle')} description={tr(fullOffload ? 'config.qwen4.vision' : 'config.vision.help')}
            control={<Switch aria-label={tr('config.vision.toggle')} checked={!!p.vision} onCheckedChange={set('vision')} />}
            note={companions && !companions.mmproj && !p.mmproj && <Notice tone="warning">{tr('config.vision.noProjector')}</Notice>} />
          {projectors.length > 0 && (
            <Row title={tr('config.vision.projector')} disabled={!p.vision}
              control={<Choice ariaLabel={tr('config.vision.projector')} className="max-w-72" disabled={!p.vision} value={p.mmproj || ''} onChange={set('mmproj')}
                options={[{ value: '', label: tr(fullOffload ? 'config.qwen4.projector' : 'config.vision.projectorAuto') }, ...projectors.map(m => ({ value: m.path, label: m.filename }))]} />} />
          )}
          <Row title={tr('config.vision.imageMinTokens')} description={tr(planned ? 'config.nemo.imageMinTokens' : 'config.vision.imageMinTokensHelp')} info={fullOffload ? undefined : tr('config.vision.imageMinTokensInfo')} disabled={!p.vision}
            control={<NumberField ariaLabel={tr('config.vision.imageMinTokens')} disabled={!p.vision} value={p.image_min_tokens ?? 1024} onChange={set('image_min_tokens')} min={0} max={4096} step={64} suffix={tr('units.tokens')} />} />
        </Section>

        <NetworkSection reload={running && !dirty && !busy ? () => void onReload() : undefined} />

        <Collapsible open={advanced} onOpenChange={setAdvanced}>
          <section className="rounded-lg border bg-card">
            <CollapsibleTrigger asChild>
              <button type="button" className="flex w-full items-center gap-2 px-4 py-3 text-left">
                <ChevronRight className={cn('size-3.5 shrink-0 text-muted-foreground transition-transform', advanced && 'rotate-90')} />
                <span className="text-[13px] font-medium text-foreground">{tr('config.advanced.title')}</span>
                <span className="truncate text-xs text-muted-foreground">{tr('config.advanced.note')}</span>
              </button>
            </CollapsibleTrigger>
            <CollapsibleContent className="divide-y divide-border border-t">
              <Row title={tr('config.advanced.gpuLayers')} description={tr('config.advanced.gpuLayersHelp')}
                control={<NumberField ariaLabel={tr('config.advanced.gpuLayers')} disabled={planned} value={p.gpu_layers} onChange={set('gpu_layers')} min={0} max={999} />} />
              <Row title={tr('config.advanced.batch')} description={tr('config.advanced.batchHelp')}
                control={<NumberField ariaLabel={tr('config.advanced.batch')} disabled={glimmer} value={p.batch} onChange={set('batch')} min={32} max={32768} suffix={tr('units.tokens')} />} />
              <Row title={tr('config.advanced.ubatch')} description={tr('config.advanced.ubatchHelp')}
                control={<NumberField ariaLabel={tr('config.advanced.ubatch')} disabled={glimmer} value={p.ubatch} onChange={set('ubatch')} min={32} max={32768} suffix={tr('units.tokens')} />} />
              <Row title={tr('config.advanced.threads')} description={tr('config.advanced.threadsHelp')}
                control={<NumberField ariaLabel={tr('config.advanced.threads')} value={p.threads} onChange={set('threads')} min={1} max={32} />} />
              <Row title={tr('config.advanced.ngram')} description={tr('config.advanced.ngramHelp')}
                control={<Switch aria-label={tr('config.advanced.ngram')} disabled={planned} checked={!!p.ngram_spec} onCheckedChange={set('ngram_spec')} />} />
            </CollapsibleContent>
          </section>
        </Collapsible>
      </>}
      {startup}

      {dirty && (
        <div className="sticky bottom-3 z-10 flex flex-wrap items-center justify-between gap-3 rounded-lg border bg-popover px-4 py-3 shadow-lg">
          <span className="text-[13px] text-foreground">{running || (netDirty && status?.identity) ? tr('config.unsavedRunning') : tr('config.unsaved')}</span>
          <div className="flex gap-2">
            <Button size="sm" variant="ghost" className="h-8" disabled={busy || netBusy} onClick={onDiscard}>{tr('actions.discard')}</Button>
            <Button size="sm" variant={running ? 'outline' : 'default'} className="h-8" disabled={busy || netBusy} onClick={() => void onSave()}>{tr('actions.save')}</Button>
            {running && <Button size="sm" className="h-8" disabled={busy || netBusy} onClick={() => void onReload()}><RotateCw className="size-3.5" />{tr('actions.saveReload')}</Button>}
          </div>
        </div>
      )}
    </div>
  )
}

function VramBar({ breakdown: b, updating }: { breakdown: VramBreakdown; updating?: boolean }) {
  const tr = useTr()
  const limit = b.usable_vram ?? b.max_vram
  const max = Math.max(b.max_vram || 0, b.total || 0, 1)
  const delta = limit != null ? limit - b.total : null
  const over = delta != null && delta < 0
  const spareBytes = delta != null && delta > 0 ? delta : 0
  const overBytes = delta != null && delta < 0 ? -delta : 0
  const pct = (bytes: number) => `${Math.max(0, Math.min(100, (bytes / max) * 100)).toFixed(2)}%`
  const segments = [
    { key: 'model', label: tr('config.vram.model'), value: b.model, color: 'bg-blue-500' },
    { key: 'kv', label: `${tr('config.vram.kv')} (${b.kv_type})`, value: b.kv, color: 'bg-emerald-500' },
    { key: 'mtp', label: tr('config.vram.mtp'), value: b.mtp, color: 'bg-violet-500' },
    { key: 'vision', label: tr('config.vram.vision'), value: b.vision, color: 'bg-amber-500' },
    { key: 'compute', label: tr('config.vram.compute'), value: b.compute, color: 'bg-slate-400' },
  ].filter(seg => seg.value > 0)
  return (
    <div className={cn('space-y-2.5 px-4 py-3 transition-opacity duration-150', updating && 'opacity-70')}>
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <span className="text-[13px] font-medium text-foreground">{tr('config.vram.title')}</span>
        <span className={cn('text-xs tabular-nums', over ? 'font-medium text-destructive' : 'text-muted-foreground')}>
          {b.max_vram ? `${gb(b.total)} / ${gb(b.max_vram)}` : gb(b.total)}
          {b.usable_vram != null && b.usable_vram < (b.max_vram ?? Infinity) && (
            <span className="ml-1.5 opacity-75">({tr('config.vram.usable', { size: gb(b.usable_vram) })})</span>
          )}
          {delta != null && (
            <span className={cn('ml-2 font-medium', over ? 'text-destructive' : 'text-emerald-600 dark:text-emerald-400')}>
              {over
                ? tr('config.vram.overLimit', { size: gb(overBytes) })
                : tr('config.vram.spare', { size: gb(spareBytes) })}
            </span>
          )}
        </span>
      </div>
      <div className="relative h-3 w-full overflow-hidden rounded-full bg-muted">
        <div className="flex h-full w-full">
          {segments.map(seg => (
            <div key={seg.key} className={cn('h-full transition-all duration-200', seg.color)}
              style={{ width: pct(seg.value) }} title={`${seg.label}: ${gb(seg.value)}`} />
          ))}
          {over && (
            <div className="h-full bg-destructive/75 transition-all duration-200"
              style={{ width: pct(overBytes) }} title={tr('config.vram.overLimit', { size: gb(overBytes) })} />
          )}
        </div>
        {b.usable_vram != null && b.max_vram != null && b.usable_vram < b.max_vram && (
          <div aria-hidden className="pointer-events-none absolute inset-y-0 w-0.5 bg-foreground/80"
            style={{ left: pct(b.usable_vram) }} title={`${tr('config.vram.limit')}: ${gb(b.usable_vram)}`} />
        )}
      </div>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-muted-foreground">
        {segments.map(seg => (
          <span key={seg.key} className="inline-flex items-center gap-1.5 tabular-nums">
            <span aria-hidden className={cn('inline-block size-2 rounded-full', seg.color)} />
            <span>{seg.label}</span>
            <span className="text-foreground">{gb(seg.value)}</span>
          </span>
        ))}
        {delta != null && (
          <span className="inline-flex items-center gap-1.5 tabular-nums">
            <span aria-hidden className={cn('inline-block size-2 rounded-full', over ? 'bg-destructive' : 'bg-muted-foreground/30')} />
            <span className={over ? 'font-medium text-destructive' : undefined}>
              {over ? tr('config.vram.overLimitLabel') : tr('config.vram.spareLabel')}
            </span>
            <span className={over ? 'font-medium text-destructive' : 'text-foreground'}>{gb(over ? overBytes : spareBytes)}</span>
          </span>
        )}
      </div>
      {b.ngram_host > 0 && (
        <div className="text-[11px] text-muted-foreground tabular-nums">
          {b.host_layers > 0
            ? tr('config.vram.offloadedLayers', { size: gb(b.ngram_host), count: b.host_layers })
            : tr('config.vram.offloaded', { size: gb(b.ngram_host) })}
        </div>
      )}
    </div>
  )
}

// Where the server listens, for the chat here and for other clients: its port, whether other devices on the local
// network may use it, and the API key it then asks for. The manager keeps them in its settings.json, which updates
// leave alone; RULITH_PORT, RULITH_HOST or RULITH_API_KEY in the environment override a field, which is then shown
// but not offered. Saved from the profile's bar; a running server keeps its address and key until it loads again.
function NetworkSection({ reload }: { reload?: () => void }) {
  const tr = useTr()
  const status = useStrixLlamaStatus(s => s.status)
  const network = useStrixLlamaNetwork(s => s.network)
  const draft = useStrixLlamaNetwork(s => s.draft)
  const edit = useStrixLlamaNetwork(s => s.edit)
  if (!network || !draft) return null
  const forced = network.forced
  // what the next load takes: the page's values, or what a variable sets instead
  const port = forced.port ? network.port : draft.port
  const lan = forced.lan ? network.lan : draft.lan
  const key = forced.api_key ? network.api_key : draft.api_key
  const hosts = forced.lan && network.host !== '0.0.0.0' ? [network.host] : network.addresses
  const pending = !!status?.network_pending && sameNetwork(draft, network.saved)
  return (
    <Section label={tr('config.network.title')}>
      <Row title={tr('config.network.port')}
        description={forced.port ? tr('config.network.forced', { name: forced.port }) : tr('config.network.portHelp')}
        control={<NumberField ariaLabel={tr('config.network.port')} value={port} onChange={v => edit('port', v)} min={1024} max={65535} disabled={!!forced.port} />} />
      <Row title={tr('config.network.lan')} info={tr('config.network.lanInfo')}
        description={forced.lan ? tr('config.network.forcedHost', { name: forced.lan, host: network.host })
          : tr(lan ? 'config.network.lanOn' : 'config.network.lanOff')}
        control={<Switch aria-label={tr('config.network.lan')} checked={lan} disabled={!!forced.lan} onCheckedChange={v => edit('lan', v)} />}
        note={lan && (
          <div className="space-y-2">
            {!key && <Notice tone="warning">{tr('config.network.noKey')}</Notice>}
            <div className="text-xs text-muted-foreground">
              {hosts.length ? tr('config.network.endpoints') : tr('config.network.noAddress', { port })}
              {hosts.map(h => <div key={h} className="mt-0.5 select-text font-mono text-foreground">{`http://${h}:${port}/v1`}</div>)}
            </div>
            <div className="text-xs text-muted-foreground">{tr('config.network.firewall')}</div>
          </div>
        )} />
      <Row title={tr('config.network.apiKey')}
        description={forced.api_key ? tr('config.network.forced', { name: forced.api_key }) : tr('config.network.apiKeyHelp')}
        control={<KeyField ariaLabel={tr('config.network.apiKey')} value={key} onChange={v => edit('api_key', v)} disabled={!!forced.api_key} />} />
      {pending && (
        <div className="px-4 py-3">
          <Notice tone="info" title={tr('config.network.pending')}
            action={reload && <Button size="sm" className="h-7" onClick={reload}><RotateCw className="size-3.5" />{tr('actions.reload')}</Button>} />
        </div>
      )}
    </Section>
  )
}

// The API key, hidden as it is typed unless shown. Spaces cannot be part of one, so a paste loses those at its ends.
function KeyField({ value, onChange, disabled, ariaLabel }: { value: string; onChange: (v: string) => void; disabled?: boolean; ariaLabel: string }) {
  const tr = useTr()
  const [shown, setShown] = useState(false)
  const label = tr(shown ? 'config.network.hideKey' : 'config.network.showKey')
  return (
    <div className="flex items-center gap-1">
      <Input type={shown ? 'text' : 'password'} aria-label={ariaLabel} autoComplete="off" spellCheck={false} disabled={disabled}
        className="h-8 w-56 font-mono text-[13px]" placeholder={tr('config.network.apiKeyNone')} value={value}
        onChange={e => onChange(e.target.value.trim())} />
      <Button type="button" size="icon-sm" variant="ghost" aria-label={label} title={label} onClick={() => setShown(!shown)}>
        {shown ? <EyeOff className="size-3.5" /> : <Eye className="size-3.5" />}
      </Button>
    </div>
  )
}

// Whether the model on this page is the one the server runs, and the action that makes it so: Load, Switch
// when another model runs (it is unloaded first), Unload when this one does. Unsaved edits are saved first.
function ServerRow({ model }: { model: Model }) {
  const tr = useTr()
  const status = useStrixLlamaStatus(s => s.status)
  const { catalog, busy, reload, unload } = useModelStore()
  const state = serverState(status)
  const mine = !!status?.identity && status.model_path === model.path
  const other = !!status?.identity && !mine
  const loaded = modelLabel(catalog?.models.find(m => m.path === status?.model_path)) || status?.model_name || ''
  const run = async () => { if (await reload()) toast(tr(other ? 'notice.switching' : 'notice.loading', { model: modelLabel(model) })) }
  return (
    <Row title={tr('config.model.server')}
      description={mine ? tr(state === 'ready' ? 'config.model.serverReady' : 'config.model.serverLoading')
        : other ? tr('config.model.serverOther', { model: loaded }) : tr('config.model.serverStopped')}
      control={mine ? (
        <div className="flex items-center gap-2">
          <StatePill state={state} />
          <Button size="sm" variant="outline" className="h-8 w-[108px] justify-center" disabled={busy} onClick={() => void unload()}>
            <Square className="size-3.5 shrink-0" />
            <span className="truncate">{tr('actions.unload')}</span>
          </Button>
        </div>
      ) : (
        <Button size="sm" className="h-8 w-[108px] justify-center" disabled={busy || !status?.runtime_available} onClick={() => void run()}>
          {other ? <ArrowLeftRight className="size-3.5 shrink-0" /> : <Play className="size-3.5 shrink-0" />}
          <span className="truncate">{other ? tr('actions.switch') : tr('actions.loadShort')}</span>
        </Button>
      )} />
  )
}
