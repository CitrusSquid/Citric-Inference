import { create } from 'zustand'

const STORAGE_KEY = 'citric-model-prefs-v1'

type PersistedPrefs = {
  favourites: string[]
  defaultModelId: string | null
}

function loadPrefs(): PersistedPrefs {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<PersistedPrefs>
      return {
        favourites: Array.isArray(parsed.favourites)
          ? parsed.favourites.filter((id): id is string => typeof id === 'string')
          : [],
        defaultModelId:
          typeof parsed.defaultModelId === 'string' && parsed.defaultModelId
            ? parsed.defaultModelId
            : null,
      }
    }
  } catch {
    // ignore storage errors in tests / restricted environments
  }
  return { favourites: [], defaultModelId: null }
}

function savePrefs(prefs: PersistedPrefs) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(prefs))
  } catch {
    // ignore storage errors
  }
}

type ModelPrefsState = PersistedPrefs & {
  toggleFavourite: (id: string) => void
  isFavourite: (id: string) => boolean
  setDefaultModel: (id: string | null) => void
}

const initial = loadPrefs()

export const useModelPrefs = create<ModelPrefsState>((set, get) => ({
  favourites: initial.favourites,
  defaultModelId: initial.defaultModelId,
  toggleFavourite: (id) => {
    const cur = get().favourites
    const next = cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id]
    const defaultModelId = get().defaultModelId
    savePrefs({ favourites: next, defaultModelId })
    set({ favourites: next })
  },
  isFavourite: (id) => get().favourites.includes(id),
  setDefaultModel: (id) => {
    const nextDefault = id && id.trim() ? id : null
    const favourites = get().favourites
    savePrefs({ favourites, defaultModelId: nextDefault })
    set({ defaultModelId: nextDefault })
  },
}))
