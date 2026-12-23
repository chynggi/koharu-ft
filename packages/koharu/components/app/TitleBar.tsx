'use client'

import * as Sentry from '@sentry/nextjs'
import { useMutation } from '@tanstack/react-query'
import { Channel, invoke } from '@tauri-apps/api/core'
import { openUrl } from '@tauri-apps/plugin-opener'
import { BookOpen, FilePlus2, FolderOpen, LoaderCircle, PenLine } from 'lucide-react'
import Image from 'next/image'
import { useState, type ComponentProps } from 'react'
import { useTranslation } from 'react-i18next'

import { AboutDialog } from '@/components/app/AboutDialog'
import { AdjustDialog, type Adjustment } from '@/components/app/AdjustDialog'
import { ExportDialog } from '@/components/app/ExportDialog'
import { GlossaryDialog } from '@/components/app/GlossaryDialog'
import { checkForUpdates } from '@/components/app/Updater'
import { useMacOS, WindowControls } from '@/components/app/WindowChrome'
import { zoomStep } from '@/components/editor/CanvasWorkspace'
import { allLayers, removableLayers } from '@/lib/document'
import { openFind } from '@/lib/find'
import {
  send,
  useImportPages,
  usePage,
  usePaste,
  usePreferences,
  useProject,
  useSavePreferences,
} from '@/lib/queries'
import { adjustable, adjustColors, applyDefaultStyles, deleteSelection } from '@/lib/scene'
import { useKeyboard, type Shortcut } from '@/lib/shortcuts'
import { useKoharuStore } from '@/lib/store'
import {
  commands,
  type ExportOptions,
  type ExportProgress,
  type PageId,
} from '@koharu/ipc/protocol'
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
} from '@koharu/ui/components/alert-dialog'
import {
  Menubar,
  MenubarCheckboxItem,
  MenubarContent,
  MenubarItem,
  MenubarMenu,
  MenubarSeparator,
  MenubarShortcut,
  MenubarSub,
  MenubarSubContent,
  MenubarSubTrigger,
  MenubarTrigger as UiMenubarTrigger,
} from '@koharu/ui/components/menubar'
import { ToggleGroup, ToggleGroupItem } from '@koharu/ui/components/toggle-group'
import { cn } from '@koharu/ui/lib/utils'

export function TitleBar() {
  const { t } = useTranslation()
  const [aboutOpen, setAboutOpen] = useState(false)
  const [exportOpen, setExportOpen] = useState(false)
  const [glossaryOpen, setGlossaryOpen] = useState(false)
  const [adjusting, setAdjusting] = useState<Adjustment | null>(null)
  const macOS = useMacOS()
  const project = useProject().data
  const preferences = usePreferences().data
  const savePreferences = useSavePreferences()
  const pageQuery = usePage(Boolean(project))
  const pages = project?.pages ?? []
  const page = project ? (pageQuery.data ?? null) : null
  const pageNumber = page ? pages.findIndex((candidate) => candidate.id === page.id) + 1 : 0
  const history = project?.history
  const original = useKoharuStore((state) => state.original)
  const setOriginal = useKoharuStore((state) => state.setOriginal)
  const rulers = useKoharuStore((state) => state.rulers)
  const setRulers = useKoharuStore((state) => state.setRulers)
  const grid = useKoharuStore((state) => state.grid)
  const setGrid = useKoharuStore((state) => state.setGrid)
  const historyOpen = useKoharuStore((state) => state.historyOpen)
  const setHistoryOpen = useKoharuStore((state) => state.setHistoryOpen)
  const selectedPages = useKoharuStore((state) => state.selectedPages)
  const selectedLayers = useKoharuStore((state) => state.selectedLayers)
  const selectLayers = useKoharuStore((state) => state.selectLayers)
  const pictures = page ? adjustable(selectedLayers, page.layers) : []
  const setSettingsOpen = useKoharuStore((state) => state.setSettingsOpen)
  const settingsOpen = useKoharuStore((state) => state.settingsOpen)
  const reading = useKoharuStore((state) => state.reading)
  const setReading = useKoharuStore((state) => state.setReading)
  // Undo, Redo, Select All Layers and Delete act on the editor's page, Paste shows the page it
  // adds there, and the View menu changes how the editor shows it, so, as their shortcuts, only
  // while it shows. The reader draws its pages on the same canvas, fit and as they are.
  const covered = settingsOpen || reading
  const { importPages, importing } = useImportPages()
  const setExporting = useKoharuStore((state) => state.setExporting)
  // An export the folder it was to go into stopped, since that holds files of a kind it writes.
  const [replacing, setReplacing] = useState<ExportRequest | null>(null)
  const exportProject = useMutation({
    mutationFn: async ({ chosen, options, destination }: ExportRequest) => {
      setExporting({ completed: 0, total: chosen.length })
      const progress = new Channel<ExportProgress>()
      progress.onmessage = setExporting
      try {
        const holding = await commands.export(chosen, options, psdLabels, destination, progress)
        if (holding !== null) setReplacing({ chosen, options, destination: holding })
      } finally {
        setExporting(null)
      }
    },
  })

  const psdLabels = {
    background: t('psd.background'),
    cleanup: t('psd.cleanup'),
    outline: t('psd.outline'),
  }

  const paste = usePaste()
  const updateCheck = useMutation({ mutationFn: () => checkForUpdates(true) })
  const exportable = pages.map(({ id }) => id).filter((id) => selectedPages.includes(id))

  /** Sentry's feedback form, in the interface's language; it leaves the page when it closes. */
  const sendFeedback = async () => {
    const feedback = Sentry.getFeedback()
    if (!feedback) return
    // The window, its native canvas included, goes with the feedback: the form's own
    // screenshot asks for a screen capture, which CEF refuses. The capture waits for the Help
    // menu to close and for CEF to paint the page without it, two frames after that.
    for (let frame = 0, clear = 0; frame < 30 && clear < 4; frame++) {
      await new Promise((resolve) => requestAnimationFrame(resolve))
      clear = document.querySelector('[role="menu"]') ? 0 : clear + 1
    }
    const image = new Uint8Array(await invoke<ArrayBuffer>('capture'))
    const attach = Sentry.getClient()?.on('preprocessEvent', (event, hint) => {
      if (event.type === 'feedback' && hint) {
        hint.attachments = [
          ...(hint.attachments ?? []),
          { filename: 'screenshot.png', data: image },
        ]
      }
    })
    const form = await feedback.createForm({
      formTitle: t('feedback.title'),
      nameLabel: t('feedback.name'),
      namePlaceholder: t('feedback.namePlaceholder'),
      emailLabel: t('feedback.email'),
      emailPlaceholder: t('feedback.emailPlaceholder'),
      messageLabel: t('feedback.message'),
      messagePlaceholder: t('feedback.messagePlaceholder'),
      isRequiredLabel: t('feedback.required'),
      submitButtonLabel: t('feedback.submit'),
      cancelButtonLabel: t('feedback.cancel'),
      successMessageText: t('feedback.sent'),
      errorEmptyMessageText: t('feedback.emptyMessage'),
      errorNoClientText: t('feedback.noClient'),
      errorTimeoutText: t('feedback.timeout'),
      errorForbiddenText: t('feedback.forbidden'),
      errorGenericText: t('feedback.failed'),
      onFormClose: () => {
        release()
        form.removeFromDom()
      },
      onFormSubmitted: () => release(),
    })
    // Keys typed in the form stay in it: the editor's shortcuts can't see into its shadow DOM
    // and would take them for the page's, deleting the selection on Backspace.
    const host = document.getElementById('sentry-feedback')
    const keep = (event: Event) => event.stopPropagation()
    host?.addEventListener('keydown', keep)
    host?.addEventListener('keyup', keep)
    const release = () => {
      attach?.()
      host?.removeEventListener('keydown', keep)
      host?.removeEventListener('keyup', keep)
    }
    form.appendToDom()
    form.open()
  }

  return (
    <>
      <header
        data-tauri-drag-region='deep'
        className='relative flex h-10 shrink-0 items-center bg-[var(--surface-titlebar)] text-[12px]'
      >
        {macOS ? (
          <div className='w-[84px] shrink-0' />
        ) : (
          <div className='relative z-10 flex h-full w-10 shrink-0 items-center justify-center rounded-br-lg'>
            <Image
              className='pointer-events-none'
              src='/icon.png'
              alt='Koharu'
              width={16}
              height={16}
              draggable={false}
              priority
            />
          </div>
        )}
        <Menubar className='relative z-10 h-full shrink-0 gap-0 border-0 bg-transparent p-0 shadow-none'>
          <MenubarMenu>
            <MenubarTrigger>{t('menu.file')}</MenubarTrigger>
            <MenubarContent>
              <MenubarSub>
                <MenubarSubTrigger disabled={!project || importing} aria-busy={importing}>
                  {importing && <LoaderCircle className='animate-spin' aria-hidden='true' />}
                  {importing ? t('navigator.importing') : t('menu.import')}
                </MenubarSubTrigger>
                <MenubarSubContent>
                  <MenubarItem disabled={importing} onClick={() => importPages('files')}>
                    <FilePlus2 />
                    {t('navigator.importFiles')}
                  </MenubarItem>
                  <MenubarItem disabled={importing} onClick={() => importPages('folder')}>
                    <FolderOpen />
                    {t('navigator.importFolder')}
                  </MenubarItem>
                </MenubarSubContent>
              </MenubarSub>
              <MenubarItem
                disabled={!project || pages.length === 0 || exportProject.isPending}
                aria-busy={exportProject.isPending}
                onClick={() => setExportOpen(true)}
              >
                {exportProject.isPending && (
                  <LoaderCircle className='animate-spin' aria-hidden='true' />
                )}
                {t('menu.export')}…
              </MenubarItem>
              <MenubarSeparator />
              {/* Google Docs' Use my default styles and Save as my default styles: a project keeps
                its own styles, which Preferences' only start. */}
              <MenubarItem
                disabled={!project || !preferences}
                onClick={() =>
                  preferences && send(applyDefaultStyles, preferences.renderer.styles ?? {})
                }
              >
                {t('menu.useDefaultStyles')}
              </MenubarItem>
              <MenubarItem
                disabled={!project || !preferences}
                onClick={() =>
                  project &&
                  preferences &&
                  savePreferences.mutate({
                    ...preferences,
                    renderer: { ...preferences.renderer, styles: project.meta.styles ?? {} },
                  })
                }
              >
                {t('menu.saveDefaultStyles')}
              </MenubarItem>
              <MenubarItem disabled={!project} onClick={() => setGlossaryOpen(true)}>
                {t('menu.glossary')}…
              </MenubarItem>
              <MenubarSeparator />
              <MenubarItem disabled={!project} onClick={() => send(commands.close)}>
                {t('menu.closeProject')}
              </MenubarItem>
              <MenubarSeparator />
              <MenubarItem onClick={() => setSettingsOpen(true)}>{t('menu.settings')}</MenubarItem>
            </MenubarContent>
          </MenubarMenu>

          <MenubarMenu>
            <MenubarTrigger>{t('menu.edit')}</MenubarTrigger>
            <MenubarContent>
              <MenubarItem
                disabled={covered || !history || history.current === 0}
                onClick={() => send(commands.undo)}
              >
                {t('menu.undo')}
                <KeyShortcut shortcut='undo' />
              </MenubarItem>
              <MenubarItem
                disabled={covered || !history || history.current >= history.steps.length}
                onClick={() => send(commands.redo)}
              >
                {t('menu.redo')}
                <KeyShortcut shortcut='redo' />
              </MenubarItem>
              <MenubarSeparator />
              <MenubarItem disabled={covered || !project || importing} onClick={() => paste.run()}>
                {t('menu.paste')}
                <KeyShortcut shortcut='paste' />
              </MenubarItem>
              <MenubarSeparator />
              <MenubarItem
                disabled={covered || !page}
                onClick={() => selectLayers(allLayers(page?.layers ?? []))}
              >
                {t('menu.selectAllLayers')}
                <KeyShortcut shortcut='selectAll' />
              </MenubarItem>
              <MenubarItem disabled={covered || !page} onClick={openFind}>
                {t('menu.find')}
                <KeyShortcut shortcut='find' />
              </MenubarItem>
              <MenubarItem
                disabled={
                  covered || removableLayers(page?.layers ?? [], selectedLayers).length === 0
                }
                variant='destructive'
                onClick={() => send(deleteSelection, selectedLayers, page?.layers ?? [])}
              >
                {t('menu.delete')}
                <KeyShortcut shortcut='delete' />
              </MenubarItem>
              <MenubarSeparator />
              {/* Frees the GPU, as Photoshop's Edit → Purge frees memory. */}
              <MenubarItem onClick={() => send(commands.unload)}>
                {t('menu.unloadModels')}
              </MenubarItem>
            </MenubarContent>
          </MenubarMenu>

          <MenubarMenu>
            <MenubarTrigger>{t('menu.image')}</MenubarTrigger>
            <MenubarContent>
              <MenubarSub>
                <MenubarSubTrigger disabled={pictures.length === 0}>
                  {t('menu.adjustments')}
                </MenubarSubTrigger>
                <MenubarSubContent className='min-w-44 p-1'>
                  {(['brightness_contrast', 'levels', 'hue'] as const).map((adjustment) => (
                    <MenubarItem key={adjustment} onClick={() => setAdjusting(adjustment)}>
                      {t(`adjust.${adjustment}`)}…
                    </MenubarItem>
                  ))}
                  <MenubarItem
                    onClick={() => send(adjustColors, pictures, [{ kind: 'grayscale' }])}
                  >
                    {t('adjust.grayscale')}
                  </MenubarItem>
                </MenubarSubContent>
              </MenubarSub>
            </MenubarContent>
          </MenubarMenu>

          <MenubarMenu>
            <MenubarTrigger>{t('menu.view')}</MenubarTrigger>
            {/* As wide as its longest item, so a long label and its shortcut keep one line. */}
            <MenubarContent className='w-max'>
              <MenubarItem disabled={covered || !page} onClick={() => zoomStep(1)}>
                {t('menu.zoomIn')}
                <KeyShortcut shortcut='zoomIn' />
              </MenubarItem>
              <MenubarItem disabled={covered || !page} onClick={() => zoomStep(-1)}>
                {t('menu.zoomOut')}
                <KeyShortcut shortcut='zoomOut' />
              </MenubarItem>
              <MenubarItem disabled={covered || !page} onClick={() => send(commands.fit)}>
                {t('menu.fit')}
                <KeyShortcut shortcut='fit' />
              </MenubarItem>
              <MenubarItem disabled={covered || !page} onClick={() => send(commands.setZoom, 1)}>
                {t('menu.actualSize')}
                <KeyShortcut shortcut='actualSize' />
              </MenubarItem>
              <MenubarCheckboxItem
                disabled={covered || !page}
                checked={original}
                onCheckedChange={setOriginal}
                closeOnClick
              >
                {t('menu.original')}
                <KeyShortcut shortcut='original' />
              </MenubarCheckboxItem>
              <MenubarSeparator />
              <MenubarCheckboxItem
                disabled={covered || !page}
                checked={rulers}
                onCheckedChange={setRulers}
                closeOnClick
              >
                {t('menu.rulers')}
                <KeyShortcut shortcut='rulers' />
              </MenubarCheckboxItem>
              <MenubarCheckboxItem
                disabled={covered || !page}
                checked={grid.shown}
                onCheckedChange={(shown) => setGrid({ shown })}
                closeOnClick
              >
                {t('menu.grid')}
                <KeyShortcut shortcut='grid' />
              </MenubarCheckboxItem>
              {/* Photoshop snaps to the grid only while it shows. */}
              <MenubarCheckboxItem
                disabled={covered || !page || !grid.shown}
                checked={grid.snap}
                onCheckedChange={(snap) => setGrid({ snap })}
                closeOnClick
              >
                {t('menu.snapToGrid')}
                <KeyShortcut shortcut='snap' />
              </MenubarCheckboxItem>
              <MenubarSeparator />
              <MenubarCheckboxItem
                disabled={covered || !page}
                checked={historyOpen}
                onCheckedChange={setHistoryOpen}
                closeOnClick
              >
                {t('menu.history')}
              </MenubarCheckboxItem>
            </MenubarContent>
          </MenubarMenu>

          <MenubarMenu>
            <MenubarTrigger>{t('menu.help')}</MenubarTrigger>
            <MenubarContent>
              <MenubarItem
                onClick={() =>
                  void openUrl('https://github.com/koharu-rs/koharu').catch(() => undefined)
                }
              >
                {t('menu.github')}
              </MenubarItem>
              <MenubarItem
                onClick={() => void openUrl('https://discord.gg/mHvHkxGnUY').catch(() => undefined)}
              >
                {t('menu.discord')}
              </MenubarItem>
              <MenubarSeparator />
              <MenubarItem
                onClick={() =>
                  void openUrl('https://github.com/sponsors/mayocream').catch(() => undefined)
                }
              >
                {t('menu.donate')}
              </MenubarItem>
              <MenubarItem onClick={() => void sendFeedback().catch(() => undefined)}>
                {t('menu.feedback')}
              </MenubarItem>
              <MenubarSeparator />
              <MenubarItem disabled={updateCheck.isPending} onClick={() => updateCheck.mutate()}>
                {t('menu.checkForUpdates')}
              </MenubarItem>
              <MenubarItem onClick={() => setAboutOpen(true)}>{t('menu.about')}</MenubarItem>
            </MenubarContent>
          </MenubarMenu>
        </Menubar>

        <div className='min-w-0 flex-1' />
        <div className='pointer-events-none absolute inset-y-0 left-1/2 flex max-w-[40vw] min-w-16 -translate-x-1/2 items-center justify-center px-3 text-[11px] text-muted-foreground select-none'>
          {project ? (
            <span className='truncate'>
              <span className='font-medium text-foreground'>{project.name}</span>
              {page && (
                <>
                  <span className='mx-2'>/</span>
                  <span>{t('navigator.pageNumber', { number: pageNumber })}</span>
                </>
              )}
            </span>
          ) : (
            <span>Koharu</span>
          )}
        </div>

        {project && !settingsOpen && (
          <ToggleGroup
            value={[reading ? 'read' : 'edit']}
            onValueChange={([next]) => next && setReading(next === 'read')}
            aria-label={t('reader.mode')}
            className='relative z-10 mr-2 shrink-0 rounded-md border border-input bg-background p-0.5'
          >
            {(
              [
                ['read', BookOpen, t('reader.read')],
                ['edit', PenLine, t('reader.edit')],
              ] as const
            ).map(([value, Icon, label]) => (
              <ToggleGroupItem
                key={value}
                value={value}
                className='h-6 gap-1 px-2 text-[10px] text-muted-foreground aria-pressed:bg-primary aria-pressed:text-primary-foreground hover:aria-pressed:bg-primary/90'
              >
                <Icon className='size-3' />
                {label}
              </ToggleGroupItem>
            ))}
          </ToggleGroup>
        )}
        {!macOS && <WindowControls />}
      </header>
      <AboutDialog open={aboutOpen} onOpenChange={setAboutOpen} />
      <GlossaryDialog open={glossaryOpen} onOpenChange={setGlossaryOpen} />
      <AdjustDialog adjustment={adjusting} layers={pictures} onClose={() => setAdjusting(null)} />
      <ExportDialog
        open={exportOpen}
        onOpenChange={setExportOpen}
        pages={pages.map((page) => page.id)}
        selected={exportable}
        onStart={(chosen, options) => exportProject.mutate({ chosen, options, destination: null })}
      />
      {/* Asks before an export replaces the files a folder holds, as Lightroom's export asks
          what to do with existing files. */}
      <AlertDialog open={replacing !== null} onOpenChange={(open) => !open && setReplacing(null)}>
        <AlertDialogContent>
          <AlertDialogHeader>
            <AlertDialogTitle>{t('export.replaceTitle')}</AlertDialogTitle>
            <AlertDialogDescription className='wrap-anywhere'>
              {t('export.replaceDescription', { folder: replacing?.destination })}
            </AlertDialogDescription>
          </AlertDialogHeader>
          <AlertDialogFooter>
            <AlertDialogCancel>{t('export.cancel')}</AlertDialogCancel>
            <AlertDialogAction
              onClick={() => {
                if (replacing) exportProject.mutate(replacing)
                setReplacing(null)
              }}
            >
              {t('export.replace')}
            </AlertDialogAction>
          </AlertDialogFooter>
        </AlertDialogContent>
      </AlertDialog>
    </>
  )
}

/** An export's pages and options, and the folder the user agreed to export into, if any. */
type ExportRequest = { chosen: PageId[]; options: ExportOptions; destination: string | null }

/** A shortcut's key as the user set it, named by what the user's layout types on it; the menu
 * mounts it as it opens, which reads the layout again. */
function KeyShortcut({ shortcut }: { shortcut: Shortcut }) {
  return <MenubarShortcut>{useKeyboard().label(shortcut)}</MenubarShortcut>
}

function MenubarTrigger({ className, ...props }: ComponentProps<typeof UiMenubarTrigger>) {
  return (
    <UiMenubarTrigger
      className={cn(
        'h-6 px-1.5 text-[11px] text-muted-foreground transition-colors hover:bg-primary/10 hover:text-muted-foreground aria-expanded:bg-primary/10 aria-expanded:text-muted-foreground',
        className,
      )}
      {...props}
    />
  )
}
