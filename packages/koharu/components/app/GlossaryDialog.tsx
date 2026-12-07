'use client'

import { Plus, Trash2 } from 'lucide-react'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'

import { send, useProject } from '@/lib/queries'
import { setGlossary } from '@/lib/scene'
import type { GlossaryEntry } from '@koharu/ipc/protocol'
import { Button } from '@koharu/ui/components/button'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@koharu/ui/components/dialog'
import { Input } from '@koharu/ui/components/input'

/** The project's glossary: each name or term with the translation it always takes, which the
 * translation stage gives the model on a page that has it. After koharu-context's Characters &
 * Terms by ofekn1 (https://github.com/ofekn1/koharu-context). The list is a draft until Save. */
export function GlossaryDialog({
  open,
  onOpenChange,
}: {
  open: boolean
  onOpenChange: (open: boolean) => void
}) {
  const { t } = useTranslation()
  const glossary = useProject().data?.meta.glossary
  const [draft, setDraft] = useState<GlossaryEntry[]>([])
  const [opened, setOpened] = useState(false)
  // The draft starts from the project's each time the dialog opens.
  if (open !== opened) {
    setOpened(open)
    if (open) setDraft(glossary ?? [])
  }
  const change = (index: number, entry: Partial<GlossaryEntry>) =>
    setDraft((rows) => rows.map((row, at) => (at === index ? { ...row, ...entry } : row)))
  const save = () => {
    const entries = draft
      .map((row) => ({ ...row, source: row.source.trim(), target: row.target.trim() }))
      .filter((row) => row.source && row.target)
    send(setGlossary, entries)
    onOpenChange(false)
  }

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className='max-w-2xl gap-4 p-5'>
        <DialogHeader>
          <DialogTitle>{t('glossary.title')}</DialogTitle>
          <DialogDescription>{t('glossary.description')}</DialogDescription>
        </DialogHeader>
        <div className='flex max-h-[50vh] flex-col gap-1.5 overflow-y-auto'>
          {draft.length === 0 ? (
            <p className='py-6 text-center text-xs text-muted-foreground'>{t('glossary.empty')}</p>
          ) : (
            draft.map((row, index) => (
              <div key={index} className='flex items-center gap-1.5'>
                <Input
                  aria-label={t('glossary.source')}
                  placeholder={t('glossary.source')}
                  value={row.source}
                  onChange={(event) => change(index, { source: event.target.value })}
                />
                <Input
                  aria-label={t('glossary.target')}
                  placeholder={t('glossary.target')}
                  value={row.target}
                  onChange={(event) => change(index, { target: event.target.value })}
                />
                <Input
                  aria-label={t('glossary.note')}
                  placeholder={t('glossary.note')}
                  value={row.note ?? ''}
                  onChange={(event) => change(index, { note: event.target.value })}
                />
                <Button
                  type='button'
                  variant='ghost'
                  size='icon'
                  aria-label={t('glossary.remove')}
                  onClick={() => setDraft((rows) => rows.filter((_, at) => at !== index))}
                >
                  <Trash2 />
                </Button>
              </div>
            ))
          )}
        </div>
        <DialogFooter className='sm:justify-between'>
          <Button
            type='button'
            variant='outline'
            onClick={() => setDraft((rows) => [...rows, { source: '', target: '', note: '' }])}
          >
            <Plus />
            {t('glossary.add')}
          </Button>
          <div className='flex gap-2'>
            <Button type='button' variant='ghost' onClick={() => onOpenChange(false)}>
              {t('common.cancel')}
            </Button>
            <Button type='button' onClick={save}>
              {t('glossary.save')}
            </Button>
          </div>
        </DialogFooter>
      </DialogContent>
    </Dialog>
  )
}
