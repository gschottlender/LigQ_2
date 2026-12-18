import { Check, Copy, ExternalLink, Quote, X } from 'lucide-react';
import { useRef, useState } from 'react';

// Keep the reference in sync with preferred-citation in CITATION.cff.
const articleUrl = 'https://doi.org/10.1021/acs.jcim.6c02746';
const authors = 'Gustavo Schottlender, Marcos Costa, María de Kemmeter, Sol Varela Gamarnik, L. Gabriel García, Augusto Carvalho de Abreu, Mateo Álvarez, Marcelo A. Marti, and Dario Fernández Do Porto';
const title = 'LigQ2: a Modular Framework for Protein Sequence-Guided Ligand Prioritization and Chemical Retrieval';
const journal = 'Journal of Chemical Information and Modeling';
const published = 'Published online December 18, 2026';

export function CitationButton() {
  const dialog = useRef<HTMLDialogElement>(null);
  const reference = useRef<HTMLParagraphElement>(null);
  const [copyState, setCopyState] = useState<'idle' | 'copied' | 'manual'>('idle');

  async function copyCitation() {
    const citation = reference.current?.textContent;
    if (!citation) return;
    try {
      await navigator.clipboard.writeText(citation);
      setCopyState('copied');
    } catch {
      if (!dialog.current?.open || !reference.current) return;
      window.getSelection()?.selectAllChildren(reference.current);
      setCopyState('manual');
    }
  }

  return (
    <>
      <button
        type="button"
        title="Cite LigQ2"
        aria-label="Cite LigQ2"
        aria-haspopup="dialog"
        onClick={() => {
          setCopyState('idle');
          dialog.current?.showModal();
        }}
        className="flex h-10 min-w-9 cursor-pointer items-center justify-center gap-1.5 rounded-lg
          font-dm-sans text-sm font-medium whitespace-nowrap text-[#0d5c6b] hover:underline dark:text-teal-300"
      >
        <Quote className="h-4.5 w-4.5" aria-hidden="true" />
        <span className="hidden md:inline">Cite LigQ2</span>
      </button>
      <dialog
        ref={dialog}
        aria-labelledby="citation-title"
        onClick={(event) => {
          if (event.target === event.currentTarget) event.currentTarget.close();
        }}
        className="m-auto max-h-[90dvh] w-[calc(100%-2rem)] max-w-lg rounded-2xl bg-white p-0
          font-dm-sans text-gray-800 shadow-2xl backdrop:bg-black/45 dark:bg-gray-800 dark:text-gray-100"
      >
        <div className="p-5 sm:p-6">
          <div className="flex items-center justify-between gap-2">
            <h2 id="citation-title" className="flex items-center gap-2 text-lg font-semibold">
              <Quote className="h-5 w-5 text-[#0d5c6b] dark:text-teal-300" aria-hidden="true" />
              Cite LigQ2
            </h2>
            <button
              type="button"
              aria-label="Close citation"
              onClick={() => dialog.current?.close()}
              className="cursor-pointer rounded-lg p-2 text-gray-500 hover:bg-gray-100 dark:text-gray-300 dark:hover:bg-gray-700"
            >
              <X className="h-5 w-5" aria-hidden="true" />
            </button>
          </div>
          <p ref={reference} className="my-4 rounded-xl bg-gray-50 p-4 text-sm leading-relaxed text-gray-700 select-text dark:bg-gray-900/50 dark:text-gray-200">
            {authors}. <strong>{title}.</strong> <em>{journal}</em>. {published}.{' '}
            <span className="inline-block max-w-full wrap-anywhere text-[#0d5c6b] dark:text-teal-300">{articleUrl}</span>
          </p>
          <div className="flex flex-col gap-2 sm:flex-row sm:justify-end">
            <a
              href={articleUrl}
              target="_blank"
              rel="noopener noreferrer"
              className="flex items-center justify-center gap-2 rounded-lg border border-gray-300 px-4 py-2.5 text-sm font-medium hover:bg-gray-50 dark:border-gray-600 dark:hover:bg-gray-700"
            >
              View article <ExternalLink className="h-4 w-4" aria-hidden="true" />
            </a>
            <button
              type="button"
              onClick={copyCitation}
              className="flex cursor-pointer items-center justify-center gap-2 rounded-lg bg-[#0d5c6b] px-4 py-2.5 text-sm font-semibold text-white hover:bg-teal-800 dark:bg-teal-700 dark:hover:bg-teal-600"
            >
              {copyState === 'copied' ? <Check className="h-4 w-4" /> : <Copy className="h-4 w-4" />}
              <span aria-live="polite">{copyState === 'copied' ? 'Copied!' : 'Copy citation'}</span>
            </button>
          </div>
          <p role="status" className="text-sm empty:hidden mt-3">
            {copyState === 'manual' && 'Clipboard access is unavailable. Copy the selected citation manually.'}
          </p>
        </div>
      </dialog>
    </>
  );
}
