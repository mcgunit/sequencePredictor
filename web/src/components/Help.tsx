import { Children, Fragment, isValidElement, useEffect, useId, useRef, useState, type ReactNode } from 'react';
import { Link } from 'react-router-dom';

// The "?" every explanation sits behind (18 Dec 2026): one round button and a text that opens in place, under the line
// the button sits on - never a floating box, so it reads the same on a phone. It starts folded and does not remember
// that it was opened. A second press folds it again, and so does Escape, which puts the focus back on the button when
// the focus was in the help (or nowhere), and leaves it where it is otherwise; a press elsewhere on the page leaves it
// open. No hover: everything is reached by touch and by keyboard.
//
// Three ways to place it:
//   Help       the button and its text as two siblings, for a head that is a wrapping flex row (a card's, a lottery
//              section's): the button stays beside the title and the text takes the full width under the head;
//   FieldHelp  a line (a field's label, a table's heading, a sub-heading) with the button at its end and the text as a
//              block right after that line;
//   useHelp    the two pieces apart, for a component that places them itself (the page head, a drawer section and
//              the confirmation put the button inside their heading and the text after it).

// A link under the text to the long version, an admin wiki page: { to: '/admin/wiki/tuning#some-heading', label }.
// It opens in a new tab (18 Dec 2026): a help also sits in a dialog's form, and a link in the same tab would leave the
// page and lose what was typed there. The arrow says so in view, the link's name says it in words.
export type HelpMore = { to: string; label: string };

type OpenHelp = { button: () => HTMLElement | null; text: () => HTMLElement | null; close: () => void };

// The helps open now, the newest last. One Escape folds one of them: the one the key was pressed in, else the newest.
const openHelps: OpenHelp[] = [];

// Escape reaches an open help before it reaches a drawer or a dialog (18 Dec 2026). useModal listens for the key on the
// document in the bubbling phase; this listener is on the document in the capture phase, which the browser runs first
// whatever the order the two were added in, and it stops the key there, so the modal does not close with the help. It
// is added only while a help is open, and it lets the key through when no open help can be reached: with none open,
// with the open ones on the page behind the top modal, or with the open ones out of view (inView), Escape closes the
// modal as before.
function onKey(ev: KeyboardEvent) {
  if ((ev.key !== 'Escape' && ev.key !== 'Esc') || ev.isComposing) return;
  // the modal on top is the last in the page: each is appended to the body when it opens
  const modals = document.querySelectorAll('[aria-modal="true"]');
  const top = modals.length ? modals[modals.length - 1] : null;
  const reach = openHelps.filter((h) => {
    const b = h.button();
    return inView(b) && (!top || top.contains(b));
  });
  if (!reach.length) return;
  const at = ev.target instanceof Node ? ev.target : null;
  const hit = reach.find((h) => at !== null && (h.button()?.contains(at) || h.text()?.contains(at))) ?? reach[reach.length - 1];
  ev.preventDefault();
  ev.stopPropagation();
  // The focus goes back to the "?" only when it was in this help (its button or its text) or nowhere, and without
  // scrolling (18 Dec 2026): Escape pressed in a field elsewhere folds the help and leaves the caret and the page
  // where they are. Read before the help folds: its text is still in the page then.
  const b = hit.button();
  const act = document.activeElement;
  const own = !act || act === document.body || Boolean(b?.contains(act)) || Boolean(hit.text()?.contains(act));
  hit.close();
  if (own) b?.focus({ preventScroll: true });
}

// Whether a help's button can be seen (18 Dec 2026). A help that was left open inside a block that was folded since
// (a <details>, whose children stay in the page) or hidden (display: none) does not take the Escape: nothing would
// change in view, and the dialog around it would need a second press. A folded <details> is read from the page
// itself, not from the layout (a browser may still give boxes for what it hides there); its summary stays in view.
function inView(b: HTMLElement | null): b is HTMLElement {
  if (!b || !b.isConnected) return false;
  for (let d = b.closest('details:not([open])'); d; d = d.parentElement ? d.parentElement.closest('details:not([open])') : null) {
    const summary = Array.from(d.children).find((c) => c.tagName === 'SUMMARY');
    if (!summary || !summary.contains(b)) return false;
  }
  return typeof b.checkVisibility === 'function' ? b.checkVisibility() : b.getClientRects().length > 0;
}

function track(h: OpenHelp) {
  if (!openHelps.length) document.addEventListener('keydown', onKey, true);
  openHelps.push(h);
  return () => {
    const at = openHelps.indexOf(h);
    if (at >= 0) openHelps.splice(at, 1);
    if (!openHelps.length) document.removeEventListener('keydown', onKey, true);
  };
}

const PHRASING = new Set(['a', 'abbr', 'b', 'br', 'cite', 'code', 'em', 'i', 'kbd', 'mark', 'q', 's', 'small', 'span', 'strong', 'sub', 'sup', 'time', 'u', 'var', 'wbr']);

// A text, or text with inline marks (a component, such as a link or a chip, counts as inline): one paragraph. Anything
// that holds a block (p, ul, div, table ...) is rendered as it is given.
function inline(node: ReactNode): boolean {
  return Children.toArray(node).every((c) => {
    if (!isValidElement(c)) return true;
    if (c.type === Fragment) return inline((c.props as { children?: ReactNode }).children);
    return typeof c.type === 'string' ? PHRASING.has(c.type) : true;
  });
}

// The button and the text of one help, apart. Without a text both are null, so a component can take an optional help.
// The state lives in the component that calls this: it survives a re-render (a poll), not a remount.
export function useHelp(title: string, text: ReactNode, more?: HelpMore): { button: ReactNode; text: ReactNode } {
  const [open, setOpen] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const region = useRef<HTMLDivElement>(null);
  const id = useId();
  const has = text !== null && text !== undefined && text !== false && text !== '';
  const shown = open && has;

  useEffect(() => {
    if (!shown) return;
    return track({ button: () => button.current, text: () => region.current, close: () => setOpen(false) });
  }, [shown]);

  if (!has) return { button: null, text: null };
  return {
    button: (
      <button
        ref={button}
        id={`${id}b`}
        type="button"
        className="helpbtn"
        aria-label={`How to read ${title}`}
        aria-expanded={open}
        aria-controls={open ? id : undefined}
        onClick={() => setOpen((o) => !o)}
      >
        ?
      </button>
    ),
    text: open ? (
      <div ref={region} id={id} className="helptext" role="region" aria-labelledby={`${id}b`}>
        {inline(text) ? <p>{text}</p> : text}
        {more ? (
          <p>
            <Link className="linkbtn more" to={more.to} target="_blank" rel="noopener" aria-label={`${more.label} (opens in a new tab)`}>
              {more.label} ↗
            </Link>
          </p>
        ) : null}
      </div>
    ) : null,
  };
}

// "?" in a head that wraps (a card's, a lottery section's): the text opens over the full width under the head.
export function Help({ title, more, children }: { title: string; more?: HelpMore; children: ReactNode }) {
  const h = useHelp(title, children, more);
  return (
    <>
      {h.button}
      {h.text}
    </>
  );
}

// A line with "?" at its end and the text right after the line. The label is the line: a field's name (with htmlFor
// it becomes the field's <label>; the button stays outside the label, so a press on the name still goes to the field),
// a sub-heading, a table heading. title: what the button is called, needed when the label is not plain text.
export function FieldHelp({
  label,
  title,
  htmlFor,
  more,
  children,
}: {
  label: ReactNode;
  title?: string;
  htmlFor?: string;
  more?: HelpMore;
  children: ReactNode;
}) {
  const h = useHelp(title ?? (typeof label === 'string' ? label : 'this'), children, more);
  return (
    <>
      <div className="helpline">
        {htmlFor ? <label htmlFor={htmlFor}>{label}</label> : label}
        {h.button}
      </div>
      {h.text}
    </>
  );
}
