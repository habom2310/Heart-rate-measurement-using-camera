import React, { useId } from 'react';
import { X } from 'lucide-react';
import type { RPPGAlgorithmType, ROIMode } from '../types/rppg';
import { Dialog } from './Dialog';

interface SettingsDialogProps {
  isOpen: boolean;
  onClose: () => void;
  algorithm: RPPGAlgorithmType;
  onAlgorithmChange: (alg: RPPGAlgorithmType) => void;
  roiMode: ROIMode;
  onRoiModeChange: (mode: ROIMode) => void;
  bufferCapacity: number;
  onBufferSizeChange: (size: number) => void;
  showMesh: boolean;
  onToggleMesh: () => void;
  showROIs: boolean;
  onToggleROIs: () => void;
  showHUD: boolean;
  onToggleHUD: () => void;
  evmEnabled: boolean;
  onToggleEVM: () => void;
  isDemoMode: boolean;
  onToggleDemoMode: () => void;
}

interface Choice<T> {
  value: T;
  name: string;
  note: string;
}

const SKIN: Choice<ROIMode>[] = [
  { value: 'cheeks', name: 'Cheeks', note: 'Works with bangs and with a beard.' },
  { value: 'all', name: 'Forehead and cheeks', note: 'More skin to read, if nothing covers your forehead.' },
  { value: 'forehead', name: 'Forehead', note: 'For when you wear a face mask or a scarf.' },
];

const WINDOWS: Choice<number>[] = [
  { value: 90, name: '90 frames', note: 'About 3 seconds at 30 frames a second. Reacts fastest.' },
  { value: 150, name: '150 frames', note: 'About 5 seconds. A good balance.' },
  { value: 300, name: '300 frames', note: 'About 10 seconds. Steadiest, and best for the beat-to-beat numbers.' },
];

const METHODS: Choice<RPPGAlgorithmType>[] = [
  { value: 'POS', name: 'POS', note: 'Cancels out movement and shine on the skin. Start with this one.' },
  { value: 'CHROM', name: 'CHROM', note: 'Compares color differences, so changes in brightness matter less.' },
  { value: 'Green', name: 'Green only', note: 'The simplest method. Best when you sit very still.' },
];

function Choices<T extends string | number>({
  title,
  choices,
  value,
  onChange,
}: {
  title: string;
  choices: Choice<T>[];
  value: T;
  onChange: (value: T) => void;
}) {
  const name = useId();
  return (
    <fieldset>
      <legend className="text-lg font-semibold">{title}</legend>
      <div className="mt-1 divide-y divide-paper-line">
        {choices.map((choice) => (
          <label key={choice.value} className="flex cursor-pointer gap-3 py-3">
            <input
              type="radio"
              name={name}
              className="pick mt-0.5"
              checked={value === choice.value}
              onChange={() => onChange(choice.value)}
            />
            <span>
              <span className="block font-semibold">{choice.name}</span>
              <span className="block text-ink-soft">{choice.note}</span>
            </span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

const Toggle: React.FC<{ name: string; note: string; on: boolean; onToggle: () => void }> = ({
  name,
  note,
  on,
  onToggle,
}) => (
  <label className="flex cursor-pointer items-center justify-between gap-4 py-3">
    <span>
      <span className="block font-semibold">{name}</span>
      <span className="block text-ink-soft">{note}</span>
    </span>
    <input type="checkbox" role="switch" className="switch" checked={on} onChange={onToggle} />
  </label>
);

export const SettingsDialog: React.FC<SettingsDialogProps> = (props) => (
  <Dialog
    isOpen={props.isOpen}
    onClose={props.onClose}
    labelledBy="settings-title"
    className="sheet m-0 ml-auto h-dvh max-h-none w-full max-w-md"
  >
    <div className="flex min-h-full flex-col">
      <header className="sticky top-0 z-10 flex items-center justify-between border-b border-paper-line bg-paper py-2 pr-3 pl-5 sm:pl-6">
        <h2 id="settings-title" className="text-xl">
          Settings
        </h2>
        <button type="button" className="icon-btn" onClick={props.onClose} aria-label="Close settings">
          <X className="size-5" aria-hidden="true" />
        </button>
      </header>

      <div className="grid flex-1 gap-9 p-5 sm:p-6">
        <Choices title="Skin to read" choices={SKIN} value={props.roiMode} onChange={props.onRoiModeChange} />
        <Choices
          title="How far back each reading looks"
          choices={WINDOWS}
          value={props.bufferCapacity}
          onChange={props.onBufferSizeChange}
        />
        <Choices
          title="How the pulse is pulled out of the color"
          choices={METHODS}
          value={props.algorithm}
          onChange={props.onAlgorithmChange}
        />

        <section>
          <h3 className="text-lg">On the camera picture</h3>
          <div className="mt-1 divide-y divide-paper-line">
            <Toggle
              name="Outline the skin being read"
              note="Follows your face as you move."
              on={props.showROIs}
              onToggle={props.onToggleROIs}
            />
            <Toggle
              name="Outline your face"
              note="Shows that the tracking has found you."
              on={props.showMesh}
              onToggle={props.onToggleMesh}
            />
            <Toggle
              name="Show the skin color"
              note="The average red, green and blue being read."
              on={props.showHUD}
              onToggle={props.onToggleHUD}
            />
            <Toggle
              name="Exaggerate the blush"
              note="Tints the skin in time with your pulse, so you can see it."
              on={props.evmEnabled}
              onToggle={props.onToggleEVM}
            />
            <Toggle
              name="Demo pulse"
              note="A drawn face with a made-up pulse of 72. Turns the camera off."
              on={props.isDemoMode}
              onToggle={props.onToggleDemoMode}
            />
          </div>
        </section>

        <section>
          <h3 className="text-lg">What it corrects for by itself</h3>
          <p className="mt-2 text-ink-soft">
            Small head movements: the outlines are smoothed so they don’t shake, and the number is held steady
            through a rough moment. Changing light: slow drifts are taken out, and sudden flashes are softened.
          </p>
        </section>
      </div>

      <footer className="sticky bottom-0 border-t border-paper-line bg-paper px-5 pt-4 pb-[max(1rem,env(safe-area-inset-bottom))] sm:px-6">
        <button type="button" className="btn btn-ink w-full" onClick={props.onClose}>
          Done
        </button>
      </footer>
    </div>
  </Dialog>
);
