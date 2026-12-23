import React from 'react';
import type { HeartRateResult, SignalQuality } from '../types/rppg';

interface NumbersProps {
  result: HeartRateResult | null;
  bufferFill: number;
  bufferCapacity: number;
  fps: number;
}

const QUALITY: Record<SignalQuality, string> = { Good: 'clear', Fair: 'fair', Low: 'weak' };
const EMPTY = '–';

export const Numbers: React.FC<NumbersProps> = ({ result, bufferFill, bufferCapacity, fps }) => {
  const hrv = result?.hrv;
  const gaps = hrv?.ibis.length ?? 0;
  const ms = (value?: number) => (value ? `${value.toFixed(1)} ms` : EMPTY);
  const hasSignal = result !== null && result.snr > -25;

  const rows = [
    {
      name: 'Signal strength',
      note: 'Pulse against noise. 6 dB or more is clear.',
      value: hasSignal ? `${result.snr.toFixed(1)} dB, ${QUALITY[result.quality]}` : EMPTY,
    },
    {
      name: 'RMSSD',
      note: 'How much each gap between beats differs from the last.',
      value: ms(hrv?.rmssd),
    },
    { name: 'SDNN', note: 'How spread out all the gaps are.', value: ms(hrv?.sdnn) },
    {
      name: 'pNN50',
      note: 'Share of gaps that differ from the last by over 50 ms.',
      value: gaps > 1 ? `${hrv!.pnn50.toFixed(1)}%` : EMPTY,
    },
    { name: 'Gaps measured', note: 'The three numbers above rest on these.', value: gaps ? String(gaps) : EMPTY },
    {
      name: 'Frames in this reading',
      note: 'Fills up, then the oldest drop off.',
      value: `${bufferFill} of ${bufferCapacity}`,
    },
    {
      name: 'Speed',
      note: bufferFill > 0 ? `One frame every ${(1000 / (fps || 30)).toFixed(0)} ms.` : 'How fast frames are read.',
      value: bufferFill > 0 ? `${fps.toFixed(0)} a second` : EMPTY,
    },
  ];

  return (
    <dl className="divide-y divide-paper-line border-y border-paper-line">
      {rows.map((row) => (
        <div key={row.name} className="grid grid-cols-[1fr_auto] gap-x-6 py-3">
          <dt className="font-semibold">{row.name}</dt>
          <dd className="text-right font-semibold whitespace-nowrap">{row.value}</dd>
          <dd className="col-span-2 max-w-[42ch] text-ink-soft">{row.note}</dd>
        </div>
      ))}
    </dl>
  );
};
