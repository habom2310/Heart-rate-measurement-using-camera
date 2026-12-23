import React, { useEffect, useRef } from 'react';
import { themeColor } from '../utils/theme';
import { useCanvasSize } from '../utils/useCanvasSize';

interface SpectrumChartProps {
  frequencies: number[]; // BPM values
  psd: number[];
  peakBpm: number;
}

const FROM = 40;
const TO = 220;
const TICKS = [60, 90, 120, 150, 180, 210];

const place = (bpm: number) => (bpm - FROM) / (TO - FROM);

export const SpectrumChart: React.FC<SpectrumChartProps> = ({ frequencies, psd, peakBpm }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const { width, height, dpr } = useCanvasSize(canvasRef);
  const hasPeak = peakBpm >= FROM && peakBpm <= TO && psd.length > 1;

  useEffect(() => {
    const ctx = canvasRef.current?.getContext('2d');
    if (!ctx || width === 0) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    ctx.lineWidth = 1;
    ctx.strokeStyle = themeColor('paper-line');
    ctx.beginPath();
    TICKS.forEach((tick) => {
      const x = Math.round(place(tick) * width) + 0.5;
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
    });
    ctx.stroke();

    const base = height - 1;
    ctx.strokeStyle = themeColor('ink');
    ctx.beginPath();
    ctx.moveTo(0, base + 0.5);
    ctx.lineTo(width, base + 0.5);
    ctx.stroke();

    if (frequencies.length < 2 || psd.length < 2) return;

    const highest = Math.max(...psd) || 1;
    const curve = new Path2D();
    let started = false;
    let firstX = 0;
    let lastX = 0;
    frequencies.forEach((bpm, i) => {
      if (bpm < FROM || bpm > TO) return;
      const x = place(bpm) * width;
      const y = base - (psd[i] / highest) * (height - 12);
      if (started) curve.lineTo(x, y);
      else {
        curve.moveTo(x, y);
        firstX = x;
        started = true;
      }
      lastX = x;
    });

    const area = new Path2D(curve);
    area.lineTo(lastX, base);
    area.lineTo(firstX, base);
    ctx.fillStyle = themeColor('grid');
    ctx.fill(area);
    ctx.lineWidth = 2;
    ctx.lineJoin = 'round';
    ctx.stroke(curve);

    if (hasPeak) {
      const x = place(peakBpm) * width;
      ctx.strokeStyle = themeColor('blood');
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, base);
      ctx.stroke();
    }
  }, [frequencies, psd, peakBpm, hasPeak, width, height, dpr]);

  return (
    <figure>
      <div className="relative h-7">
        {hasPeak && (
          <span
            className="absolute bottom-1 font-semibold whitespace-nowrap text-blood"
            style={
              place(peakBpm) > 0.7
                ? { right: `${(1 - place(peakBpm)) * 100}%` }
                : { left: `${place(peakBpm) * 100}%` }
            }
          >
            {peakBpm.toFixed(1)} a minute
          </span>
        )}
      </div>
      <div className="relative">
        <canvas
          ref={canvasRef}
          role="img"
          aria-label={
            hasPeak
              ? `Strength of each rhythm from ${FROM} to ${TO} beats a minute. The tallest peak is at ${peakBpm.toFixed(0)}.`
              : 'Empty chart, waiting for a pulse'
          }
          className="block h-44 w-full sm:h-56"
        />
        {!hasPeak && (
          <p className="absolute inset-0 grid place-items-center px-6 text-center text-ink-soft">
            <span className="bg-paper px-2">Fills in after about a second of reading.</span>
          </p>
        )}
      </div>
      <div className="relative mt-1 h-6 text-sm text-ink-soft" aria-hidden="true">
        {TICKS.map((tick) => (
          <span key={tick} className="absolute -translate-x-1/2" style={{ left: `${place(tick) * 100}%` }}>
            {tick}
          </span>
        ))}
      </div>
      <figcaption className="text-sm text-ink-soft">Beats a minute</figcaption>
    </figure>
  );
};
