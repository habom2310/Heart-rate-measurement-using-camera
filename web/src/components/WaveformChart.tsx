import React, { useEffect, useRef } from 'react';
import { themeColor } from '../utils/theme';
import { useCanvasSize } from '../utils/useCanvasSize';

interface WaveformChartProps {
  filteredPulse: number[];
  bufferCapacity: number;
  fps: number;
  running: boolean;
  children: React.ReactNode;
}

/** Real chart paper: 0.04 s squares, a heavier line every 0.2 s, the heaviest every second. */
const RULINGS = [
  { seconds: 0.04, color: 'grid-fine' },
  { seconds: 0.2, color: 'grid' },
  { seconds: 1, color: 'grid-second' },
];
const NARROWEST_SQUARE = 7;

/** The pulse, drawn at true time scale on a strip of heart-trace paper as wide as the page. */
export const WaveformChart: React.FC<WaveformChartProps> = ({
  filteredPulse,
  bufferCapacity,
  fps,
  running,
  children,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const { width, height, dpr } = useCanvasSize(canvasRef);
  // Whole frames a second, so the ruling doesn't breathe with every small change
  const rate = Math.max(10, Math.round(fps / 5) * 5);

  useEffect(() => {
    const ctx = canvasRef.current?.getContext('2d');
    if (!ctx || width === 0) return;

    const secondsShown = bufferCapacity / rate;
    const pxPerSecond = width / secondsShown;
    // The newest sample lines up with the right edge of the page's columns
    const penX = width - Math.max(20, (width - 1280) / 2 + 32);

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    RULINGS.forEach(({ seconds, color }) => {
      const step = seconds * pxPerSecond;
      if (step < NARROWEST_SQUARE) return;
      ctx.beginPath();
      for (let x = penX % step; x < width; x += step) {
        ctx.moveTo(Math.round(x) + 0.5, 0);
        ctx.lineTo(Math.round(x) + 0.5, height);
      }
      // Squares, so the same ruling runs across. The one-second line only marks time.
      if (seconds < 1) {
        for (let y = (height / 2) % step; y < height; y += step) {
          ctx.moveTo(0, Math.round(y) + 0.5);
          ctx.lineTo(width, Math.round(y) + 0.5);
        }
      }
      ctx.strokeStyle = themeColor(color);
      ctx.lineWidth = 1;
      ctx.stroke();
    });

    // The trace keeps clear of the caption printed along the top
    const top = 64;
    const bottom = height - 24;
    const middle = (top + bottom) / 2;
    const n = filteredPulse.length;

    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.strokeStyle = themeColor('ink');

    if (n < 4) {
      // Nothing measured yet: the pen rests on the line
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(0, middle);
      ctx.lineTo(penX, middle);
      ctx.stroke();
      drawPen(ctx, penX, middle);
      return;
    }

    let min = Infinity;
    let max = -Infinity;
    for (const value of filteredPulse) {
      if (value < min) min = value;
      if (value > max) max = value;
    }
    const range = Math.max(0.001, max - min);
    const dx = width / bufferCapacity;
    const at = (i: number) => ({
      x: penX - (n - 1 - i) * dx,
      y: bottom - ((filteredPulse[i] - min) / range) * (bottom - top),
    });

    ctx.lineWidth = 2.5;
    ctx.beginPath();
    let previous = at(0);
    ctx.moveTo(previous.x, previous.y);
    for (let i = 1; i < n; i++) {
      const point = at(i);
      ctx.quadraticCurveTo(previous.x, previous.y, (previous.x + point.x) / 2, (previous.y + point.y) / 2);
      previous = point;
    }
    ctx.lineTo(previous.x, previous.y);
    ctx.stroke();
    drawPen(ctx, previous.x, previous.y);
  }, [filteredPulse, bufferCapacity, rate, width, height, dpr]);

  return (
    <section aria-labelledby="pulse-title" className="relative h-52 overflow-hidden bg-paper sm:h-60">
      <canvas
        ref={canvasRef}
        role="img"
        aria-label={running ? 'Your pulse, drawn as it is read' : 'Empty chart paper, waiting for a pulse'}
        className="absolute inset-0 h-full w-full"
      />
      <div className="relative mx-auto flex max-w-7xl flex-wrap items-baseline justify-between gap-x-6 px-5 pt-3 lg:px-8">
        {children}
      </div>
    </section>
  );
};

function drawPen(ctx: CanvasRenderingContext2D, x: number, y: number) {
  ctx.fillStyle = themeColor('blood');
  ctx.beginPath();
  ctx.arc(x, y, 5, 0, Math.PI * 2);
  ctx.fill();
}
