import React from 'react';
import type { HeartRateResult } from '../types/rppg';
import { useSteady } from '../utils/useSteady';
import type { CameraStatus } from './CameraFeed';

interface ReadingProps {
  result: HeartRateResult | null;
  bufferFill: number;
  bufferCapacity: number;
  camera: CameraStatus;
  isDemoMode: boolean;
  onStart: () => void;
  onStop: () => void;
  onFlip: () => void;
  onDemo: () => void;
  onStopDemo: () => void;
}

/** One sentence on how far to trust the number, most pressing first. */
function describe(result: HeartRateResult | null, full: boolean, camera: CameraStatus, isDemoMode: boolean) {
  if (isDemoMode) return 'This is the demo. Its pulse is made up, at 72 beats a minute.';
  if (camera.tracker === 'loading') return 'Loading the face tracking.';
  if (camera.tracker === 'ready' && !camera.faceSeen) return 'Looking for your face. Line it up with the oval.';
  if (camera.tracker === 'failed') return 'Face tracking didn’t load. Hold your face still inside the oval.';
  if (!result || result.bpm <= 0) return 'Found you. Hold still.';
  if (result.motionDetected) return 'You moved, so this may be off. Hold still.';
  if (!full) return 'A first guess. It settles as more frames come in.';
  if (result.quality === 'Good') return 'Clear signal.';
  if (result.quality === 'Fair') return 'Fair signal. More light or less movement will sharpen it.';
  return 'Weak signal. Don’t go by this number yet.';
}

export const Reading: React.FC<ReadingProps> = ({
  result,
  bufferFill,
  bufferCapacity,
  camera,
  isDemoMode,
  onStart,
  onStop,
  onFlip,
  onDemo,
  onStopDemo,
}) => {
  const running = camera.live || isDemoMode;
  const full = bufferFill >= bufferCapacity;
  const sentence = useSteady(
    running ? describe(result, full, camera, isDemoMode) : 'Stopped. This was the last reading.',
    350
  );

  const [whole, tenth] = result && result.bpm > 0 ? result.bpm.toFixed(1).split('.') : ['––', null];
  // The number stays grey until the sentence under it says it can be believed
  const trusted =
    running && tenth !== null && (isDemoMode || (camera.faceSeen && full && result?.quality !== 'Low'));

  return (
    <div className="flex flex-col gap-6 lg:h-full lg:justify-between">
      <div>
        <h1 className="sr-only">Heart rate</h1>
        <p className={trusted ? 'text-linen' : 'text-linen-soft'}>
          <span className="reading block font-semibold whitespace-nowrap">
            {whole}
            {tenth !== null && <span className="text-[0.42em] tracking-tight">.{tenth}</span>}
          </span>
          <span className="mt-4 block text-xl font-semibold lg:mt-6">beats a minute</span>
        </p>
        <p className="mt-1 text-linen-soft">Most adults at rest are between 60 and 100.</p>
      </div>

      <div>
        {/* Two lines tall at all times, so the buttons under it never move */}
        <p className="min-h-[2lh] max-w-[30ch] text-lg" role="status">
          {sentence}
        </p>
        <div className="mt-4 flex flex-wrap gap-3">
          {camera.live && (
            <>
              <button type="button" className="btn btn-quiet" onClick={onStop}>
                Stop the camera
              </button>
              <button type="button" className="btn btn-quiet" onClick={onFlip}>
                Use the {camera.facing === 'user' ? 'rear' : 'front'} one
              </button>
            </>
          )}
          {!camera.live && (
            <>
              <button type="button" className="btn btn-main" onClick={onStart} disabled={camera.connecting}>
                {camera.connecting ? 'Starting…' : isDemoMode ? 'Use my camera' : 'Start again'}
              </button>
              <button type="button" className="btn btn-quiet" onClick={isDemoMode ? onStopDemo : onDemo}>
                {isDemoMode ? 'Stop the demo' : 'Try the demo'}
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
};
