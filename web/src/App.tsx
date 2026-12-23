import React, { useCallback, useEffect, useRef, useState } from 'react';
import { SlidersHorizontal } from 'lucide-react';
import { BrandLogo } from './components/BrandLogo';
import { CameraFeed } from './components/CameraFeed';
import type { CameraHandle, CameraStatus } from './components/CameraFeed';
import { Intro } from './components/Intro';
import { Numbers } from './components/Numbers';
import { Reading } from './components/Reading';
import { ResetDialog } from './components/ResetDialog';
import { SettingsDialog } from './components/SettingsDialog';
import { SpectrumChart } from './components/SpectrumChart';
import { WaveformChart } from './components/WaveformChart';
import type {
  HeartRateResult,
  RGBFrame,
  ROIMode,
  RPPGAlgorithmType,
  SessionDataRecord,
  WorkerMessageFromWorker,
  WorkerMessageToWorker,
} from './types/rppg';
import { downloadCSV, downloadJSON } from './utils/export';
import { SKIN_LABEL } from './utils/labels';
import { LONGEST_GAP_MS } from './workers/dsp';

export const App: React.FC = () => {
  // DSP & Visualization state
  const [algorithm, setAlgorithm] = useState<RPPGAlgorithmType>('POS');
  const [bufferCapacity, setBufferCapacity] = useState<number>(150);
  const [showMesh, setShowMesh] = useState<boolean>(true);
  const [showROIs, setShowROIs] = useState<boolean>(true);
  const [roiMode, setRoiMode] = useState<ROIMode>('cheeks'); // Cheeks Only by default (Bangs & Beard safe)
  const [showHUD, setShowHUD] = useState<boolean>(true);
  const [evmEnabled, setEvmEnabled] = useState<boolean>(false);
  const [isDemoMode, setIsDemoMode] = useState<boolean>(false);

  // What the camera is doing, reported by CameraFeed
  const cameraRef = useRef<CameraHandle | null>(null);
  const [camera, setCamera] = useState<CameraStatus>({
    live: false,
    connecting: false,
    faceSeen: false,
    tracker: 'loading',
    facing: 'user',
    problem: null,
  });
  const running = camera.live || isDemoMode;

  // UI Modals & Drawers
  const [isSettingsOpen, setIsSettingsOpen] = useState<boolean>(false);
  const [isResetModalOpen, setIsResetModalOpen] = useState<boolean>(false);

  // Realtime results from Web Worker
  const [latestResult, setLatestResult] = useState<HeartRateResult | null>(null);
  const latestResultRef = useRef<HeartRateResult | null>(null);
  const [bufferFill, setBufferFill] = useState<number>(0);
  const [fps, setFps] = useState<number>(30);

  // Session recording data for export
  const sessionRecordsRef = useRef<SessionDataRecord[]>([]);
  const [recordCount, setRecordCount] = useState<number>(0);

  // DSP Web Worker reference
  const workerRef = useRef<Worker | null>(null);

  // Initialize Web Worker
  useEffect(() => {
    const worker = new Worker(new URL('./workers/rppgWorker.ts', import.meta.url), {
      type: 'module',
    });

    worker.onmessage = (event: MessageEvent<WorkerMessageFromWorker>) => {
      const msg = event.data;
      if (msg.type === 'RESULTS') {
        const res = msg.data;
        latestResultRef.current = res;
        setLatestResult(res);
        setBufferFill(res.bufferFill);
        setFps(res.fps);
      }
    };

    workerRef.current = worker;

    // Send initial configuration
    worker.postMessage({
      type: 'SET_ALGORITHM',
      algorithm: 'POS',
    } as WorkerMessageToWorker);

    worker.postMessage({
      type: 'SET_BUFFER_SIZE',
      size: 150,
    } as WorkerMessageToWorker);

    return () => {
      worker.terminate();
      workerRef.current = null;
    };
  }, []);

  // Update Worker on algorithm change
  const handleAlgorithmChange = (newAlg: RPPGAlgorithmType) => {
    setAlgorithm(newAlg);
    workerRef.current?.postMessage({
      type: 'SET_ALGORITHM',
      algorithm: newAlg,
    } as WorkerMessageToWorker);
  };

  // Update Worker on buffer size change
  const handleBufferSizeChange = (newSize: number) => {
    setBufferCapacity(newSize);
    workerRef.current?.postMessage({
      type: 'SET_BUFFER_SIZE',
      size: newSize,
    } as WorkerMessageToWorker);
  };

  // Reset buffers
  const handleReset = () => {
    workerRef.current?.postMessage({ type: 'RESET' } as WorkerMessageToWorker);
    sessionRecordsRef.current = [];
    latestResultRef.current = null;
    setRecordCount(0);
    setLatestResult(null);
    setBufferFill(0);
  };

  // Empties the window and takes the number down. Samples already recorded for export stay.
  const clearReading = useCallback(() => {
    workerRef.current?.postMessage({ type: 'RESET' } as WorkerMessageToWorker);
    latestResultRef.current = null;
    setLatestResult(null);
    setBufferFill(0);
  }, []);

  // Runs out when no sample has come for a while, usually because the face has left the picture
  const silenceTimerRef = useRef<number | undefined>(undefined);

  // A new source starts with an empty window, so demo frames never leak into a real reading.
  // Stopping keeps the last one on the page.
  useEffect(() => {
    if (!running) return;
    clearReading();
    return () => window.clearTimeout(silenceTimerRef.current);
  }, [running, isDemoMode, clearReading]);

  const startCamera = () => {
    setIsDemoMode(false);
    cameraRef.current?.start();
  };

  // Frame received from CameraFeed
  const handleFrame = useCallback(
    (frame: RGBFrame) => {
      if (workerRef.current) {
        workerRef.current.postMessage({
          type: 'FRAME',
          data: frame,
        } as WorkerMessageToWorker);
      }

      // An old number must not stand there as if it were still being read
      window.clearTimeout(silenceTimerRef.current);
      silenceTimerRef.current = window.setTimeout(clearReading, LONGEST_GAP_MS);

      const res = latestResultRef.current;
      const currentPulse =
        res && res.filteredPulse.length > 0
          ? res.filteredPulse[res.filteredPulse.length - 1]
          : 0;

      sessionRecordsRef.current.push({
        timestamp: frame.timestamp,
        timeSec: frame.timestamp / 1000.0,
        r: frame.r,
        g: frame.g,
        b: frame.b,
        pulse: currentPulse,
        bpm: res?.bpm || 0,
        snr: res?.snr || -30,
        quality: res?.quality || 'Low',
      });

      if (sessionRecordsRef.current.length > 10000) {
        sessionRecordsRef.current.shift();
      }

      // Throttle record count state updates to once per 30 frames (~1 Hz) to prevent 30 FPS React re-render thrashing
      if (sessionRecordsRef.current.length % 30 === 0) {
        setRecordCount(sessionRecordsRef.current.length);
      }
    },
    [clearReading]
  );

  const handleExportCSV = () => {
    downloadCSV(sessionRecordsRef.current);
  };

  const handleExportJSON = () => {
    downloadJSON(sessionRecordsRef.current, latestResult);
  };

  const bpm = latestResult?.bpm || 0;
  const hasReading = running || bpm > 0;

  // One beat of the blushing cheeks lasts as long as one of yours. Rounded, so it isn't restarted on every frame.
  const beat = running && bpm > 0 ? `${(60 / (Math.round(bpm / 4) * 4)).toFixed(2)}s` : undefined;

  const secondsShown = Math.round(bufferCapacity / Math.max(10, fps));

  return (
    <div style={beat ? ({ '--beat': beat } as React.CSSProperties) : undefined}>
      <div className="bg-drape text-linen">
        <header className="mx-auto flex max-w-7xl items-center justify-between py-1.5 pr-2 pl-5 lg:px-8 lg:py-3">
          <div className="flex items-center gap-2.5">
            <BrandLogo size={30} />
            <span className="text-lg font-semibold tracking-tight">PulseSense</span>
          </div>
          <button type="button" className="btn lg:-mr-[18px]" onClick={() => setIsSettingsOpen(true)}>
            <SlidersHorizontal className="size-[1.125rem]" aria-hidden="true" />
            Settings
          </button>
        </header>

        <main className="mx-auto grid max-w-7xl gap-6 pb-8 lg:grid-cols-[7fr_5fr] lg:items-center lg:gap-14 lg:px-8 lg:pt-2 lg:pb-10">
          <CameraFeed
            ref={cameraRef}
            onFrame={handleFrame}
            onStatus={setCamera}
            showMesh={showMesh}
            showROIs={showROIs}
            roiMode={roiMode}
            showHUD={showHUD}
            evmEnabled={evmEnabled}
            isDemoMode={isDemoMode}
            currentBpm={latestResult?.bpm || 70}
            motionCompensated={latestResult?.motionCompensated}
            lightCompensated={latestResult?.lightCompensated}
          />

          <div className="px-5 lg:h-full lg:px-0">
            {hasReading && !(camera.problem && !running) ? (
              <Reading
                result={latestResult}
                bufferFill={bufferFill}
                bufferCapacity={bufferCapacity}
                camera={camera}
                isDemoMode={isDemoMode}
                onStart={startCamera}
                onStop={() => cameraRef.current?.stop()}
                onFlip={() => cameraRef.current?.flip()}
                onDemo={() => setIsDemoMode(true)}
                onStopDemo={() => setIsDemoMode(false)}
              />
            ) : (
              <div className="lg:flex lg:h-full lg:items-center">
                <Intro
                  camera={camera}
                  onStart={startCamera}
                  onFlip={() => cameraRef.current?.flip()}
                  onDemo={() => setIsDemoMode(true)}
                />
              </div>
            )}
          </div>
        </main>
      </div>

      <WaveformChart
        filteredPulse={latestResult?.filteredPulse || []}
        bufferCapacity={bufferCapacity}
        fps={fps}
        running={running}
      >
        <h2 id="pulse-title" className="text-lg">
          {running
            ? `The last ${secondsShown} seconds of ${isDemoMode ? 'the demo' : 'your'} pulse`
            : hasReading
              ? 'Where the last reading stopped'
              : 'Your pulse will be drawn here'}
        </h2>
        <p className="text-sm text-ink-soft">One dark line, one second</p>
      </WaveformChart>

      <div className="mx-auto grid max-w-7xl gap-x-14 gap-y-14 px-5 pt-12 pb-10 lg:grid-cols-[7fr_5fr] lg:px-8 lg:pt-16">
        <div className="grid content-start gap-14">
          <section aria-labelledby="rhythm-title">
            <h2 id="rhythm-title" className="text-xl">
              Where the number comes from
            </h2>
            <p className="mt-2 max-w-[60ch] text-ink-soft">
              The color of your skin carries many rhythms at once: breathing, flicker, small movements. This shows how
              strong each one is. The tallest peak is taken as your heart rate.
            </p>
            <div className="mt-6">
              <SpectrumChart
                frequencies={latestResult?.frequencies || []}
                psd={latestResult?.psd || []}
                peakBpm={bpm}
              />
            </div>
            <p className="mt-6">
              Reading your {SKIN_LABEL[roiMode]} with the {algorithm === 'Green' ? 'green-only' : algorithm} method,{' '}
              {bufferCapacity} frames at a time.{' '}
              <button type="button" className="link" onClick={() => setIsSettingsOpen(true)}>
                Change
              </button>
            </p>
          </section>

          <section aria-labelledby="tips-title">
            <h2 id="tips-title" className="text-xl">
              For a better reading
            </h2>
            <p className="mt-2 max-w-[60ch]">
              Sit still, facing a window or a lamp that lights both sides of your face evenly. Keep hair and
              hands off your {SKIN_LABEL[roiMode]}. Give it a few seconds to settle before you go by the
              number.
            </p>
          </section>
        </div>

        <section aria-labelledby="numbers-title">
          <h2 id="numbers-title" className="text-xl">
            Between the beats
          </h2>
          <p className="mt-2 mb-5 max-w-[46ch] text-ink-soft">
            The time from one beat to the next is never quite the same. These numbers say how much it varies, and how good
            the reading is.
          </p>
          <Numbers
            result={latestResult}
            bufferFill={bufferFill}
            bufferCapacity={bufferCapacity}
            fps={fps}
          />
        </section>

        <section
          aria-labelledby="save-title"
          className="flex flex-wrap items-end justify-between gap-x-14 gap-y-5 lg:col-span-2"
        >
          <div>
            <h2 id="save-title" className="text-xl">
              Keep this session
            </h2>
            <p className="mt-2 text-ink-soft">
              {recordCount > 0
                ? `${recordCount.toLocaleString('en-US')} samples recorded. They are gone when you close the page unless you save them.`
                : 'Samples collect here once a reading starts.'}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-3">
            <button type="button" className="btn btn-ink" onClick={handleExportCSV} disabled={recordCount === 0}>
              Save as CSV
            </button>
            <button type="button" className="btn btn-quiet" onClick={handleExportJSON} disabled={recordCount === 0}>
              Save as JSON
            </button>
            <button type="button" className="btn px-1 text-blood" onClick={() => setIsResetModalOpen(true)}>
              Start over
            </button>
          </div>
        </section>
      </div>

      <footer className="mx-auto max-w-7xl px-5 pb-[max(2rem,env(safe-area-inset-bottom))] text-sm text-ink-soft lg:px-8">
        <p className="border-t border-paper-line pt-5">
          PulseSense v2.0 reads heart rate from video, a technique called remote photoplethysmography (rPPG). All of
          the measuring happens in your browser. It is an experiment, not a medical device.
        </p>
      </footer>

      <SettingsDialog
        isOpen={isSettingsOpen}
        onClose={() => setIsSettingsOpen(false)}
        algorithm={algorithm}
        onAlgorithmChange={handleAlgorithmChange}
        roiMode={roiMode}
        onRoiModeChange={setRoiMode}
        bufferCapacity={bufferCapacity}
        onBufferSizeChange={handleBufferSizeChange}
        showMesh={showMesh}
        onToggleMesh={() => setShowMesh(!showMesh)}
        showROIs={showROIs}
        onToggleROIs={() => setShowROIs(!showROIs)}
        showHUD={showHUD}
        onToggleHUD={() => setShowHUD(!showHUD)}
        evmEnabled={evmEnabled}
        onToggleEVM={() => setEvmEnabled(!evmEnabled)}
        isDemoMode={isDemoMode}
        onToggleDemoMode={() => setIsDemoMode(!isDemoMode)}
      />

      <ResetDialog
        isOpen={isResetModalOpen}
        onClose={() => setIsResetModalOpen(false)}
        onConfirm={handleReset}
        recordCount={recordCount}
      />
    </div>
  );
};

export default App;
