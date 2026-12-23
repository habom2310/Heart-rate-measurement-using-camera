import React, { useCallback, useEffect, useImperativeHandle, useRef, useState } from 'react';
import { Maximize2, X } from 'lucide-react';
import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';
import type { RGBFrame, ROIMode } from '../types/rppg';
import { FACE } from '../utils/face';
import { themeColor } from '../utils/theme';
import { FaceFigure } from './FaceFigure';

export interface CameraProblem {
  kind: 'insecure' | 'denied' | 'failed';
  detail?: string;
}

/** What the rest of the page needs to know to say, in words, what is going on. */
export interface CameraStatus {
  live: boolean;
  connecting: boolean;
  faceSeen: boolean;
  tracker: 'loading' | 'ready' | 'failed';
  facing: 'user' | 'environment';
  problem: CameraProblem | null;
}

export interface CameraHandle {
  start: () => void;
  stop: () => void;
  flip: () => void;
  scrollIntoView: () => void;
}

interface CameraFeedProps {
  ref?: React.Ref<CameraHandle>;
  onFrame: (frame: RGBFrame) => void;
  onStatus: (status: CameraStatus) => void;
  showMesh: boolean;
  showROIs: boolean;
  roiMode?: ROIMode;
  showHUD: boolean;
  evmEnabled: boolean;
  isDemoMode: boolean;
  currentBpm: number;
  motionCompensated?: boolean;
  lightCompensated?: boolean;
}

// MediaPipe 468 landmark subsets (Anatomically calibrated for rPPG)
// Stable rigid nasal anchors for inter-frame velocity estimation
const ANCHOR_INDICES = [1, 4, 168, 197];
// Symmetrical Mid-Forehead (balanced across facial midline, avoiding hair & eyebrows)
const FOREHEAD_INDICES = [67, 109, 10, 338, 297, 299, 296, 336, 9, 107, 66, 69];
// Right Malar Cheek (subject's right, viewer's left in mirror mode)
const RIGHT_CHEEK_INDICES = [117, 118, 119, 100, 101, 50, 205, 36, 123];
// Left Malar Cheek (subject's left, viewer's right in mirror mode)
const LEFT_CHEEK_INDICES = [346, 347, 348, 329, 330, 280, 425, 266, 352];
const JAWLINE_INDICES = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];

// 2D Monotone Chain convex hull to ensure ROI polygons never self-intersect or twist
function getConvexHull(points: { x: number; y: number }[]): { x: number; y: number }[] {
  if (points.length <= 3) return points;
  const sorted = points.slice().sort((a, b) => (a.x !== b.x ? a.x - b.x : a.y - b.y));

  const cross = (o: { x: number; y: number }, a: { x: number; y: number }, b: { x: number; y: number }) =>
    (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);

  const lower: { x: number; y: number }[] = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) {
      lower.pop();
    }
    lower.push(p);
  }

  const upper: { x: number; y: number }[] = [];
  for (let i = sorted.length - 1; i >= 0; i--) {
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) {
      upper.pop();
    }
    upper.push(p);
  }

  upper.pop();
  lower.pop();
  return lower.concat(upper);
}

type Point = { x: number; y: number };

/** Pale line over a dark one, so it reads on any skin and any background. */
function strokeOutline(ctx: CanvasRenderingContext2D, shape: Path2D, scale: number, dash: number[] = []) {
  ctx.save();
  ctx.lineJoin = 'round';
  ctx.lineCap = 'round';
  ctx.setLineDash(dash.map((d) => d * scale));
  ctx.strokeStyle = 'rgba(3, 32, 25, 0.6)';
  ctx.lineWidth = 5 * scale;
  ctx.stroke(shape);
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = 2 * scale;
  ctx.stroke(shape);
  ctx.restore();
}

function polygon(points: readonly Point[]): Path2D {
  const path = new Path2D();
  points.forEach((pt, i) => (i === 0 ? path.moveTo(pt.x, pt.y) : path.lineTo(pt.x, pt.y)));
  path.closePath();
  return path;
}

/** The page's own face again, with its skin filled in the color being measured. */
function drawDemoFace(ctx: CanvasRenderingContext2D, width: number, height: number, skin: string) {
  ctx.fillStyle = themeColor('drape-deep');
  ctx.fillRect(0, 0, width, height);
  ctx.fillStyle = themeColor('drape');
  ctx.fill(new Path2D(FACE.shoulders));
  ctx.fill(new Path2D(FACE.hairBack));
  ctx.fillStyle = skin;
  ctx.fill(new Path2D(FACE.ears));
  ctx.fill(new Path2D(FACE.head));
  ctx.fillStyle = themeColor('drape');
  ctx.fill(new Path2D(FACE.hair));
  ctx.strokeStyle = themeColor('drape-deep');
  ctx.lineWidth = 4;
  ctx.lineCap = 'round';
  FACE.features.forEach((d) => ctx.stroke(new Path2D(d)));
}

/** How long a face stays "seen" after the last frame it was found in. */
const FACE_HOLD_MS = 500;

export const CameraFeed: React.FC<CameraFeedProps> = ({
  ref,
  onFrame,
  onStatus,
  showMesh,
  showROIs,
  roiMode = 'cheeks',
  showHUD,
  evmEnabled,
  isDemoMode,
  currentBpm,
  motionCompensated = false,
  lightCompensated = false,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);

  const landmarkerRef = useRef<FaceLandmarker | null>(null);
  const animationFrameId = useRef<number | null>(null);
  const lastVideoTime = useRef<number>(-1);

  // Adaptive landmark stabilization and motion estimation
  const smoothedLandmarksRef = useRef<{ x: number; y: number }[] | null>(null);
  const lastAnchorPointsRef = useRef<{ x: number; y: number }[] | null>(null);
  const currentMotionVelocityRef = useRef<number>(0);
  const lastSampledLuminanceRef = useRef<number>(0);
  const lastSampledRGBRef = useRef<{ r: number; g: number; b: number } | null>(null);

  const [streamActive, setStreamActive] = useState<boolean>(false);
  const [isConnecting, setIsConnecting] = useState<boolean>(false);
  const [cameraFacing, setCameraFacing] = useState<'user' | 'environment'>('user');
  const [videoAspect, setVideoAspect] = useState<number>(4 / 3);
  const [cameraError, setCameraError] = useState<CameraProblem | null>(null);
  const [tracker, setTracker] = useState<CameraStatus['tracker']>('loading');
  const [faceDetected, setFaceDetected] = useState<boolean>(false);
  const faceDetectedRef = useRef<boolean>(false);
  const lastFaceAtRef = useRef<number>(-Infinity);
  const currentMeanRGBRef = useRef<{ r: number; g: number; b: number }>({
    r: 0,
    g: 0,
    b: 0,
  });

  const isSecureContext = typeof window !== 'undefined' ? window.isSecureContext : false;
  const hasMediaDevices = typeof navigator !== 'undefined' && !!navigator.mediaDevices?.getUserMedia;

  // Eulerian magnification temporal phase accumulator
  const evmPhaseRef = useRef<number>(0);

  // Picture-in-Picture (PiP) corner docking on scroll
  const anchorRef = useRef<HTMLDivElement | null>(null);
  const [isScrolledPast, setIsScrolledPast] = useState<boolean>(false);
  const [pipDismissed, setPipDismissed] = useState<boolean>(false);

  useEffect(() => {
    const anchor = anchorRef.current;
    if (!anchor || typeof IntersectionObserver === 'undefined') return;

    // 20 granular evaluation thresholds (every 5%) to accurately detect the 80% scroll mark
    const thresholds: number[] = [];
    for (let i = 0; i <= 20; i++) {
      thresholds.push(i / 20);
    }

    const observer = new IntersectionObserver(
      ([entry]) => {
        const isPastTop = entry.boundingClientRect.top < 0;
        const ratio = entry.intersectionRatio;

        // Proactive early docking: dock when ~80% of camera has scrolled out of view (ratio <= 0.20),
        // rather than waiting until 100% gone. Hysteresis undocks when ratio >= 0.28 or back at top.
        if (isPastTop && ratio <= 0.20) {
          setIsScrolledPast(true);
        } else if (!isPastTop || ratio >= 0.28) {
          setIsScrolledPast(false);
          setPipDismissed(false);
        }
      },
      {
        threshold: thresholds,
      }
    );

    observer.observe(anchor);
    return () => observer.disconnect();
  }, []);

  const handleScrollToCamera = useCallback(() => {
    anchorRef.current?.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }, []);

  const shouldDock = isScrolledPast && (streamActive || isDemoMode) && !pipDismissed;

  // Initialize MediaPipe FaceLandmarker
  useEffect(() => {
    let isMounted = true;
    async function initFaceLandmarker() {
      try {
        setTracker('loading');
        const filesetResolver = await FilesetResolver.forVisionTasks(
          'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm'
        );
        let landmarker: FaceLandmarker;
        try {
          landmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
            baseOptions: {
              modelAssetPath:
                'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
              delegate: 'GPU',
            },
            runningMode: 'VIDEO',
            numFaces: 1,
            outputFaceBlendshapes: false,
            outputFacialTransformationMatrixes: false,
          });
        } catch (gpuErr) {
          console.warn('MediaPipe GPU initialization failed, attempting CPU fallback:', gpuErr);
          landmarker = await FaceLandmarker.createFromOptions(filesetResolver, {
            baseOptions: {
              modelAssetPath:
                'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
              delegate: 'CPU',
            },
            runningMode: 'VIDEO',
            numFaces: 1,
            outputFaceBlendshapes: false,
            outputFacialTransformationMatrixes: false,
          });
        }

        if (isMounted) {
          landmarkerRef.current = landmarker;
          setTracker('ready');
        }
      } catch (err) {
        console.warn('MediaPipe FaceLandmarker failed to load from remote CDN, using fallback tracking:', err);
        if (isMounted) {
          setTracker('failed');
        }
      }
    }

    initFaceLandmarker();

    return () => {
      isMounted = false;
      if (landmarkerRef.current) {
        landmarkerRef.current.close();
        landmarkerRef.current = null;
      }
    };
  }, []);

  // Stop camera helper
  const stopCamera = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    setStreamActive(false);
    setIsConnecting(false);
  }, []);

  // Start Camera with explicit user action
  const startCamera = useCallback(async (facing: 'user' | 'environment' = cameraFacing) => {
    if (!hasMediaDevices || !isSecureContext) {
      setCameraError({ kind: 'insecure' });
      return;
    }

    setIsConnecting(true);
    setCameraError(null);

    // Stop existing stream if any
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    try {
      let stream: MediaStream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: facing,
            width: { ideal: 640 },
          },
          audio: false,
        });
      } catch (initialErr) {
        console.warn('Initial getUserMedia with facingMode failed, falling back to basic video constraint:', initialErr);
        stream = await navigator.mediaDevices.getUserMedia({
          video: true,
          audio: false,
        });
      }

      streamRef.current = stream;

      if (videoRef.current) {
        const video = videoRef.current;
        video.srcObject = stream;
        video.setAttribute('playsinline', 'true');
        video.setAttribute('webkit-playsinline', 'true');
        video.muted = true;

        await video.play();
        setCameraError(null);
        setStreamActive(true);
        setIsConnecting(false);
      }
    } catch (err: unknown) {
      console.error('Camera access failed:', err);
      setIsConnecting(false);
      setStreamActive(false);
      const message = err instanceof Error ? err.message : 'Unable to access camera';
      setCameraError(
        message.includes('Permission') || message.includes('denied')
          ? { kind: 'denied' }
          : { kind: 'failed', detail: message }
      );
    }
  }, [cameraFacing, hasMediaDevices, isSecureContext]);

  // Flip between front and rear cameras
  const toggleFacingMode = useCallback(() => {
    const nextFacing = cameraFacing === 'user' ? 'environment' : 'user';
    setCameraFacing(nextFacing);
    if (streamActive) {
      startCamera(nextFacing);
    }
  }, [cameraFacing, startCamera, streamActive]);

  // Clean up tracks when demo mode is enabled
  useEffect(() => {
    if (isDemoMode) {
      stopCamera();
    }
  }, [isDemoMode, stopCamera]);

  // Clean up camera stream only when component truly unmounts
  useEffect(() => {
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
        streamRef.current = null;
      }
    };
  }, []);

  useImperativeHandle(
    ref,
    () => ({
      start: () => void startCamera(),
      stop: stopCamera,
      flip: toggleFacingMode,
      scrollIntoView: handleScrollToCamera,
    }),
    [startCamera, stopCamera, toggleFacingMode, handleScrollToCamera]
  );

  // Tell the page what the camera is doing
  useEffect(() => {
    onStatus({
      live: streamActive,
      connecting: isConnecting,
      faceSeen: faceDetected,
      tracker,
      facing: cameraFacing,
      problem: !hasMediaDevices || !isSecureContext ? { kind: 'insecure' } : cameraError,
    });
  }, [
    onStatus,
    streamActive,
    isConnecting,
    faceDetected,
    tracker,
    cameraFacing,
    cameraError,
    hasMediaDevices,
    isSecureContext,
  ]);

  // Main Render and RGB Extraction Loop
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return;

    if (!offscreenCanvasRef.current) {
      offscreenCanvasRef.current = document.createElement('canvas');
      offscreenCanvasRef.current.width = 640;
      offscreenCanvasRef.current.height = 480;
    }
    const offCanvas = offscreenCanvasRef.current;
    const offCtx = offCanvas.getContext('2d', { willReadFrequently: true });

    const processFrame = () => {
      const now = performance.now();

      if (isDemoMode) {
        // Ensure Demo Mode stays at canonical 4:3 640x480 resolution
        if (canvas.width !== 640 || canvas.height !== 480) {
          canvas.width = 640;
          canvas.height = 480;
          if (offscreenCanvasRef.current) {
            offscreenCanvasRef.current.width = 640;
            offscreenCanvasRef.current.height = 480;
          }
          setVideoAspect(4 / 3);
        }

        const width = canvas.width;
        const height = canvas.height;

        // --- SYNTHETIC DEMO SIMULATION ---
        if (!faceDetectedRef.current) {
          faceDetectedRef.current = true;
          setFaceDetected(true);
        }
        // Simulated heart rate at ~72 BPM (1.2 Hz) + subtle 0.25 Hz respiration modulation
        const heartFreq = 1.2;
        const heartPhase = (now / 1000.0) * heartFreq * 2.0 * Math.PI;
        const pulseMod = Math.sin(heartPhase) * 2.8 + Math.sin(heartPhase * 2.0) * 0.9;

        // Base skin color
        const baseR = 195.0 + Math.sin(now * 0.0008) * 1.5;
        const baseG = 142.0 + pulseMod; // Hemoglobin modulates Green strongly
        const baseB = 120.0 - pulseMod * 0.4;

        currentMeanRGBRef.current = {
          r: Math.round(baseR),
          g: Math.round(baseG),
          b: Math.round(baseB),
        };

        onFrame({
          r: baseR,
          g: baseG,
          b: baseB,
          timestamp: now,
        });

        // Draw the demo face, flushing harder if the exaggerated blush is on
        const ampFactor = evmEnabled ? 8.0 : 1.0;
        const evmR = Math.min(255, Math.max(0, baseR + (evmEnabled ? pulseMod * ampFactor : 0)));
        const evmG = Math.min(255, Math.max(0, baseG - (evmEnabled ? pulseMod * ampFactor * 0.5 : 0)));
        const evmB = Math.min(255, Math.max(0, baseB - (evmEnabled ? pulseMod * ampFactor * 0.5 : 0)));

        drawDemoFace(
          ctx,
          width,
          height,
          `rgb(${Math.round(evmR)}, ${Math.round(evmG)}, ${Math.round(evmB)})`
        );

        if (showMesh) strokeOutline(ctx, new Path2D(FACE.head), 1, [2, 9]);
        if (showROIs) {
          const patches = [
            ...(roiMode === 'cheeks' ? [] : [FACE.forehead]),
            ...(roiMode === 'forehead' ? [] : FACE.cheeks),
          ];
          patches.forEach((d) => strokeOutline(ctx, new Path2D(d), 1));
        }

        animationFrameId.current = requestAnimationFrame(processFrame);
        return;
      }

      // --- LIVE WEBCAM PROCESSING ---
      const video = videoRef.current;
      if (!video || video.readyState < 2) {
        animationFrameId.current = requestAnimationFrame(processFrame);
        return;
      }

      // Synchronize canvas resolution with incoming video feed to eliminate aspect ratio squashing/stretching
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      if (vw > 0 && vh > 0 && (canvas.width !== vw || canvas.height !== vh)) {
        canvas.width = vw;
        canvas.height = vh;
        if (offscreenCanvasRef.current) {
          offscreenCanvasRef.current.width = vw;
          offscreenCanvasRef.current.height = vh;
        }
        const aspect = vw / vh;
        setVideoAspect((prev) => (Math.abs(prev - aspect) > 0.01 ? aspect : prev));
      }

      const width = canvas.width;
      const height = canvas.height;

      // Draw video frame to canvas
      ctx.save();
      if (cameraFacing === 'user') {
        // Mirrored only for front-facing selfie camera
        ctx.translate(width, 0);
        ctx.scale(-1, 1);
        ctx.drawImage(video, 0, 0, width, height);
      } else {
        // Natural non-mirrored orientation for rear/environment camera
        ctx.drawImage(video, 0, 0, width, height);
      }
      ctx.restore();

      let detected = false;
      let landmarks: { x: number; y: number }[] | null = null;

      if (landmarkerRef.current && video.currentTime !== lastVideoTime.current) {
        lastVideoTime.current = video.currentTime;
        try {
          const results = landmarkerRef.current.detectForVideo(video, now);
          if (results.faceLandmarks && results.faceLandmarks.length > 0) {
            detected = true;
            // Map normalized coordinates [0, 1] to canvas coordinates matching mirror state
            const rawLandmarks = results.faceLandmarks[0].map((pt) => ({
              x: cameraFacing === 'user' ? (1.0 - pt.x) * width : pt.x * width,
              y: pt.y * height,
            }));

            // 1. Calculate physical head motion velocity from stable rigid nasal anchors
            let anchorDisp = 0;
            if (lastAnchorPointsRef.current && rawLandmarks.length > 200) {
              let dispSum = 0;
              for (let k = 0; k < ANCHOR_INDICES.length; k++) {
                const idx = ANCHOR_INDICES[k];
                const prev = lastAnchorPointsRef.current[k];
                const curr = rawLandmarks[idx];
                const dx = curr.x - prev.x;
                const dy = curr.y - prev.y;
                dispSum += Math.sqrt(dx * dx + dy * dy);
              }
              anchorDisp = dispSum / ANCHOR_INDICES.length;
            }
            lastAnchorPointsRef.current = ANCHOR_INDICES.map((idx) => ({
              x: rawLandmarks[idx].x,
              y: rawLandmarks[idx].y,
            }));
            currentMotionVelocityRef.current = anchorDisp;

            // 2. Adaptive Landmark Stabilization (One-Euro / Dynamic EMA)
            // Locks the ROI boundary stationary when subject has micro-tremor/jitter (< 1.2 px),
            // while tracking smoothly with zero lag when the user turns or moves (> 5 px).
            if (
              !smoothedLandmarksRef.current ||
              smoothedLandmarksRef.current.length !== rawLandmarks.length
            ) {
              smoothedLandmarksRef.current = rawLandmarks.map((pt) => ({ x: pt.x, y: pt.y }));
            } else {
              const beta =
                anchorDisp < 1.2
                  ? 0.15
                  : anchorDisp > 5.5
                  ? 0.90
                  : 0.15 + (anchorDisp - 1.2) * 0.17;
              for (let i = 0; i < rawLandmarks.length; i++) {
                smoothedLandmarksRef.current[i].x =
                  (1.0 - beta) * smoothedLandmarksRef.current[i].x + beta * rawLandmarks[i].x;
                smoothedLandmarksRef.current[i].y =
                  (1.0 - beta) * smoothedLandmarksRef.current[i].y + beta * rawLandmarks[i].y;
              }
            }

            landmarks = smoothedLandmarksRef.current;
          }
        } catch {
          // Detection frame drop fallback
        }
      }

      // The tracker only runs on new video frames, so hold the last face for a moment
      // rather than letting the outline and the wording flicker in between
      if (detected) lastFaceAtRef.current = now;
      const faceHeld = now - lastFaceAtRef.current < FACE_HOLD_MS;
      if (faceDetectedRef.current !== faceHeld) {
        faceDetectedRef.current = faceHeld;
        setFaceDetected(faceHeld);
      }

      // Extract ROIs
      let foreheadPts: { x: number; y: number }[] = [];
      let leftCheekPts: { x: number; y: number }[] = [];
      let rightCheekPts: { x: number; y: number }[] = [];

      if (landmarks && landmarks.length > 400) {
        foreheadPts = getConvexHull(FOREHEAD_INDICES.map((idx) => landmarks![idx]));
        leftCheekPts = getConvexHull(LEFT_CHEEK_INDICES.map((idx) => landmarks![idx]));
        rightCheekPts = getConvexHull(RIGHT_CHEEK_INDICES.map((idx) => landmarks![idx]));
      } else {
        // Fallback default center-face ROI if face landmarker is still loading
        const cx = width / 2;
        const cy = height / 2;
        foreheadPts = [
          { x: cx - 45, y: cy - 70 },
          { x: cx + 45, y: cy - 70 },
          { x: cx + 40, y: cy - 40 },
          { x: cx - 40, y: cy - 40 },
        ];
        leftCheekPts = [
          { x: cx - 65, y: cy },
          { x: cx - 25, y: cy },
          { x: cx - 30, y: cy + 40 },
          { x: cx - 65, y: cy + 40 },
        ];
        rightCheekPts = [
          { x: cx + 25, y: cy },
          { x: cx + 65, y: cy },
          { x: cx + 65, y: cy + 40 },
          { x: cx + 30, y: cy + 40 },
        ];
      }

      // Determine active sampling ROIs based on roiMode (default: 'cheeks')
      const activeROIs =
        roiMode === 'forehead'
          ? [foreheadPts]
          : roiMode === 'all'
          ? [foreheadPts, leftCheekPts, rightCheekPts]
          : [leftCheekPts, rightCheekPts];

      // Compute Spatial Mean RGB from active ROIs
      if (offCtx) {
        let totalR = 0;
        let totalG = 0;
        let totalB = 0;
        let totalCount = 0;

        activeROIs.forEach((poly) => {
          if (poly.length < 3) return;

          let minX = width;
          let maxX = 0;
          let minY = height;
          let maxY = 0;
          poly.forEach((pt) => {
            if (pt.x < minX) minX = pt.x;
            if (pt.x > maxX) maxX = pt.x;
            if (pt.y < minY) minY = pt.y;
            if (pt.y > maxY) maxY = pt.y;
          });

          const bx = Math.max(0, Math.floor(minX));
          const by = Math.max(0, Math.floor(minY));
          const bw = Math.min(width - bx, Math.ceil(maxX - minX));
          const bh = Math.min(height - by, Math.ceil(maxY - minY));

          if (bw > 2 && bh > 2) {
            try {
              const imgData = ctx.getImageData(bx, by, bw, bh);
              const data = imgData.data;
              for (let i = 0; i < data.length; i += 4) {
                const r = data[i];
                const g = data[i + 1];
                const b = data[i + 2];
                // Luminance outlier rejection
                const lum = 0.299 * r + 0.587 * g + 0.114 * b;
                // Biological skin vs. hair/beard/shadow discriminator:
                // Rejects dark hair, beard stubble (lum < 35 or r ~= g ~= b) and specular highlights (lum > 240)
                const isSkin = lum > 35 && lum < 240 && r > b && (r >= g || Math.abs(r - g) < 20);
                if (isSkin) {
                  totalR += r;
                  totalG += g;
                  totalB += b;
                  totalCount++;
                }
              }
            } catch {
              // Canvas tainted or bounds error guard
            }
          }
        });

        if (totalCount > 10) {
          let meanR = totalR / totalCount;
          let meanG = totalG / totalCount;
          let meanB = totalB / totalCount;

          // Illumination Step Guard: check for abrupt (> 18%) luminance transient across adjacent frames
          // (e.g. camera auto-exposure re-calibration, phone screen brightness change, lamp flickers)
          const currentLum = 0.299 * meanR + 0.587 * meanG + 0.114 * meanB;
          if (lastSampledLuminanceRef.current > 10 && lastSampledRGBRef.current) {
            const lumRatio =
              Math.abs(currentLum - lastSampledLuminanceRef.current) / lastSampledLuminanceRef.current;
            if (lumRatio > 0.18) {
              // Soften sudden flash so the bandpass filter does not experience an impulse spike
              meanR = 0.65 * lastSampledRGBRef.current.r + 0.35 * meanR;
              meanG = 0.65 * lastSampledRGBRef.current.g + 0.35 * meanG;
              meanB = 0.65 * lastSampledRGBRef.current.b + 0.35 * meanB;
            }
          }
          lastSampledLuminanceRef.current = currentLum;
          lastSampledRGBRef.current = { r: meanR, g: meanG, b: meanB };

          currentMeanRGBRef.current = {
            r: Math.round(meanR),
            g: Math.round(meanG),
            b: Math.round(meanB),
          };

          onFrame({
            r: meanR,
            g: meanG,
            b: meanB,
            timestamp: now,
            motionVelocity: currentMotionVelocityRef.current,
          });

          // Eulerian Video Magnification (EVM) pulse highlight overlay
          if (evmEnabled) {
            evmPhaseRef.current += (currentBpm > 40 ? currentBpm : 70) * 0.003;
            const evmPulse = Math.sin(evmPhaseRef.current);
            ctx.save();
            ctx.fillStyle = `rgba(214, 44, 44, ${Math.max(0, evmPulse * 0.35).toFixed(2)})`;
            activeROIs.forEach((poly) => {
              if (poly.length >= 3) {
                ctx.beginPath();
                ctx.moveTo(poly[0].x, poly[0].y);
                for (let i = 1; i < poly.length; i++) ctx.lineTo(poly[i].x, poly[i].y);
                ctx.closePath();
                ctx.fill();
              }
            });
            ctx.restore();
          }
        }
      }

      // Everything below is drawn over the picture after it has been sampled
      const scale = Math.max(1, width / 640);
      const seen = landmarks ?? (faceHeld ? smoothedLandmarksRef.current : null);

      if (showROIs) {
        const drawnROIs =
          seen && seen.length > 400
            ? [
                ...(roiMode === 'cheeks' ? [] : [FOREHEAD_INDICES]),
                ...(roiMode === 'forehead' ? [] : [LEFT_CHEEK_INDICES, RIGHT_CHEEK_INDICES]),
              ].map((indices) => getConvexHull(indices.map((idx) => seen[idx])))
            : activeROIs;
        drawnROIs.forEach((poly) => strokeOutline(ctx, polygon(poly), scale));
      }

      if (showMesh && seen && seen.length > 400) {
        strokeOutline(ctx, polygon(JAWLINE_INDICES.map((idx) => seen[idx])), scale, [2, 9]);
      }

      // Oval to line up with while no face has been found
      if (!faceHeld && streamActive) {
        const oval = new Path2D();
        oval.ellipse(
          width / 2,
          height / 2 - 10,
          Math.min(width, height) * 0.28,
          Math.min(width, height) * 0.38,
          0,
          0,
          Math.PI * 2
        );
        strokeOutline(ctx, oval, scale, [10, 10]);
      }

      animationFrameId.current = requestAnimationFrame(processFrame);
    };

    animationFrameId.current = requestAnimationFrame(processFrame);

    return () => {
      if (animationFrameId.current) {
        cancelAnimationFrame(animationFrameId.current);
      }
    };
  }, [
    isDemoMode,
    onFrame,
    showMesh,
    showROIs,
    roiMode,
    showHUD,
    evmEnabled,
    currentBpm,
    cameraFacing,
    streamActive,
  ]);

  const running = streamActive || isDemoMode;
  const portrait = videoAspect < 1;

  return (
    <div
      ref={anchorRef}
      className={`relative mx-auto max-h-[52svh] w-full lg:max-h-[min(34rem,64svh)] ${portrait ? 'lg:max-w-[26rem]' : ''}`}
      style={{ aspectRatio: videoAspect }}
    >
      {/* Holds the camera's place while it is docked in the corner */}
      {shouldDock && (
        <div className="grid h-full w-full place-items-center bg-drape-deep lg:rounded-frame">
          <p className="text-linen-soft">The camera is in the corner while you read on.</p>
        </div>
      )}

      <div
        onClick={shouldDock ? handleScrollToCamera : undefined}
        className={
          shouldDock
            ? 'docked fixed right-4 bottom-4 z-40 w-36 cursor-pointer overflow-hidden rounded-frame bg-drape-deep text-linen shadow-[0_8px_28px_rgb(6_40_32/0.35)] sm:w-56'
            : 'relative h-full w-full overflow-hidden bg-drape-deep lg:rounded-frame'
        }
        style={shouldDock ? { aspectRatio: videoAspect, maxHeight: '15rem' } : undefined}
      >
        {/* Offscreen HTML5 Video element (cannot be display:none for iOS Safari WebKit decoder) */}
        <video
          ref={videoRef}
          autoPlay
          playsInline
          muted
          style={{
            position: 'absolute',
            top: 0,
            left: 0,
            width: '1px',
            height: '1px',
            opacity: 0,
            pointerEvents: 'none',
            zIndex: -1,
          }}
        />

        <canvas
          ref={canvasRef}
          width={portrait ? 480 : 640}
          height={portrait ? 640 : 480}
          role="img"
          aria-label={isDemoMode ? 'Drawn demo face' : 'Your camera picture'}
          className={`block h-full w-full object-cover ${running ? '' : 'invisible'}`}
        />

        {!running && (
          <div className="absolute inset-0">
            <FaceFigure roiMode={roiMode} />
          </div>
        )}

        {shouldDock && (
          <div className="absolute inset-x-0 top-0 flex justify-between">
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                handleScrollToCamera();
              }}
              className="icon-btn"
              aria-label="Go back to the camera"
            >
              <span className="grid size-7 place-items-center rounded-full bg-drape-deep/85">
                <Maximize2 className="size-3.5" aria-hidden="true" />
              </span>
            </button>
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                setPipDismissed(true);
              }}
              className="icon-btn"
              aria-label="Hide the corner camera"
            >
              <span className="grid size-7 place-items-center rounded-full bg-drape-deep/85">
                <X className="size-4" aria-hidden="true" />
              </span>
            </button>
          </div>
        )}

        {showHUD && running && !shouldDock && (
          <SkinReadout
            colorRef={currentMeanRGBRef}
            notes={[
              evmEnabled && 'blush exaggerated',
              motionCompensated && 'held steady',
              lightCompensated && !motionCompensated && 'corrected for light',
            ].filter((note): note is string => Boolean(note))}
          />
        )}
      </div>
    </div>
  );
};

/** The average skin color being read right now, as a swatch and as numbers. */
const SkinReadout: React.FC<{
  colorRef: React.RefObject<{ r: number; g: number; b: number }>;
  notes: string[];
}> = ({ colorRef, notes }) => {
  const [color, setColor] = useState({ r: 0, g: 0, b: 0 });

  // Five times a second is as fast as anyone can read it
  useEffect(() => {
    const id = window.setInterval(() => setColor(colorRef.current), 200);
    return () => window.clearInterval(id);
  }, [colorRef]);

  return (
    <div className="absolute bottom-3 left-3 flex max-w-[calc(100%-1.5rem)] items-center gap-2 rounded-control bg-drape-deep/88 p-1.5 pr-2.5 text-sm text-linen">
      <span
        className="size-5 shrink-0 rounded-[3px]"
        style={{ background: `rgb(${color.r} ${color.g} ${color.b})` }}
      />
      <span>
        <span className="whitespace-nowrap">
          R {color.r} G {color.g} B {color.b}
        </span>
        {notes.length > 0 && <span className="text-linen-soft">, {notes.join(', ')}</span>}
      </span>
    </div>
  );
};
