/** Longest wait for a callback before going by the clock instead. */
const CALLBACK_SILENCE_MS = 500;

export interface VideoFrameWatcher {
  /** True once for every picture the camera delivers, however often the screen asks. */
  isNew: (now: number) => boolean;
  stop: () => void;
}

/**
 * Tells a new camera picture from a repeat of the last one. The page redraws as fast as the screen
 * refreshes, which is often two or four times for each picture.
 *
 * Browsers that announce each video frame are taken at their word, because in some of them the
 * clock of a live camera runs on between pictures. The clock is what's left for the others.
 */
export function watchVideoFrames(video: HTMLVideoElement): VideoFrameWatcher {
  let waiting = false;
  let lastCallbackAt: number | null = null;
  let lastTime = -1;
  let handle = 0;

  const canAnnounce = typeof video.requestVideoFrameCallback === 'function';
  const announce = (now: number) => {
    waiting = true;
    lastCallbackAt = now;
    handle = video.requestVideoFrameCallback(announce);
  };
  if (canAnnounce) handle = video.requestVideoFrameCallback(announce);

  return {
    isNew: (now) => {
      // The first callback gets the same time to arrive as any other
      lastCallbackAt ??= canAnnounce ? now : -Infinity;
      const timeMoved = video.currentTime !== lastTime;
      lastTime = video.currentTime;
      const isNew = now - lastCallbackAt < CALLBACK_SILENCE_MS ? waiting : timeMoved;
      waiting = false;
      return isNew;
    },
    stop: () => {
      if (canAnnounce) video.cancelVideoFrameCallback(handle);
    },
  };
}
