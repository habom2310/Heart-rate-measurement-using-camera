// Checks how camera pictures become samples, and samples a heart rate, on the page's own source files
import assert from 'node:assert';
import { createServer } from 'vite';

console.log('--- Verifying sampling and gaps ---');

const server = await createServer({
  logLevel: 'error',
  appType: 'custom',
  server: { middlewareMode: true, hmr: false, ws: false, watch: null },
  optimizeDeps: { noDiscovery: true },
});

try {
  const { watchVideoFrames } = await server.ssrLoadModule('/src/utils/videoFrames.ts');

  // Test 1: one sample for each camera picture, whatever the screen and the browser do
  const countNew = ({ hz, cameraFps, announces, runningClock }) => {
    const seconds = 10;
    let callback = null;
    let picture = 0;
    const video = { currentTime: 0 };
    if (announces !== 'no') {
      video.requestVideoFrameCallback = (cb) => {
        if (announces === 'yes') callback = cb;
        return 1;
      };
      video.cancelVideoFrameCallback = () => {
        callback = null;
      };
    }

    const watcher = watchVideoFrames(video);
    let seen = 0;
    for (let i = 1; i <= hz * seconds; i++) {
      const now = (i * 1000) / hz;
      const latest = Math.floor((now / 1000) * cameraFps + 1e-6);
      if (runningClock) video.currentTime = now / 1000;
      if (latest !== picture) {
        picture = latest;
        if (!runningClock) video.currentTime = picture / cameraFps;
        const announce = callback;
        callback = null;
        announce?.(now, {});
      }
      if (watcher.isNew(now)) seen++;
    }
    watcher.stop();
    return { seen, pictures: picture };
  };

  for (const hz of [30, 60, 90, 120, 144]) {
    for (const [how, browser] of Object.entries({
      'announces frames': { announces: 'yes', runningClock: false },
      'announces frames, clock runs on': { announces: 'yes', runningClock: true },
      'clock only': { announces: 'no', runningClock: false },
      'announcements never come': { announces: 'never', runningClock: false },
    })) {
      const { seen, pictures } = countNew({ hz, cameraFps: 30, ...browser });
      // Where announcements never come, half a second goes by before the clock takes over
      const lateStart = browser.announces === 'never' ? 15 : 0;
      assert(
        seen <= pictures + 1 && seen >= pictures - lateStart - 1,
        `${hz} Hz, ${how}: ${seen} samples for ${pictures} pictures`
      );
    }
  }
  console.log('✓ One sample for each camera picture at 30, 60, 90, 120 and 144 Hz.');

  // Test 2: the worker keeps the rate right across a short gap and starts over after a long one
  let latest = null;
  globalThis.self = {
    postMessage: (message) => {
      latest = message.data;
    },
  };
  await server.ssrLoadModule('/src/workers/rppgWorker.ts');
  const { LONGEST_GAP_MS } = await server.ssrLoadModule('/src/workers/dsp.ts');

  const target = 78;
  const feed = (from, to) => {
    for (let i = Math.round(from * 30); i < Math.round(to * 30); i++) {
      const pulse = Math.sin(2 * Math.PI * (target / 60) * (i / 30));
      globalThis.self.onmessage({
        data: {
          type: 'FRAME',
          data: { r: 190 + 0.3 * pulse, g: 138 + 1.2 * pulse, b: 116 + 0.5 * pulse, timestamp: (i * 1000) / 30 },
        },
      });
    }
  };

  feed(0, 6);
  assert(Math.abs(latest.bpm - target) < 1, `Steady: expected ${target}, got ${latest.bpm}`);

  const shortGap = (LONGEST_GAP_MS * 0.8) / 1000;
  feed(6 + shortGap, 9);
  console.log(`Target: ${target} BPM | Detected across a ${shortGap} s gap: ${latest.bpm} BPM, ${latest.fps} fps`);
  assert.equal(latest.bufferFill, 150);
  assert(Math.abs(latest.bpm - target) < 2, `Short gap: expected ${target}, got ${latest.bpm}`);
  assert(Math.abs(latest.fps - 30) < 0.5, `Short gap: expected 30 fps, got ${latest.fps}`);
  console.log('✓ A short gap leaves the rate where it was.');

  feed(12, 12.5);
  assert.equal(latest.bufferFill, 15, 'A long gap should empty the window');
  assert.equal(latest.bpm, 0, 'A long gap should take the old number down');
  console.log('✓ A long gap starts the reading over.');

  console.log('\nAll sampling verifications passed successfully!');
} finally {
  await server.close();
}
