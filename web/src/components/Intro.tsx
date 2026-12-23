import React from 'react';
import type { CameraStatus } from './CameraFeed';

interface IntroProps {
  camera: CameraStatus;
  onStart: () => void;
  onFlip: () => void;
  onDemo: () => void;
}

const httpsAddress = () => {
  const { protocol, href, host, pathname } = window.location;
  return protocol === 'https:' ? href : `https://${host}${pathname}`;
};

/** What stands beside the drawn face until there is a pulse to show. */
export const Intro: React.FC<IntroProps> = ({ camera, onStart, onFlip, onDemo }) => {
  const { problem, connecting, facing } = camera;

  const demo = (
    <button type="button" className="btn btn-quiet" onClick={onDemo}>
      Try the demo
    </button>
  );

  const flip = (
    <p className="mt-5 text-linen-soft">
      Using the {facing === 'user' ? 'front' : 'rear'} camera.{' '}
      <button type="button" className="link text-linen" onClick={onFlip}>
        Use the {facing === 'user' ? 'rear' : 'front'} one
      </button>
    </p>
  );

  if (problem?.kind === 'insecure') {
    return (
      <div>
        <h1 className="text-2xl tracking-tight">The camera needs a secure address</h1>
        <p className="mt-4 max-w-[46ch]">
          Browsers only allow the camera on addresses that start with https. Open this one instead:
        </p>
        <p className="mt-2 break-all select-all font-semibold">{httpsAddress()}</p>
        <div className="mt-6 flex flex-wrap gap-3">
          <a className="btn btn-main" href={httpsAddress()}>
            Open the secure page
          </a>
          {demo}
        </div>
      </div>
    );
  }

  if (problem) {
    return (
      <div role="alert">
        <h1 className="text-2xl tracking-tight">
          {problem.kind === 'denied' ? 'The camera is blocked' : 'The camera didn’t start'}
        </h1>
        <p className="mt-4 max-w-[46ch]">
          {problem.kind === 'denied'
            ? 'Allow the camera for this page in your browser’s settings, next to the address, then try again. The demo works without one.'
            : `Check that it is plugged in and that no other app is using it. The browser said: ${problem.detail}.`}
        </p>
        <div className="mt-6 flex flex-wrap gap-3">
          <button type="button" className="btn btn-main" onClick={onStart} disabled={connecting}>
            {connecting ? 'Starting…' : 'Try again'}
          </button>
          {demo}
        </div>
        {flip}
      </div>
    );
  }

  return (
    <div>
      <h1 className="max-w-[24ch] text-2xl tracking-tight">Your face changes color with every heartbeat</h1>
      <p className="mt-4 max-w-[44ch] text-lg">
        Too little for an eye to notice, enough for a camera. Sit still for a few seconds and read your pulse from
        your cheeks.
      </p>
      <div className="mt-6 flex flex-wrap gap-3">
        <button type="button" className="btn btn-main" onClick={onStart} disabled={connecting}>
          {connecting ? 'Starting…' : 'Start the camera'}
        </button>
        {demo}
      </div>
      {flip}
      <p className="mt-2 text-linen-soft">The video stays on this device.</p>
    </div>
  );
};
