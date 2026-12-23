import React from 'react';
import type { ROIMode } from '../types/rppg';
import { FACE } from '../utils/face';

/** Stands where the camera picture will be, showing which skin will be read. */
export const FaceFigure: React.FC<{ roiMode: ROIMode }> = ({ roiMode }) => {
  const patches = [
    ...(roiMode === 'cheeks' ? [] : [FACE.forehead]),
    ...(roiMode === 'forehead' ? [] : FACE.cheeks),
  ];

  return (
    <svg
      viewBox="0 0 640 480"
      preserveAspectRatio="xMidYMax slice"
      className="block h-full w-full"
      aria-hidden="true"
    >
      <path d={FACE.shoulders} className="fill-drape" />
      <path d={FACE.hairBack} className="fill-drape" />
      <path d={FACE.ears} className="fill-drape-line" />
      <path d={FACE.head} className="fill-drape-line" />
      <path d={FACE.hair} className="fill-drape" />
      <g fill="none" className="stroke-drape-deep" strokeWidth="4" strokeLinecap="round">
        {FACE.features.map((d) => (
          <path key={d} d={d} />
        ))}
      </g>
      {patches.map((d) => (
        <path key={d} d={d} className="cheek" />
      ))}
    </svg>
  );
};
