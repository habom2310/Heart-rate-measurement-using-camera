import React from 'react';

/** A calm face with two flushed cheeks, which is all the page ever looks at. */
export const BrandLogo: React.FC<{ size?: number }> = ({ size = 32 }) => (
  <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true" className="shrink-0">
    <circle cx="16" cy="16" r="14" fill="currentColor" />
    <g fill="none" stroke="var(--color-drape)" strokeWidth="2" strokeLinecap="round">
      <path d="M7.5 13Q10 15.2 12.5 13M19.5 13Q22 15.2 24.5 13" />
      <path d="M13 23Q16 25 19 23" />
    </g>
    <path d="M6 18L11 17.2L12 20.5L9 22.8L6.5 21.5ZM26 18L21 17.2L20 20.5L23 22.8L25.5 21.5Z" fill="var(--color-blush)" />
  </svg>
);
