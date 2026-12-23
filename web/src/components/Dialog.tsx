import React, { useEffect, useRef } from 'react';

interface DialogProps {
  isOpen: boolean;
  onClose: () => void;
  labelledBy: string;
  describedBy?: string;
  role?: 'dialog' | 'alertdialog';
  className: string;
  children: React.ReactNode;
}

/** Native dialog: the browser keeps focus inside, closes on Escape and gives focus back after. */
export const Dialog: React.FC<DialogProps> = ({
  isOpen,
  onClose,
  labelledBy,
  describedBy,
  role,
  className,
  children,
}) => {
  const ref = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (isOpen && !dialog.open) dialog.showModal();
    if (!isOpen && dialog.open) dialog.close();
  }, [isOpen]);

  return (
    <dialog
      ref={ref}
      role={role}
      aria-labelledby={labelledBy}
      aria-describedby={describedBy}
      className={className}
      onClose={onClose}
      onClick={(e) => {
        // Only the backdrop hits the dialog element itself; the content fills the rest
        if (e.target === ref.current) onClose();
      }}
    >
      {children}
    </dialog>
  );
};
