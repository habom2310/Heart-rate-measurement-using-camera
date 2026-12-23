import React from 'react';
import { Dialog } from './Dialog';

interface ResetDialogProps {
  isOpen: boolean;
  onClose: () => void;
  onConfirm: () => void;
  recordCount: number;
}

export const ResetDialog: React.FC<ResetDialogProps> = ({ isOpen, onClose, onConfirm, recordCount }) => (
  <Dialog
    isOpen={isOpen}
    onClose={onClose}
    role="alertdialog"
    labelledBy="reset-title"
    describedBy="reset-text"
    className="prompt m-auto w-[min(26rem,calc(100%-2rem))] rounded-frame"
  >
    <div className="p-6">
      <h2 id="reset-title" className="text-xl">
        Start over?
      </h2>
      <p id="reset-text" className="mt-2">
        This clears {recordCount > 0 ? `the ${recordCount.toLocaleString('en-US')} samples` : 'everything'}{' '}
        recorded so far and begins a new reading.
      </p>
      <div className="mt-6 flex flex-wrap justify-end gap-3">
        <button type="button" className="btn btn-quiet" onClick={onClose}>
          Keep them
        </button>
        <button
          type="button"
          className="btn btn-danger"
          onClick={() => {
            onConfirm();
            onClose();
          }}
        >
          Clear and start over
        </button>
      </div>
    </div>
  </Dialog>
);
