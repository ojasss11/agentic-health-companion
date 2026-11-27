"use client";

import { useState } from "react";

import { submitFeedback } from "@/lib/api";
import type { FeedbackRating } from "@/lib/types";

export function FeedbackButtons({ recordId }: { recordId: string }) {
  const [rating, setRating] = useState<FeedbackRating | null>(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function vote(next: FeedbackRating) {
    if (rating !== null || pending) return;
    setPending(true);
    setError(null);
    try {
      await submitFeedback({ record_id: recordId, rating: next });
      setRating(next);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Feedback could not be saved.");
    } finally {
      setPending(false);
    }
  }

  return (
    <div className="space-y-2">
      <p className="text-sm font-medium text-foreground">Was this guidance useful?</p>
      <div className="flex flex-wrap gap-2">
        <VoteButton
          label="Helpful"
          pressed={rating === 1}
          disabled={pending || rating !== null}
          onClick={() => vote(1)}
        />
        <VoteButton
          label="Not helpful"
          pressed={rating === -1}
          disabled={pending || rating !== null}
          onClick={() => vote(-1)}
        />
      </div>
      {rating === 1 ? <p className="text-sm text-brand">Marked helpful.</p> : null}
      {rating === -1 ? <p className="text-sm text-warn">Marked not helpful.</p> : null}
      {error ? (
        <p className="text-sm text-danger" role="alert">
          {error}
        </p>
      ) : null}
    </div>
  );
}

function VoteButton({
  label,
  pressed,
  disabled,
  onClick,
}: {
  label: string;
  pressed: boolean;
  disabled: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      aria-pressed={pressed}
      disabled={disabled}
      onClick={onClick}
      className={`rounded-full border px-4 py-2 text-sm font-medium disabled:cursor-not-allowed ${
        pressed
          ? "border-brand bg-brand-soft text-brand"
          : "border-line bg-surface text-foreground hover:border-brand"
      }`}
    >
      {label}
    </button>
  );
}
