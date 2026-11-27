function Bone({ className }: { className: string }) {
  return <div className={`animate-pulse rounded-lg bg-line-soft ${className}`} />;
}

export function AnalysisSkeleton() {
  return (
    <div className="space-y-4" aria-busy="true" aria-live="polite">
      <p className="sr-only">Analyzing the visit</p>
      <Bone className="h-28 w-full rounded-2xl" />
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {["cardio", "metabolic", "respiratory", "general"].map((head) => (
          <Bone key={head} className="h-32 rounded-2xl" />
        ))}
      </div>
      <div className="grid gap-4 lg:grid-cols-2">
        <Bone className="h-64 rounded-2xl sm:h-80" />
        <Bone className="h-64 rounded-2xl sm:h-80" />
      </div>
    </div>
  );
}

export function HistorySkeleton() {
  return (
    <div className="space-y-4" aria-busy="true" aria-live="polite">
      <p className="sr-only">Loading visit history</p>
      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.4fr)_minmax(260px,0.8fr)]">
        <Bone className="h-64 rounded-2xl sm:h-80" />
        <Bone className="h-40 rounded-2xl sm:h-80" />
      </div>
      <Bone className="h-48 w-full rounded-2xl" />
    </div>
  );
}

export function FairnessSkeleton() {
  return (
    <div className="mt-3 space-y-2" aria-busy="true" aria-live="polite">
      <p className="sr-only">Loading fairness summary</p>
      {["female", "male", "other", "unknown"].map((row) => (
        <Bone key={row} className="h-10 w-full" />
      ))}
    </div>
  );
}
