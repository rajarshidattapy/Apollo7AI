"use client";

import { useAuth } from "@clerk/nextjs";
import { useEffect, useState } from "react";
import { StudioButton } from "@/components/studio/StudioControls";
import {
  fetchContinuity,
  resolveContinuityConflict,
  type Continuity,
} from "@/lib/api";

function show(value: unknown): string {
  return Array.isArray(value) ? value.join(", ") : String(value ?? "—");
}

/** What the series remembers so far, and changes that contradict it. */
export function SeriesMemory({ projectId }: { projectId: string }) {
  const { getToken, isSignedIn } = useAuth();
  const [memory, setMemory] = useState<Continuity | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!isSignedIn) return;
    let cancelled = false;
    setMemory(null);
    setError(null);
    fetchContinuity(() => getToken(), projectId)
      .then((value) => {
        if (!cancelled) setMemory(value);
      })
      .catch((err: Error) => {
        if (!cancelled) setError(err.message);
      });
    return () => {
      cancelled = true;
    };
  }, [projectId, isSignedIn, getToken]);

  async function decide(id: string, decision: "accepted" | "rejected") {
    setBusy(true);
    setError(null);
    try {
      setMemory(
        await resolveContinuityConflict(() => getToken(), projectId, id, decision),
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save the decision");
    } finally {
      setBusy(false);
    }
  }

  if (error) {
    return (
      <p role="alert" className="mt-12 text-sm text-arena-parchment/55">
        Series memory: {error}
      </p>
    );
  }
  if (!memory?.series_id) return null;

  return (
    <section className="mt-12">
      <p className="font-arena-sans text-[11px] uppercase tracking-[0.2em] text-arena-sun">
        Series memory · episode {memory.episode_number}
      </p>
      <p className="mt-4 text-sm font-light leading-relaxed text-arena-parchment/75">
        {memory.entities.length
          ? memory.entities.map((entity) => entity.name).join(" · ")
          : "Nothing established yet."}
      </p>
      <ul>
        {memory.conflicts.map((conflict) => (
          <li key={conflict.id} className="mt-6">
            <p className="text-sm text-arena-parchment">
              {conflict.entity}: {conflict.predicate.replaceAll("_", " ")} changed
              in episode {conflict.episode}
            </p>
            <p className="mt-2 text-sm font-light text-arena-parchment/55">
              Before: {show(conflict.previous_value)}
            </p>
            <p className="mt-1 text-sm font-light text-arena-parchment/55">
              Now: {show(conflict.value)}
            </p>
            <div className="mt-3 flex flex-wrap gap-3">
              <StudioButton
                type="button"
                variant="secondary"
                disabled={busy}
                onClick={() => void decide(conflict.id, "accepted")}
              >
                Accept change
              </StudioButton>
              <StudioButton
                type="button"
                variant="ghost"
                disabled={busy}
                onClick={() => void decide(conflict.id, "rejected")}
              >
                Keep earlier
              </StudioButton>
            </div>
          </li>
        ))}
      </ul>
    </section>
  );
}
