"use client";

// Temporary: proves the data + in-browser search work end to end.
// Replaced by the real strategy explorer once the design is agreed.
import { useEffect, useState } from "react";
import { fetchRace } from "@/lib/data";
import { describe, search, type SearchResult } from "@/lib/strategy";
import type { Race, RaceIndexEntry } from "@/lib/types";

export default function SetupCheck({ races }: { races: RaceIndexEntry[] }) {
  const [slug, setSlug] = useState("2024-sakhir");
  const [race, setRace] = useState<Race | null>(null);
  const [result, setResult] = useState<SearchResult | null>(null);
  const [ms, setMs] = useState(0);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let live = true;
    fetchRace(slug)
      .then((r) => {
        if (!live) return;
        const t0 = performance.now();
        const res = search(r);
        setMs(performance.now() - t0);
        setRace(r);
        setResult(res);
        setError(null);
      })
      .catch((e: Error) => live && setError(e.message));
    return () => {
      live = false;
    };
  }, [slug]);

  return (
    <section className="border-[1.5px] border-ink bg-panel p-6 flex flex-col gap-4">
      <div className="font-mono text-xs text-muted">SETUP CHECK — DATA + IN-BROWSER SEARCH</div>
      <label className="flex flex-col gap-1 max-w-sm">
        <span className="text-sm font-medium">Race</span>
        <select
          className="border border-ink bg-paper px-3 py-2 font-mono text-sm"
          value={slug}
          onChange={(e) => setSlug(e.target.value)}
        >
          {races.map((r) => (
            <option key={r.slug} value={r.slug}>
              {r.year} {r.event}
            </option>
          ))}
        </select>
      </label>
      {error && <p className="text-accent-text">{error}</p>}
      {race && result && (
        <dl className="grid grid-cols-[auto_1fr] gap-x-6 gap-y-2 font-mono text-sm">
          <dt className="text-muted">Plans searched</dt>
          <dd>{result.count.toLocaleString()} in {ms.toFixed(1)} ms</dd>
          <dt className="text-muted">Best 1-stop</dt>
          <dd>{result.oneStop ? describe(result.oneStop.plan) : "none legal"}</dd>
          <dt className="text-muted">Best 2-stop</dt>
          <dd>{result.twoStop ? describe(result.twoStop.plan) : "none legal"}</dd>
          <dt className="text-muted">Fastest overall</dt>
          <dd className="text-accent-text">{describe(result.ranked[0].plan)}</dd>
          <dt className="text-muted">Winner ({race.actual[0]?.driver})</dt>
          <dd>{race.actual[0] ? `${describe(race.actual[0].plan)} · ${race.actual[0].stops} stop(s)` : "—"}</dd>
          <dt className="text-muted">Pit loss</dt>
          <dd>{race.pitLoss.toFixed(1)} s</dd>
        </dl>
      )}
    </section>
  );
}
