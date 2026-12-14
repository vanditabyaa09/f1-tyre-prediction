import type { Race } from "./types";

/** Load one race's exported JSON in the browser (served from public/data). */
export async function fetchRace(slug: string): Promise<Race> {
  const res = await fetch(`/data/races/${slug}.json`);
  if (!res.ok) throw new Error(`Could not load race ${slug} (${res.status})`);
  return res.json();
}
