import SetupCheck from "@/components/SetupCheck";
import index from "../../public/data/races/index.json";
import type { RaceIndex } from "@/lib/types";

// Placeholder page in style C. The full landing page comes after the design pass.
export default function Home() {
  const { races } = index as RaceIndex;
  return (
    <main className="mx-auto w-full max-w-5xl px-6 py-10 flex flex-col gap-8">
      <header className="border-[1.5px] border-ink bg-paper px-4 py-3 flex justify-between items-center">
        <span className="font-mono text-sm font-medium">
          F1-TYRE-LAB <span className="text-muted">· DWG 001 · working title</span>
        </span>
        <span className="font-mono text-xs text-muted">{races.length} RACES LOADED</span>
      </header>
      <div className="flex flex-col gap-3">
        <p className="font-mono text-xs text-accent-text">FIG. 0 — PROJECT SET-UP</p>
        <h1 className="text-5xl font-bold leading-none tracking-tight">How much does a tyre cost you, lap by lap?</h1>
        <p className="text-lg text-ink-2 max-w-2xl">
          The landing page is not designed yet. This page checks that the exported model data loads and that the pit
          strategy search runs in your browser.
        </p>
      </div>
      <SetupCheck races={races} />
    </main>
  );
}
