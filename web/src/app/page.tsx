import StrategyExplorer from "@/components/StrategyExplorer";
import WearExplorer, { type CircuitOption } from "@/components/WearExplorer";
import { Label, Panel, SectionHeader } from "@/components/ui";
import { shortEvent } from "@/lib/format";
import { SITE } from "@/lib/site";
import type { Backtest, ModelData, RaceIndex } from "@/lib/types";
import backtestJson from "../../public/data/backtest.json";
import modelJson from "../../public/data/model.json";
import indexJson from "../../public/data/races/index.json";

const index = indexJson as RaceIndex;
const model = modelJson as unknown as ModelData;
const backtest = backtestJson as Backtest;

const score = (name: string, set = model.cvByRace) => set.find((m) => m.model === name)!;
const BASE = "Baseline (driver average)", LIN = "Linear (fuel + wear)", CIRC = "Linear + circuit wear", BOOST = "Linear + boosted trees";
const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
};

export default function Home() {
  const boosted = score(BOOST), baseline = score(BASE);
  const better = Math.round((1 - boosted.MAE / baseline.MAE) * 100);
  const gaps = backtest.rows.flatMap((r) => (r.WinnerGap === null ? [] : [r.WinnerGap]));
  const agree = backtest.rows.filter((r) => r.Agree).length;
  const btMedian = median(gaps);

  const names = new Map<string, string>();
  for (const r of index.races) names.set(r.location, shortEvent(r.event)); // later years win
  const circuits: CircuitOption[] = Object.keys(model.curvesByCircuit)
    .map((location) => ({ location, name: names.get(location) ?? location }))
    .sort((a, b) => (model.circuitExtraWear[b.location] ?? 0) - (model.circuitExtraWear[a.location] ?? 0));

  const coef = model.linear;
  const links = [
    SITE.githubUrl && { href: SITE.githubUrl, text: "Source on GitHub" },
    SITE.resumeUrl && { href: SITE.resumeUrl, text: "Resume" },
    SITE.email && { href: `mailto:${SITE.email}`, text: SITE.email },
  ].filter(Boolean) as { href: string; text: string }[];

  return (
    <div className="mx-auto flex w-full max-w-[1280px] flex-col gap-24 px-5 pt-6 sm:px-12">
      <header className="flex flex-col gap-16">
        <nav aria-label="Main" className="flex flex-wrap items-center justify-between gap-x-6 gap-y-3 border-[1.5px] border-ink bg-paper px-4 py-3">
          <span className="font-mono text-[13px] font-medium">
            F1-TYRE-LAB <span className="text-muted">· DWG 001</span>
          </span>
          <ul className="flex flex-wrap gap-x-6 gap-y-2 text-[15px] font-medium">
            <li><a href="#explorer" className="hover:text-accent-text">Explorer</a></li>
            <li><a href="#wear" className="hover:text-accent-text">Tyre wear</a></li>
            <li><a href="#model" className="hover:text-accent-text">Model</a></li>
            <li><a href="#method" className="hover:text-accent-text">Method</a></li>
            {SITE.githubUrl && <li><a href={SITE.githubUrl} className="hover:text-accent-text">GitHub ↗</a></li>}
          </ul>
        </nav>

        <section className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,460px),1fr))] items-stretch gap-10">
          <div className="flex flex-col gap-5">
            <span className="font-mono text-xs tracking-wide text-accent-text">FIG. 0 — LAP TIME &amp; TYRE DEGRADATION MODEL, 2023–24</span>
            <h1 className="text-[clamp(44px,5.6vw,72px)] font-bold leading-none tracking-tight">How much does a tyre cost you, lap by lap?</h1>
            <p className="max-w-[620px] text-xl leading-relaxed text-ink-2">
              Trained on {model.laps.toLocaleString("en-US")} laps from {model.races} Formula 1 races, the model predicts lap
              times on races it has never seen, then searches every one- and two-stop strategy right in your browser.
            </p>
            <div className="mt-1 flex flex-wrap gap-3">
              <a href="#explorer" className="bg-ink px-5 py-3.5 font-semibold text-paper hover:bg-ink-2">Open the strategy explorer</a>
              <a href="#method" className="border-[1.5px] border-ink bg-paper px-5 py-3 font-semibold hover:text-accent-text">How it was built</a>
            </div>
          </div>
          <dl className="grid grid-cols-2 self-center border-[1.5px] border-ink bg-paper">
            {[
              { k: "ERROR · UNSEEN RACES", v: `${boosted.MAE.toFixed(2)} s`, d: "per lap, mean absolute" },
              { k: "VS BASELINE", v: `−${better}%`, d: "less error", accent: true },
              { k: "DATA", v: String(model.races), d: `dry races, ${model.laps.toLocaleString("en-US")} laps` },
              { k: "2024 BACKTEST", v: `${btMedian.toFixed(1)} s`, d: "winner's plan vs model's best" },
            ].map((s, i) => (
              <div key={s.k} className={`flex flex-col p-5 ${i % 2 === 0 ? "border-r border-rule" : ""} ${i < 2 ? "border-b border-rule" : ""}`}>
                <dt className="order-1 font-mono text-[11px] text-muted">{s.k}</dt>
                <dd className={`order-2 mt-1 text-[clamp(34px,4vw,48px)] font-bold leading-tight ${s.accent ? "text-accent" : ""}`}>{s.v}</dd>
                <dd className="order-3 text-sm text-ink-2">{s.d}</dd>
              </div>
            ))}
          </dl>
        </section>
      </header>

      <main className="flex flex-col gap-24">
        <section aria-labelledby="explorer" className="flex flex-col gap-5">
          <SectionHeader id="explorer" title="Plan a race strategy" fig="FIG. 1 — STRATEGY EXPLORER" />
          <StrategyExplorer races={index.races} initialSlug="2024-sakhir" />
        </section>

        <section aria-labelledby="wear" className="flex flex-col gap-5">
          <SectionHeader id="wear" title="What a lap of tyre age costs" fig="FIG. 2 — TYRE DEGRADATION BY CIRCUIT" />
          <WearExplorer model={model} circuits={circuits} initial="Sakhir" />
        </section>

        <section aria-labelledby="model" className="flex flex-col gap-5">
          <SectionHeader id="model" title="How good is the model?" fig="FIG. 3 — ERROR ON RACES IT NEVER SAW" />
          <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,440px),1fr))] items-start gap-6">
            <Panel className="flex flex-col gap-4 p-5">
              <div className="flex justify-between font-mono text-xs"><span>MEAN ABSOLUTE ERROR PER LAP</span><span className="text-muted">5-FOLD, SPLIT BY RACE</span></div>
              {[
                [BASE, "Baseline (driver average)"], [LIN, "Linear: fuel + wear"], [CIRC, "+ circuit wear"], [BOOST, "+ boosted trees"],
              ].map(([key, label]) => {
                const s = score(key);
                const top = key === BOOST;
                return (
                  <div key={key} className="grid grid-cols-[minmax(0,1fr)_64px] items-center gap-x-3 gap-y-1.5 sm:grid-cols-[minmax(0,170px)_minmax(0,1fr)_64px]">
                    <span className={top ? "font-semibold" : ""}>{label}</span>
                    <span className="order-3 col-span-2 h-3.5 bg-[#DCE3E9] sm:order-none sm:col-span-1"><span className={`block h-3.5 ${top ? "bg-accent" : "bg-ink"}`} style={{ width: `${(s.MAE / baseline.MAE) * 100}%` }} /></span>
                    <span className="text-right font-mono text-sm">{s.MAE.toFixed(3)} s</span>
                  </div>
                );
              })}
              <p className="text-[15px] leading-relaxed text-ink-2">
                Trained on 2023 and tested on 2024, the final model scores {score(BOOST, model.season2023to2024).MAE.toFixed(3)} s.
                A race is never in both the training and the test data.
              </p>
            </Panel>
            <Panel>
              <div className="border-b border-rule px-4 py-3 font-mono text-xs">TABLE 2 — WHAT THE MODEL LEARNED</div>
              <table className="w-full border-separate border-spacing-0 text-[15px]">
                <thead><tr className="font-mono text-[11px] text-muted">
                  <th scope="col" className="w-[58%] border-b-[1.5px] border-ink px-4 py-2 text-left font-medium">EFFECT</th>
                  <th scope="col" className="border-b-[1.5px] border-ink px-4 py-2 text-left font-medium">ESTIMATE</th>
                </tr></thead>
                <tbody>
                  {[
                    ["Full fuel tank vs empty", `+${coef.FuelLoad.toFixed(1)} s / lap`],
                    ["Soft wear", `+${coef.TyreLife_Soft.toFixed(3)} s / lap of age`],
                    ["Medium wear", `+${coef.TyreLife_Medium.toFixed(3)} s / lap of age`],
                    ["Hard wear", `+${coef.TyreLife_Hard.toFixed(3)} s / lap of age`],
                    ["Soft vs Hard, new tyres", `${Math.abs(coef.IsSoft).toFixed(2)} s faster`],
                    ["Track temperature", `+${coef.TrackTempDelta.toFixed(2)} s / °C`],
                  ].map(([k, v], i, all) => (
                    <tr key={k}>
                      <th scope="row" className={`px-4 py-2.5 text-left font-normal ${i < all.length - 1 ? "border-b border-[#C5D0DA]" : ""}`}>{k}</th>
                      <td className={`px-4 py-2.5 font-mono ${i < all.length - 1 ? "border-b border-[#C5D0DA]" : ""}`}>{v}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </Panel>
          </div>
        </section>

        <section aria-labelledby="backtest" className="flex flex-col gap-5">
          <SectionHeader id="backtest" title={`Would it have called the ${backtest.year} races?`} fig={`TABLE 3 — ${backtest.year} BACKTEST, ${backtest.rows.length} DRY RACES`} />
          <p className="max-w-[860px] text-lg leading-relaxed text-ink-2">
            The model picks the winner&apos;s number of stops in <b>{agree} of {backtest.rows.length} races</b> and rates the
            winning strategy a median <b>{btMedian.toFixed(1)} s</b> off its own best over a full race. Where it differs, it
            usually prefers one stop where the winner stopped twice: it still underestimates wear at the harshest tracks, and
            it doesn&apos;t know about safety cars.
          </p>
          <Panel className="overflow-x-auto">
            <table className="w-full min-w-[760px] border-separate border-spacing-0 text-[15px]">
              <thead><tr className="font-mono text-[11px] text-muted">
                {["RACE", "LAPS", "MODEL PREFERS", "BY", "WINNER", "WINNER VS BEST", "SC LAPS", "STOPS"].map((h) => (
                  <th key={h} scope="col" className="border-b-[1.5px] border-ink bg-panel px-3 py-2 text-left font-medium">{h}</th>
                ))}
              </tr></thead>
              <tbody>
                {backtest.rows.map((r, i) => {
                  const line = i < backtest.rows.length - 1 ? "border-b border-[#C5D0DA]" : "";
                  return (
                    <tr key={r.Race}>
                      <th scope="row" className={`px-3 py-2 text-left font-normal ${line}`}>{names.get(r.Race) ?? r.Race}</th>
                      <td className={`px-3 py-2 ${line}`}>{r.Laps}</td>
                      <td className={`px-3 py-2 ${line}`}>{r.Model}</td>
                      <td className={`px-3 py-2 font-mono ${line}`}>{r.Margin === null ? "—" : `${r.Margin.toFixed(1)} s`}</td>
                      <td className={`px-3 py-2 ${line}`}>{r.Winner}</td>
                      <td className={`px-3 py-2 font-mono ${line}`}>{r.WinnerGap === null ? "—" : `+${r.WinnerGap.toFixed(1)} s`}</td>
                      <td className={`px-3 py-2 ${line}`}>{r.SCLaps}</td>
                      <td className={`px-3 py-2 ${line} ${r.Agree ? "" : "text-accent-text"}`}>{r.Agree ? "✓ same" : "✗ differs"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </Panel>
          <p className="text-sm text-ink-2">
            &ldquo;—&rdquo; in Winner vs best: tyres were changed under a red flag, so the winner&apos;s plan can&apos;t be compared.
            Winners are from the official results.
          </p>
        </section>

        <section aria-labelledby="method" className="flex flex-col gap-5">
          <SectionHeader id="method" title="How it was built" fig="FIG. 4 — PIPELINE" />
          <ol className="grid grid-cols-1 gap-4 lg:grid-cols-5 lg:gap-12">
            {[
              ["01 DATA", "OpenF1 API", "50,975 laps · 46 races"],
              ["02 CLEAN", "11 ordered rules", `${model.laps.toLocaleString("en-US")} laps kept`],
              ["03 FEATURES", "fuel · tyre age · compound", "track temp · circuit"],
              ["04 MODEL", "fixed effects + boosting", `${boosted.MAE.toFixed(2)} s on unseen races`],
              ["05 STRATEGY", "every 1- & 2-stop plan", "searched in the browser"],
            ].map(([step, a, b], i) => (
              <li key={step} className="relative flex min-h-24 flex-col items-center justify-center border-[1.5px] border-ink bg-panel px-3 py-3 text-center">
                <span className="font-mono text-xs text-accent-text">{step}</span>
                <span>{a}</span>
                <span className="text-ink-2">{b}</span>
                {i < 4 && (
                  <svg aria-hidden="true" width="40" height="10" viewBox="0 0 40 10" className="absolute -right-11 top-1/2 hidden -translate-y-1/2 lg:block">
                    <path d="M0 5 H33" stroke="#0F2740" strokeWidth="2" />
                    <path d="M32 1 L39 5 L32 9 Z" fill="#0F2740" />
                  </svg>
                )}
              </li>
            ))}
          </ol>
          <Label className="mt-2">FIVE THINGS THAT WENT WRONG, AND THE FIX — EACH NOW COVERED BY A TEST</Label>
          <div className="grid grid-cols-[repeat(auto-fit,minmax(min(100%,340px),1fr))] gap-4">
            {[
              ["Fuel hides tyre wear", "Lap times barely rise with tyre age because the car gets lighter. Fuel load is a feature, so the two effects separate."],
              ["A biased first fit", "On fake races with a known 3.0 s fuel effect, the first fit said 4.3 s. A fixed-effects fit recovers 3.03 s."],
              ["Outlier rules deleted real data", "“107% of the fastest lap” threw out 2,435 normal laps, and a straight-line filter removed the tyre cliff. Both replaced."],
              ["One wear rate for every track", "The simulator under-stopped at harsh tracks. A per-circuit wear term, tuned by cross-validation, fixed part of it."],
              ["No peeking", "Every score is on unseen races, and the simulator’s model is retrained without the race it simulates."],
            ].map(([title, body], i) => (
              <Panel key={title} className="flex flex-col gap-1.5 p-5">
                <span className="font-mono text-xs text-accent-text">NOTE {i + 1}</span>
                <b className="text-lg">{title}</b>
                <span className="text-[15px] leading-relaxed text-ink-2">{body}</span>
              </Panel>
            ))}
          </div>
        </section>
      </main>

      <footer className="mb-12 grid grid-cols-[repeat(auto-fit,minmax(min(100%,240px),1fr))] border-[1.5px] border-ink bg-paper">
        <div className="flex flex-col gap-1.5 border-b border-rule p-5 sm:border-r">
          <Label>PROJECT</Label>
          <b className="text-lg">{SITE.name}</b>
          <span className="text-sm text-ink-2">Python · scikit-learn · Next.js</span>
        </div>
        {links.length > 0 && (
          <div className="flex flex-col gap-1.5 border-b border-rule p-5 sm:border-r">
            <Label>LINKS</Label>
            {links.map((l) => <a key={l.href} href={l.href} className="underline hover:text-accent-text">{l.text}</a>)}
          </div>
        )}
        <div className="flex flex-col gap-1.5 border-b border-rule p-5 sm:border-r">
          <Label>DATA</Label>
          <span className="text-sm text-ink-2">
            Timing from the <a href="https://openf1.org" className="underline">OpenF1 API</a>, 2023–24 seasons. Not affiliated with Formula 1.
          </span>
        </div>
        <div className="flex flex-col gap-1.5 p-5">
          <Label>DWG</Label>
          <span className="font-mono text-[13px]">001 · REV A · 2026</span>
        </div>
      </footer>
    </div>
  );
}
