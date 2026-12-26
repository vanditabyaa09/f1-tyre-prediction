// Shapes of the JSON written by `python -m src.export_web` (schema 1).

export type Compound = "SOFT" | "MEDIUM" | "HARD";
export type Stint = [Compound, number]; // compound, laps
export type Plan = Stint[];

export interface BestPlan {
  plan: Plan;
  time: number; // predicted race time, model units (only differences matter)
  gap: number; // seconds behind the fastest plan
}

export interface ActualPlan {
  pos: number;
  driver: string;
  stops: number;
  plan: Plan;
  finished: boolean;
  comparable: boolean; // false: tyres changed under a red flag, can't compare
}

export interface Race {
  schema: number;
  slug: string;
  year: number;
  location: string;
  event: string;
  sessionKey: number;
  totalLaps: number;
  pitLoss: number; // seconds lost per pit stop
  pitLossSource: string;
  trackTemp: number;
  scLaps: number;
  compounds: Compound[];
  minStint: number;
  maxStint: Record<Compound, number>;
  plansSearched: number;
  best: { oneStop: BestPlan | null; twoStop: BestPlan | null };
  top: { plan: Plan; gap: number }[];
  winner: { driver: string; plan: Plan; gap: number } | null;
  actual: ActualPlan[];
  // cost[compound][lap - 1][age - 1] = predicted lap time on that lap with tyres that old
  cost: Record<Compound, number[][]>;
}

export type RaceIndexEntry = Pick<
  Race,
  "slug" | "year" | "location" | "event" | "totalLaps" | "pitLoss" | "trackTemp" | "scLaps" | "plansSearched" | "best" | "winner"
> & { winnerActual: ActualPlan | null };

export interface RaceIndex {
  schema: number;
  races: RaceIndexEntry[];
}

export interface ModelScore {
  model: string;
  MAE: number;
  RMSE: number;
  R2: number;
  "MAE vs baseline": string;
}

export interface ModelData {
  schema: number;
  laps: number;
  races: number;
  cvByRace: ModelScore[];
  season2023to2024: ModelScore[];
  linear: Record<string, number>; // coefficients: FuelLoad, TyreLife_Soft, IsSoft, ...
  circuitExtraWear: Record<string, number>; // location -> extra s per lap of tyre age
  curves: Record<Compound, number[]>; // seconds lost vs a new tyre, index = age - 1
  curvesByCircuit: Record<string, Record<Compound, number[]>>;
}

export interface BacktestRow {
  Race: string;
  Laps: number;
  PitLoss: number;
  Model: string;
  Margin: number | null; // null: no legal one-stop
  Winner: string;
  WinnerGap: number | null; // null: winner's plan can't be compared
  SCLaps: number;
  Agree: boolean;
}

export interface Backtest {
  schema: number;
  year: number;
  rows: BacktestRow[];
}
