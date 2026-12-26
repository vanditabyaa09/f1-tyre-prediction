import type { Plan } from "./types";

export const signed = (s: number, digits = 1) => `${s >= 0 ? "+" : "−"}${Math.abs(s).toFixed(digits)} s`;
export const stopsLabel = (plan: Plan) => `${plan.length - 1} stop${plan.length === 2 ? "" : "s"}`;
/** "Bahrain Grand Prix" -> "Bahrain" */
export const shortEvent = (event: string) => event.replace(/ Grand Prix$/, "");
