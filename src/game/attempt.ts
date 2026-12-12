import { compile, type CompileResult } from '../compile';
import type { KernelIR } from '../ir/ir';
import type { Diagnostic } from '../lang/diagnostics';
import { makeInputs, type Inputs, type Level, type Par } from '../levels/types';
import { simulate, type Arg, type FaultKind, type SimResult } from '../sim/machine';

export type ProblemKind = 'compile' | 'signature' | FaultKind | 'wrong';

export interface Problem {
  kind: ProblemKind;
  message: string;
  line: number;
  col: number;
  /** Trace step to jump to, for runtime faults. */
  step?: number;
}

export interface OutputCheck {
  name: string;
  expected: Float64Array;
  actual: Float64Array;
  /** Indices that differ beyond the tolerance. */
  wrong: number[];
  /** A row can fail normalization even when every element passes. */
  rowError?: string;
}

export interface Attempt {
  compiled: CompileResult;
  inputs: Inputs;
  sim?: SimResult;
  outputs: OutputCheck[];
  problem?: Problem;
  warnings: Diagnostic[];
  solved: boolean;
  score?: Par;
}

const describeParam = (p: Level['params'][number]) =>
  p.kind === 'scalar' ? `${p.type} ${p.name}` : `${p.output ? '' : 'const '}${p.type}* ${p.name}`;

export function signature(level: Level): string {
  return level.params.map(describeParam).join(', ');
}

function checkSignature(level: Level, k: KernelIR): string | undefined {
  const want = level.params;
  const got = k.params;
  const ok =
    want.length === got.length &&
    want.every((p, i) => {
      const g = got[i];
      if (g.type !== p.type) return false;
      if (p.kind === 'scalar') return g.kind === 'scalar';
      return g.kind === 'buffer' && (p.output || g.isConst);
    });
  return ok ? undefined : `this level's kernel takes (${signature(level)})`;
}

function close(a: number, b: number, tol: Level['tolerance']): boolean {
  if (a === b) return true;
  if (!tol) return false;
  return Math.abs(a - b) <= Math.max(tol.absolute, tol.relative * Math.abs(b));
}

/** Compile and run a player's kernel on a level, and check the outputs. */
export function attempt(level: Level, src: string, opts: { trace?: boolean } = {}): Attempt {
  const compiled = compile(src);
  const inputs = makeInputs(level);
  const base = { compiled, inputs, outputs: [], warnings: compiled.warnings, solved: false };
  if (!compiled.ok) {
    return { ...base, problem: { kind: 'compile', ...compiled.error } };
  }
  const k = compiled.kernel;
  const sigError = checkSignature(level, k);
  if (sigError) return { ...base, problem: { kind: 'signature', message: sigError, line: 1, col: 1 } };

  // Keep diagnostics from both launches, independently of which trace we show.
  const warnings = [...compiled.warnings];
  const run = (values: Inputs, label?: string) => {
    const args: Arg[] = level.params.map((p) => values[p.name]);
    const sim = simulate(k, level.launch, args, { trace: opts.trace });
    for (const note of sim.notes) {
      warnings.push(label ? { ...note, message: `${label}: ${note.message}` } : note);
    }
    const checked = checkResult(level, k, values, sim);
    return { compiled, inputs: values, sim, warnings, solved: !checked.problem, ...checked };
  };

  const primary = run(inputs, level.checkData ? 'First input' : undefined);
  if (primary.problem) return primary;
  if (level.checkData) {
    const other = run(makeInputs(level, level.checkData), 'Second input');
    if (other.problem) {
      // Replay the counterexample, including its own memory, steps and any fault.
      other.problem.message = `Second input (shown in Memory): ${other.problem.message}`;
      return other;
    }
  }
  const { cycles, globalSectors } = primary.sim.metrics;
  return { ...primary, score: { cycles, sectors: globalSectors, lines: k.lines } };
}

function checkResult(level: Level, k: KernelIR, inputs: Inputs, sim: SimResult): Pick<Attempt, 'outputs' | 'problem'> {
  const outputs: OutputCheck[] = [];
  if (sim.fault) {
    const { kind, message, line, col, step } = sim.fault;
    return { outputs, problem: { kind, message, line, col, step } };
  }
  const expected = level.expected(inputs);
  const tol = level.tolerance;
  level.params.forEach((p, i) => {
    if (p.kind !== 'array' || !p.output) return;
    const param = k.params[i];
    if (param.kind !== 'buffer') return;
    const actual = sim.buffers[param.buf];
    const values = expected[p.name];
    const exp = values instanceof Float64Array ? values : Float64Array.from(values);
    const wrong: number[] = [];
    for (let j = 0; j < exp.length; j++) if (!close(actual[j], exp[j], tol)) wrong.push(j);
    const output: OutputCheck = { name: p.name, expected: exp, actual, wrong };
    if (!wrong.length && tol?.rowSum !== undefined) {
      const [rows, cols] = p.shape;
      for (let r = 0; r < rows; r++) {
        let sum = 0;
        for (let c = 0; c < cols; c++) sum += actual[r * cols + c];
        if (Math.abs(sum - 1) > tol.rowSum) {
          output.rowError = `row ${r} sums to ${Number(sum.toPrecision(9))}, expected 1 within ${tol.rowSum}`;
          break;
        }
      }
    }
    outputs.push(output);
  });
  const first = outputs.find((o) => o.wrong.length || o.rowError);
  if (!first) return { outputs };
  const n = outputs.reduce((s, o) => s + o.wrong.length, 0);
  const message = first.rowError
    ? `${first.name} ${first.rowError}`
    : mismatch(first, first.wrong[0]) + (n > 1 ? ` (${n} wrong values)` : '');
  const line = lastStoreLine(k, bufferOf(level, k, first.name));
  return { outputs, problem: { kind: 'wrong', message, line, col: 1 } };
}

export function mismatch(o: OutputCheck, i: number): string {
  let expected = fmt(o.expected[i]);
  let actual = fmt(o.actual[i]);
  if (expected === actual) {
    // Nine significant digits distinguish adjacent float32 values.
    expected = String(Number(o.expected[i].toPrecision(9)));
    actual = String(Number(o.actual[i].toPrecision(9)));
  }
  return `${o.name}[${i}] should be ${expected} but is ${actual}`;
}

function bufferOf(level: Level, k: KernelIR, name: string): number {
  const i = level.params.findIndex((p) => p.name === name);
  const p = k.params[i];
  return p.kind === 'buffer' ? p.buf : -1;
}

/** The line of the last store to a buffer, a decent place to point at for wrong output. */
function lastStoreLine(k: KernelIR, buf: number): number {
  for (let i = k.code.length - 1; i >= 0; i--) {
    const ins = k.code[i];
    if ((ins.op === 'st' || ins.op === 'atom') && ins.space === 'global' && ins.buf === buf) return ins.line;
  }
  return 0;
}

export function fmt(v: number): string {
  if (Number.isNaN(v)) return 'NaN';
  if (!Number.isFinite(v)) return v > 0 ? 'inf' : '-inf';
  if (Number.isInteger(v)) return String(v);
  const s = v.toPrecision(5);
  return s.includes('e') ? s : String(parseFloat(s));
}

const METRICS = ['cycles', 'sectors', 'lines'] as const;

function joinNames(names: string[]): string {
  return names.length < 2 ? names.join('') : `${names.slice(0, -1).join(', ')} and ${names.at(-1)}`;
}

/** One or two sentences on how a solved score compares with par and with the previous best. */
export function verdict(score: Par, par: Par, prevBest?: Par): string {
  const under = METRICS.filter((m) => score[m] < par[m]);
  const over = METRICS.filter((m) => score[m] > par[m]);
  let text: string;
  // The metric names are plural nouns, so "cycles are over par".
  if (!under.length && !over.length) text = 'All three scores match par.';
  else if (!over.length) text = `You beat par on ${joinNames(under)}.`;
  else if (!under.length) {
    const names = joinNames(over);
    text = `${names[0].toUpperCase()}${names.slice(1)} are over par, so there is a better kernel to find.`;
  } else text = `You beat par on ${joinNames(under)}, while ${joinNames(over)} are over par.`;
  const better = prevBest ? METRICS.filter((m) => score[m] < prevBest[m]) : [];
  if (better.length) text += ` That beats your previous best on ${joinNames(better)}.`;
  return text;
}
