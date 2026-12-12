import type { Instr, KernelIR, SharedArray } from '../ir/ir';
import { binOp, cvtOp, DivideByZero, InvalidShift, madOp, mathOp, unOp } from '../ir/ops';
import type { Diagnostic } from '../lang/diagnostics';
import { BANKS, COST, SECTOR_BYTES } from './cost';
import { ATOMIC, READ, Trace, WRITE } from './trace';

export interface Dim {
  x: number;
  y: number;
}

export interface Launch {
  grid: Dim;
  block: Dim;
}

/** Kernel arguments in parameter order: array contents for pointers, numbers for scalars. */
export type Arg = Float64Array | number;

export type FaultKind = 'race' | 'deadlock' | 'oob' | 'runtime' | 'timeout';

export interface Fault {
  kind: FaultKind;
  message: string;
  line: number;
  col: number;
  /** Trace step where the fault happened. */
  step: number;
}

/**
 * cycles = issued + specialCycles + shuffleCycles + globalCycles + sharedCycles + barrierWait.
 * Each *Cycles field is what that kind of instruction costs on top of its one issue cycle.
 */
export interface Metrics {
  cycles: number;
  issued: number;
  /** Active lanes summed over every issued instruction. */
  activeLanes: number;
  divergentBranches: number;
  specialCycles: number;
  shuffleCycles: number;
  globalRequests: number;
  globalSectors: number;
  /** Sectors the requests would need if every byte read were packed together. */
  globalIdealSectors: number;
  globalCycles: number;
  sharedRequests: number;
  sharedWavefronts: number;
  /** Extra wavefronts caused by bank conflicts (and serialized shared atomics). */
  bankConflicts: number;
  sharedCycles: number;
  atomicCollisions: number;
  barriers: number;
  barrierWait: number;
}

export interface SimResult {
  /** Final contents of every pointer argument, by buffer number. */
  buffers: Float64Array[];
  fault?: Fault;
  /** Number of racing access pairs seen (the first one is the fault). */
  races: number;
  metrics: Metrics;
  /** Cycles spent on each source line, indexed by line number. */
  lineCycles: Float64Array;
  notes: Diagnostic[];
  warpsPerBlock: number;
  trace?: Trace;
  /** With `inspect`: the watched warp's registers right after the chosen step. */
  inspected?: { regs: Float64Array; live: number };
}

export interface SimOptions {
  trace?: boolean;
  maxSteps?: number;
  /** Stop after this step and capture the registers of one warp (global warp index). */
  inspect?: { step: number; warp: number };
}

/** Thrown to stop a run early once the inspected step is reached. */
class Stop extends Error {}

const RUN = 0;
const BAR = 1;
const DONE = 2;

interface StackEntry {
  pc: number;
  /** Reconvergence point: pop this entry when pc reaches it. -1 is the kernel exit. */
  rpc: number;
  mask: number;
}

interface Warp {
  /** Index across the whole grid. */
  id: number;
  index: number;
  regs: Float64Array;
  /** One mask per register: only lanes that have written it may read it. */
  initialized: Int32Array;
  stack: StackEntry[];
  /** Lanes that exist (a partial last warp has fewer). */
  exists: number;
  /** Lanes that have not returned. */
  live: number;
  clock: number;
  state: number;
  barPc: number;
  barStep: number;
  /** Bumped at every __syncwarp and __syncthreads, for race ordering. */
  sync: number;
  /** Lanes that left through a return statement, and the line of the first one. */
  early: number;
  earlyLine: number;
}

class Fail extends Error {
  constructor(
    readonly kind: FaultKind,
    message: string,
  ) {
    super(message);
  }
}

const popcount = (m: number) => {
  m = m - ((m >>> 1) & 0x55555555);
  m = (m & 0x33333333) + ((m >>> 2) & 0x33333333);
  return (((m + (m >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24;
};

/** "lanes 0-15" style description of a lane mask. */
export function laneList(mask: number): string {
  const parts: string[] = [];
  let l = 0;
  while (l < 32) {
    if ((mask >>> l) & 1) {
      let r = l;
      while (r + 1 < 32 && (mask >>> (r + 1)) & 1) r++;
      parts.push(r === l ? `${l}` : `${l}-${r}`);
      l = r + 1;
    } else l++;
  }
  return parts.join(', ');
}

type MemoryInstr = Extract<Instr, { op: 'ld' | 'st' | 'atom' }>;

/**
 * Per word: two representative loads, the last plain store, then (only in
 * buffers with atomics) two representative atomic updates. Loads and atomics
 * each conflict with the other group, but not with their own group.
 */
class Shadow {
  readonly thread: Int32Array;
  readonly epoch: Int32Array;
  readonly sync: Int32Array;
  readonly pc: Int32Array;

  constructor(words: number, readonly stride: 3 | 5) {
    const slots = stride * words;
    this.thread = new Int32Array(slots).fill(-1);
    this.epoch = new Int32Array(slots);
    this.sync = new Int32Array(slots);
    this.pc = new Int32Array(slots);
  }

  reset(): void {
    this.thread.fill(-1);
  }
}

export class Machine {
  private readonly code: Instr[];
  private readonly baseCost: Int32Array;
  private readonly threads: number;
  private readonly warpsPerBlock: number;
  private readonly buffers: Float64Array[];
  private readonly bufferNames: string[];
  private readonly bufferInt: boolean[];
  private readonly shared: SharedArray[];
  private readonly sharedMem: Float64Array;
  private readonly sharedInit: Uint8Array;
  private readonly globalShadow: Shadow[];
  private readonly sharedShadow: Shadow;
  private readonly trace?: Trace;
  private readonly maxSteps: number;
  private readonly metrics: Metrics = {
    cycles: 0,
    issued: 0,
    activeLanes: 0,
    divergentBranches: 0,
    specialCycles: 0,
    shuffleCycles: 0,
    globalRequests: 0,
    globalSectors: 0,
    globalIdealSectors: 0,
    globalCycles: 0,
    sharedRequests: 0,
    sharedWavefronts: 0,
    bankConflicts: 0,
    sharedCycles: 0,
    atomicCollisions: 0,
    barriers: 0,
    barrierWait: 0,
  };
  private readonly lineCycles: Float64Array;
  private readonly notes: Diagnostic[] = [];
  private readonly notedLines = new Set<number>();
  private races = 0;
  private steps = 0;
  private block = 0;
  private blockEpoch = 0;
  private blockIdx: Dim = { x: 0, y: 0 };
  private step = -1;
  private pc = 0;
  /** Scratch space for coalescing and bank conflict counting. */
  private readonly scratch = new Int32Array(32);
  private readonly args: Arg[];
  private raceFault?: Fault;
  /** Warps of the block being run. */
  private warps: Warp[] = [];
  private readonly bankWords = new Int32Array(BANKS * 32);
  private readonly bankCount = new Int32Array(BANKS);
  private readonly shflTmp = new Float64Array(32);

  constructor(
    private readonly k: KernelIR,
    private readonly launch: Launch,
    args: Arg[],
    private readonly opts: SimOptions = {},
  ) {
    if (args.length !== k.params.length) {
      throw new Error(`kernel ${k.name} takes ${k.params.length} arguments, got ${args.length}`);
    }
    this.code = k.code;
    this.threads = launch.block.x * launch.block.y;
    this.warpsPerBlock = Math.ceil(this.threads / 32);
    this.buffers = [];
    this.bufferNames = [];
    this.bufferInt = [];
    k.params.forEach((p, i) => {
      if (p.kind !== 'buffer') return;
      const a = args[i];
      if (typeof a === 'number') throw new Error(`argument ${p.name} must be an array`);
      this.buffers[p.buf] = p.type === 'float' ? Float64Array.from(a, Math.fround) : Float64Array.from(a);
      this.bufferNames[p.buf] = p.name;
      this.bufferInt[p.buf] = p.type === 'int';
    });
    this.shared = k.shared;
    this.sharedMem = new Float64Array(k.sharedWords);
    this.sharedInit = new Uint8Array(k.sharedWords);
    this.trace = opts.trace ? new Trace() : undefined;
    this.maxSteps = opts.maxSteps ?? 2_000_000;
    let maxLine = 0;
    let atomicBuffers: Set<number> | undefined;
    for (const ins of this.code) {
      maxLine = Math.max(maxLine, ins.line);
      if (ins.op === 'atom') (atomicBuffers ??= new Set()).add(ins.space === 'shared' ? -1 : ins.buf);
    }
    this.globalShadow = this.buffers.map((b, i) => new Shadow(b.length, atomicBuffers?.has(i) ? 5 : 3));
    this.sharedShadow = new Shadow(k.sharedWords, atomicBuffers?.has(-1) ? 5 : 3);
    this.lineCycles = new Float64Array(maxLine + 2);
    const isConst = new Uint8Array(k.numRegs);
    for (const c of k.consts) isConst[c.reg] = 1;
    this.baseCost = Int32Array.from(this.code, (ins) => {
      if (ins.op === 'math') return COST.special;
      if (ins.op === 'shfl') return COST.shuffle;
      if (ins.op === 'bin' && ins.fn === 'div' && ins.float) return COST.special;
      if (ins.op === 'bin' && !ins.float && (ins.fn === 'div' || ins.fn === 'rem') && !isConst[ins.b]) return COST.special;
      return COST.issue;
    });
    this.args = args;
  }

  run(): SimResult {
    let fault: Fault | undefined;
    let inspected: SimResult['inspected'];
    try {
      for (let by = 0; by < this.launch.grid.y; by++) {
        for (let bx = 0; bx < this.launch.grid.x; bx++) {
          this.runBlock(bx, by);
        }
      }
    } catch (err) {
      if (err instanceof Stop) {
        const w = this.warps.find((x) => x.id === this.opts.inspect!.warp);
        if (w) inspected = { regs: w.regs.slice(), live: w.live };
      } else {
        if (!(err instanceof Fail)) throw err;
        const ins = this.code[this.pc];
        fault = { kind: err.kind, message: err.message, line: ins?.line ?? 0, col: ins?.col ?? 0, step: this.step };
      }
    }
    return {
      buffers: this.buffers,
      fault: fault ?? this.raceFault,
      races: this.races,
      metrics: this.metrics,
      lineCycles: this.lineCycles,
      notes: this.notes,
      warpsPerBlock: this.warpsPerBlock,
      trace: this.trace,
      inspected,
    };
  }

  private runBlock(bx: number, by: number): void {
    this.blockIdx = { x: bx, y: by };
    this.block = by * this.launch.grid.x + bx;
    this.blockEpoch = 0;
    this.sharedShadow.reset();
    this.sharedInit.fill(0);
    for (const arr of this.shared) {
      this.sharedMem.fill(arr.type === 'float' ? NaN : -559038737, arr.offset, arr.offset + arr.size);
    }
    const warps: Warp[] = (this.warps = []);
    for (let w = 0; w < this.warpsPerBlock; w++) warps.push(this.makeWarp(w));
    for (;;) {
      let running = false;
      for (const w of warps) {
        if (w.state !== RUN) continue;
        running = true;
        this.stepWarp(w);
      }
      if (running) continue;
      const waiting = warps.filter((w) => w.state === BAR);
      if (waiting.length === 0) return;
      this.releaseBarrier(warps, waiting);
    }
  }

  private makeWarp(index: number): Warp {
    const id = this.block * this.warpsPerBlock + index;
    const regs = new Float64Array(this.k.numRegs * 32);
    const initialized = new Int32Array(this.k.numRegs);
    // Don't present unwritten slots as zero in a snapshot. NaN itself is a valid value.
    if (this.opts.inspect?.warp === id) regs.fill(NaN);
    let exists = 0;
    for (let l = 0; l < 32; l++) {
      const tid = index * 32 + l;
      if (tid >= this.threads) continue;
      exists |= 1 << l;
      const tx = tid % this.launch.block.x;
      const ty = Math.floor(tid / this.launch.block.x);
      for (const s of this.k.specials) {
        let v = 0;
        switch (s.which) {
          case 'threadIdx.x': v = tx; break;
          case 'threadIdx.y': v = ty; break;
          case 'blockIdx.x': v = this.blockIdx.x; break;
          case 'blockIdx.y': v = this.blockIdx.y; break;
          case 'blockDim.x': v = this.launch.block.x; break;
          case 'blockDim.y': v = this.launch.block.y; break;
          case 'gridDim.x': v = this.launch.grid.x; break;
          case 'gridDim.y': v = this.launch.grid.y; break;
          case 'blockDim.z':
          case 'gridDim.z': v = 1; break;
        }
        regs[s.reg * 32 + l] = v;
      }
    }
    for (const s of this.k.specials) initialized[s.reg] = exists;
    for (const c of this.k.consts) {
      regs.fill(c.value, c.reg * 32, c.reg * 32 + 32);
      initialized[c.reg] = exists;
    }
    this.k.params.forEach((p, i) => {
      if (p.kind === 'scalar') {
        const a = this.args[i] as number;
        const v = p.type === 'float' ? Math.fround(a) : p.type === 'bool' ? (a ? 1 : 0) : a | 0;
        regs.fill(v, p.reg * 32, p.reg * 32 + 32);
        initialized[p.reg] = exists;
      }
    });
    return {
      id,
      index,
      regs,
      initialized,
      stack: [{ pc: 0, rpc: -1, mask: exists }],
      exists,
      live: exists,
      clock: 0,
      state: RUN,
      barPc: -1,
      barStep: -1,
      sync: 0,
      early: 0,
      earlyLine: 0,
    };
  }

  /** Name a thread the way CUDA tools do. */
  private threadName(warp: number, lane: number): string {
    const tid = warp * 32 + lane;
    const { block, grid } = this.launch;
    const t = block.y > 1 ? `(${tid % block.x},${Math.floor(tid / block.x)})` : `${tid}`;
    if (grid.x * grid.y === 1) return `thread ${t}`;
    const b = grid.y > 1 ? `(${this.blockIdx.x},${this.blockIdx.y})` : `${this.blockIdx.x}`;
    return `thread ${t} of block ${b}`;
  }

  private globalThreadName(gt: number): string {
    const { block, grid } = this.launch;
    const b = Math.floor(gt / this.threads);
    const tid = gt % this.threads;
    const t = block.y > 1 ? `(${tid % block.x},${Math.floor(tid / block.x)})` : `${tid}`;
    if (grid.x * grid.y === 1) return `thread ${t}`;
    const bn = grid.y > 1 ? `(${b % grid.x},${Math.floor(b / grid.x)})` : `${b}`;
    return `thread ${t} of block ${bn}`;
  }

  private releaseBarrier(warps: Warp[], waiting: Warp[]): void {
    const first = waiting[0];
    this.pc = first.barPc;
    this.step = first.barStep;
    const line = this.code[first.barPc].line;
    let early = 0;
    let earlyLine = 0;
    let finished = 0;
    let finishedWarps = 0;
    for (const w of warps) {
      const gone = w.exists & ~w.live;
      if (!gone) continue;
      early += popcount(gone & w.early);
      earlyLine ||= w.earlyLine;
      if (gone & ~w.early) {
        finished += popcount(gone & ~w.early);
        finishedWarps |= 1 << w.index;
      }
    }
    const expects = `__syncthreads() on line ${line} expects all ${this.threads} threads of the block`;
    if (early > 0) {
      throw new Fail(
        'deadlock',
        `${expects}, but ${early} of them returned early on line ${earlyLine}. ` +
          `CUDA requires every thread to reach the barrier, so guard the work with an if instead of returning.`,
      );
    }
    if (finished > 0) {
      const which = `warp${popcount(finishedWarps) > 1 ? 's' : ''} ${laneList(finishedWarps)}`;
      throw new Fail(
        'deadlock',
        `${expects}, but ${finished} of them (${which}) finished the kernel without reaching it. ` +
          `CUDA requires every thread to reach the barrier, which fails when it sits inside an if or a loop that not every thread runs.`,
      );
    }
    if (waiting.some((w) => w.barPc !== first.barPc)) {
      const calls = new Map<number, number[]>();
      for (const w of waiting) {
        const group = calls.get(w.barPc);
        if (group) group.push(w.index);
        else calls.set(w.barPc, [w.index]);
      }
      const where = [...calls].map(([pc, ws]) => {
        const { line, col } = this.code[pc];
        const sameLine = waiting.some((w) => w.barPc !== pc && this.code[w.barPc].line === line);
        return `warp${ws.length > 1 ? 's' : ''} ${ws.join(', ')} on line ${line}${sameLine ? `, column ${col}` : ''}`;
      });
      throw new Fail(
        'deadlock',
        `the warps of this block wait at different __syncthreads() calls (${where.join(', ')}), ` +
          `and since CUDA leaves that undefined, the kernel may hang or misbehave on a real GPU.`,
      );
    }
    let maxClock = 0;
    for (const w of waiting) maxClock = Math.max(maxClock, w.clock);
    const release = this.trace ? this.trace.steps : 0;
    for (const w of waiting) {
      const wait = maxClock - w.clock;
      this.metrics.barrierWait += wait;
      this.metrics.cycles += wait;
      this.lineCycles[line] += wait;
      w.clock = maxClock;
      w.state = RUN;
      w.sync++;
      if (this.trace) this.trace.release[w.barStep] = release;
    }
    this.metrics.barriers++;
    this.blockEpoch++;
  }

  /** Validate every active lane before the instruction can write any results. */
  private readBase(w: Warp, reg: number, mask: number): number {
    const missing = mask & ~w.initialized[reg];
    if (missing) {
      const local = this.k.vars.find((v) => v.reg === reg);
      const name = local ? `local '${local.name}'` : `register ${reg}`;
      const lanes = `${popcount(missing) === 1 ? 'lane' : 'lanes'} ${laneList(missing)}`;
      throw new Fail(
        'runtime',
        `read of uninitialized ${name} by ${lanes} of warp ${w.index} in block ${this.block}. ` +
          `Assign it on every path that reaches this line.`,
      );
    }
    return reg * 32;
  }

  private stepWarp(w: Warp): void {
    const stack = w.stack;
    while (stack.length) {
      const top = stack[stack.length - 1];
      if (top.mask === 0 || top.pc === top.rpc) {
        stack.pop();
        continue;
      }
      // Process lifetime changes under the current mask, before scheduling an instruction.
      // A failed check takes the normal fault path so its line and lanes are replayable.
      const ins = this.code[top.pc];
      if (ins.op === 'clear') {
        w.initialized[ins.reg] &= ~top.mask;
        if (this.opts.inspect?.warp === w.id) {
          for (let l = 0; l < 32; l++) if ((top.mask >>> l) & 1) w.regs[ins.reg * 32 + l] = NaN;
        }
      } else if (ins.op !== 'check' || (top.mask & ~w.initialized[ins.reg])) {
        return this.issue(w, top, ins);
      }
      top.pc++;
    }
    w.state = DONE;
  }

  private issue(w: Warp, top: StackEntry, ins: Instr): void {
    if (++this.steps > this.maxSteps) {
      throw new Fail('timeout', `the kernel ran for more than ${this.maxSteps.toLocaleString('en-US')} warp instructions, which usually means a loop that never ends`);
    }
    const stack = w.stack;
    const pc = top.pc;
    const m = top.mask;
    this.pc = pc;
    const tr = this.trace;
    const s = tr ? tr.beginStep(w.id, pc, m, stack.length) : this.steps - 1;
    this.step = s;
    const R = w.regs;
    const baseCost = this.baseCost[pc];
    let cost = baseCost;
    let units = 0;
    top.pc = pc + 1;
    try {
      switch (ins.op) {
        case 'check':
          this.readBase(w, ins.reg, m);
          break;
        case 'mov': {
          const d = ins.dst * 32;
          const a = this.readBase(w, ins.a, m);
          for (let l = 0; l < 32; l++) if ((m >>> l) & 1) R[d + l] = R[a + l];
          break;
        }
        case 'bin': {
          const { fn, float } = ins;
          const uns = ins.unsigned === true;
          const d = ins.dst * 32;
          const a = this.readBase(w, ins.a, m);
          const b = this.readBase(w, ins.b, m);
          for (let l = 0; l < 32; l++) if ((m >>> l) & 1) R[d + l] = binOp(fn, float, R[a + l], R[b + l], uns);
          break;
        }
        case 'mad': {
          const d = ins.dst * 32;
          const a = this.readBase(w, ins.a, m);
          const b = this.readBase(w, ins.b, m);
          const c = this.readBase(w, ins.c, m);
          for (let l = 0; l < 32; l++) if ((m >>> l) & 1) R[d + l] = madOp(ins.float, R[a + l], R[b + l], R[c + l]);
          break;
        }
        case 'un': {
          const d = ins.dst * 32;
          const a = this.readBase(w, ins.a, m);
          for (let l = 0; l < 32; l++) if ((m >>> l) & 1) R[d + l] = unOp(ins.fn, ins.float, R[a + l]);
          break;
        }
        case 'cvt': {
          const d = ins.dst * 32;
          const a = this.readBase(w, ins.a, m);
          for (let l = 0; l < 32; l++) if ((m >>> l) & 1) R[d + l] = cvtOp(ins.fn, R[a + l]);
          break;
        }
        case 'math': {
          const d = ins.dst * 32;
          const a = this.readBase(w, ins.a, m);
          for (let l = 0; l < 32; l++) if ((m >>> l) & 1) R[d + l] = mathOp(ins.fn, R[a + l]);
          break;
        }
        case 'ld':
        case 'st':
        case 'atom':
          if (ins.space === 'global') {
            const extra = this.globalAccess(w, ins, m);
            units = extra.sectors;
            cost += extra.cycles;
          } else {
            units = this.sharedAccess(w, ins, m);
            cost += units * COST.sharedWavefront;
            this.metrics.sharedCycles += units * COST.sharedWavefront;
          }
          break;
        case 'shfl':
        case 'syncwarp':
          this.requireFullWarp(w, ins, m);
          if (ins.op === 'shfl') this.shuffle(w, ins, m);
          else w.sync++;
          break;
        case 'bar':
          if (m !== w.live) this.divergedAt(w, m, '__syncthreads()');
          w.state = BAR;
          w.barPc = pc;
          w.barStep = s;
          break;
        case 'br':
          top.pc = ins.target;
          break;
        case 'cbr': {
          const c = this.readBase(w, ins.cond, m);
          let t = 0;
          for (let l = 0; l < 32; l++) if ((m >>> l) & 1 && R[c + l] !== 0) t |= 1 << l;
          const f = m & ~t;
          if (f === 0) top.pc = ins.t;
          else if (t === 0) top.pc = ins.f;
          else {
            this.metrics.divergentBranches++;
            tr?.divergences.push(s);
            const rpc = ins.join === -1 ? top.rpc : ins.join;
            if (rpc === top.rpc) stack.pop();
            else top.pc = rpc;
            if (ins.f !== rpc) stack.push({ pc: ins.f, rpc, mask: f });
            if (ins.t !== rpc) stack.push({ pc: ins.t, rpc, mask: t });
          }
          break;
        }
        case 'ret':
          for (const e of stack) e.mask &= ~m;
          w.live &= ~m;
          if (ins.early) {
            w.early |= m;
            w.earlyLine ||= ins.line;
          }
          break;
      }
    } catch (err) {
      // Keep the faulting step for replay without advancing the warp's clock.
      tr?.endStep(s, 0, w.clock, 0);
      if (err instanceof DivideByZero) {
        throw new Fail('runtime', 'integer division by zero');
      }
      if (err instanceof InvalidShift) throw new Fail('runtime', err.message);
      throw err;
    }
    if ('dst' in ins) w.initialized[ins.dst] |= m;
    if (baseCost > COST.issue) {
      if (ins.op === 'shfl') this.metrics.shuffleCycles += baseCost - COST.issue;
      else this.metrics.specialCycles += baseCost - COST.issue;
    }
    this.metrics.issued++;
    this.metrics.activeLanes += popcount(m);
    this.metrics.cycles += cost;
    w.clock += cost;
    this.lineCycles[ins.line] += cost;
    tr?.endStep(s, cost, w.clock, units);
    if (this.opts.inspect?.step === s) throw new Stop();
  }

  private divergedAt(w: Warp, m: number, what: string): never {
    const others = w.live & ~m;
    let where = '';
    for (let i = w.stack.length - 2; i >= 0; i--) {
      const e = w.stack[i];
      if (e.mask & others && e.pc >= 0 && e.pc < this.code.length) {
        where = ` (their next line is ${this.code[e.pc].line})`;
        break;
      }
    }
    const rule =
      what === '__syncthreads()'
        ? 'CUDA requires every thread of the block to reach the same __syncthreads(), so move it out of the branch.'
        : `This simulator requires every lane of the warp to reach the same ${what} call, so move it out of the branch.`;
    throw new Fail(
      'deadlock',
      `${what} on line ${this.code[this.pc].line} was reached by lanes ${laneList(m)} of warp ${w.index} while lanes ${laneList(others)} took another branch${where}. ${rule}`,
    );
  }

  private globalAccess(w: Warp, ins: MemoryInstr, m: number): { sectors: number; cycles: number } {
    const R = w.regs;
    const buf = this.buffers[ins.buf];
    const name = this.bufferNames[ins.buf];
    const isInt = this.bufferInt[ins.buf];
    const shadow = this.globalShadow[ins.buf];
    const idxBase = this.readBase(w, ins.idx, m);
    const valBase = ins.op === 'ld' ? 0 : this.readBase(w, ins.val, m);
    const tr = this.trace;
    const kind = ins.op === 'ld' ? READ : ins.op === 'st' ? WRITE : ATOMIC;
    let nsect = 0;
    let lanes = 0;
    let collisions = 0;
    const seen = this.scratch;
    const addrs = this.bankWords;
    let naddr = 0;
    for (let l = 0; l < 32; l++) {
      if (!((m >>> l) & 1)) continue;
      const idx = R[idxBase + l];
      if (idx < 0 || idx >= buf.length) {
        const verb = kind === READ ? 'read' : 'write';
        throw new Fail(
          'oob',
          `out-of-bounds ${verb}: ${name}[${idx}] but ${name} has ${buf.length} elements (${this.threadName(w.index, l)})`,
        );
      }
      lanes++;
      const sector = Math.floor((idx * 4) / SECTOR_BYTES);
      let found = false;
      for (let j = 0; j < nsect; j++) {
        if (seen[j] === sector) {
          found = true;
          break;
        }
      }
      if (!found) seen[nsect++] = sector;
      if (kind === ATOMIC) {
        let dup = false;
        for (let j = 0; j < naddr; j++) {
          if (addrs[j] === idx) {
            dup = true;
            break;
          }
        }
        if (dup) collisions++;
        else addrs[naddr++] = idx;
      }
      this.checkRace(shadow, idx, w, l, ins);
      const old = buf[idx];
      if (ins.op === 'ld') {
        R[ins.dst * 32 + l] = old;
        tr?.access(l, ins.buf, idx, READ, old, old);
      } else if (ins.op === 'st') {
        buf[idx] = R[valBase + l];
        tr?.access(l, ins.buf, idx, WRITE, old, buf[idx]);
      } else {
        buf[idx] = atomApply(ins.fn, !isInt, old, R[valBase + l]);
        R[ins.dst * 32 + l] = old;
        tr?.access(l, ins.buf, idx, ATOMIC, old, buf[idx]);
      }
    }
    const metrics = this.metrics;
    metrics.globalRequests++;
    metrics.globalSectors += nsect;
    metrics.globalIdealSectors += Math.ceil((lanes * 4) / SECTOR_BYTES);
    metrics.atomicCollisions += collisions;
    const cycles = nsect * COST.globalSector + collisions * COST.atomicCollision;
    metrics.globalCycles += cycles;
    return { sectors: nsect, cycles };
  }

  /** Returns the number of wavefronts the access needs. */
  private sharedAccess(w: Warp, ins: MemoryInstr, m: number): number {
    const R = w.regs;
    const arr = this.shared[ins.buf];
    const mem = this.sharedMem;
    const idxBase = this.readBase(w, ins.idx, m);
    const valBase = ins.op === 'ld' ? 0 : this.readBase(w, ins.val, m);
    const tr = this.trace;
    const kind = ins.op === 'ld' ? READ : ins.op === 'st' ? WRITE : ATOMIC;
    const counts = this.bankCount;
    const words = this.bankWords;
    counts.fill(0);
    let wavefronts = 0;
    for (let l = 0; l < 32; l++) {
      if (!((m >>> l) & 1)) continue;
      const idx = R[idxBase + l];
      if (idx < 0 || idx >= arr.size) {
        const verb = kind === READ ? 'read' : 'write';
        throw new Fail(
          'oob',
          `out-of-bounds shared ${verb}: ${sharedName(arr, idx)} is outside ${arr.name}, which has ${arr.size} elements (${this.threadName(w.index, l)})`,
        );
      }
      const word = arr.offset + idx;
      const bank = word % BANKS;
      // Same word in a bank is a broadcast for loads and stores, but atomics serialize.
      let dup = false;
      if (kind !== ATOMIC) {
        for (let j = 0; j < counts[bank]; j++) {
          if (words[bank * 32 + j] === word) {
            dup = true;
            break;
          }
        }
      }
      if (!dup) {
        words[bank * 32 + counts[bank]] = word;
        counts[bank]++;
        if (counts[bank] > wavefronts) wavefronts = counts[bank];
      }
      this.checkRace(this.sharedShadow, word, w, l, ins);
      const old = mem[word];
      const enc = -(ins.buf + 1);
      if (ins.op === 'ld') {
        if (!this.sharedInit[word]) this.noteUninitialized(ins.line, arr, idx);
        R[ins.dst * 32 + l] = old;
        tr?.access(l, enc, idx, READ, old, old);
      } else if (ins.op === 'st') {
        mem[word] = R[valBase + l];
        this.sharedInit[word] = 1;
        tr?.access(l, enc, idx, WRITE, old, mem[word]);
      } else {
        if (!this.sharedInit[word]) this.noteUninitialized(ins.line, arr, idx);
        mem[word] = atomApply(ins.fn, arr.type === 'float', old, R[valBase + l]);
        this.sharedInit[word] = 1;
        R[ins.dst * 32 + l] = old;
        tr?.access(l, enc, idx, ATOMIC, old, mem[word]);
      }
    }
    this.metrics.sharedRequests++;
    this.metrics.sharedWavefronts += wavefronts;
    this.metrics.bankConflicts += Math.max(0, wavefronts - 1);
    return wavefronts;
  }

  private noteUninitialized(line: number, arr: SharedArray, idx: number): void {
    if (this.notedLines.has(line) || this.notes.length >= 3) return;
    this.notedLines.add(line);
    this.notes.push({
      severity: 'warning',
      message: `reads ${sharedName(arr, idx)} before any thread wrote it, and shared memory starts out as garbage`,
      line,
      col: 1,
    });
  }

  /** An empty slot or an access ordered before this lane can safely be replaced. */
  private ordered(sh: Shadow, slot: number, gt: number, w: Warp): boolean {
    const prev = sh.thread[slot];
    if (prev < 0 || prev === gt) return true;
    const tid = prev - this.block * this.threads;
    if (tid < 0) return false; // An earlier block, regardless of its barrier count.
    return sh.epoch[slot] < this.blockEpoch || ((tid >>> 5) === w.index && sh.sync[slot] < w.sync);
  }

  private readerSlot(sh: Shadow, first: number, gt: number, w: Warp): number {
    if (this.ordered(sh, first, gt, w)) return first;
    const base = this.block * this.threads;
    // A witness in a completed block stays unordered with every future block.
    if (sh.thread[first] < base) return -1;
    const second = first + 1;
    if (this.ordered(sh, second, gt, w)) return second;

    // An access cannot be by both lanes, and a warp barrier orders both.
    // Keep one witness per warp once two warps touch the word: only a block
    // barrier can order a subsequent access with both.
    const warpA = (sh.thread[first] - base) >>> 5;
    const warpB = (sh.thread[second] - base) >>> 5;
    return warpA === warpB && warpA !== w.index ? second : -1;
  }

  private checkRace(sh: Shadow, word: number, w: Warp, lane: number, ins: MemoryInstr): void {
    const gt = this.block * this.threads + w.index * 32 + lane;
    const base = sh.stride * word;
    const writer = base + 2;
    const first = ins.op === 'ld' ? writer : base;
    const end = ins.op === 'atom' ? writer + 1 : base + sh.stride;
    for (let i = first; i < end; i++) {
      if (!this.ordered(sh, i, gt, w)) {
        this.reportRace(sh, i, gt, word, ins);
        break;
      }
    }

    let slot = writer;
    if (ins.op === 'st') {
      sh.thread[base] = sh.thread[base + 1] = -1;
      if (sh.stride === 5) sh.thread[writer + 1] = sh.thread[writer + 2] = -1;
    } else {
      slot = this.readerSlot(sh, ins.op === 'ld' ? base : writer + 1, gt, w);
      if (slot < 0) return;
    }
    sh.thread[slot] = gt;
    sh.epoch[slot] = this.blockEpoch;
    sh.sync[slot] = w.sync;
    sh.pc[slot] = this.pc;
  }

  private reportRace(sh: Shadow, slot: number, gt: number, word: number, c: MemoryInstr): void {
    this.races++;
    if (this.raceFault) return;
    const verb = (ins: Instr) => (ins.op === 'ld' ? 'read' : ins.op === 'st' ? 'wrote' : 'atomically updated');
    const prev = sh.thread[slot];
    const p = this.code[sh.pc[slot]];
    const sameBlock = Math.floor(prev / this.threads) === this.block;
    const sameLine = p.line === c.line;
    const writeWrite = sameLine && p.op === 'st' && c.op === 'st';
    // A load and a store through the same index register on one line: `x[k] += v` or `x[k]++`.
    const inPlace = sameLine && p.op !== c.op && 'idx' in p && p.idx === c.idx;
    const hint =
      p.op === 'atom' || c.op === 'atom'
        ? `An atomic update does not order a plain access. Use atomics throughout or separate the accesses with ${sameBlock ? '__syncthreads()' : 'ordered kernel launches'}.`
        : inPlace
          ? 'Both threads update it in place at the same time, so the update has to be an atomic such as atomicAdd.'
          : !sameBlock
            ? writeWrite
              ? 'Blocks run in no fixed order, so if each block should write its own elements the index needs blockIdx, and if they all add into one place the update has to be an atomic.'
              : 'Blocks run in no fixed order and cannot wait for each other inside a kernel, so the update has to be an atomic.'
            : writeWrite
              ? 'Both threads wrote it from the same line, so if each thread should have its own element, check the index math and the bounds, and if they share it, let one thread write it or use an atomic.'
              : 'Put a __syncthreads() between them.';
    const name = c.space === 'global'
      ? `${this.bufferNames[c.buf]}[${word}]`
      : `shared ${sharedName(this.shared[c.buf], word - this.shared[c.buf].offset)}`;
    const message =
      `race on ${name}: ${this.globalThreadName(prev)} ${verb(p)} it on line ${p.line} and ` +
      `${this.globalThreadName(gt)} ${verb(c)} it on line ${c.line}, with nothing ordering the two. ${hint}`;
    this.raceFault = { kind: 'race', message, line: c.line, col: c.col, step: this.step };
  }

  private requireFullWarp(w: Warp, ins: Extract<Instr, { op: 'shfl' | 'syncwarp' }>, m: number): void {
    const base = this.readBase(w, ins.mask, m);
    let badLane = -1;
    for (let l = 0; l < 32; l++) {
      if (((m >>> l) & 1) && (w.regs[base + l] >>> 0) !== 0xffffffff) {
        badLane = l;
        break;
      }
    }
    if (badLane < 0 && m === w.exists) return;
    const name = ins.op === 'syncwarp' ? '__syncwarp' : `__shfl_${ins.mode === 'idx' ? '' : ins.mode + '_'}sync`;
    if (badLane >= 0) {
      const mask = (w.regs[base + badLane] >>> 0).toString(16).padStart(8, '0');
      throw new Fail(
        'runtime',
        `${name}: lane ${badLane} of warp ${w.index} passed mask 0x${mask}. ` +
          `This simulator only supports full-warp calls. Pass 0xffffffff in every lane and move the call outside divergent branches.`,
      );
    }
    const exited = w.exists & ~w.live;
    if (exited) {
      throw new Fail(
        'deadlock',
        `${name} names lanes ${laneList(exited)} of warp ${w.index} in its mask, but they already returned. ` +
          `Move the full-warp call before the return.`,
      );
    }
    this.divergedAt(w, m, name);
  }

  private shuffle(w: Warp, ins: Extract<Instr, { op: 'shfl' }>, m: number): void {
    const R = w.regs;
    const tmp = this.shflTmp;
    const width = ins.width;
    const valBase = this.readBase(w, ins.val, m);
    const argBase = this.readBase(w, ins.arg, m);
    for (let l = 0; l < 32; l++) {
      if (!((m >>> l) & 1)) continue;
      const arg = R[argBase + l] >>> 0;
      const base = l & ~(width - 1);
      let src: number;
      switch (ins.mode) {
        case 'idx': src = base + (arg & (width - 1)); break;
        case 'up': src = (l & (width - 1)) - arg < 0 ? l : l - arg; break;
        case 'down': src = (l & (width - 1)) + arg >= width ? l : l + arg; break;
        case 'xor': src = l ^ arg; if (src >= base + width || src < 0 || src > 31) src = l; break;
      }
      if (!((w.exists >>> src) & 1)) {
        throw new Fail(
          'runtime',
          `shuffle: lane ${l} of warp ${w.index} requested lane ${src}, but this partial warp has only lanes ${laneList(w.exists)}.`,
        );
      }
      tmp[l] = R[valBase + src];
    }
    for (let l = 0; l < 32; l++) if ((m >>> l) & 1) R[ins.dst * 32 + l] = tmp[l];
  }
}

function atomApply(fn: string, float: boolean, old: number, v: number): number {
  switch (fn) {
    case 'add': return float ? Math.fround(old + v) : (old + v) | 0;
    case 'sub': return float ? Math.fround(old - v) : (old - v) | 0;
    case 'max': return Math.max(old, v);
    case 'min': return Math.min(old, v);
    default: return v;
  }
}

/** tile[3][4] for 2D arrays, buf[7] for flat ones. */
export function sharedName(arr: SharedArray, idx: number): string {
  if (arr.dims.length === 0) return arr.name;
  if (arr.dims.length === 1 || idx < 0 || idx >= arr.size) return `${arr.name}[${idx}]`;
  const parts: number[] = [];
  let rest = idx;
  for (let d = arr.dims.length - 1; d >= 0; d--) {
    parts.unshift(rest % arr.dims[d]);
    rest = Math.floor(rest / arr.dims[d]);
  }
  return arr.name + parts.map((p) => `[${p}]`).join('');
}

export function simulate(k: KernelIR, launch: Launch, args: Arg[], opts?: SimOptions): SimResult {
  return new Machine(k, launch, args, opts).run();
}
