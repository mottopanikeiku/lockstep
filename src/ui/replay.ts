import type { KernelIR } from '../ir/ir';
import type { Launch } from '../sim/machine';
import { READ, type Trace } from '../sim/trace';

export type WarpStatus = 'idle' | 'run' | 'bar' | 'done';

export interface WarpView {
  index: number;
  status: WarpStatus;
  /** Lanes active in the warp's latest instruction. */
  mask: number;
  /** Lanes that have not returned. */
  live: number;
  exists: number;
  /** Source line of the warp's latest instruction (0 before it starts). */
  line: number;
  /** The warp issued the current step. */
  issuing: boolean;
}

export interface Access {
  lane: number;
  /** Global buffer index, or -(shared array + 1). */
  buf: number;
  idx: number;
  kind: number;
  value: number;
}

/**
 * Rebuilds memory contents and warp states at any step of a trace, moving
 * forward or backward through the write log.
 */
export class Replay {
  readonly warpsPerBlock: number;
  readonly threads: number;
  readonly blocks: number;
  readonly global: Float64Array[];
  private readonly shared: Float64Array[];
  private readonly sharedWrites: Uint32Array[];
  /** First most expensive completed memory instruction, or -1. */
  readonly peakAccess: number = -1;
  private cursor = -1;
  private readonly warpSteps: Int32Array[];
  private readonly retSteps: { step: number; live: number }[][];

  constructor(
    readonly kernel: KernelIR,
    readonly launch: Launch,
    initial: Float64Array[],
    readonly trace: Trace,
  ) {
    this.threads = launch.block.x * launch.block.y;
    this.warpsPerBlock = Math.ceil(this.threads / 32);
    this.blocks = launch.grid.x * launch.grid.y;
    this.global = initial.map((a) => Float64Array.from(a));
    const sharedBlocks = kernel.sharedWords ? this.blocks : 0;
    this.shared = Array.from({ length: sharedBlocks }, () => new Float64Array(kernel.sharedWords));
    this.sharedWrites = Array.from({ length: sharedBlocks }, () => new Uint32Array(kernel.sharedWords));
    const nwarps = this.blocks * this.warpsPerBlock;
    const counts = new Int32Array(nwarps);
    for (let s = 0; s < trace.steps; s++) counts[trace.warp[s]]++;
    this.warpSteps = Array.from(counts, (n) => new Int32Array(n));
    counts.fill(0);
    this.retSteps = Array.from({ length: nwarps }, () => []);
    const live = Array.from({ length: nwarps }, (_, w) => this.existsMask(w % this.warpsPerBlock));
    for (let s = 0; s < trace.steps; s++) {
      const w = trace.warp[s];
      this.warpSteps[w][counts[w]++] = s;
      if (trace.units[s] && (this.peakAccess < 0 || trace.cost[s] > trace.cost[this.peakAccess])) this.peakAccess = s;
      if (kernel.code[trace.pc[s]].op === 'ret') {
        live[w] &= ~trace.mask[s];
        this.retSteps[w].push({ step: s, live: live[w] >>> 0 });
      }
    }
  }

  existsMask(warpIndex: number): number {
    const n = Math.min(32, this.threads - warpIndex * 32);
    return n >= 32 ? 0xffffffff : ((1 << n) - 1) >>> 0;
  }

  blockOfStep(s: number): number {
    return Math.floor(this.trace.warp[s] / this.warpsPerBlock);
  }

  /** First step issued by any warp of a block, or -1. */
  firstStepOfBlock(block: number): number {
    let best = -1;
    for (let w = 0; w < this.warpsPerBlock; w++) {
      const steps = this.warpSteps[block * this.warpsPerBlock + w];
      if (steps.length && (best < 0 || steps[0] < best)) best = steps[0];
    }
    return best;
  }

  /** Skip arithmetic and unfinished instructions. Wrap so Next works just after Run. */
  nextAccess(step: number, direction: 1 | -1): number {
    if (this.peakAccess < 0) return -1;
    const { steps, units } = this.trace;
    if (step === -1 && direction === -1) step = 0;
    do {
      step = (step + direction + steps) % steps;
    } while (!units[step]);
    return step;
  }

  /** Bring memory to the state right after step `s` (-1 for the initial state). */
  seek(s: number): void {
    const t = this.trace;
    while (this.cursor < s) {
      const k = ++this.cursor;
      for (let a = t.accStart[k]; a < t.accStart[k + 1]; a++) this.apply(k, a, 1);
    }
    while (this.cursor > s) {
      const k = this.cursor--;
      // Repeated writes to one address must be undone in reverse lane order.
      for (let a = t.accStart[k + 1] - 1; a >= t.accStart[k]; a--) this.apply(k, a, -1);
    }
  }

  private apply(step: number, a: number, direction: 1 | -1): void {
    const t = this.trace;
    if (t.aKind[a] === READ) return;
    const buf = t.aBuf[a];
    const idx = t.aIdx[a];
    const value = direction === 1 ? t.aNew[a] : t.aOld[a];
    if (buf >= 0) {
      this.global[buf][idx] = value;
    } else {
      const block = this.blockOfStep(step);
      const word = this.kernel.shared[-buf - 1].offset + idx;
      this.shared[block][word] = value;
      this.sharedWrites[block][word] += direction;
    }
  }

  /** Both NaN and the simulator's initial integer pattern can be written deliberately. */
  sharedAt(block: number, word: number): number | undefined {
    return this.sharedWrites[block][word] ? this.shared[block][word] : undefined;
  }

  accesses(s: number): Access[] {
    const t = this.trace;
    const out: Access[] = [];
    if (s < 0 || s >= t.steps) return out;
    for (let a = t.accStart[s]; a < t.accStart[s + 1]; a++) {
      out.push({ lane: t.aLane[a], buf: t.aBuf[a], idx: t.aIdx[a], kind: t.aKind[a], value: t.aNew[a] });
    }
    return out;
  }

  /** The latest step ≤ s issued by a warp, or -1. */
  lastStep(warp: number, s: number): number {
    const steps = this.warpSteps[warp];
    let lo = 0;
    let hi = steps.length - 1;
    let found = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (steps[mid] <= s) {
        found = steps[mid];
        lo = mid + 1;
      } else hi = mid - 1;
    }
    return found;
  }

  warpsAt(s: number, block: number): WarpView[] {
    const t = this.trace;
    const out: WarpView[] = [];
    for (let w = 0; w < this.warpsPerBlock; w++) {
      const id = block * this.warpsPerBlock + w;
      const exists = this.existsMask(w);
      const last = this.lastStep(id, s);
      let live = exists;
      for (const r of this.retSteps[id]) if (r.step <= s) live = r.live;
      if (last < 0) {
        out.push({ index: w, status: 'idle', mask: exists, live, exists, line: 0, issuing: false });
        continue;
      }
      const ins = this.kernel.code[t.pc[last]];
      const release = t.release[last];
      let status: WarpStatus = 'run';
      if (ins.op === 'bar' && (release < 0 || release > s)) status = 'bar';
      else if (live === 0) status = 'done';
      out.push({ index: w, status, mask: t.mask[last], live, exists, line: ins.line, issuing: last === s });
    }
    return out;
  }
}
