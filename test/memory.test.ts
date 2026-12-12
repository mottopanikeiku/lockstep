import { describe, expect, it } from 'vitest';
import { simulate } from '../src/sim/machine';
import { accessCost, laneDetail, mapAccess } from '../src/ui/access';
import { Replay } from '../src/ui/replay';
import { iota, kernel, launch1d, oneWarp, run, zeros } from './helpers';

const copy = (index: string) => `__global__ void k(const float* a, float* out) {
  int t = threadIdx.x;
  out[t] = a[${index}];
}`;

function replay(src: string, ...args: Float64Array[]): Replay {
  const k = kernel(src);
  const result = simulate(k, oneWarp, args, { trace: true });
  return new Replay(k, oneWarp, args, result.trace!);
}

describe('memory paths in replay', () => {
  it('finds a misaligned load, groups its two partial sectors and wraps past non-memory steps', () => {
    const r = replay(copy('t + 1'), iota(33), zeros(32));
    const read = r.peakAccess;
    const write = r.nextAccess(read, 1);
    expect(mapAccess(r, write)).toMatchObject({ buf: 1, units: 4, cycles: 17 });
    expect(r.nextAccess(write, 1)).toBe(read);
    expect(r.nextAccess(read, -1)).toBe(write);
    const map = mapAccess(r, read)!;
    expect(map.groups.map((g) => g.words.size)).toEqual([7, 8, 8, 8, 1]);
    expect(map.groups[4].lanes[0]).toMatchObject({ lane: 31, idx: 32 });
    expect(accessCost(map)).toBe('1 issue + 5 sectors × 4 = 21 cycles');
  });

  it('counts one word for a broadcast but charges collisions on repeated global atomics', () => {
    const r = replay(copy('0'), iota(32), zeros(32));
    const load = mapAccess(r, r.nextAccess(r.trace.steps - 1, 1))!;
    expect(load.words).toBe(1);
    expect(accessCost(load)).toBe('1 issue + 1 sector × 4 = 5 cycles');
    const a = replay('__global__ void k(int* out) { atomicAdd(&out[threadIdx.x % 2], 1); }', zeros(2));
    expect(accessCost(mapAccess(a, a.peakAccess)!)).toBe('1 issue + 1 sector × 4 + 30 collisions × 4 = 125 cycles');
  });

  it('uses physical bank offsets and separates same-word broadcasts from serialized atomics', () => {
    const r = replay(`__global__ void k(int* out) {
      __shared__ int pad[3];
      __shared__ int s[64];
      int t = threadIdx.x;
      s[2 * t] = 0;
      __syncthreads();
      out[t] = s[0];
      __syncthreads();
      atomicAdd(&s[0], 1);
    }`, zeros(32));
    const write = r.nextAccess(r.trace.steps - 1, 1);
    const first = mapAccess(r, write)!;
    expect(first.groups.find((g) => g.id === 3)?.lanes.map((a) => a.lane)).toEqual([0, 16]);
    expect(accessCost(first)).toBe('1 issue + 2 wavefronts × 1 = 3 cycles');
    const read = mapAccess(r, r.nextAccess(write, 1))!;
    expect(read.groups[0]).toMatchObject({ id: 3, requests: 1 });
    expect(read.units).toBe(1);
    expect(laneDetail(read, read.groups[0], read.lanes[0])).toContain('1 word broadcast');
    const atom = mapAccess(r, r.peakAccess)!;
    expect(atom.groups[0]).toMatchObject({ id: 3, requests: 32 });
    expect(atom.units).toBe(32);
  });

  it('does not teach a many-writer race as a shared broadcast', () => {
    const r = replay('__global__ void k() { __shared__ int s; s = threadIdx.x; }');
    const m = mapAccess(r, r.peakAccess)!;
    expect(laneDetail(m, m.groups[0], m.lanes[0])).toContain('write race');
  });

  it('warns only the lanes writing the same word, not their neighbors in the sector', () => {
    const r = replay(copy('t').replace('out[t]', 'out[t == 1 ? 0 : t]'), iota(32), zeros(32));
    const store = mapAccess(r, r.nextAccess(-1, -1))!;
    const detail = (lane: number) => laneDetail(store, store.groups[0], store.lanes[lane]);
    expect(detail(0)).toContain('write race');
    expect(detail(1)).toContain('write race');
    expect(detail(7)).toContain('Lane 7 writes out[7]');
    expect(detail(7)).not.toContain('write race');
  });

  it('preserves deliberately written values when rewinding shared atomics, including the initial integer pattern', () => {
    const r = replay(`__global__ void k() {
      __shared__ int s;
      if (threadIdx.x == 0) s = -559038737;
      __syncthreads();
      atomicAdd(&s, 1);
    }`);
    r.seek(r.peakAccess);
    expect(r.sharedAt(0, 0)).toBe(-559038737 + 32);
    r.seek(r.peakAccess - 1);
    expect(r.sharedAt(0, 0)).toBe(-559038737);
    r.seek(-1);
    expect(r.sharedAt(0, 0)).toBeUndefined();
  });

  it('keeps sparse lane IDs and chooses the first equal-cost access before a fault', () => {
    const r = replay(`__global__ void k(const float* a, float* out) {
      int t = threadIdx.x;
      if (t == 7 || t == 31) out[t] = a[t];
      out[t] = a[t + 1];
    }`, iota(32), zeros(32));
    const first = r.nextAccess(-1, 1);
    const last = r.nextAccess(-1, -1);
    expect(r.peakAccess).toBe(first);
    expect(mapAccess(r, first)!.lanes.map((a) => a.lane)).toEqual([7, 31]);
    expect(mapAccess(r, last)).toMatchObject({ buf: 1, cycles: 9 });
    expect(r.nextAccess(last, 1)).toBe(first);
    expect(mapAccess(r, r.trace.steps)).toBeNull();
  });

  it('does not turn lanes recorded before a fault into a charged transfer', () => {
    const r = replay(copy('t + 20'), iota(40), zeros(32));
    expect(r.peakAccess).toBe(-1);
    expect(r.nextAccess(0, 1)).toBe(-1);
    const partial = mapAccess(r, r.trace.steps - 1)!;
    expect(partial.lanes.map((a) => a.lane)).toEqual(Array.from({ length: 20 }, (_, i) => i));
    expect(accessCost(partial)).toBe('Incomplete access · no cycles charged');
  });
});

describe('coalescing', () => {
  it('counts 32-byte sectors per warp access', () => {
    const sectorsFor = (index: string) => {
      const r = run(copy(index), oneWarp, [iota(1056), zeros(32)]);
      expect(r.fault).toBeUndefined();
      // The store to out[t] always takes 4 sectors.
      return r.metrics.globalSectors - 4;
    };
    expect(sectorsFor('t')).toBe(4);
    expect(sectorsFor('t + 1')).toBe(5);
    expect(sectorsFor('31 - t')).toBe(4);
    expect(sectorsFor('0')).toBe(1);
    expect(sectorsFor('2 * t')).toBe(8);
    expect(sectorsFor('32 * t')).toBe(32);
  });

  it('charges cycles per sector', () => {
    const fast = run(copy('t'), oneWarp, [iota(1024), zeros(32)]);
    const slow = run(copy('32 * t'), oneWarp, [iota(1024), zeros(32)]);
    // 28 more sectors at 4 cycles each, plus the multiply for 32 * t.
    expect(slow.metrics.cycles - fast.metrics.cycles).toBe((32 - 4) * 4 + 1);
    expect([...slow.buffers[1]]).toEqual(Array.from({ length: 32 }, (_, i) => 32 * i));
  });

  it('reports out-of-bounds accesses with the thread', () => {
    const r = run(copy('t + 20'), oneWarp, [iota(40), zeros(32)]);
    expect(r.fault).toMatchObject({ kind: 'oob', line: 3 });
    expect(r.fault!.message).toBe('out-of-bounds read: a[40] but a has 40 elements (thread 20)');
  });
});

const sharedRead = (decl: string, write: string, read: string) => `__global__ void k(float* out) {
  int t = threadIdx.x;
  __shared__ float s${decl};
  ${write} = 1.0f;
  __syncwarp();
  out[t] = ${read};
}`;

describe('bank conflicts', () => {
  const wavefronts = (decl: string, write: string, read: string) => {
    const r = run(sharedRead(decl, write, read), oneWarp, [zeros(32)]);
    expect(r.fault).toBeUndefined();
    const t = r.trace!;
    for (let s = 0; s < t.steps; s++) {
      if (t.units[s] && r.trace!.accStart[s + 1] > r.trace!.accStart[s] && t.aBuf[t.accStart[s]] < 0 && t.aKind[t.accStart[s]] === 0) {
        return t.units[s];
      }
    }
    throw new Error('no shared read');
  };

  it('is conflict-free along a row', () => {
    expect(wavefronts('[32][32]', 's[t][t]', 's[0][t]')).toBe(1);
  });

  it('serializes a column of a 32-wide tile', () => {
    expect(wavefronts('[32][32]', 's[t][t]', 's[t][0]')).toBe(32);
  });

  it('padding the row to 33 removes the conflict', () => {
    expect(wavefronts('[32][33]', 's[t][t]', 's[t][0]')).toBe(1);
  });

  it('broadcasts one word to every lane', () => {
    expect(wavefronts('[32]', 's[t]', 's[0]')).toBe(1);
  });

  it('two-way conflict for stride 2', () => {
    expect(wavefronts('[64]', 's[2 * t]', 's[2 * t]')).toBe(2);
  });

  it('adds one cycle per extra wavefront', () => {
    // Write and read the same column: 32-way in both directions without padding.
    const a = run(sharedRead('[32][33]', 's[t][0]', 's[t][0]'), oneWarp, [zeros(32)]);
    const b = run(sharedRead('[32][32]', 's[t][0]', 's[t][0]'), oneWarp, [zeros(32)]);
    expect(b.metrics.bankConflicts - a.metrics.bankConflicts).toBe(31 + 31);
    expect(b.metrics.cycles - a.metrics.cycles).toBe(31 + 31);
  });
});

describe('atomics', () => {
  it('serializes lanes that hit the same global address', () => {
    const src = `__global__ void k(int* out) { atomicAdd(&out[0], 1); }`;
    const r = run(src, launch1d(2, 64), [zeros(1)]);
    expect(r.buffers[0][0]).toBe(128);
    expect(r.metrics.atomicCollisions).toBe(4 * 31);
    expect(r.fault).toBeUndefined();
  });

  it('serializes shared atomics on one word', () => {
    const src = `__global__ void k(int* out) {
  __shared__ int c;
  if (threadIdx.x == 0) c = 0;
  __syncthreads();
  int old = atomicAdd(&c, 1);
  __syncthreads();
  if (threadIdx.x == 0) out[0] = c;
  out[1 + threadIdx.x] = old;
}`;
    const r = run(src, oneWarp, [zeros(33)]);
    expect(r.fault).toBeUndefined();
    expect(r.buffers[0][0]).toBe(32);
    expect([...r.buffers[0].subarray(1)].sort((x, y) => x - y)).toEqual(Array.from({ length: 32 }, (_, i) => i));
    expect(r.metrics.bankConflicts).toBe(31);
  });
});
