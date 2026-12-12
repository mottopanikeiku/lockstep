import { describe, expect, it } from 'vitest';
import { kernel, launch1d, oneWarp, run, stepsOnLine, zeros } from './helpers';
import { simulate } from '../src/sim/machine';

const lanes = (lo: number, hi: number) => {
  let m = 0;
  for (let l = lo; l < hi; l++) m |= 1 << l;
  return m >>> 0;
};

describe('lockstep execution', () => {
  it('runs both sides of a divergent branch, then reconverges', () => {
    const src = `__global__ void k(int* out) {
  int t = threadIdx.x;
  int v;
  if (t < 8) v = 1;
  else v = 2;
  out[t] = v;
}`;
    const k = kernel(src);
    const r = simulate(k, oneWarp, [zeros(32)], { trace: true });
    const t = r.trace!;
    const maskOn = (line: number) => stepsOnLine(r, k, line).map((s) => t.mask[s]);
    expect(maskOn(4)).toContain(lanes(0, 8));
    expect(maskOn(5)).toContain(lanes(8, 32));
    expect(maskOn(6)).toEqual([lanes(0, 32)]);
    expect(stepsOnLine(r, k, 4).at(-1)!).toBeLessThan(stepsOnLine(r, k, 5)[0]);
    expect(r.metrics.divergentBranches).toBe(1);
    expect([...r.buffers[0]]).toEqual(Array.from({ length: 32 }, (_, i) => (i < 8 ? 1 : 2)));
  });

  it('handles nested divergence', () => {
    const src = `__global__ void k(int* out) {
  int t = threadIdx.x, v;
  if (t < 16) {
    if (t < 4) v = 1;
    else v = 2;
  } else v = 3;
  out[t] = v;
}`;
    const k = kernel(src);
    const r = simulate(k, oneWarp, [zeros(32)], { trace: true });
    const t = r.trace!;
    const maskOn = (line: number) => new Set(stepsOnLine(r, k, line).map((s) => t.mask[s]));
    expect(maskOn(4)).toContain(lanes(0, 4));
    expect(maskOn(5)).toContain(lanes(4, 16));
    expect(maskOn(6)).toContain(lanes(16, 32));
    expect([...maskOn(7)]).toEqual([lanes(0, 32)]);
    // base, outer else, outer then (parked at the inner join), inner else, inner then
    expect(Math.max(...t.depth.subarray(0, t.steps))).toBe(5);
  });

  it('keeps looping with fewer lanes as threads finish their trips', () => {
    const src = `__global__ void k(int* out) {
  int t = threadIdx.x, s = 0;
  for (int j = 0; j < t; j++)
    s += j;
  out[t] = s;
}`;
    const k = kernel(src);
    const r = simulate(k, oneWarp, [zeros(32)], { trace: true });
    const t = r.trace!;
    const body = stepsOnLine(r, k, 4).map((s) => t.mask[s]);
    expect(body).toHaveLength(31);
    expect(body[0]).toBe(lanes(1, 32));
    expect(body[30]).toBe(lanes(31, 32));
    expect(stepsOnLine(r, k, 5).map((s) => t.mask[s])).toEqual([lanes(0, 32)]);
    expect([...r.buffers[0]]).toEqual(Array.from({ length: 32 }, (_, i) => (i * (i - 1)) / 2 + 0));
  });

  it('reconverges lanes that break out of a loop early', () => {
    const src = `__global__ void k(int* out) {
  int t = threadIdx.x, s = 0;
  for (int j = 0; j < 32; j++) {
    if (j == t) break;
    s++;
  }
  out[t] = s;
}`;
    const k = kernel(src);
    const r = simulate(k, oneWarp, [zeros(32)], { trace: true });
    expect([...r.buffers[0]]).toEqual(Array.from({ length: 32 }, (_, i) => i));
    expect(stepsOnLine(r, k, 7).map((s) => r.trace!.mask[s])).toEqual([lanes(0, 32)]);
  });

  it('drops lanes that return and keeps going with the rest', () => {
    const src = `__global__ void k(int* out) {
  int t = threadIdx.x;
  if (t >= 20) return;
  out[t] = 1;
}`;
    const k = kernel(src);
    const r = simulate(k, oneWarp, [zeros(32)], { trace: true });
    expect(stepsOnLine(r, k, 4).map((s) => r.trace!.mask[s])).toEqual([lanes(0, 20)]);
    expect(r.buffers[0][19]).toBe(1);
    expect(r.buffers[0][20]).toBe(0);
  });

  it('only charges divergence when lanes of one warp disagree', () => {
    const uniform = `__global__ void k(float* out) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (threadIdx.x < 32) out[t] = expf(1.0f * t);
  else out[t] = sqrtf(1.0f * t);
}`;
    const split = uniform.replace('threadIdx.x < 32', 'threadIdx.x % 2 == 0');
    const a = run(uniform, launch1d(1, 64), [zeros(64)]);
    const b = run(split, launch1d(1, 64), [zeros(64)]);
    expect(a.metrics.divergentBranches).toBe(0);
    expect(b.metrics.divergentBranches).toBe(2);
    expect(b.metrics.issued).toBeGreaterThan(a.metrics.issued);
    expect(b.metrics.cycles).toBeGreaterThan(a.metrics.cycles);
    expect(a.metrics.activeLanes / a.metrics.issued).toBe(32);
  });

  it('computes 32-bit int and float arithmetic like the GPU', () => {
    const src = `__global__ void k(int* o, float* f) {
  int big = 2147483647;
  o[0] = big + 1;
  o[1] = -7 / 2;
  o[2] = -7 % 2;
  o[3] = (int)-2.7f;
  o[4] = 1 << 31;
  f[0] = 0.1f + 0.2f;
  f[1] = (float)16777217;
}`;
    const r = run(src, { grid: { x: 1, y: 1 }, block: { x: 1, y: 1 } }, [zeros(5), zeros(2)]);
    expect([...r.buffers[0]]).toEqual([-2147483648, -3, -1, -2, -2147483648]);
    expect(r.buffers[1][0]).toBe(Math.fround(Math.fround(0.1) + Math.fround(0.2)));
    expect(r.buffers[1][1]).toBe(16777216);
  });

  it.each(['(int)threadIdx.x', 'int(threadIdx.x)', 'static_cast<int>(threadIdx.x)'])(
    'uses signed arithmetic in a neighbor guard after %s',
    (cast) => {
      const k = kernel(`__global__ void k(const int* a, int* out) {
  int i = threadIdx.x;
  if (${cast} - 1 >= 0) out[i] = a[i - 1];
  else out[i] = -1;
}`);
      expect(k.warnings).toEqual([]);
      const r = simulate(k, launch1d(1, 4), [Float64Array.of(3, 7, 11, 15), zeros(4)]);
      expect(r.fault).toBeUndefined();
      expect([...r.buffers[1]]).toEqual([-1, 3, 7, 11]);
    },
  );

  it('casts wrapped bits to signed int but still promotes a mixed expression to unsigned', () => {
    const r = run(`__global__ void k(float* out) {
  out[0] = (int)(threadIdx.x - 1);
  out[1] = (int)(threadIdx.x - 3) / 2;
  out[2] = ((int)threadIdx.x - 3 + blockIdx.x) / 2;
  out[3] = (threadIdx.x * 0 + -3) / 2;
}`, launch1d(1, 1), [zeros(4)]);
    expect([...r.buffers[0]]).toEqual([-1, -1, 2147483648, 2147483648]);
  });

  it('keeps unsigned literals through folding, identities, casts and register operations', () => {
    const r = run(`#define ALL 0xffffffff
const float big = ALL;
__global__ void k(int* o, float* f) {
  int x = (int)threadIdx.x - 1;
  const int signedBits = ALL;
  const int top = 0x80000000 >> 31;
  const int half = ~0U / 2;
  o[0] = top;
  o[1] = half;
  o[2] = 4294967295u % 7;
  o[3] = 037777777777 >> 16;
  o[4] = signedBits >> 16u;
  o[5] = int(0xffffffffu) >> 16;
  o[6] = (x + 0u) >> 16;
  o[7] = (x * 1U) / 2;
  o[8] = (x / 1u) % 7;
  o[9] = (x * 2 + 0u) >> 16;
  o[10] = (x >> 1u) < 0;
  o[11] = min(ALL, 7);
  o[12] = max(7u, x) >> 16;
  o[13] = (o[14] = ALL) < 0;
  f[0] = big;
  f[1] = 0xffffffffu;
  f[2] = (float)(x | 0u);
  f[3] = (int)ALL;
}`, launch1d(1, 1), [zeros(15), zeros(4)]);
    expect(r.fault).toBeUndefined();
    expect([...r.buffers[0]]).toEqual([1, 2147483647, 3, 65535, -1, -1, 65535, 2147483647, 3, 65535, 1, 7, 65535, 1, -1]);
    expect([...r.buffers[1]]).toEqual([4294967296, 4294967296, 4294967296, -1]);
  });

  it('converts both constant and runtime Map conditionals to float before division', () => {
    const a = Float64Array.from({ length: 32 }, (_, i) => i);
    const r = run(`__global__ void map(const float* a, float* out, float* dynamic) {
  int i = threadIdx.x;
  out[i] = a[i] + 10.0f + (true ? 1 : 0.0f) / 2;
  dynamic[i] = a[i] + 10.0f + (i >= 0 ? 1 : 0.0f) / 2;
}`, oneWarp, [a, zeros(32), zeros(32)]);
    expect(r.fault).toBeUndefined();
    expect(r.buffers[1]).toEqual(a.map((v) => v + 10.5));
    expect(r.buffers[2]).toEqual(r.buffers[1]);
  });

  it('types both arms but evaluates only the chosen arm, including in constant expressions', () => {
    const r = run(`const float half = (false ? 0.0f : 1) / 2;
__global__ void k(float* out) {
  const float fromBits = true ? -1 : (1u / 0);
  const int mask = (false ? 0u : -1) >> 16;
  int x = 1;
  out[0] = half;
  out[1] = fromBits;
  out[2] = mask;
  out[3] = (true ? x : out[100]) / 2;
  out[4] = (false ? x++ : 1.0f) / 2;
  out[5] = x;
  out[6] = (true ? 1 : (false ? 0 : 0.0f)) / 2;
  out[7] = (true ? -1 : threadIdx.x) > 0 ? 3 : 1 / 0;
}`, launch1d(1, 1), [zeros(8)]);
    expect(r.fault).toBeUndefined();
    expect([...r.buffers[0]]).toEqual([0.5, 4294967296, 65535, 0.5, 0.5, 1, 0.5, 3]);
  });

  it('promotes a selected signed cast when the other arm is unsigned, even when folded', () => {
    const r = run(`__global__ void k(int* out) {
  int i = threadIdx.x;
  out[0] = ((true ? (int)threadIdx.x : threadIdx.x) - 1) / 2;
  out[1] = ((i >= 0 ? (int)threadIdx.x : threadIdx.x) - 1) / 2;
  out[2] = (false ? ~threadIdx.x : i - 1) >> 16;
  out[3] = (true ? i - 1 : (0 >> threadIdx.x)) >> 16;
  out[4] = (int)(true ? i - 1 : 0u) >> 16;
  out[5] = (true ? i - 1 : (i + 0u)) >> 16;
}`, launch1d(1, 1), [zeros(6)]);
    expect(r.fault).toBeUndefined();
    expect([...r.buffers[0]]).toEqual([2147483647, 2147483647, 65535, -1, -1, 65535]);
  });

  it('breaks binary32 multiply-add ties using the tail lost in binary64', () => {
    const r = run(`__global__ void k(float k, float* out) {
  out[0] = k * 4097.0f + 1.0e-10f;
  out[1] = k * 4097.0f + -1.0e-10f;
  out[2] = k * 4097.0f + 0.0f;
  out[3] = -k * 4097.0f + -1.0e-10f;
  out[4] = k * 4099.0f + -1.0e-10f;
  float product = k * 4097.0f;
  out[5] = product + 1.0e-10f;
}`, launch1d(1, 1), [4097, zeros(6)]);
    expect([...r.buffers[0]]).toEqual([16785410, 16785408, 16785408, -16785410, 16793602, 16785408]);
  });

  it('distinguishes the overflow midpoint from a fused result just below it', () => {
    // 31 * 1082401 = 2^25 - 1, so the exact product is 2^128 - 2^103.
    const r = run(`__global__ void k(float a, float b, float* out) {
  out[0] = a * b + -1.0f;
  out[1] = a * b + 1.0f;
  out[2] = -a * b + 1.0f;
}`, launch1d(1, 1), [31 * 2 ** 52, 1082401 * 2 ** 51, zeros(3)]);
    const max = 2 ** 128 - 2 ** 104;
    expect([...r.buffers[0]]).toEqual([max, Infinity, -max]);
  });

  it('rejects the Map correction for the double-rounded result on every lane', () => {
    const a = Float64Array.from({ length: 32 }, (_, i) => i);
    const r = run(`__global__ void map(const float* a, float* out, float* old, float k) {
  int i = threadIdx.x;
  float v = k * 4097.0f + 1.0e-10f;
  out[i] = a[i] + 10.0f + (v - 16785410.0f);
  old[i] = a[i] + 10.0f + (v - 16785408.0f);
}`, oneWarp, [a, zeros(32), zeros(32), 4097]);
    expect(r.fault).toBeUndefined();
    expect(r.buffers[1]).toEqual(a.map((v) => v + 10));
    expect(r.buffers[2]).toEqual(a.map((v) => v + 12));
  });

  it('preserves NaN and infinity in a zero multiply-add, with or without a temporary', () => {
    const src = `__global__ void map(const float* a, float* out, float* tmp, float* acc) {
  int i = threadIdx.x;
  out[i] = 0.0f * (1.0f / a[i]) + (a[i] + 10.0f);
  float product = 0.0f * (1.0f / a[i]);
  tmp[i] = product + (a[i] + 10.0f);
  float v = 1.0f;
  v += a[i] * 0.0f;
  acc[i] = v;
}`;
    const a = Float64Array.of(0, 1, -2, Infinity, -Infinity, NaN);
    const r = run(src, launch1d(1, a.length), [a, zeros(a.length), zeros(a.length), zeros(a.length)]);
    expect(r.fault).toBeUndefined();
    expect([...r.buffers[1]]).toEqual([NaN, 11, 8, Infinity, -Infinity, NaN]);
    expect(r.buffers[2]).toEqual(r.buffers[1]);
    expect([...r.buffers[3]]).toEqual([1, 1, 1, NaN, NaN, NaN]);
  });

  it('keeps the sign of zero in a reciprocal after a fused or folded product', () => {
    const r = run(`__global__ void k(const float* a, float* out) {
  out[0] = 1.0f / (0.0f * a[0] + -0.0f);
  out[1] = 1.0f / (0.0f * a[1] + -0.0f);
  out[2] = 1.0f / (0.0f * 1.0f + a[2]);
}`, launch1d(1, 1), [Float64Array.of(1, -1, -0), zeros(3)]);
    expect([...r.buffers[1]]).toEqual([Infinity, -Infinity, Infinity]);
  });

  it('treats threadIdx and friends as unsigned, like CUDA does', () => {
    const src = `__global__ void k(int* o, float* f) {
  int t = threadIdx.x;
  o[0] = threadIdx.x - 1 >= 0;
  o[1] = t - 1 >= 0;
  o[2] = (threadIdx.x - 2) / 2;
  o[3] = (t - 2) / 2;
  o[4] = threadIdx.x - 1;
  o[5] = min(threadIdx.x - 1, 5);
  o[6] = (threadIdx.x - 1) >> 28;
  f[0] = threadIdx.x - 1;
}`;
    const k = kernel(src);
    expect(k.warnings).toHaveLength(1);
    expect(k.warnings[0]).toMatchObject({ line: 3, message: expect.stringMatching(/^this comparison is always true in CUDA, because/) });
    const r = simulate(k, { grid: { x: 1, y: 1 }, block: { x: 1, y: 1 } }, [zeros(7), zeros(1)]);
    expect([...r.buffers[0]]).toEqual([1, 0, 2147483647, -1, -1, 5, 15]);
    expect(r.buffers[1][0]).toBe(4294967296);
  });

  it('reduces a warp with shuffles', () => {
    const src = `__global__ void k(const int* a, int* down, int* xr) {
  int t = threadIdx.x;
  int v = a[t], w = a[t];
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffff, v, off);
    w += __shfl_xor_sync(0xffffffff, w, off);
  }
  down[t] = v;
  xr[t] = w;
}`;
    const a = Float64Array.from({ length: 32 }, (_, i) => i + 1);
    const r = run(src, oneWarp, [a, zeros(32), zeros(32)]);
    expect(r.buffers[1][0]).toBe(528);
    expect([...r.buffers[2]].every((x) => x === 528)).toBe(true);
    expect(r.metrics.shuffleCycles).toBeGreaterThan(0);
  });

  it.each([
    ['__syncwarp(0)', 'lane 0', '0x00000000'],
    ['if (i < 16) __syncwarp(0xffff)', 'lane 0', '0x0000ffff'],
    ['__syncwarp(i == 31 ? 0x80000000 : 0xffffffff)', 'lane 31', '0x80000000'],
    ['__shfl_down_sync(i == 0 ? 0xffffffff : 0, i, 1)', 'lane 1', '0x00000000'],
    ['if (i < 16) __shfl_sync(0xffff, i, 0, 16)', 'lane 0', '0x0000ffff'],
  ])('rejects unsupported participant masks in %s', (call, lane, mask) => {
    const r = run(`__global__ void k() {
  int i = threadIdx.x;
  ${call};
}`, oneWarp, []);
    expect(r.fault).toMatchObject({ kind: 'runtime', line: 3 });
    expect(r.fault!.message).toContain(`${lane} of warp 0 passed mask ${mask}`);
    expect(r.fault!.message).toContain('0xffffffff in every lane');
  });

  it.each(['__syncwarp', '__shfl_sync', '__shfl_up_sync', '__shfl_down_sync', '__shfl_xor_sync'])(
    'checks literal, folded and lane-dependent masks in %s',
    (name) => {
      const args = name === '__syncwarp' ? '' : ', i, 1';
      const masks = [
        ['0x0000ffff', 0],
        ['0xffffffff >> 16', 0],
        ['0xffffffffu >> 16', 0],
        ['~0u >> 16', 0],
        ['~0U >> (i == 17 ? 16 : 0)', 17],
        ['(i == 31 ? (true ? -1 : 0u) >> 16 : -1)', 31],
      ] as const;
      for (const [mask, lane] of masks) {
        const r = run(`__global__ void k() {
  int i = threadIdx.x;
  ${name}(${mask}${args});
}`, oneWarp, []);
        expect(r.fault, mask).toMatchObject({ kind: 'runtime', line: 3 });
        expect(r.fault!.message, mask).toContain(`${name}: lane ${lane} of warp 0 passed mask 0x0000ffff`);
      }
    },
  );

  it('keeps unsigned shuffle values but respects a cast to signed before shifting', () => {
    const r = run(`__global__ void k(int* out) {
  __syncwarp((int)0xffffffff >> 16u);
  out[threadIdx.x] = __shfl_sync(~0u, 0xffffffffu, 0) >> 16;
}`, oneWarp, [zeros(32)]);
    expect(r.fault).toBeUndefined();
    expect(r.buffers[0]).toEqual(new Float64Array(32).fill(65535));
  });

  it('reports out-of-range register shift counts instead of wrapping them modulo 32', () => {
    const r = run('__global__ void k() { __syncwarp(~0u >> blockDim.x); }', oneWarp, []);
    expect(r.fault).toMatchObject({ kind: 'runtime', message: expect.stringContaining('shift count') });
  });

  it('accepts full masks with narrower shuffle width and a partial last warp', () => {
    const src = `__global__ void k(int* out) {
  int i = threadIdx.x;
  int mask = i == 0 ? -1 : 0xffffffff;
  __syncwarp(mask);
  out[i] = __shfl_sync(mask, i, 0, 16);
}`;
    const r = run(src, launch1d(1, 36), [zeros(36)]);
    expect(r.fault).toBeUndefined();
    expect([...r.buffers[0]]).toEqual(Array.from({ length: 36 }, (_, i) => i & ~15));
  });

  it.each([
    ['__shfl_sync(0xffffffff, i, 31)', 0, 31],
    ['__shfl_down_sync(0xffffffff, i, 1)', 3, 4],
    ['__shfl_xor_sync(0xffffffff, i, 4)', 0, 4],
  ] as const)('rejects nonexistent shuffle sources in a 36-thread block: %s', (call, lane, source) => {
    const r = run(`__global__ void k(int* out) {
  int i = threadIdx.x;
  out[i] = ${call};
}`, launch1d(1, 36), [zeros(36)]);
    expect(r.fault).toMatchObject({ kind: 'runtime', line: 3 });
    expect(r.fault!.message).toContain(`lane ${lane} of warp 1 requested lane ${source}`);
    expect(r.fault!.message).toContain('only lanes 0-3');
  });

  it('keeps the caller at a shuffle width boundary, including in a partial warp', () => {
    const r = run(`__global__ void k(int* out) {
  int i = threadIdx.x;
  out[i] = __shfl_down_sync(0xffffffff, i, 1, 4);
}`, launch1d(1, 36), [zeros(36)]);
    expect(r.fault).toBeUndefined();
    expect([...r.buffers[0].slice(32)]).toEqual([33, 34, 35, 35]);
  });

  it('reports missing lanes for a full-warp barrier instead of issuing it', () => {
    const split = run('__global__ void k() { if (threadIdx.x < 16) __syncwarp(); }', oneWarp, []);
    expect(split.fault?.kind).toBe('deadlock');
    expect(split.fault!.message).toContain('lanes 16-31 took another branch');
    const exited = run('__global__ void k() { if (threadIdx.x >= 16) return; __syncwarp(0xffffffff); }', oneWarp, []);
    expect(exited.fault?.kind).toBe('deadlock');
    expect(exited.fault!.message).toContain('lanes 16-31 of warp 0 in its mask, but they already returned');
  });

  it('reports a shuffle in divergent code', () => {
    const src = `__global__ void k(int* out) {
  int v = threadIdx.x;
  if (threadIdx.x < 16)
    v = __shfl_down_sync(0xffffffff, v, 1);
  out[threadIdx.x] = v;
}`;
    const r = run(src, oneWarp, [zeros(32)]);
    expect(r.fault).toMatchObject({ kind: 'deadlock', line: 4 });
    expect(r.fault!.message).toContain('lanes 16-31');
  });

  it('stops runaway kernels', () => {
    const src = `__global__ void k(int* out) { while (out[0] == 0) { } }`;
    const r = simulate(kernel(src), oneWarp, [zeros(1)], { maxSteps: 1000 });
    expect(r.fault?.kind).toBe('timeout');
  });

  it('reports integer division by zero at the line', () => {
    const src = `__global__ void k(int* out) {
  int z = threadIdx.x - threadIdx.x;
  out[0] = 5 / z;
}`;
    const r = run(src, oneWarp, [zeros(1)]);
    expect(r.fault).toMatchObject({ kind: 'runtime', line: 3 });
  });
});
