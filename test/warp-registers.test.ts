import { describe, expect, it } from 'vitest';
import { attempt } from '../src/game/attempt';
import { LEVELS } from '../src/levels';
import { simulate } from '../src/sim/machine';
import { kernel, launch1d, oneWarp, run, stepsOnLine, zeros } from './helpers';

describe('warp registers', () => {
  it('rejects Map on the second input when only nonnegative lanes initialize offset', () => {
    const src = `__global__ void map(const float* a, float* out) {
  int i = threadIdx.x;
  float offset;
  if (a[i] >= 0.0f) offset = 0.0f;
  out[i] = a[i] + 10.0f + offset;
}`;
    const a = attempt(LEVELS[0], src, { trace: true });
    expect(a.solved).toBe(false);
    expect(a.score).toBeUndefined();
    expect(a.problem).toMatchObject({ kind: 'runtime', line: 5, message: expect.stringMatching(/Second input.*uninitialized local 'offset'/) });
    expect(attempt(LEVELS[0], src.replace('float offset;', 'float offset = 0.0f;')).solved).toBe(true);
  });

  it('rejects Map when a loop local was written only on the first trip', () => {
    const src = `__global__ void map(const float* a, float* out) {
  int i = threadIdx.x;
  for (int j = 0; j < 2; ++j) {
    float x;
    if (j == 0) x = 10.0f;
    out[i] = a[i] + x;
  }
}`;
    const a = attempt(LEVELS[0], src, { trace: true });
    expect(a.problem).toMatchObject({ kind: 'runtime', line: 6, message: expect.stringContaining("uninitialized local 'x' by lanes 0-31") });
    expect(a.score).toBeUndefined();
    expect(a.sim!.metrics.globalRequests).toBe(3); // First load/store and the second load.
    expect(a.sim!.lineCycles[4]).toBe(0);
  });

  it('clears only the lanes re-entering a declaration, including in snapshots', () => {
    const k = kernel(`__global__ void k(int* out) {
  int i = threadIdx.x;
  for (int j = 0; j < 1 + (i == 31); ++j) {
    int x;
    if (j == 0) x = i;
    out[i] = x;
  }
}`);
    const args = [zeros(32)];
    const r = simulate(k, oneWarp, args, { trace: true });
    expect(r.fault).toMatchObject({ line: 6, message: expect.stringContaining("uninitialized local 'x' by lane 31") });
    const step = stepsOnLine(r, k, 5).at(-1)!;
    const snapshot = simulate(k, oneWarp, args, { inspect: { step, warp: 0 } }).inspected!;
    const base = k.vars.find((v) => v.name === 'x')!.reg! * 32;
    expect(snapshot.regs[base + 30]).toBe(30);
    expect(snapshot.regs[base + 31]).toBeNaN();
  });

  it('keeps the read in a folded Map multiply-add without charging for the fault', () => {
    const src = LEVELS[0].reference.replace('out[i] = a[i] + 10.0f;', 'int x; out[i] = a[i] + (x * 0 + 10);');
    const a = attempt(LEVELS[0], src, { trace: true });
    expect(a.problem).toMatchObject({ kind: 'runtime', line: 3, message: expect.stringContaining("uninitialized local 'x' by lanes 0-31") });
    expect(a.score).toBeUndefined();
    const { trace, metrics } = a.sim!;
    expect(trace!.cost[a.problem!.step!]).toBe(0);
    expect(trace!.steps).toBe(metrics.issued + 1);
  });

  it('charges neither steps nor cycles for fresh lifetimes and successful folded reads', () => {
    const src = `__global__ void k(int* out) {
      for (int j = 0; j < 2; ++j) {
        int x;
        x = threadIdx.x;
        out[x] = 10 + 0 * x;
      }
    }`;
    const plain = src.replace('int x;', '').replace('for (', 'int x; for (').replace('10 + 0 * x', '10');
    const baseline = run(plain, oneWarp, [zeros(32)]);
    const r = simulate(kernel(src), oneWarp, [zeros(32)], { trace: true, maxSteps: baseline.metrics.issued });
    expect(r.fault).toBeUndefined();
    expect(r.buffers[0]).toEqual(zeros(32).fill(10));
    expect(r.metrics).toEqual(baseline.metrics);
    expect(r.trace!.steps).toBe(baseline.trace!.steps);
  });

  it.each(['i == 0 || x == 1', '!(i != 0 && x != 1)'])('reads x only on the required lanes of %s', (guard) => {
    const map = LEVELS[0];
    const src = map.reference.replace('out[i] =', `int x;
  if (i != 0) x = 1;
  if (${guard}) out[i] =`);
    expect(attempt(map, src).solved).toBe(true);
    expect(attempt(map, src.replace(`if (${guard})`, `bool ok = ${guard}; if (ok)`)).solved).toBe(true);
    const missing = attempt(map, src.replace('if (i != 0) x', 'if (i > 1) x'));
    expect(missing.problem).toMatchObject({ kind: 'runtime', line: 5, message: expect.stringContaining("uninitialized local 'x' by lane 1 ") });
  });

  it.each(['i == 0 || x != 0', '!(i != 0 && x == 0)'])('rejoins all lanes before a barrier guarded by %s', (guard) => {
    const src = `__global__ void map(const float* a, float* out) {
  int i = threadIdx.x;
  int x; x = i;
  if (${guard}) {
    __syncwarp();
    out[i] = a[i] + 10.0f;
  }
}`;
    expect(attempt(LEVELS[0], src).solved).toBe(true);
    expect(attempt(LEVELS[0], src.replace('x = i;', 'if (i != 0) x = i;')).solved).toBe(true);
    expect(attempt(LEVELS[0], src.replace('x = i;', 'if (i > 1) x = i;')).problem).toMatchObject({
      kind: 'runtime', message: expect.stringContaining("uninitialized local 'x' by lane 1 "),
    });
  });

  it('reads only the selected lanes and distinguishes explicit zero from an unwritten slot when inspecting', () => {
    const k = kernel(`__global__ void k(int seed, int* out) {
  int i = threadIdx.x, v;
  if (i < 31)
    v = seed;
  out[i] = i < 31 ? v : -1;
}`);
    const args = [0, zeros(32).fill(42)];
    const r = simulate(k, oneWarp, args, { trace: true });
    expect(r.fault).toBeUndefined();
    expect(r.buffers[0]).toEqual(zeros(32).fill(-1, 31));
    const step = stepsOnLine(r, k, 4)[0];
    const snapshot = simulate(k, oneWarp, args, { inspect: { step, warp: 0 } }).inspected!;
    const base = k.vars.find((v) => v.name === 'v')!.reg! * 32;
    expect(snapshot.regs[base + 30]).toBe(0);
    expect(snapshot.regs[base + 31]).toBeNaN();
  });

  it('checks lane 31 before an in-place update marks its destination written', () => {
    const r = run(`__global__ void k() {
  int x;
  if (threadIdx.x < 31) x = 1;
  x++;
}`, oneWarp, [], false);
    expect(r.fault).toMatchObject({ kind: 'runtime', line: 4, message: expect.stringContaining("uninitialized local 'x' by lane 31") });
  });

  it('keeps masks separate across blocks and warps and rejects the entire store before writing any lanes', () => {
    const r = run(`__global__ void k(int* out) {
  int i = threadIdx.x, v;
  if (blockIdx.x == 0 || i < 34) v = i + 1;
  out[blockIdx.x * blockDim.x + i] = v;
}`, launch1d(2, 36), [zeros(72)]);
    expect(r.fault).toMatchObject({ kind: 'runtime', line: 4, message: expect.stringContaining('lanes 2-3 of warp 1 in block 1') });
    expect([...r.buffers[0].subarray(32, 36)]).toEqual([33, 34, 35, 36]);
    expect(r.buffers[0].subarray(68)).toEqual(zeros(4));
  });

  it.each([
    'int x, y; y = x; out[i] = y;',
    'int x; int y = x;',
    'int x; x += 0;',
    'bool x; if (x || true) out[i] = 1;',
    'int x; out[i] = 10 + 0 * (x + 0u);',
    'int x; out[i] += x * 0;',
    'bool x; if (x) out[i] = 1;',
    'int x; out[i] = ~x;',
    'int x; out[i] = i * 2 + x;',
    'float x; out[i] = (int)x;',
    'float x; out[i] = sqrtf(x);',
    'int x; out[i] = out[x];',
    'int x; atomicAdd(&out[i], x);',
    'int x; __shared__ int s[32]; s[x] = i;',
    'int x; __shared__ int s[32]; s[i] = x;',
    'int x; __syncwarp(x);',
    'int x; __shfl_sync(~0u, x, i);',
    'int x; __shfl_sync(~0u, i, x);',
  ])('does not substitute zero in %s', (body) => {
    const r = run(`__global__ void k(int* out) { int i = threadIdx.x; ${body} }`, oneWarp, [zeros(32)], false);
    expect(r.fault).toMatchObject({ kind: 'runtime', message: expect.stringContaining("uninitialized local 'x'") });
  });
});

describe('rejected instructions', () => {
  it.each([
    ['__shfl_sync(0xffff, 1, 0);', 'passed mask'],
    ['int q = 1 / threadIdx.x;', 'division by zero'],
  ])('keeps the first fault available for replay without charging %s', (body, reason) => {
    const r = run(`__global__ void k() { ${body} }`, oneWarp, []);
    expect(r.fault).toMatchObject({ kind: 'runtime', step: 0, message: expect.stringContaining(reason) });
    expect(r.metrics).toMatchObject({ issued: 0, activeLanes: 0, cycles: 0, shuffleCycles: 0, specialCycles: 0 });
    expect(r.trace!.steps).toBe(1);
    expect(r.trace!.cost[0]).toBe(0);
    expect(r.lineCycles[1]).toBe(0);
  });

  it('preserves earlier costs and the warp clock when the last lane faults', () => {
    const r = run(`__global__ void k(float* out) {
  int i = threadIdx.x;
  float x = sqrtf(4.0f);
  out[i] = __shfl_sync(~0u, x, 0);
  int q = 1 / (31 - i);
}`, oneWarp, [zeros(32)]);
    expect(r.fault).toMatchObject({ kind: 'runtime', line: 5, message: 'integer division by zero' });
    expect(r.metrics).toMatchObject({ specialCycles: 3, shuffleCycles: 1, globalCycles: 16, cycles: 24 });
    expect(r.trace!.cost[r.fault!.step]).toBe(0);
    expect(r.trace!.clock[r.fault!.step]).toBe(r.metrics.cycles);
    expect(r.lineCycles.reduce((a, b) => a + b, 0)).toBe(r.metrics.cycles);
  });
});
