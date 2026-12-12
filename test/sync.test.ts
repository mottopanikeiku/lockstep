import { describe, expect, it } from 'vitest';
import { iota, launch1d, oneWarp, run, zeros } from './helpers';

describe('barriers', () => {
  it('reports __syncthreads() inside a divergent branch as a deadlock', () => {
    const src = `__global__ void k(float* out) {
  int t = threadIdx.x;
  if (t < 16) {
    __syncthreads();
  }
  out[t] = 1.0f;
}`;
    const r = run(src, oneWarp, [zeros(32)]);
    expect(r.fault).toMatchObject({ kind: 'deadlock', line: 4 });
    expect(r.fault!.message).toContain('lanes 0-15 of warp 0 while lanes 16-31 took another branch');
  });

  it('reports a barrier after some threads returned', () => {
    const src = `__global__ void k(const float* a, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  __shared__ float s[64];
  s[threadIdx.x] = a[i];
  __syncthreads();
  out[i] = s[63 - threadIdx.x];
}`;
    const r = run(src, launch1d(2, 64), [iota(100), zeros(100), 100]);
    expect(r.fault).toMatchObject({ kind: 'deadlock', line: 6 });
    expect(r.fault!.message).toContain('28 of them returned early on line 3');
  });

  it('tells a skipped barrier apart from an early return', () => {
    const src = `__global__ void k(float* out) {
  int t = threadIdx.x;
  if (t < 32) {
    __syncthreads();
  }
  out[t] = 1.0f;
}`;
    const r = run(src, launch1d(1, 128), [zeros(128)]);
    expect(r.fault).toMatchObject({ kind: 'deadlock', line: 4 });
    expect(r.fault!.message).toContain('96 of them (warps 1-3) finished the kernel without reaching it');
    expect(r.fault!.message).not.toContain('return');
  });

  it('reports warps waiting at different barriers', () => {
    const src = `__global__ void k(float* out) {
  if (threadIdx.x < 32) {
    __syncthreads();
  } else {
    __syncthreads();
  }
}`;
    const r = run(src, launch1d(1, 64), [zeros(1)]);
    expect(r.fault?.kind).toBe('deadlock');
    expect(r.fault!.message).toContain('(warp 0 on line 3, warp 1 on line 5)');
  });

  it('distinguishes separate barriers on one line, even at the same macro expansion site', () => {
    const split = 'if (i < 32) __syncthreads(); else __syncthreads();';
    const src = `__global__ void k() {
  int i = threadIdx.x;
  ${split}
}`;
    const launch = launch1d(1, 64);
    const r = run(src, launch, []);
    expect(r.fault).toMatchObject({ kind: 'deadlock', line: 3, col: 15 });
    expect(r.fault!.message).toContain('warp 0 on line 3, column 15');
    expect(r.fault!.message).toContain('warp 1 on line 3, column 37');
    const macro = `#define SPLIT ${split}\n` + src.replace(split, 'SPLIT');
    expect(run(macro, launch, []).fault?.kind).toBe('deadlock');
  });

  it('accepts a warp-uniform branch around work and charges the wait', () => {
    const src = `__global__ void k(float* out) {
  float x = 1.0f;
  if (threadIdx.x < 32) {
    for (int j = 0; j < 10; j++) x = sqrtf(x + 1.0f);
  }
  __syncthreads();
  out[threadIdx.x] = x;
}`;
    const r = run(src, launch1d(1, 64), [zeros(64)]);
    expect(r.fault).toBeUndefined();
    expect(r.metrics.barriers).toBe(1);
    expect(r.metrics.divergentBranches).toBe(0);
    expect(r.metrics.barrierWait).toBeGreaterThan(40);
    // Every cycle lands on a line, including the time warp 1 waits at the barrier.
    expect(r.lineCycles.reduce((a, b) => a + b, 0)).toBe(r.metrics.cycles);
    expect(r.lineCycles[6]).toBeGreaterThanOrEqual(r.metrics.barrierWait);
  });
});

describe('race detector', () => {
  it.each(['i < n', 'i == 0 || i == 32'])('keeps Guard readers from both warps when %s', (read) => {
    const guard = (sync: string) => `__global__ void guard(const float* a, float* out, int n) {
  int i = threadIdx.x;
  float v = 0.0f;
  if (${read}) v = out[0];
  ${sync}
  if (i < n) out[i] = a[i] + 10.0f + v;
}`;
    const launch = launch1d(1, 64);
    const r = run(guard('__syncwarp();'), launch, [iota(50), zeros(50), 50]);
    expect(r.fault).toMatchObject({ kind: 'race', line: 6 });
    expect(r.fault!.message).toContain('out[0]: thread 32 read it on line 4 and thread 0 wrote it');
    const ok = run(guard('__syncthreads();'), launch, [iota(50), zeros(50), 50]);
    expect(ok.fault).toBeUndefined();
    expect(ok.races).toBe(0);
    expect(ok.buffers[1]).toEqual(iota(50).map((x) => x + 10));
  });

  it('does not let a computed half-mask order a Map exchange across the two halves', () => {
    const map = (barrier: string) => run(`__global__ void map(const float* a, float* out) {
  int i = threadIdx.x;
  __shared__ float s[32];
  s[i] = a[i];
  ${barrier}
  out[i] = s[i ^ 16] - a[i ^ 16] + a[i] + 10.0f;
}`, oneWarp, [iota(32), zeros(32)]);
    expect(map('').races).toBe(32);
    for (const mask of ['0x0000ffff', '0xffffffff >> 16']) {
      const r = map(`__syncwarp(${mask});`);
      expect(r.fault).toMatchObject({ kind: 'runtime', line: 5 });
      expect(r.fault!.message).toContain('passed mask 0x0000ffff');
    }
    const ok = map('__syncwarp(0xffffffff);');
    expect(ok.fault).toBeUndefined();
    expect(ok.races).toBe(0);
    expect(ok.buffers[1]).toEqual(iota(32).map((v) => v + 10));
  });

  it('orders Guard reads before atomic updates only with a block barrier', () => {
    const guard = (sync: string) => run(`__global__ void guard(const float* a, float* out, int n) {
  int i = threadIdx.x;
  float v = 0.0f;
  if (i < n) v = out[0];
  ${sync}
  if (i < n) atomicAdd(&out[i], a[i] + 10.0f + v);
}`, launch1d(1, 64), [iota(50), zeros(50), 50]);
    for (const sync of ['', '__syncwarp();']) {
      const r = guard(sync);
      expect(r.fault).toMatchObject({ kind: 'race', line: 6 });
      expect(r.fault!.message).toContain('read it on line 4 and thread 0 atomically updated it');
    }
    const safe = guard('__syncthreads();');
    expect(safe.fault).toBeUndefined();
    expect(safe.buffers[1]).toEqual(iota(50).map((v) => v + 10));
  });

  it('retains an earlier plain read by an atomic writer when another lane also updates', () => {
    const r = run(`__global__ void k(int* out) {
  if (threadIdx.x == 0) { int v = out[0]; atomicAdd(out, v); }
  atomicAdd(out, 1);
}`, oneWarp, [zeros(1)]);
    expect(r.fault?.kind).toBe('race');
    expect(r.fault!.message).toContain('thread 0 read it on line 2 and thread 1 atomically updated it');
  });

  it('checks plain reads after shared atomics without racing atomic peers', () => {
    const read = (sync: string) => run(`__global__ void k(int* out) {
  __shared__ int s;
  if (threadIdx.x == 0) s = 0;
  __syncwarp();
  atomicAdd(&s, 1);
  ${sync}
  out[threadIdx.x] = s;
}`, oneWarp, [zeros(32)]);
    const r = read('');
    expect(r.fault).toMatchObject({ kind: 'race', line: 7 });
    expect(r.fault!.message).toContain('atomically updated it on line 5 and thread 0 read it');
    const safe = read('__syncwarp();');
    expect(safe.fault).toBeUndefined();
    expect(safe.buffers[0]).toEqual(new Float64Array(32).fill(32));
  });

  it('keeps a shared reader in the partial last warp across a fresh read by the writer', () => {
    const src = `__global__ void k() {
  __shared__ int pad, tile[2];
  int t = threadIdx.x;
  if (t == 0) tile[1] = 7;
  __syncthreads();
  int v = tile[1];
  __syncwarp();
  if (t == 0) tile[1] = tile[1] + v;
}`;
    const launch = launch1d(2, 33);
    const r = run(src, launch, []);
    expect(r.fault?.kind).toBe('race');
    expect(r.fault!.message).toContain('shared tile[1]: thread 32 of block 0 read it on line 6');
    expect(run(src.replace('__syncwarp()', '__syncthreads()'), launch, []).fault).toBeUndefined();
  });

  it('does not retire a global reader from another block at a block barrier', () => {
    const src = `__global__ void k(int* out) {
  int v = out[0];
  __syncthreads();
  if (blockIdx.x == 1 && threadIdx.x == 0) out[0] = v + 1;
}`;
    const r = run(src, launch1d(2, 33), [zeros(1)]);
    expect(r.fault?.kind).toBe('race');
    expect(r.fault!.message).toContain('thread 0 of block 0 read it on line 2 and thread 0 of block 1 wrote it');
  });

  it('does not let the last atomic hide another lane from a plain store', () => {
    const src = `__global__ void k(int* out) {
  int v = atomicAdd(out, 1);
  if (threadIdx.x == 31) out[0] = v;
}`;
    const r = run(src, oneWarp, [zeros(1)]);
    expect(r.fault?.kind).toBe('race');
    expect(r.fault!.message).toContain('atomically updated it on line 2 and thread 31 wrote it');
  });

  const rotate = (sync: string) => `__global__ void k(const float* a, float* out) {
  __shared__ float s[64];
  int t = threadIdx.x;
  s[t] = a[t];
  ${sync}
  out[t] = s[(t + 1) % 64];
}`;

  it('catches a missing __syncthreads()', () => {
    const r = run(rotate(''), launch1d(1, 64), [iota(64), zeros(64)]);
    expect(r.fault).toMatchObject({ kind: 'race', line: 6 });
    expect(r.fault!.message).toMatch(/^race on shared s\[1\]: thread 1 wrote it on line 4 and thread 0 read it on line 6/);
    expect(r.races).toBe(64);
  });

  it('is quiet once the barrier is there', () => {
    const r = run(rotate('__syncthreads();'), launch1d(1, 64), [iota(64), zeros(64)]);
    expect(r.fault).toBeUndefined();
    expect(r.buffers[1][63]).toBe(0);
    expect(r.buffers[1][0]).toBe(1);
  });

  it('treats lanes of one warp as unordered without __syncwarp()', () => {
    const src = (sync: string) => `__global__ void k(int* out) {
  __shared__ int s[32];
  s[threadIdx.x] = threadIdx.x;
  ${sync}
  out[threadIdx.x] = s[threadIdx.x ^ 1];
}`;
    expect(run(src(''), oneWarp, [zeros(32)]).fault?.kind).toBe('race');
    expect(run(src('__syncwarp();'), oneWarp, [zeros(32)]).fault).toBeUndefined();
  });

  it('flags many threads writing one shared word', () => {
    const src = `__global__ void k(int* out) {
  __shared__ int s;
  s = threadIdx.x;
  __syncthreads();
  out[0] = s;
}`;
    const r = run(src, oneWarp, [zeros(1)]);
    expect(r.fault?.kind).toBe('race');
    expect(r.fault!.message).toContain('Both threads wrote it from the same line');
  });

  it('points at blockIdx when every block writes the same elements', () => {
    const src = `__global__ void k(const float* a, float* out) {
  int i = threadIdx.x;
  out[i] = a[i] + 1.0f;
}`;
    const r = run(src, launch1d(2, 32), [iota(64), zeros(64)]);
    expect(r.fault?.kind).toBe('race');
    expect(r.fault!.message).toContain('thread 0 of block 0 wrote it on line 3 and thread 0 of block 1 wrote it on line 3');
    expect(r.fault!.message).toContain('the index needs blockIdx');
  });

  it('asks for an atomic when threads update one element in place', () => {
    const src = `__global__ void k(const int* a, int* hist) {
  hist[a[threadIdx.x]]++;
}`;
    const r = run(src, oneWarp, [zeros(32), zeros(4)]);
    expect(r.fault?.kind).toBe('race');
    expect(r.fault!.message).toContain('update it in place');
    expect(r.fault!.message).toContain('atomicAdd');
  });

  it('notes reads of shared memory nobody wrote', () => {
    const src = `__global__ void k(int* out) {
  __shared__ int s[32];
  out[threadIdx.x] = s[threadIdx.x];
}`;
    const r = run(src, oneWarp, [zeros(32)]);
    expect(r.notes[0]).toMatchObject({ line: 3, message: 'reads s[0] before any thread wrote it, and shared memory starts out as garbage' });
  });

  it('flags plain read-modify-write across blocks and accepts atomics', () => {
    const plain = `__global__ void k(const int* a, int* out) {
  if (threadIdx.x == 0) out[0] += a[blockIdx.x];
}`;
    const r = run(plain, launch1d(4, 32), [iota(4), zeros(1)]);
    expect(r.fault?.kind).toBe('race');
    expect(r.fault!.message).toContain('thread 0 of block 0 wrote it on line 2 and thread 0 of block 1 read it on line 2');
    expect(r.fault!.message).toContain('the update has to be an atomic');
    const atomic = plain.replace('out[0] += a[blockIdx.x]', 'atomicAdd(&out[0], a[blockIdx.x])');
    const ok = run(atomic, launch1d(4, 32), [iota(4), zeros(1)]);
    expect(ok.fault).toBeUndefined();
    expect(ok.buffers[1][0]).toBe(6);
  });

  it('allows one thread to read and write its own element', () => {
    const src = `__global__ void k(float* x) { x[threadIdx.x] = x[threadIdx.x] * 2.0f; }`;
    expect(run(src, oneWarp, [iota(32)]).fault).toBeUndefined();
  });
});
