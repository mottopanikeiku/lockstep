import { describe, expect, it } from 'vitest';
import { attempt } from '../src/game/attempt';
import { LEVELS } from '../src/levels';
import { kernel, launch1d, run, zeros } from './helpers';

const map = LEVELS[0];
const oneThread = launch1d(1, 1);

describe('assignment sequencing', () => {
  it('reads the original lane before incrementing the Map destination', () => {
    const good = map.reference.replace('out[i]', 'out[i++]');
    expect(attempt(map, good).solved).toBe(true);
    const shifted = attempt(map, good.replace('a[i]', 'a[(i + 31) & 31]'));
    expect(shifted.problem).toMatchObject({ kind: 'wrong', line: 3 });
    expect(shifted.outputs[0].wrong).toHaveLength(32);
    expect(shifted.outputs[0].actual[0]).toBe(41);
  });

  it('snapshots register aliases before computing each destination exactly once', () => {
    const r = run(`__global__ void k(int* out) {
      int i = 0;
      out[i++] = i;
      out[i++] = i + 0;
      out[i++] += i;
      out[i++] += 3 * i;
      out[4] = i;
    }`, oneThread, [Float64Array.of(-1, -1, 10, 10, -1)]);
    expect(r.fault).toBeUndefined();
    expect([...r.buffers[0]]).toEqual([0, 1, 12, 19, 4]);
  });

  it('observes RHS writes before evaluating an index or reading a compound destination', () => {
    const r = run(`__global__ void k(int* out) {
      int i = 0;
      out[i + 1] = ++i;
      out[0] += (out[0] = 5);
    }`, oneThread, [zeros(3)]);
    expect([...r.buffers[0]]).toEqual([10, 0, 1]);
  });

  it('retains the pre-increment multiplicand and the fused rounding of +=', () => {
    const r = run(`__global__ void k(int i, float* out) {
      out[i++ - 4097] += i * 4097.0f;
    }`, oneThread, [4097, Float64Array.of(1e-10)]);
    expect(r.buffers[0][0]).toBe(16785410);
  });

  it('preserves earlier shared subscripts when a later subscript mutates them', () => {
    const r = run(`__global__ void k(int* out) {
      __shared__ int tile[3][3];
      int i = 1;
      tile[i][i++] = i;
      out[0] = tile[1][1];
      out[1] = i;
    }`, oneThread, [zeros(2)]);
    expect([...r.buffers[0]]).toEqual([1, 2]);
    expect(r.notes).toEqual([]);
  });
});

describe('discarded conditional arms', () => {
  it.each([
    ['a[typo]', /'typo' is not declared/],
    ['sqrtf()', /sqrtf\(\) takes 1 argument/],
    ['sqrtf((float)!(typo == 1))', /'typo' is not declared/],
    ['(typo ? 1 : 2)', /'typo' is not declared/],
    ['a[i][0]', /flat array/],
    ['a[0.5f]', /index must be an int/],
    ['a', /is a pointer/],
    ['a[i]++', /is const/],
    ['(i++ = 1)', /cannot be assigned to/],
    ['(out[i] %= 2)', /needs int operands/],
    ['~1.0f', /needs an int operand/],
    ['atomicAdd(&a[i], 1.0f)', /is const/],
    ['__shfl_sync(0.0f, i, 0)', /masks must be integers/],
    ['__shfl_sync(-1, i, 0, 3)', /shuffle width/],
    ['__syncthreads()', /does not return a value/],
  ] as const)('rejects %s even when the other arm would solve Map', (arm, message) => {
    const src = map.reference.replace('10.0f', `(true ? 10.0f : ${arm})`);
    expect(() => kernel(src)).toThrow(message);
  });

  it('checks a discarded true arm inside a compile-time array bound', () => {
    expect(() => kernel('__global__ void k() { __shared__ int s[false ? int(typo) : 4]; }')).toThrow(/'typo' is not declared/);
  });

  it('does not execute discarded loads, mutations, atomics, or arithmetic faults', () => {
    const r = run(`__global__ void k(int* out) {
      int i = 0;
      const int n = true ? 3 : 1 / 0;
      out[0] = true ? 7 : out[99] + i++;
      out[1] = false ? atomicAdd(&out[0], 5) : i;
      out[2] = true ? n : 1 << 32;
    }`, oneThread, [zeros(3)]);
    expect(r.fault).toBeUndefined();
    expect([...r.buffers[0]]).toEqual([7, 0, 3]);
  });

  it('does not turn a writable loop counter into a constant during entry folding', () => {
    const r = run(`__global__ void k(int* out) {
      for (int i = 0; true ? i++ < 2 : false; ) out[0] += i;
    }`, oneThread, [zeros(1)]);
    expect(r.buffers[0][0]).toBe(3);
  });
});

describe('line scoring', () => {
  it('does not let block markers in line comments hide the Map kernel', () => {
    const result = attempt(map, `// /*\n${map.reference}\n// */`);
    expect(result.score?.lines).toBe(3);
  });

  it('cannot hide Map from scoring with a comment-prefixed pragma', () => {
    const src = `/*note*/ #pragma unroll /*\n${map.reference}// */`;
    const a = attempt(map, src);
    expect(a.problem).toMatchObject({ kind: 'compile', line: 1, message: expect.stringContaining('multiline comments') });
    expect(a.score).toBeUndefined();
    expect(attempt(map, src.replace('unroll /*', 'unroll // /*')).score?.lines).toBe(3);
  });

  it('resumes after a real block, ignores directives inside it, and counts the macro definition', () => {
    const src = [
      '#include <cuda_runtime.h>',
      '/* note */ #pragma unroll /* ignored with the directive */',
      '#define OFFSET 10.0f // /*',
      '/*',
      '#define HIDDEN 1',
      '// */ __global__ void map(const float* a, float* out) {',
      '  int /* // */ i = threadIdx.x; /*',
      '     // still in block',
      '  */ out[i] = a[i] + OFFSET; // */',
      '  ; /* comment */',
      '}',
    ].join('\r\n');
    expect(attempt(map, src).score?.lines).toBe(4);
  });
});
