import { describe, expect, it } from 'vitest';
import { compile } from '../src/compile';
import { attempt } from '../src/game/attempt';
import { lex } from '../src/lang/lexer';
import { LEVELS } from '../src/levels';
import { launch1d, run, zeros } from './helpers';

const map = LEVELS.find((level) => level.id === 'map')!;
const exchange = `__global__ void map(const float* a, float* out) {
  int i = threadIdx.x;
  __shared__ float s[32];
  s[i] = a[i];
  __syncwarp(MASK);
  out[i] = s[i^16] - a[i^16] + a[i] + 10.0f;
}`;

describe('macro scope', () => {
  const half = '#define MASK (0xffffffffu >> 16)';
  const full = '#define MASK 0xffffffffu';

  it('does not let a later full mask authorize an earlier shared exchange', () => {
    const a = attempt(map, `${half}\n${exchange}\n#undef MASK\n${full}`);
    expect(a.solved).toBe(false);
    expect(a.problem).toMatchObject({ kind: 'runtime', line: 6, message: expect.stringContaining('passed mask 0x0000ffff') });
    expect(attempt(map, `${full}\n${exchange}\n#undef MASK`).solved).toBe(true);
  });

  it.each(['__shfl_sync', '__shfl_up_sync', '__shfl_down_sync', '__shfl_xor_sync'])(
    'checks the mask in force at the %s call', (name) => {
      const src = `__global__ void map(const float* a, float* out) {
  int i = threadIdx.x;
  out[i] = ${name}(MASK, a[i], ${name === '__shfl_sync' ? 'i' : '0'}) + 10.0f;
}`;
      const a = attempt(map, `${half}\n${src}\n#undef MASK\n${full}`);
      expect(a.problem).toMatchObject({ kind: 'runtime', line: 4, message: expect.stringContaining('passed mask 0x0000ffff') });
      expect(attempt(map, `${full}\n${src}`).solved).toBe(true);
    },
  );

  it('cannot fix an incorrect Map offset by redefining it after the kernel', () => {
    const src = `#define OFFSET 9.0f\n${map.reference.replace('10.0f', 'OFFSET')}\n#define OFFSET 10.0f`;
    const a = attempt(map, src);
    expect(a.problem?.kind).toBe('wrong');
    expect(a.outputs[0].wrong).toHaveLength(32);
    expect(a.outputs[0].actual[0]).toBe(9);
  });

  it.each([
    ['#include <cuda_runtime.h>', '#define OFFSET 9.0f', '#undef OFFSET\n#define OFFSET 10.0f', map.reference.replace('10.0f', 'OFFSET')],
    ['#pragma unroll', half, `#undef MASK\n${full}`, exchange],
  ])('rejects a comment spanning macro changes after %s', (directive, before, hidden, kernel) => {
    const a = attempt(map, `${before}\n${directive} /*\n${hidden}\n// */\n${kernel}`);
    expect(a.problem).toMatchObject({
      kind: 'compile', line: 2, col: directive.length + 2, message: expect.stringContaining('multiline comments'),
    });
    expect(a.score).toBeUndefined();
  });

  it.each(['#pragma message(R"TAG(")TAG")', "#pragma unroll 1'6"])(
    'does not let unsupported literals expose hidden directives after %s', (directive) => {
      const prefix = `${directive} /*\n#undef MASK\n${full}\n#undef OFFSET\n#define OFFSET 10.0f\n// */`;
      for (const kernel of [exchange, map.reference.replace('10.0f', 'OFFSET')]) {
        const result = attempt(map, `${half}\n#define OFFSET 9.0f\n${prefix}\n${kernel}`);
        expect(result.problem).toMatchObject({ kind: 'compile', line: 3 });
        expect(result.score).toBeUndefined();
      }
    },
  );

  it('validates directive comments before expanding even earlier macros', () => {
    const result = compile('#define BAD BAD\nBAD\n#pragma message("//") /*\n*/');
    expect(result).toMatchObject({ ok: false, error: { line: 3, message: expect.stringContaining('multiline comments') } });
  });

  it('rescans aliases at each use and restores the local name after #undef', () => {
    const r = run(`#define PAIR (X + X)
__global__ void k(int* out) {
  const int X = 2;
  out[0] = PAIR;
  /* width */ #define X 3
  const int before = PAIR;
  #define X 4
  out[1] = before;
  out[2] = PAIR;
  #undef X /* back to the variable */
  out[3] = PAIR;
}`, launch1d(1, 1), [zeros(4)]);
    expect([...r.buffers[0]]).toEqual([4, 6, 8, 4]);
  });

  it('reports an undefined alias at its use even if the name is defined later', () => {
    const r = compile(`#define ALIAS MASK
#define MASK ~0u
#undef MASK
__global__ void k() {
  __syncwarp(ALIAS);
}
#define MASK ~0u`);
    expect(r).toMatchObject({ ok: false, error: { line: 5, col: 14, message: expect.stringContaining("'MASK' is not declared") } });
  });

  it.each([
    ['#undef', /#undef needs a name/],
    ['#undef X Y', /#undef takes only a macro name/],
    ['#define OFFSET 9 /*\n*/', /multiline comments/],
    ['#undef OFFSET /*\n*/', /multiline comments/],
    ['#include <path//header.h> /*\n*/', /multiline comments/],
    ['#define A B\n#define B A\nA', /recursive macro/],
    ['#pragma pop_macro("MASK")', /restoring macros/],
    ['// ignore \\\n#undef MASK', /line continuations/],
  ] as const)('rejects unsupported preprocessing in %s', (src, message) => {
    expect(() => lex(src)).toThrow(message);
  });
});

describe('decimal float literals', () => {
  const next = 1 + 2 ** -23;
  it.each([
    ['1.0000000596046448f', next],
    ['1.000000059604644775390625f', 1],
    ['1.0000001788139343F', next],
    ['1000000178813934326171875e-24f', 1 + 2 ** -22],
    [`1.000000059604644775390625${'0'.repeat(130)}1f`, next],
    ['7.0064923216240854e-46f', 2 ** -149],
    ['340282356779733661637539395458142568447.0f', 2 ** 128 - 2 ** 104],
  ] as const)('rounds %s to the nearest binary32 value, ties to even', (literal, expected) => {
    expect(lex(literal).tokens[0].value).toBe(expected);
  });

  it('does not round a mask condition down to a false full-warp solve', () => {
    const a = attempt(map, exchange.replace('MASK', '1.0000000596046448f > 1.0f ? 0xffffu : ~0u'));
    expect(a.solved).toBe(false);
    expect(a.problem).toMatchObject({ kind: 'runtime', line: 5, message: expect.stringContaining('passed mask 0x0000ffff') });
  });
});

it('groups functional casts without treating their opening parenthesis as a C-style type', () => {
  const r = run(`__global__ void k(float* out) {
  int i = (const int)threadIdx.x;
  out[i] = (bool((int(threadIdx.x) - 1) < 0) ? -1.0f : (float(i) + 0.5f) * 2);
}`, launch1d(1, 3), [zeros(3)]);
  expect([...r.buffers[0]]).toEqual([-1, 3, 5]);
});
