import { writeFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { attempt } from '../src/game/attempt';
import { LEVELS, PAR } from '../src/levels';
import type { Par } from '../src/levels/types';

const scores: Record<string, Par> = {};

describe('reference solutions', () => {
  it.each(LEVELS.map((l) => [l.id, l] as const))('%s', (_, level) => {
    const a = attempt(level, level.reference);
    expect(a.problem).toBeUndefined();
    expect(a.warnings).toEqual([]);
    expect(a.solved).toBe(true);
    // The breakdown docs/cost-model.md describes adds up to the score.
    const m = a.sim!.metrics;
    expect(m.issued + m.specialCycles + m.shuffleCycles + m.globalCycles + m.sharedCycles + m.barrierWait).toBe(m.cycles);
    expect(a.sim!.lineCycles.reduce((x, y) => x + y, 0)).toBe(m.cycles);
    scores[level.id] = a.score!;
  });

  // UPDATE_PAR=1 npx vitest run test/levels.test.ts rewrites the table after a cost model change.
  it('match the par table', () => {
    if (process.env.UPDATE_PAR) {
      writeFileSync(new URL('../src/levels/par.json', import.meta.url), JSON.stringify(scores, null, 2) + '\n');
    } else {
      expect(scores).toEqual(PAR);
    }
  });
});

describe('starter code', () => {
  it.each(LEVELS.map((l) => [l.id, l] as const))('%s compiles but does not solve the level', (_, level) => {
    const a = attempt(level, level.starter);
    expect(a.compiled.ok).toBe(true);
    expect(a.solved).toBe(false);
  });
});

describe('levels', () => {
  it('have unique ids and par for each', () => {
    expect(new Set(LEVELS.map((l) => l.id)).size).toBe(LEVELS.length);
    expect(LEVELS).toHaveLength(20);
  });

  it('reject a kernel with the wrong signature', () => {
    const a = attempt(LEVELS[0], '__global__ void map(const float* a, int* out) { }');
    expect(a.problem).toMatchObject({ kind: 'signature', message: `this level's kernel takes (const float* a, float* out)` });
  });

  it('replay the counterexample when Map computes from the index alone', () => {
    const map = LEVELS[0];
    const a = attempt(map, map.reference.replace('a[i]', 'i'), { trace: true });
    expect(a.solved).toBe(false);
    expect(a.score).toBeUndefined();
    expect(a.problem).toMatchObject({ kind: 'wrong', line: 3 });
    expect(a.problem!.message).toContain('Second input');
    const input = a.inputs.a as Float64Array;
    expect(input.some((x) => x < 0)).toBe(true);
    expect(a.outputs[0].expected[0]).toBe(input[0] + 10);
    expect(a.outputs[0].actual[0]).toBe(10);
    expect(a.sim!.trace!.steps).toBeGreaterThan(0);
  });

  it('show faults on the second input but only score the first launch', () => {
    const map = LEVELS[0];
    const branch = map.reference.replace('out[i] =', 'if (a[i] < 0) out[i] = a[32]; else out[i] =');
    const failed = attempt(map, branch, { trace: true });
    expect(failed.problem).toMatchObject({ kind: 'oob', line: 3 });
    expect(failed.problem!.message).toContain('Second input');
    expect(failed.score).toBeUndefined();
    const solved = attempt(map, branch.replace('a[32]', 'a[i] + 10.0f'));
    expect(solved.solved).toBe(true);
    expect((solved.inputs.a as Float64Array)[0]).toBe(0);
    expect(solved.score?.cycles).toBe(solved.sim!.metrics.cycles);
  });

  it('keep a second-input warning even when fmaxf discards the uninitialized value', () => {
    const map = LEVELS[0];
    const src = map.reference.replace('out[i] = a[i]', `__shared__ float s[32];
  float x = a[i];
  if (x < 0.0f) x = fmaxf(x, s[i]);
  out[i] = x`);
    const first = attempt({ ...map, checkData: undefined }, src, { trace: true });
    const both = attempt(map, src, { trace: true });
    expect(both.solved).toBe(true);
    expect(both.warnings).toContainEqual(expect.objectContaining({ line: 5, message: expect.stringMatching(/^Second input: .*s\[2\]/) }));
    expect(both.sim!.notes).toEqual([]);
    expect(both.score).toEqual(first.score);
    expect(both.sim!.trace!.steps).toBe(first.sim!.trace!.steps);
    expect(both.inputs.a).toEqual(first.inputs.a);
  });

  it('distinguish adjacent float values in the error message', () => {
    const map = LEVELS[0];
    const a = attempt(map, map.reference.replace('10.0f', '10.000001f'));
    expect(a.problem?.message).toMatch(/^out\[0\] should be 10 but is 10\.\d+ \(6 wrong values\)$/);
  });

  it('report the first wrong value and point at the store', () => {
    const src = LEVELS[0].reference.replace('10.0f', '11.0f');
    const a = attempt(LEVELS[0], src);
    expect(a.problem).toMatchObject({ kind: 'wrong', line: 3, message: 'out[0] should be 10 but is 11 (32 wrong values)' });
    expect(a.outputs[0].wrong).toHaveLength(32);
  });
});
