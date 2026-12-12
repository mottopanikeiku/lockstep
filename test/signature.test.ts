import { expect, it } from 'vitest';
import { attempt } from '../src/game/attempt';
import { basics } from '../src/levels/basics';

const [map, zip, guard] = basics;

it('rejects a Map kernel that would solve by modifying its input', () => {
  const result = attempt(map, `__global__ void map(float* a, float* out) {
  int i = threadIdx.x;
  out[i] = (a[i] += 10.0f);
}`);
  expect(result.problem).toMatchObject({ kind: 'signature', message: `this level's kernel takes (const float* a, float* out)` });
  expect(result.sim).toBeUndefined();
  expect(result.score).toBeUndefined();
  expect(result.solved).toBe(false);
});

it('requires const data on the second input even if a const pointer only reads it', () => {
  const result = attempt(zip, zip.reference.replace('const float* b', 'float* const b'));
  expect(result.problem?.kind).toBe('signature');
});

it('accepts equivalent input qualifiers and const by-value scalars', () => {
  const src = guard.reference.replace('const float* a', 'float const* a').replace('int n', 'const int n');
  expect(attempt(guard, src).solved).toBe(true);
});
