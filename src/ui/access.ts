import type { SharedArray } from '../ir/ir';
import { BANKS, COST, SECTOR_BYTES } from '../sim/cost';
import { sharedName } from '../sim/machine';
import { ATOMIC, READ, WRITE } from '../sim/trace';
import { contentWidth, fitCanvas, palette, type Palette } from './canvas';
import type { Access, Replay } from './replay';

export const SECTOR_WORDS = SECTOR_BYTES / 4;
export const KIND_COLOR = (p: Palette, kind: number) => (kind === READ ? p.read : kind === WRITE ? p.accent : p.atomic);

interface Destination {
  id: number;
  lanes: Access[];
  words: Set<number>;
  /** Distinct shared words, except that each atomic needs its own turn. */
  requests: number;
}

export interface AccessMap {
  buf: number;
  name: string;
  kind: number;
  lanes: Access[];
  groups: Destination[];
  words: number;
  shared: SharedArray | null;
  units: number;
  cycles: number;
}

/** A warp instruction touches one array. Group its recorded lanes once for both views. */
export function mapAccess(r: Replay, step: number): AccessMap | null {
  const t = r.trace;
  if (step < 0 || step >= t.steps || t.accStart[step] === t.accStart[step + 1]) return null;
  const lanes = r.accesses(step);
  const { buf, kind } = lanes[0];
  const shared = buf < 0 ? r.kernel.shared[-buf - 1] : null;
  const name = shared ? shared.name : r.kernel.params.find((p) => p.kind === 'buffer' && p.buf === buf)!.name;
  const byId = new Map<number, Destination>();
  let words = 0;
  for (const a of lanes) {
    const id = shared ? (shared.offset + a.idx) % BANKS : Math.floor(a.idx / SECTOR_WORDS);
    let d = byId.get(id);
    if (!d) {
      d = { id, lanes: [], words: new Set(), requests: 0 };
      byId.set(id, d);
    }
    d.lanes.push(a);
    if (!d.words.has(a.idx)) {
      d.words.add(a.idx);
      words++;
    }
    d.requests = kind === ATOMIC ? d.lanes.length : d.words.size;
  }
  const groups = [...byId.values()].sort((a, b) => a.id - b.id);
  return { buf, name, kind, lanes, groups, words, shared, units: t.units[step], cycles: t.cost[step] };
}

const count = (n: number, unit: string) => `${n} ${unit}${n === 1 ? '' : 's'}`;

export function accessCost(m: AccessMap): string {
  // A fault can interrupt the lane loop before the simulator charges the instruction.
  if (!m.units) return 'Incomplete access · no cycles charged';
  const units = m.shared ? `${count(m.units, 'wavefront')} × ${COST.sharedWavefront}` : `${count(m.units, 'sector')} × ${COST.globalSector}`;
  const collisions = !m.shared && m.kind === ATOMIC ? m.lanes.length - m.words : 0;
  const extra = collisions ? ` + ${count(collisions, 'collision')} × ${COST.atomicCollision}` : '';
  return `${COST.issue} issue + ${units}${extra} = ${m.cycles} cycles`;
}

export function bankSummary(wavefronts: number, atomic: boolean): string {
  if (atomic) return `${count(wavefronts, 'atomic')} in the busiest bank`;
  return wavefronts === 1 ? 'no bank conflict' : `${wavefronts}-way bank conflict`;
}

export function laneDetail(m: AccessMap, d: Destination, a: Access): string {
  const verb = m.kind === READ ? 'reads' : m.kind === WRITE ? 'writes' : 'atomically updates';
  const address = m.shared ? sharedName(m.shared, a.idx) : `${m.name}[${a.idx}]`;
  const route = m.shared
    ? `shared word ${m.shared.offset + a.idx} → bank ${d.id}`
    : `+${a.idx * 4} B → sector ${d.id}, word ${a.idx % SECTOR_WORDS}`;
  let use = m.shared ? count(d.words.size, 'word') : `${d.words.size}/${SECTOR_WORDS} words used`;
  if (m.kind === WRITE && d.lanes.some((other) => other.idx === a.idx && other.lane !== a.lane)) use += ' · write race';
  if (m.shared && m.kind === ATOMIC) use = count(d.requests, 'atomic');
  if (m.shared && m.kind === READ && d.words.size === 1 && d.lanes.length > 1) use = '1 word broadcast';
  return `Lane ${a.lane} ${verb} ${address} · ${route} · ${count(d.lanes.length, 'lane')}, ${use}`;
}

const LEFT = 48;
const HEIGHT = 88;
// At high sector counts, collapse each group to one bar rather than drawing subpixel words.
const wordWidth = (slot: number) => slot < 28 ? 0 : Math.min(14, (slot - 4) / SECTOR_WORDS);

/** The top rail always has 32 lane positions. The bottom rail shows only the
 * sectors touched, or all 32 bank positions for shared memory. */
export class AccessView {
  private readonly nav: HTMLElement;
  private readonly peak: HTMLButtonElement;
  private readonly chart: HTMLElement;
  private readonly note: HTMLElement;
  private readonly prevLane: HTMLButtonElement;
  private readonly nextLane: HTMLButtonElement;
  private readonly canvas: HTMLCanvasElement;
  private readonly cost: HTMLElement;
  private readonly detail: HTMLElement;
  private replay: Replay | null = null;
  private step = -1;
  private map: AccessMap | null = null;
  private selected = 0;
  private lane = 0;
  private playing = false;

  constructor(root: HTMLElement, onSeek: (step: number) => void) {
    this.nav = root.querySelector('.access-nav')!;
    this.peak = root.querySelector('#access-peak')!;
    this.chart = root.querySelector('.access-chart')!;
    this.note = root.querySelector('#access-note')!;
    this.prevLane = root.querySelector('#lane-prev')!;
    this.nextLane = root.querySelector('#lane-next')!;
    this.canvas = root.querySelector('canvas')!;
    this.cost = root.querySelector('.access-cost')!;
    this.detail = root.querySelector('.access-detail')!;
    this.peak.addEventListener('click', () => onSeek(this.replay!.peakAccess));
    root.querySelector('#access-prev')!.addEventListener('click', () => onSeek(this.replay!.nextAccess(this.step, -1)));
    root.querySelector('#access-next')!.addEventListener('click', () => onSeek(this.replay!.nextAccess(this.step, 1)));
    this.prevLane.addEventListener('click', () => this.select(this.selected - 1));
    this.nextLane.addEventListener('click', () => this.select(this.selected + 1));
    this.canvas.addEventListener('pointermove', (e) => {
      if (e.pointerType === 'mouse' && e.offsetY < 28) this.point(e);
    });
    this.canvas.addEventListener('click', (e) => this.point(e));
    this.canvas.addEventListener('keydown', (e) => {
      if (!this.map || e.altKey) return;
      const last = this.map.lanes.length - 1;
      const moves: Record<string, number> = {
        ArrowLeft: this.selected - 1, ArrowDown: this.selected - 1,
        ArrowRight: this.selected + 1, ArrowUp: this.selected + 1, Home: 0, End: last,
      };
      if (!(e.key in moves)) return;
      e.preventDefault();
      this.select(Math.max(0, Math.min(last, moves[e.key])));
    });
  }

  private point(e: MouseEvent): void {
    const m = this.map!;
    const x = e.offsetX - LEFT;
    const width = this.canvas.clientWidth - LEFT;
    if (x < 0 || x >= width) return;
    if (e.offsetY < 28) {
      const lane = Math.floor(x * 32 / width);
      this.select(m.lanes.findIndex((a) => a.lane === lane));
    } else if (e.offsetY >= 52) {
      const slot = width / (m.shared ? BANKS : m.groups.length);
      const i = Math.floor(x / slot);
      const d = m.shared ? m.groups.find((g) => g.id === i) : m.groups[i];
      if (!d) return;
      const cell = wordWidth(slot);
      if (!m.shared && cell && e.offsetY < 70) {
        const word = Math.floor((x - (i + 0.5) * slot) / cell + SECTOR_WORDS / 2);
        const hit = d.lanes.find((a) => a.idx % SECTOR_WORDS === word);
        if (hit) this.select(m.lanes.indexOf(hit));
      } else if (!d.lanes.includes(m.lanes[this.selected])) {
        this.select(m.lanes.indexOf(d.lanes[0]));
      }
    }
  }

  setRun(replay: Replay | null): void {
    this.replay = replay;
    this.map = null;
    this.lane = 0;
    this.chart.hidden = true;
    this.note.hidden = !replay;
    this.nav.hidden = !replay || replay.peakAccess < 0;
    this.note.textContent = this.nav.hidden
      ? 'No completed memory accesses in this run.'
      : 'Choose Peak to trace the costliest access, or Next to find the next load, store or atomic.';
    if (replay && replay.peakAccess >= 0) this.peak.textContent = `Peak · ${replay.trace.cost[replay.peakAccess]} cycles`;
  }

  // Keep the array grids still during playback. Pause or jump to follow a lane.
  setPlaying(on: boolean): void {
    this.playing = on;
    this.setStep(this.step, this.map);
  }

  setStep(step: number, map: AccessMap | null): void {
    this.step = step;
    this.map = map;
    this.chart.hidden = this.playing || !map?.units;
    this.note.hidden = !this.replay || !this.chart.hidden;
    if (this.playing || !map?.units) return;
    this.selected = Math.max(0, map.lanes.findIndex((a) => a.lane === this.lane));
    this.cost.textContent = `Step ${step + 1} · ${accessCost(map)}`;
    this.canvas.setAttribute('aria-valuemin', String(map.lanes[0].lane));
    this.canvas.setAttribute('aria-valuemax', String(map.lanes.at(-1)!.lane));
    this.draw(map);
  }

  private select(index: number): void {
    const m = this.map!;
    if (index < 0 || index >= m.lanes.length) return;
    // The displayed fallback on a sparse access may not be the lane we were following.
    this.lane = m.lanes[index].lane;
    if (this.selected === index) return;
    this.selected = index;
    this.draw(m);
  }

  private draw(m: AccessMap): void {
    const width = contentWidth(this.chart);
    const ctx = fitCanvas(this.canvas, width, HEIGHT);
    const p = palette();
    const color = KIND_COLOR(p, m.kind);
    const pitch = (width - LEFT) / 32;
    const slot = (width - LEFT) / (m.shared ? BANKS : m.groups.length);
    const selected = m.lanes[this.selected];
    this.prevLane.disabled = this.selected === 0;
    this.nextLane.disabled = this.selected === m.lanes.length - 1;
    ctx.font = `11px ${p.mono}`;
    ctx.textAlign = 'left';
    ctx.fillStyle = p.ink2;
    ctx.fillText('lane', 0, 20);
    ctx.fillText(m.shared ? 'bank' : 'sector', 0, 66);
    ctx.textAlign = 'center';
    for (let lane = 0; lane < 32; lane++) {
      const x = LEFT + (lane + 0.5) * pitch;
      ctx.fillStyle = p.rule;
      ctx.fillRect(x - pitch / 2 + 1, 14, pitch - 2, 7);
      if (m.shared) ctx.fillRect(x - pitch / 2 + 1, 58, pitch - 2, 8);
      if (lane === selected.lane || (lane % 8 === 0 && Math.abs(lane - selected.lane) * pitch > 16)) {
        ctx.fillStyle = lane === selected.lane ? p.ink : p.ink2;
        ctx.fillText(String(lane), Math.min(x, width - 7), 10);
      }
    }
    const cell = m.shared ? 0 : wordWidth(slot);
    let selectedTarget = 0;
    for (const [i, d] of m.groups.entries()) {
      const focus = d.lanes.includes(selected);
      const target = LEFT + ((m.shared ? d.id : i) + 0.5) * slot;
      const conflict = m.shared && d.requests > 1;
      ctx.globalAlpha = focus ? 1 : 0.55;
      for (const a of d.lanes) {
        if (a !== selected) this.path(ctx, a.lane, pitch, target, color, 1);
      }
      if (cell) {
        for (let j = 0; j < SECTOR_WORDS; j++) {
          const idx = d.id * SECTOR_WORDS + j;
          ctx.fillStyle = idx === selected.idx ? p.ink : d.words.has(idx) ? color : p.rule;
          ctx.fillRect(target + (j - SECTOR_WORDS / 2) * cell, 58, cell - 1, 8);
        }
      } else {
        ctx.fillStyle = conflict ? p.bad : color;
        ctx.fillRect(target - slot / 2 + 1, 58, slot - 2, 8);
        if (conflict) ctx.fillRect(target - slot / 2 + 1, 67, slot - 2, 2);
      }
      ctx.globalAlpha = 1;
      const digits = String(d.id).length;
      if (focus || slot >= (digits + 1) * 7) {
        ctx.fillStyle = focus ? p.ink : p.ink2;
        ctx.fillText(String(d.id), Math.min(target, width - 3.5 * digits), 82);
      }
      if (focus) {
        selectedTarget = target;
        const path = laneDetail(m, d, selected);
        this.detail.textContent = path;
        this.canvas.setAttribute('aria-valuenow', String(selected.lane));
        this.canvas.setAttribute('aria-valuetext', path);
      }
    }
    // Draw the chosen lane last, above any crossing routes.
    this.path(ctx, selected.lane, pitch, selectedTarget, p.ink, 2);
  }

  private path(ctx: CanvasRenderingContext2D, lane: number, pitch: number, target: number, color: string, weight: number): void {
    const x = LEFT + (lane + 0.5) * pitch;
    ctx.strokeStyle = ctx.fillStyle = color;
    ctx.fillRect(x - pitch / 2 + 1, 14, pitch - 2, 7);
    ctx.lineWidth = weight;
    ctx.beginPath();
    ctx.moveTo(x, 21);
    ctx.bezierCurveTo(x, 39, target, 40, target, 58);
    ctx.stroke();
  }
}
