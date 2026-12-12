import type { BinaryOp, Expr, Program, Stmt } from '../lang/ast';
import { CompileError, suggest, type Diagnostic, type Loc } from '../lang/diagnostics';
import type {
  AtomFn,
  BinFn,
  ElemType,
  Instr,
  KernelIR,
  KernelParam,
  MathFn,
  SharedArray,
  ShflMode,
  Special,
  UnFn,
  ValType,
} from './ir';
import { binOp, cvtOp, DivideByZero, InvalidShift, unOp } from './ops';
import { postDominators } from './postdom';

/** Signed and unsigned expressions share register bits, not arithmetic or conversion rules. */
type ExprType = ValType | 'uint';
type Constant = { t: ExprType; c: number; reg?: undefined };
/** `read` follows a potentially unwritten local through identities until an instruction consumes it. */
type V = Constant | { t: ExprType; reg: number; c?: undefined; read?: Loc };
type Unary = Extract<Expr, { k: 'unary' }>;
type Call = Extract<Expr, { k: 'call' }>;

type Sym =
  | { k: 'var'; reg: number; t: ValType; isConst: boolean }
  /** `constexpr` is false for values we fold but C++ would not accept as an array size. */
  | { k: 'const'; value: number; t: ValType; constexpr: boolean }
  | { k: 'buffer'; buf: number; t: ElemType; isConst: boolean }
  | { k: 'shared'; arr: number; t: ElemType; dims: number[] };

type RegTarget = { k: 'reg'; reg: number; t: ValType };
type Memory = { k: 'mem'; space: 'global' | 'shared'; buf: number; t: ElemType };
type MemTarget = Memory & { indices: Expr[]; dims?: number[] };
type Target = RegTarget | MemTarget;
type LValue = RegTarget | (Memory & { idx: V });

type Term = { line: number; col: number } & (
  | { k: 'br'; to: number }
  | { k: 'cbr'; cond: number; t: number; f: number }
  /** `early` for a return statement, false for falling off the end of the kernel. */
  | { k: 'ret'; early: boolean }
);

interface Block {
  id: number;
  instrs: Instr[];
  term?: Term;
}

const BUILTIN_CONSTS: Record<string, { value: number; t: ValType; constexpr: boolean }> = {
  warpSize: { value: 32, t: 'int', constexpr: false },
  INFINITY: { value: Infinity, t: 'float', constexpr: true },
  HUGE_VALF: { value: Infinity, t: 'float', constexpr: true },
  FLT_MAX: { value: 3.4028234663852886e38, t: 'float', constexpr: true },
  INT_MAX: { value: 2147483647, t: 'int', constexpr: true },
  INT_MIN: { value: -2147483648, t: 'int', constexpr: true },
};

const SPECIAL_OBJECTS: Record<string, true> = { threadIdx: true, blockIdx: true, blockDim: true, gridDim: true };

type MathEntry =
  | { k: 'math'; fn: MathFn }
  | { k: 'un'; fn: UnFn; type: 'float' | 'any' }
  | { k: 'bin'; fn: 'min' | 'max'; type: 'float' | 'any' };

type Builtin =
  | (MathEntry & { t: ExprType })
  | { k: 'bar' | 'syncwarp'; t: null }
  | { k: 'atom'; fn: AtomFn; target: MemTarget; t: ElemType }
  | { k: 'shfl'; mode: ShflMode; width: number; t: ExprType };

const MATH: Record<string, MathEntry> = {
  expf: { k: 'math', fn: 'exp' },
  __expf: { k: 'math', fn: 'exp' },
  exp: { k: 'math', fn: 'exp' },
  logf: { k: 'math', fn: 'log' },
  __logf: { k: 'math', fn: 'log' },
  log: { k: 'math', fn: 'log' },
  sqrtf: { k: 'math', fn: 'sqrt' },
  sqrt: { k: 'math', fn: 'sqrt' },
  rsqrtf: { k: 'math', fn: 'rsqrt' },
  fabsf: { k: 'un', fn: 'abs', type: 'float' },
  fabs: { k: 'un', fn: 'abs', type: 'float' },
  abs: { k: 'un', fn: 'abs', type: 'any' },
  floorf: { k: 'un', fn: 'floor', type: 'float' },
  floor: { k: 'un', fn: 'floor', type: 'float' },
  ceilf: { k: 'un', fn: 'ceil', type: 'float' },
  ceil: { k: 'un', fn: 'ceil', type: 'float' },
  fminf: { k: 'bin', fn: 'min', type: 'float' },
  fmaxf: { k: 'bin', fn: 'max', type: 'float' },
  min: { k: 'bin', fn: 'min', type: 'any' },
  max: { k: 'bin', fn: 'max', type: 'any' },
};

const ATOMICS: Record<string, AtomFn> = {
  atomicAdd: 'add',
  atomicSub: 'sub',
  atomicMax: 'max',
  atomicMin: 'min',
  atomicExch: 'exch',
};

const SHUFFLES: Record<string, ShflMode> = {
  __shfl_down_sync: 'down',
  __shfl_up_sync: 'up',
  __shfl_xor_sync: 'xor',
  __shfl_sync: 'idx',
};

const KNOWN_CALLS = [
  ...Object.keys(MATH),
  ...Object.keys(ATOMICS),
  ...Object.keys(SHUFFLES),
  '__syncthreads',
  '__syncwarp',
];

const ARITH: Partial<Record<BinaryOp, BinFn>> = {
  '+': 'add',
  '-': 'sub',
  '*': 'mul',
  '/': 'div',
  '%': 'rem',
  '&': 'and',
  '|': 'or',
  '^': 'xor',
  '<<': 'shl',
  '>>': 'shr',
  '<': 'lt',
  '<=': 'le',
  '>': 'gt',
  '>=': 'ge',
  '==': 'eq',
  '!=': 'ne',
};

const COMPARISON: Record<string, true> = { '<': true, '<=': true, '>': true, '>=': true, '==': true, '!=': true };
const BITWISE: Record<string, true> = { '&': true, '|': true, '^': true, '<<': true, '>>': true };

const storageType = (t: ExprType): ValType => t === 'uint' ? 'int' : t;

function promote(a: ExprType, b: ExprType): 'int' | 'uint' | 'float' {
  if (a === 'float' || b === 'float') return 'float';
  return a === 'uint' || b === 'uint' ? 'uint' : 'int';
}

function arithmeticType(op: BinaryOp, l: ExprType, r: ExprType, at: Loc): ExprType {
  const t = promote(l, r);
  if (t === 'float' && BITWISE[op]) throw new CompileError(`'${op}' needs int operands, not float`, at);
  if (t === 'float' && op === '%') throw new CompileError(`'%' needs int operands; fmodf is not supported`, at);
  // Shift counts never change the signedness of the left operand.
  return op === '<<' || op === '>>' ? promote(l, 'int') : t;
}

function unaryType(e: Unary, operand: ExprType): ExprType {
  if (e.op === '&') throw new CompileError(`'&' is only allowed for atomic targets, like atomicAdd(&out[i], v)`, e.loc);
  if (e.op === '~' && operand === 'float') throw new CompileError(`'~' needs an int operand`, e.loc);
  return e.op === '!' ? 'bool' : promote('int', operand);
}

function isMul(e: Expr): e is Extract<Expr, { k: 'binary' }> {
  return e.k === 'binary' && e.op === '*';
}

class Lowerer {
  private blocks: Block[] = [];
  private layout: number[] = [];
  private cur!: Block;
  private scopes: Map<string, Sym>[] = [];
  private globals = new Map<string, Sym>();
  private nregs = 0;
  private vars: KernelIR['vars'] = [];
  private constRegs = new Map<string, number>();
  private consts: { reg: number; value: number }[] = [];
  private specialRegs = new Map<Special, number>();
  private shared: SharedArray[] = [];
  private sharedWords = 0;
  private params: KernelParam[] = [];
  private loops: { brk: number; cont: number }[] = [];
  /** Names that some statement assigns after declaration. */
  private assigned = new Set<string>();
  /** Registers of variables that get reassigned, so other variables must copy them. */
  private mutableRegs = new Set<number>();
  /** Locals declared without an initializer can be unwritten in any subset of lanes. */
  private uninitializedRegs = new Set<number>();

  constructor(private readonly warnings: Diagnostic[]) {}

  lower(prog: Program, lines: number): KernelIR {
    for (const g of prog.consts) {
      const value = this.constValue(g.init, true);
      if (value === undefined) throw new CompileError(`'${g.name}' needs a compile-time value`, g.loc);
      if (this.globals.has(g.name)) throw new CompileError(`'${g.name}' is declared twice`, g.loc);
      this.globals.set(g.name, { k: 'const', value: this.constConvert(value, g.type), t: g.type, constexpr: true });
    }
    const k = prog.kernel;
    this.cur = this.newBlock();
    this.layout.push(this.cur.id);
    this.scopes.push(new Map());
    let nbufs = 0;
    for (const p of k.params) {
      if (this.scopes[0].has(p.name)) throw new CompileError(`parameter '${p.name}' is declared twice`, p.loc);
      if (p.pointer) {
        if (p.type === 'bool') throw new CompileError('bool arrays are not supported; use int', p.loc);
        const buf = nbufs++;
        this.params.push({ kind: 'buffer', name: p.name, type: p.type, isConst: p.isConst, buf });
        this.scopes[0].set(p.name, { k: 'buffer', buf, t: p.type, isConst: p.isConst });
      } else {
        const reg = this.newReg();
        this.params.push({ kind: 'scalar', name: p.name, type: p.type, reg });
        this.scopes[0].set(p.name, { k: 'var', reg, t: p.type, isConst: p.isConst });
        this.vars.push({ name: p.name, type: p.type, reg });
      }
    }
    for (const s of k.body) collectAssigned(s, this.assigned);
    for (const p of this.params) if (p.kind === 'scalar' && this.assigned.has(p.name)) this.mutableRegs.add(p.reg);
    for (const s of k.body) this.stmt(s);
    this.terminate({ k: 'ret', early: false, ...k.end });
    this.scopes.pop();
    return {
      name: k.name,
      params: this.params,
      shared: this.shared,
      sharedWords: this.sharedWords,
      numRegs: this.nregs,
      consts: this.consts,
      specials: [...this.specialRegs].map(([which, reg]) => ({ reg, which })),
      vars: this.vars,
      code: this.flatten(),
      lines,
      warnings: this.warnings,
    };
  }

  // ---- blocks and registers ----

  private newBlock(): Block {
    const b: Block = { id: this.blocks.length, instrs: [] };
    this.blocks.push(b);
    return b;
  }

  /** Make `b` the current block, falling through from the previous one. */
  private place(b: Block, at: Loc): void {
    if (!this.cur.term) this.cur.term = { k: 'br', to: b.id, line: at.line, col: at.col };
    this.layout.push(b.id);
    this.cur = b;
  }

  private terminate(term: Term): void {
    if (!this.cur.term) this.cur.term = term;
  }

  /** Code after break/continue/return goes into a block nothing jumps to. */
  private startDeadBlock(): void {
    this.cur = this.newBlock();
    this.layout.push(this.cur.id);
  }

  private emit(ins: Instr): void {
    if (!this.cur.term) this.cur.instrs.push(ins);
  }

  private newReg(): number {
    return this.nregs++;
  }

  private constReg(t: ExprType, value: number): number {
    const key = `${t === 'float' ? 'f' : 'i'}${Object.is(value, -0) ? '-0' : value}`;
    let reg = this.constRegs.get(key);
    if (reg === undefined) {
      reg = this.newReg();
      this.constRegs.set(key, reg);
      this.consts.push({ reg, value });
    }
    return reg;
  }

  private reg(v: V): number {
    return v.reg !== undefined ? v.reg : this.constReg(v.t, v.c);
  }

  private localValue(t: ValType, reg: number, at: Loc): V {
    return this.uninitializedRegs.has(reg) ? { t, reg, read: at } : { t, reg };
  }

  /** If folding removes the consuming instruction, the source read must still happen. */
  private discard(v: V): void {
    if (v.reg !== undefined && v.read) this.emit({ op: 'check', reg: v.reg, ...v.read });
  }

  private into(v: V, dst: number, at: Loc): void {
    if (v.reg === dst) return this.discard(v);
    this.emit({ op: 'mov', dst, a: this.reg(v), ...at });
  }

  // ---- symbols ----

  private lookup(name: string): Sym | undefined {
    for (let i = this.scopes.length - 1; i >= 0; i--) {
      const s = this.scopes[i].get(name);
      if (s) return s;
    }
    const g = this.globals.get(name);
    if (g) return g;
    const b = BUILTIN_CONSTS[name];
    if (b && Object.hasOwn(BUILTIN_CONSTS, name)) return { k: 'const', ...b };
    return undefined;
  }

  private scalar(e: Extract<Expr, { k: 'name' }>) {
    const s = this.lookup(e.name);
    if (!s) throw this.undeclared(e.name, e.loc);
    if (s.k === 'buffer') throw new CompileError(`'${e.name}' is a pointer; read an element with ${e.name}[i]`, e.loc);
    if (s.k === 'shared' && s.dims.length) throw new CompileError(`'${e.name}' is an array; index it like ${e.name}[i]`, e.loc);
    return s;
  }

  private undeclared(name: string, loc: Loc): CompileError {
    if (Object.hasOwn(SPECIAL_OBJECTS, name)) return new CompileError(`${name} has fields .x, .y and .z`, loc);
    const names = new Set<string>([...this.globals.keys(), ...Object.keys(BUILTIN_CONSTS), ...Object.keys(SPECIAL_OBJECTS)]);
    for (const s of this.scopes) for (const n of s.keys()) names.add(n);
    const hint = suggest(name, names);
    return new CompileError(`'${name}' is not declared${hint ? `; did you mean '${hint}'?` : ''}`, loc);
  }

  private declare(name: string, sym: Sym, loc: Loc): void {
    const scope = this.scopes[this.scopes.length - 1];
    if (scope.has(name)) throw new CompileError(`'${name}' is already declared in this scope`, loc);
    if (Object.hasOwn(SPECIAL_OBJECTS, name) || Object.hasOwn(BUILTIN_CONSTS, name)) {
      throw new CompileError(`'${name}' is a built-in name`, loc);
    }
    scope.set(name, sym);
    if (sym.k === 'var') this.vars.push({ name, type: sym.t, reg: sym.reg });
    else if (sym.k === 'const') this.vars.push({ name, type: sym.t, value: sym.value });
  }

  private specialName(obj: string, prop: string, loc: Loc): Special {
    if (!Object.hasOwn(SPECIAL_OBJECTS, obj)) {
      if (this.lookup(obj)) throw new CompileError(`'${obj}' has no fields; only threadIdx, blockIdx, blockDim and gridDim do`, loc);
      throw this.undeclared(obj, loc);
    }
    if (prop !== 'x' && prop !== 'y' && prop !== 'z') throw new CompileError(`${obj} has fields .x, .y and .z, not .${prop}`, loc);
    return `${obj}.${prop}` as Special;
  }

  private special(which: Special): V {
    let reg = this.specialRegs.get(which);
    if (reg === undefined) {
      reg = this.newReg();
      this.specialRegs.set(which, reg);
    }
    return { t: 'uint', reg };
  }

  // ---- constants ----

  private constConvert(v: Constant, to: ExprType): number {
    if (v.t === to) return v.c;
    if (to === 'float') return cvtOp(v.t === 'uint' ? 'u2f' : 'i2f', v.c);
    if (to === 'bool') return cvtOp('tobool', v.c);
    return v.t === 'float' ? cvtOp('f2i', v.c) : v.c;
  }

  private constInt(e: Expr): number | undefined {
    const v = this.constValue(e, true);
    if (!v || v.t === 'float') return undefined;
    return v.t === 'uint' ? v.c >>> 0 : v.c;
  }

  /** Strict contexts (e.g. array bounds) cannot use locals folded only as an optimization. */
  private constValue(e: Expr, strict = false): Constant | undefined {
    switch (e.k) {
      case 'num':
        return { t: this.typeOf(e), c: e.value };
      case 'bool':
        return { t: 'bool', c: e.value ? 1 : 0 };
      case 'name': {
        const s = this.lookup(e.name);
        return s?.k === 'const' && (s.constexpr || !strict) ? { t: s.t, c: s.value } : undefined;
      }
      case 'unary': {
        const v = this.constValue(e.e, strict);
        return v ? this.unary(e, v) : undefined;
      }
      case 'binary': {
        const l = this.constValue(e.l, strict);
        if (!l) return undefined;
        if ((e.op === '&&' && l.c === 0) || (e.op === '||' && l.c !== 0)) {
          this.typeOf(e.r);
          return { t: 'bool', c: e.op === '||' ? 1 : 0 };
        }
        const r = this.constValue(e.r, strict);
        if (!r) return undefined;
        if (e.op === '&&' || e.op === '||') return { t: 'bool', c: this.constConvert(r, 'bool') };
        return this.arith(e.op, l, r, e.loc);
      }
      case 'cast': {
        const v = this.constValue(e.e, strict);
        return v ? { t: e.to, c: this.constConvert(v, e.to) } : undefined;
      }
      case 'cond': {
        const t = this.typeOf(e);
        const c = this.constValue(e.c, strict);
        if (!c) return undefined;
        const v = this.constValue(c.c !== 0 ? e.t : e.f, strict);
        return v ? { t, c: this.constConvert(v, t) } : undefined;
      }
      default:
        return undefined;
    }
  }

  // ---- conversions ----

  private convert(v: V, to: ExprType, at: Loc, dst?: number): V {
    if (v.t === to) return v;
    if (v.c !== undefined) return { t: to, c: this.constConvert(v, to) };
    if (storageType(to) === 'int' && v.t !== 'float') return { ...v, t: to };
    const fn = to === 'float' ? (v.t === 'uint' ? 'u2f' : 'i2f') : to === 'bool' ? 'tobool' : 'f2i';
    const out = dst ?? this.newReg();
    this.emit({ op: 'cvt', fn, dst: out, a: v.reg, ...at });
    return { t: to, reg: out };
  }

  // ---- statements ----

  private stmt(s: Stmt): void {
    switch (s.k) {
      case 'block':
        this.scopes.push(new Map());
        for (const x of s.body) this.stmt(x);
        this.scopes.pop();
        return;
      case 'empty':
        return;
      case 'decl':
        return this.decl(s);
      case 'expr':
        return this.stmtExpr(s.e);
      case 'if': {
        const thenB = this.newBlock();
        const elseB = s.else ? this.newBlock() : undefined;
        const merge = this.newBlock();
        this.cond(s.cond, thenB.id, (elseB ?? merge).id);
        this.place(thenB, s.loc);
        this.scoped(s.then);
        if (elseB) {
          this.terminate({ k: 'br', to: merge.id, ...s.loc });
          this.place(elseB, s.loc);
          this.scoped(s.else!);
        }
        this.place(merge, s.loc);
        return;
      }
      case 'while': {
        const body = this.newBlock();
        const test = this.newBlock();
        const exit = this.newBlock();
        this.cond(s.cond, body.id, exit.id);
        this.place(body, s.loc);
        this.loops.push({ brk: exit.id, cont: test.id });
        this.scoped(s.body);
        this.loops.pop();
        this.place(test, s.cond.loc);
        this.cond(s.cond, body.id, exit.id);
        this.place(exit, s.loc);
        return;
      }
      case 'do': {
        const body = this.newBlock();
        const test = this.newBlock();
        const exit = this.newBlock();
        this.place(body, s.loc);
        this.loops.push({ brk: exit.id, cont: test.id });
        this.scoped(s.body);
        this.loops.pop();
        this.place(test, s.cond.loc);
        this.cond(s.cond, body.id, exit.id);
        this.place(exit, s.loc);
        return;
      }
      case 'for': {
        this.scopes.push(new Map());
        if (s.init) this.stmt(s.init);
        const body = this.newBlock();
        const step = this.newBlock();
        const exit = this.newBlock();
        const entry = this.entryCondition(s);
        if (entry === undefined && s.cond) this.cond(s.cond, body.id, exit.id);
        else if (entry === false) this.terminate({ k: 'br', to: exit.id, ...s.loc });
        this.place(body, s.loc);
        this.loops.push({ brk: exit.id, cont: step.id });
        this.scoped(s.body);
        this.loops.pop();
        this.place(step, s.step?.loc ?? s.loc);
        if (s.step) this.stmtExpr(s.step);
        if (s.cond) this.cond(s.cond, body.id, exit.id);
        else this.terminate({ k: 'br', to: body.id, ...s.loc });
        this.place(exit, s.loc);
        this.scopes.pop();
        return;
      }
      case 'break':
      case 'continue': {
        const loop = this.loops[this.loops.length - 1];
        if (!loop) throw new CompileError(`'${s.k}' outside a loop`, s.loc);
        this.terminate({ k: 'br', to: s.k === 'break' ? loop.brk : loop.cont, ...s.loc });
        this.startDeadBlock();
        return;
      }
      case 'return':
        this.terminate({ k: 'ret', early: true, ...s.loc });
        this.startDeadBlock();
        return;
    }
  }

  /** A statement that forms its own scope, like the body of an if. */
  private scoped(s: Stmt): void {
    this.scopes.push(new Map());
    this.stmt(s);
    this.scopes.pop();
  }

  private decl(s: Extract<Stmt, { k: 'decl' }>): void {
    for (const d of s.decls) {
      if (s.shared) {
        if (s.type === 'bool') throw new CompileError('__shared__ bool is not supported; use int', d.loc);
        if (d.init) throw new CompileError('a __shared__ variable cannot have an initializer', d.loc);
        const dims = d.dims.map((e) => {
          const n = this.constInt(e);
          if (n === undefined) throw new CompileError('__shared__ array sizes must be compile-time integer constants', e.loc);
          if (n <= 0) throw new CompileError(`array size must be a positive integer, got ${n}`, e.loc);
          return n;
        });
        const size = dims.reduce((a, b) => a * b, 1);
        const arr = this.shared.length;
        this.shared.push({ name: d.name, type: s.type, dims, size, offset: this.sharedWords, line: d.loc.line });
        this.sharedWords += size;
        if (this.sharedWords > 12288) throw new CompileError('more than 48 KB of shared memory per block', d.loc);
        this.declare(d.name, { k: 'shared', arr, t: s.type, dims }, d.loc);
        continue;
      }
      if (d.dims.length) {
        throw new CompileError('local arrays are not supported; use __shared__ memory or separate variables', d.loc);
      }
      if (s.isConst) {
        if (!d.init) throw new CompileError(`const '${d.name}' needs a value`, d.loc);
        const c = this.constValue(d.init, true);
        if (c !== undefined) {
          this.declare(d.name, { k: 'const', value: this.constConvert(c, s.type), t: s.type, constexpr: true }, d.loc);
          continue;
        }
      }
      if (d.init && !this.assigned.has(d.name)) {
        // Never reassigned, so the name can refer to the initializer's value without a copy.
        const v = this.convert(this.value(d.init), s.type, d.loc);
        if (v.c !== undefined) {
          this.declare(d.name, { k: 'const', value: v.c, t: s.type, constexpr: false }, d.loc);
          continue;
        }
        if (!this.mutableRegs.has(v.reg)) {
          this.discard(v);
          this.declare(d.name, { k: 'var', reg: v.reg, t: s.type, isConst: s.isConst }, d.loc);
          continue;
        }
        const reg = this.newReg();
        this.into(v, reg, d.loc);
        this.declare(d.name, { k: 'var', reg, t: s.type, isConst: s.isConst }, d.loc);
        continue;
      }
      const reg = this.newReg();
      if (this.assigned.has(d.name)) this.mutableRegs.add(reg);
      if (d.init) {
        const v = this.convert(this.value(d.init, reg), s.type, d.loc, reg);
        this.into(v, reg, d.loc);
      } else {
        this.uninitializedRegs.add(reg);
        // Fresh warp registers start unwritten. Only a loop can revisit a declaration.
        if (this.loops.length) this.emit({ op: 'clear', reg, ...d.loc });
      }
      this.declare(d.name, { k: 'var', reg, t: s.type, isConst: s.isConst }, d.loc);
    }
  }

  /**
   * The loop condition's value on entry when it is known at compile time,
   * as in `for (int i = 0; i < 16; i++)`, so the entry check can be skipped.
   */
  private entryCondition(s: Extract<Stmt, { k: 'for' }>): boolean | undefined {
    if (!s.cond) return true;
    const init = s.init;
    if (init?.k !== 'decl' || init.shared || init.decls.length !== 1) return undefined;
    const d = init.decls[0];
    const c = d.init ? this.constValue(d.init) : undefined;
    if (c === undefined) return undefined;
    // Don't replace a writable counter with a constant while checking a conditional arm.
    let writesCounter = false;
    visitAssigned(s.cond, (name) => { if (name === d.name) writesCounter = true; });
    if (writesCounter) return undefined;
    const value = this.constConvert(c, init.type);
    const probe = new Map<string, Sym>([[d.name, { k: 'const', value, t: init.type, constexpr: false }]]);
    this.scopes.push(probe);
    const v = this.constValue(s.cond);
    this.scopes.pop();
    return v ? v.c !== 0 : undefined;
  }

  /** An expression whose value is discarded. */
  private stmtExpr(e: Expr): void {
    if (e.k === 'incdec') {
      this.incdec({ ...e, prefix: true });
      return;
    }
    if (e.k === 'call') {
      this.call(e);
      return;
    }
    const v = this.value(e);
    // A bare name doesn't fetch a value; an assignment already consumes its RHS.
    if (e.k !== 'name' && e.k !== 'assign') this.discard(v);
  }

  /** Branch to `t` if `e` is true, else to `f`. */
  private cond(e: Expr, t: number, f: number): void {
    // logical() rejoins lanes that skipped the RHS before this branch.
    // Jumping straight into the body would split a uniform barrier in two.
    if (e.k === 'unary' && e.op === '!') {
      this.cond(e.e, f, t);
      return;
    }
    const v = this.value(e);
    if (v.c !== undefined) {
      this.terminate({ k: 'br', to: v.c !== 0 ? t : f, ...e.loc });
      return;
    }
    this.terminate({ k: 'cbr', cond: v.reg, t, f, ...e.loc });
  }

  /** Cheap and side-effect free, so `a && b` can evaluate both sides without a branch. */
  private isSimple(e: Expr): boolean {
    switch (e.k) {
      case 'num':
      case 'bool':
      case 'member':
        return true;
      case 'name': {
        const s = this.lookup(e.name);
        return s?.k === 'const' || (s?.k === 'var' && !this.uninitializedRegs.has(s.reg));
      }
      case 'unary':
        return e.op !== '&' && this.isSimple(e.e);
      case 'cast':
        return this.isSimple(e.e);
      case 'binary':
        return e.op !== '/' && e.op !== '%' && e.op !== '<<' && e.op !== '>>' && this.isSimple(e.l) && this.isSimple(e.r);
      default:
        return false;
    }
  }

  // ---- expressions ----

  /** Lower an expression that must produce a value. `dst` is where to put a freshly computed result. */
  private value(e: Expr, dst?: number): V {
    const v = this.expr(e, dst);
    if (!v) throw new CompileError(`${e.k === 'call' ? e.callee + '()' : 'this expression'} does not return a value`, e.loc);
    return v;
  }

  private expr(e: Expr, dst?: number): V | null {
    switch (e.k) {
      case 'num':
      case 'bool':
        return this.constValue(e)!;
      case 'name': {
        const s = this.scalar(e);
        if (s.k === 'var') return this.localValue(s.t, s.reg, e.loc);
        if (s.k === 'const') return { t: s.t, c: s.value };
        return this.load({ k: 'mem', space: 'shared', buf: s.arr, t: s.t, idx: { t: 'int', c: 0 } }, e.loc, dst);
      }
      case 'member':
        return this.special(this.specialName(e.obj, e.prop, e.loc));
      case 'index':
        return this.load(this.lvalue(this.target(e, false)), e.loc, dst);
      case 'call':
        return this.call(e, dst);
      case 'unary':
        return this.unary(e, this.value(e.e), dst);
      case 'incdec':
        return this.incdec(e);
      case 'binary':
        return this.binary(e, dst);
      case 'assign':
        return this.assign(e);
      case 'cond':
        return this.ternary(e, dst);
      case 'cast':
        return this.convert(this.value(e.e), e.to, e.loc, dst);
    }
  }

  private unary(e: Unary, v: Constant): Constant;
  private unary(e: Unary, v: V, dst?: number): V;
  private unary(e: Unary, v: V, dst?: number): V {
    const t = unaryType(e, v.t);
    if (e.op === '+') return v.t === t ? v : { ...v, t };
    const fn = e.op === '-' ? 'neg' : e.op === '!' ? 'not' : 'bnot';
    if (v.c !== undefined) return { t, c: unOp(fn, v.t === 'float', v.c) };
    const out = dst ?? this.newReg();
    this.emit({ op: 'un', fn, float: v.t === 'float', dst: out, a: v.reg, ...e.loc });
    return { t, reg: out };
  }

  private binary(e: Extract<Expr, { k: 'binary' }>, dst?: number): V {
    if (e.op === '&&' || e.op === '||') return this.logical(e);
    if (e.op === '+' && (isMul(e.l) || isMul(e.r))) {
      const prod = isMul(e.l) ? e.l : (e.r as Extract<Expr, { k: 'binary' }>);
      const other = prod === e.l ? e.r : e.l;
      return this.mulAdd(this.value(prod.l), this.value(prod.r), this.value(other), prod.loc, e.loc, dst);
    }
    let l = this.value(e.l);
    if (e.op === '<<' || e.op === '>>') l = this.capture(l, e.r);
    const r = this.value(e.r);
    return this.arith(e.op, l, r, e.loc, dst);
  }

  /** `a*b + c`, fused into one mad instruction when the types allow it. */
  private mulAdd(a: V, b: V, c: V, mulAt: Loc, at: Loc, dst?: number): V {
    const pt = promote(a.t, b.t);
    const t = promote(pt, c.t);
    if (storageType(pt) !== storageType(t) || (a.c !== undefined && b.c !== undefined)) {
      return this.arith('+', this.arith('*', a, b, mulAt), c, at, dst);
    }
    const ac = this.convert(a, t, at);
    const bc = this.convert(b, t, at);
    const cc = this.convert(c, t, at);
    // A floating zero product can be NaN (0 * infinity) or carry a sign.
    if (t !== 'float') {
      if (ac.c === 0 || bc.c === 0) {
        this.discard(ac.c === 0 ? bc : ac);
        return cc;
      }
      if (cc.c === 0) return this.arith('*', ac, bc, at, dst);
    }
    const out = dst ?? this.newReg();
    this.emit({ op: 'mad', float: t === 'float', dst: out, a: this.reg(ac), b: this.reg(bc), c: this.reg(cc), ...at });
    return { t, reg: out };
  }

  private arith(op: BinaryOp, l: Constant, r: Constant, at: Loc): Constant;
  private arith(op: BinaryOp, l: V, r: V, at: Loc, dst?: number): V;
  private arith(op: BinaryOp, l: V, r: V, at: Loc, dst?: number): V {
    const fn = ARITH[op]!;
    const t = arithmeticType(op, l.t, r.t, at);
    // Convert before simplifying: even x + 0u changes the type of a signed x.
    const a = this.convert(l, t, at);
    const b = this.convert(r, t, at);
    const rt = COMPARISON[op] ? 'bool' : t;
    if (a.c !== undefined && b.c !== undefined) {
      try {
        return { t: rt, c: binOp(fn, t === 'float', a.c, b.c, t === 'uint') };
      } catch (err) {
        if (err instanceof DivideByZero) throw new CompileError('division by zero', at);
        if (err instanceof InvalidShift) throw new CompileError(err.message, at);
        throw err;
      }
    }
    if (t === 'uint' && COMPARISON[op]) this.unsignedZero(fn, a, b, at);
    if (t !== 'float') {
      if ((fn === 'div' || fn === 'rem') && b.c === 0) throw new CompileError('division by zero', at);
      if (b.c === 0 && (fn === 'add' || fn === 'sub' || fn === 'or' || fn === 'xor' || fn === 'shl' || fn === 'shr')) return a;
      if (a.c === 0 && (fn === 'add' || fn === 'or' || fn === 'xor')) return b;
    }
    if (b.c === 1 && (fn === 'mul' || fn === 'div')) return a;
    if (a.c === 1 && fn === 'mul') return b;
    const out = dst ?? this.newReg();
    const ins: Extract<Instr, { op: 'bin' }> = { op: 'bin', fn, float: t === 'float', dst: out, a: this.reg(a), b: this.reg(b), ...at };
    if (t === 'uint') ins.unsigned = true;
    this.emit(ins);
    return { t: rt, reg: out };
  }

  /** Warn where nvcc would: an unsigned value compared with 0 in a way that always or never holds. */
  private unsignedZero(fn: BinFn, a: V, b: V, at: Loc): void {
    let always: boolean | undefined;
    if (b.c === 0) always = fn === 'ge' ? true : fn === 'lt' ? false : undefined;
    else if (a.c === 0) always = fn === 'le' ? true : fn === 'gt' ? false : undefined;
    if (always === undefined) return;
    this.warnings.push({
      severity: 'warning',
      message: `this comparison is always ${always} in CUDA, because it compares an unsigned value with zero. Use signed int operands to test for negative values.`,
      line: at.line,
      col: at.col,
    });
  }

  private toBool(v: V, at: Loc, dst?: number): V {
    return this.convert(v, 'bool', at, dst);
  }

  private logical(e: Extract<Expr, { k: 'binary' }>): V {
    if (this.isSimple(e.r)) {
      const l = this.toBool(this.value(e.l), e.loc);
      const r = this.toBool(this.value(e.r), e.loc);
      if (l.c !== undefined && r.c !== undefined) {
        return { t: 'bool', c: e.op === '&&' ? l.c & r.c : l.c | r.c };
      }
      if (l.c !== undefined) {
        if (e.op === '&&') return l.c ? r : l;
        return l.c ? l : r;
      }
      if (r.c !== undefined) {
        if (e.op === '&&' ? r.c !== 0 : r.c === 0) return l;
        this.discard(l);
        return r;
      }
      const out = this.newReg();
      this.emit({ op: 'bin', fn: e.op === '&&' ? 'and' : 'or', float: false, dst: out, a: l.reg, b: r.reg, ...e.loc });
      return { t: 'bool', reg: out };
    }
    const out = this.newReg();
    const rhs = this.newBlock();
    const end = this.newBlock();
    this.into(this.toBool(this.value(e.l), e.loc, out), out, e.loc);
    if (e.op === '&&') this.terminate({ k: 'cbr', cond: out, t: rhs.id, f: end.id, ...e.loc });
    else this.terminate({ k: 'cbr', cond: out, t: end.id, f: rhs.id, ...e.loc });
    this.place(rhs, e.r.loc);
    this.into(this.toBool(this.value(e.r), e.loc, out), out, e.loc);
    this.place(end, e.loc);
    return { t: 'bool', reg: out };
  }

  private ternary(e: Extract<Expr, { k: 'cond' }>, dst?: number): V {
    const t = this.typeOf(e);
    const c = this.constValue(e.c);
    if (c) {
      const selected = c.c !== 0 ? e.t : e.f;
      return this.convert(this.value(selected, dst), t, selected.loc, dst);
    }
    const out = dst ?? this.newReg();
    const tb = this.newBlock();
    const fb = this.newBlock();
    const end = this.newBlock();
    this.cond(e.c, tb.id, fb.id);
    this.place(tb, e.t.loc);
    const tv = this.convert(this.value(e.t, out), t, e.t.loc, out);
    this.into(tv, out, e.t.loc);
    this.terminate({ k: 'br', to: end.id, ...e.loc });
    this.place(fb, e.f.loc);
    const fv = this.convert(this.value(e.f, out), t, e.f.loc, out);
    this.into(fv, out, e.f.loc);
    this.place(end, e.loc);
    return { t, reg: out };
  }

  /** Check all operands, including discarded arms, without evaluating them or emitting code. */
  private typeOf(e: Expr): ExprType {
    switch (e.k) {
      case 'num':
        return e.float ? 'float' : e.unsigned ? 'uint' : 'int';
      case 'bool':
        return 'bool';
      case 'name':
        return this.scalar(e).t;
      case 'member':
        this.specialName(e.obj, e.prop, e.loc);
        return 'uint';
      case 'index':
        return this.target(e, false).t;
      case 'call': {
        const { t } = this.builtin(e);
        if (t === null) throw new CompileError(`${e.callee}() does not return a value`, e.loc);
        return t;
      }
      case 'unary':
        return unaryType(e, this.typeOf(e.e));
      case 'incdec':
        return this.incdecTarget(e).t;
      case 'binary': {
        const l = this.typeOf(e.l);
        const r = this.typeOf(e.r);
        if (e.op === '&&' || e.op === '||' || COMPARISON[e.op]) return 'bool';
        return arithmeticType(e.op, l, r, e.loc);
      }
      case 'assign': {
        const t = this.target(e.l, true).t;
        const r = this.typeOf(e.r);
        if (e.op !== '=') arithmeticType(e.op.slice(0, -1) as BinaryOp, t, r, e.loc);
        return t;
      }
      case 'cond': {
        this.typeOf(e.c);
        const a = this.typeOf(e.t);
        const b = this.typeOf(e.f);
        return a === b ? a : promote(a, b);
      }
      case 'cast':
        this.typeOf(e.e);
        return e.to;
    }
  }

  /** Resolve the destination statically. Index expressions run later, once, at the access. */
  private target(e: Expr, write: boolean): Target {
    if (e.k === 'name') {
      const s = this.lookup(e.name);
      if (!s) throw this.undeclared(e.name, e.loc);
      if (s.k === 'var') {
        if (s.isConst) throw new CompileError(`'${e.name}' is const`, e.loc);
        return { k: 'reg', reg: s.reg, t: s.t };
      }
      if (s.k === 'shared' && s.dims.length === 0) {
        return { k: 'mem', space: 'shared', buf: s.arr, indices: [], t: s.t };
      }
      if (s.k === 'const') throw new CompileError(`'${e.name}' is a constant`, e.loc);
      if (s.k === 'buffer') throw new CompileError(`cannot assign to the pointer '${e.name}'; write ${e.name}[i] = ...`, e.loc);
      throw new CompileError(`'${e.name}' is an array; index it like ${e.name}[i]`, e.loc);
    }
    if (e.k === 'index') {
      const indices: Expr[] = [];
      let b: Expr = e;
      while (b.k === 'index') {
        indices.unshift(b.index);
        b = b.base;
      }
      if (b.k !== 'name') throw new CompileError('only arrays can be indexed', e.loc);
      const s = this.lookup(b.name);
      if (!s) throw this.undeclared(b.name, b.loc);
      if (s.k === 'buffer') {
        if (indices.length !== 1) throw new CompileError(`'${b.name}' is a flat array; use one index like ${b.name}[row * width + col]`, e.loc);
        return this.bufferTarget(s, b.name, indices, write, e.loc);
      }
      if (s.k === 'shared') {
        if (indices.length !== s.dims.length) {
          throw new CompileError(`'${b.name}' has ${s.dims.length} dimension${s.dims.length === 1 ? '' : 's'}, got ${indices.length} index${indices.length === 1 ? '' : 'es'}`, e.loc);
        }
        for (const i of indices) this.checkIndex(i);
        return { k: 'mem', space: 'shared', buf: s.arr, indices, dims: s.dims, t: s.t };
      }
      throw new CompileError(`'${b.name}' is not an array`, b.loc);
    }
    if (e.k === 'member') throw new CompileError(`${e.obj}.${e.prop} is read-only`, e.loc);
    throw new CompileError('this expression cannot be assigned to', e.loc);
  }

  private bufferTarget(s: Extract<Sym, { k: 'buffer' }>, name: string, indices: Expr[], write: boolean, at: Loc): MemTarget {
    if (write && s.isConst) throw new CompileError(`'${name}' is const and cannot be written`, at);
    if (indices.length) this.checkIndex(indices[0]);
    return { k: 'mem', space: 'global', buf: s.buf, indices, t: s.t };
  }

  private checkIndex(e: Expr): void {
    if (this.typeOf(e) === 'float') throw new CompileError('array index must be an int, not a float', e.loc);
  }

  private index({ indices, dims }: MemTarget): V {
    if (!indices.length) return { t: 'int', c: 0 };
    let flat = this.value(indices[0]);
    if (!dims) return flat;
    for (let j = 1; j < indices.length; j++) {
      flat = this.capture(flat, indices[j]);
      flat = this.imad(flat, dims[j], this.value(indices[j]), indices[j].loc);
    }
    return flat;
  }

  private lvalue(target: Target): LValue {
    if (target.k === 'reg') return target;
    return { k: 'mem', space: target.space, buf: target.buf, t: target.t, idx: this.index(target) };
  }

  /** a * k + b for a row-major index, folding constants. */
  private imad(a: V, k: number, b: V, at: Loc): V {
    if (a.c !== undefined) return this.arith('+', { t: 'int', c: Math.imul(a.c, k) }, b, at);
    if (b.c === 0) return this.arith('*', a, { t: 'int', c: k }, at);
    const out = this.newReg();
    this.emit({ op: 'mad', float: false, dst: out, a: a.reg, b: this.constReg('int', k), c: this.reg(b), ...at });
    return { t: 'int', reg: out };
  }

  private load(lv: LValue, at: Loc, dst?: number): V {
    if (lv.k === 'reg') return this.localValue(lv.t, lv.reg, at);
    const out = dst ?? this.newReg();
    this.emit({ op: 'ld', space: lv.space, buf: lv.buf, idx: this.reg(lv.idx), dst: out, ...at });
    return { t: lv.t, reg: out };
  }

  private store(lv: LValue, v: V, at: Loc): V {
    const cv = this.convert(v, lv.t, at, lv.k === 'reg' ? lv.reg : undefined);
    if (lv.k === 'reg') {
      this.into(cv, lv.reg, at);
      return { t: lv.t, reg: lv.reg };
    }
    this.emit({ op: 'st', space: lv.space, buf: lv.buf, idx: this.reg(lv.idx), val: this.reg(cv), ...at });
    return cv;
  }

  /** A folded result like `i + 0` can still refer to i's register. Save it only if the next expression writes it. */
  private capture(v: V, next: Expr): V {
    if (v.reg === undefined || !this.mutableRegs.has(v.reg)) return v;
    let overwritten = false;
    visitAssigned(next, (name) => {
      const s = this.lookup(name);
      if (s?.k === 'var' && s.reg === v.reg) overwritten = true;
    });
    if (!overwritten) return v;
    const reg = this.newReg();
    this.into(v, reg, next.loc);
    return { t: v.t, reg };
  }

  private assign(e: Extract<Expr, { k: 'assign' }>): V {
    const target = this.target(e.l, true);
    const op = e.op === '=' ? undefined : e.op.slice(0, -1) as BinaryOp;
    let dst: number | undefined;
    if (target.k === 'reg') {
      const t = this.typeOf(e.r);
      const result = op ? arithmeticType(op, target.t, t, e.loc) : t;
      if (storageType(result) === target.t) dst = target.reg;
    }
    // C++17 sequences the RHS before the destination, including its read for compound assignment.
    if (op === '+' && isMul(e.r)) {
      const a = this.capture(this.value(e.r.l), e.l);
      const b = this.capture(this.value(e.r.r), e.l);
      const lv = this.lvalue(target);
      const res = this.mulAdd(a, b, this.load(lv, e.loc), e.r.loc, e.loc, dst);
      return this.store(lv, res, e.loc);
    }
    const rhs = this.capture(this.value(e.r, op ? undefined : dst), e.l);
    const lv = this.lvalue(target);
    const res = op ? this.arith(op, this.load(lv, e.loc), rhs, e.loc, dst) : rhs;
    return this.store(lv, res, e.loc);
  }

  private incdecTarget(e: Extract<Expr, { k: 'incdec' }>): Target {
    const target = this.target(e.e, true);
    if (target.t === 'bool') throw new CompileError(`'${e.op}' does not work on bool`, e.loc);
    return target;
  }

  private incdec(e: Extract<Expr, { k: 'incdec' }>): V {
    const lv = this.lvalue(this.incdecTarget(e));
    const one: V = { t: lv.t, c: 1 };
    const fn = e.op === '++' ? '+' : '-';
    const old = this.load(lv, e.loc);
    let saved = old;
    if (!e.prefix && lv.k === 'reg') {
      saved = { t: lv.t, reg: this.newReg() };
      this.into(old, saved.reg!, e.loc);
    }
    const res = this.arith(fn, old, one, e.loc, lv.k === 'reg' ? lv.reg : undefined);
    const stored = this.store(lv, res, e.loc);
    return e.prefix ? stored : saved;
  }

  /** Resolve and check built-ins identically in evaluated and unevaluated expressions. */
  private builtin(e: Call): Builtin {
    const name = e.callee;
    const args = e.args;
    const arity = (n: number, m = n) => {
      if (args.length < n || args.length > m) {
        const want = n === m ? `${n}` : `${n} or ${m}`;
        throw new CompileError(`${name}() takes ${want} argument${want === '1' ? '' : 's'}, got ${args.length}`, e.loc);
      }
    };
    if (name === '__syncthreads') {
      arity(0);
      return { k: 'bar', t: null };
    }
    if (name === '__syncwarp') {
      arity(0, 1);
      if (args[0]) this.checkMask(args[0]);
      return { k: 'syncwarp', t: null };
    }
    if (Object.hasOwn(ATOMICS, name)) {
      arity(2);
      const fn = ATOMICS[name];
      const target = this.atomicTarget(args[0], name);
      if (target.t === 'float' && (fn === 'max' || fn === 'min')) {
        throw new CompileError(`${name} works on int here, not float`, e.loc);
      }
      this.typeOf(args[1]);
      return { k: 'atom', fn, target, t: target.t };
    }
    if (Object.hasOwn(SHUFFLES, name)) {
      arity(3, 4);
      this.checkMask(args[0]);
      const t = promote('int', this.typeOf(args[1]));
      this.typeOf(args[2]);
      let width = 32;
      if (args[3]) {
        const w = this.constInt(args[3]);
        if (w === undefined || ![1, 2, 4, 8, 16, 32].includes(w)) {
          throw new CompileError('shuffle width must be a constant power of two up to 32', args[3].loc);
        }
        width = w;
      }
      return { k: 'shfl', mode: SHUFFLES[name], width, t };
    }
    if (Object.hasOwn(MATH, name)) {
      const m = MATH[name];
      arity(m.k === 'bin' ? 2 : 1);
      const a = this.typeOf(args[0]);
      if (m.k === 'bin') {
        const b = this.typeOf(args[1]);
        return { ...m, t: m.type === 'float' ? 'float' : promote(a, b) };
      }
      const t = m.k === 'math' || m.type === 'float' ? 'float' : promote('int', a);
      if (t === 'uint') throw new CompileError('abs() on unsigned values is not supported; cast to int first', e.loc);
      return { ...m, t };
    }
    throw this.unknownCall(name, e.loc);
  }

  private checkMask(arg: Expr): void {
    if (this.typeOf(arg) === 'float') throw new CompileError('warp masks must be integers; use 0xffffffff for all lanes', arg.loc);
  }

  private call(e: Call, dst?: number): V | null {
    const m = this.builtin(e);
    const { args } = e;
    if (m.t === null) {
      if (m.k === 'bar') this.emit({ op: 'bar', ...e.loc });
      else {
        const mask = args[0] ? this.reg(this.value(args[0])) : this.constReg('int', -1);
        this.emit({ op: 'syncwarp', mask, ...e.loc });
      }
      return null;
    }
    const { t } = m;
    if (m.k === 'atom') {
      const { fn, target } = m;
      const idx = this.capture(this.index(target), args[1]);
      const val = this.convert(this.value(args[1]), t, e.loc);
      const out = dst ?? this.newReg();
      this.emit({ op: 'atom', fn, space: target.space, buf: target.buf, idx: this.reg(idx), val: this.reg(val), dst: out, ...e.loc });
      return { t, reg: out };
    }
    if (m.k === 'shfl') {
      const mask = this.capture(this.capture(this.value(args[0]), args[1]), args[2]);
      const val = this.capture(this.value(args[1]), args[2]);
      const arg = this.convert(this.value(args[2]), 'int', e.loc);
      const out = dst ?? this.newReg();
      this.emit({ op: 'shfl', mode: m.mode, dst: out, val: this.reg(val), arg: this.reg(arg), mask: this.reg(mask), width: m.width, ...e.loc });
      return { t, reg: out };
    }
    if (m.k === 'bin') {
      const a = this.capture(this.convert(this.value(args[0]), t, e.loc), args[1]);
      const b = this.convert(this.value(args[1]), t, e.loc);
      if (a.c !== undefined && b.c !== undefined) return { t, c: binOp(m.fn, t === 'float', a.c, b.c, t === 'uint') };
      const out = dst ?? this.newReg();
      const ins: Extract<Instr, { op: 'bin' }> = { op: 'bin', fn: m.fn, float: t === 'float', dst: out, a: this.reg(a), b: this.reg(b), ...e.loc };
      if (t === 'uint') ins.unsigned = true;
      this.emit(ins);
      return { t, reg: out };
    }
    const a = this.convert(this.value(args[0]), t, e.loc);
    const out = dst ?? this.newReg();
    if (m.k === 'math') this.emit({ op: 'math', fn: m.fn, dst: out, a: this.reg(a), ...e.loc });
    else this.emit({ op: 'un', fn: m.fn, float: t === 'float', dst: out, a: this.reg(a), ...e.loc });
    return { t, reg: out };
  }

  private unknownCall(name: string, at: Loc): CompileError {
    if (this.lookup(name)) return new CompileError(`'${name}' is not a function`, at);
    const hint = suggest(name, KNOWN_CALLS);
    return new CompileError(`unknown function '${name}'${hint ? `; did you mean '${hint}'?` : ''}`, at);
  }

  /** The address argument of an atomic: &a[i], &s, a (element 0) or a + i. */
  private atomicTarget(arg: Expr, name: string): MemTarget {
    if (arg.k === 'unary' && arg.op === '&') {
      const target = this.target(arg.e, true);
      if (target.k === 'mem') return target;
    } else {
      const offset = arg.k === 'binary' && arg.op === '+' ? arg : undefined;
      const base = offset ? offset.l : arg;
      if (base.k === 'name') {
        const s = this.lookup(base.name);
        if (s?.k === 'buffer') return this.bufferTarget(s, base.name, offset ? [offset.r] : [], true, arg.loc);
      }
    }
    throw new CompileError(`${name} needs the address of an array element, like ${name}(&out[i], v)`, arg.loc);
  }

  // ---- layout ----

  private flatten(): Instr[] {
    const reachable = new Uint8Array(this.blocks.length);
    const stack = [this.layout[0]];
    reachable[this.layout[0]] = 1;
    const succOf = (b: Block): number[] => {
      const t = b.term!;
      if (t.k === 'br') return [t.to];
      if (t.k === 'cbr') return [t.t, t.f];
      return [];
    };
    for (const b of this.blocks) {
      if (!b.term) b.term = { k: 'ret', early: false, line: 0, col: 0 };
    }
    while (stack.length) {
      const b = this.blocks[stack.pop()!];
      for (const s of succOf(b)) {
        if (!reachable[s]) {
          reachable[s] = 1;
          stack.push(s);
        }
      }
    }
    const order = this.layout.filter((id) => reachable[id]);
    // Post-dominators over the reachable blocks plus a virtual exit node.
    const index = new Map<number, number>();
    order.forEach((id, i) => index.set(id, i));
    const exit = order.length;
    const succ = order.map((id) => {
      const b = this.blocks[id];
      return b.term!.k === 'ret' ? [exit] : succOf(b).map((s) => index.get(s)!);
    });
    succ.push([]);
    const ipdom = postDominators(succ, exit);

    const code: Instr[] = [];
    const start = new Int32Array(order.length + 1);
    const branches: { ins: Extract<Instr, { op: 'br' }>; to: number }[] = [];
    const conds: { ins: Extract<Instr, { op: 'cbr' }>; t: number; f: number; join: number }[] = [];
    for (let i = 0; i < order.length; i++) {
      const b = this.blocks[order[i]];
      start[i] = code.length;
      code.push(...b.instrs);
      const t = b.term!;
      const at = { line: t.line, col: t.col };
      if (t.k === 'br') {
        const to = index.get(t.to)!;
        if (to !== i + 1) {
          const ins: Extract<Instr, { op: 'br' }> = { op: 'br', target: -1, ...at };
          branches.push({ ins, to });
          code.push(ins);
        }
      } else if (t.k === 'cbr') {
        const ins: Extract<Instr, { op: 'cbr' }> = { op: 'cbr', cond: t.cond, t: -1, f: -1, join: -1, ...at };
        conds.push({ ins, t: index.get(t.t)!, f: index.get(t.f)!, join: ipdom[i] });
        code.push(ins);
      } else {
        code.push({ op: 'ret', early: t.early, ...at });
      }
    }
    start[order.length] = -1;
    for (const b of branches) b.ins.target = start[b.to];
    for (const c of conds) {
      c.ins.t = start[c.t];
      c.ins.f = start[c.f];
      c.ins.join = start[c.join];
    }
    return code;
  }
}

function visitAssigned(e: Expr, visit: (name: string) => void): void {
  switch (e.k) {
    case 'assign':
      if (e.l.k === 'name') visit(e.l.name);
      else visitAssigned(e.l, visit);
      visitAssigned(e.r, visit);
      break;
    case 'incdec':
      if (e.e.k === 'name') visit(e.e.name);
      else visitAssigned(e.e, visit);
      break;
    case 'index':
      visitAssigned(e.base, visit);
      visitAssigned(e.index, visit);
      break;
    case 'call':
      for (const arg of e.args) visitAssigned(arg, visit);
      break;
    case 'unary':
    case 'cast':
      visitAssigned(e.e, visit);
      break;
    case 'binary':
      visitAssigned(e.l, visit);
      visitAssigned(e.r, visit);
      break;
    case 'cond':
      visitAssigned(e.c, visit);
      visitAssigned(e.t, visit);
      visitAssigned(e.f, visit);
      break;
  }
}

/** Collect the names of scalar variables that are assigned or incremented anywhere in `s`. */
function collectAssigned(s: Stmt, out: Set<string>): void {
  const expr = (e: Expr | undefined) => {
    if (e) visitAssigned(e, (name) => out.add(name));
  };
  switch (s.k) {
    case 'block':
      s.body.forEach((x) => collectAssigned(x, out));
      return;
    case 'decl':
      s.decls.forEach((d) => {
        d.dims.forEach(expr);
        expr(d.init);
      });
      return;
    case 'expr':
      expr(s.e);
      return;
    case 'if':
      expr(s.cond);
      collectAssigned(s.then, out);
      if (s.else) collectAssigned(s.else, out);
      return;
    case 'for':
      if (s.init) collectAssigned(s.init, out);
      expr(s.cond);
      expr(s.step);
      collectAssigned(s.body, out);
      return;
    case 'while':
    case 'do':
      expr(s.cond);
      collectAssigned(s.body, out);
      return;
  }
}

export function lowerProgram(prog: Program, lines: number, warnings: Diagnostic[]): KernelIR {
  return new Lowerer(warnings).lower(prog, lines);
}
