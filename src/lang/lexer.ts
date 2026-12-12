import { CompileError, type Diagnostic, type Loc } from './diagnostics';

export type TokenKind = 'ident' | 'int' | 'float' | 'punct' | 'eof';

export interface Token {
  kind: TokenKind;
  text: string;
  /** Integer bits are stored as signed 32-bit values, even for unsigned literals. */
  value: number;
  unsigned?: boolean;
  /** A float literal without an `f` suffix, which CUDA treats as double. */
  double: boolean;
  line: number;
  col: number;
}

const PUNCTS = [
  '<<=', '>>=',
  '++', '--', '+=', '-=', '*=', '/=', '%=', '&=', '|=', '^=', '<<', '>>', '<=', '>=', '==', '!=', '&&', '||', '->', '::',
  '+', '-', '*', '/', '%', '&', '|', '^', '~', '!', '<', '>', '=', '?', ':', ';', ',', '.', '(', ')', '[', ']', '{', '}',
];

const isIdent = (c: string) => /[A-Za-z0-9_]/.test(c);
const isDigit = (c: string) => c >= '0' && c <= '9';

/** Remove comments before processing any directives, keeping source positions intact. */
function sourceLines(src: string): string[] {
  const lines = src.split('\n');
  let block: Loc | undefined;
  for (let n = 0; n < lines.length; n++) {
    const raw = lines[n];
    if (!block && !/[/"']/.test(raw)) continue;
    let code = '';
    let i = 0;
    while (i < raw.length) {
      if (block) {
        const end = raw.indexOf('*/', i);
        if (end < 0) break;
        block = undefined;
        i = end + 2;
      }
      const start = i;
      for (; i < raw.length; i++) {
        const c = raw[i];
        if (c === '/' && (raw[i + 1] === '/' || raw[i + 1] === '*')) break;
        // Either spelling can hide a comment opener from an ordinary quote scan.
        if ((c === '"' && raw[i - 1] === 'R') || (c === "'" && i > 0 && isIdent(raw[i - 1]))) {
          throw new CompileError('raw strings and digit separators are not supported', { line: n + 1, col: i + 1 });
        }
        // An ignored pragma argument or include path can itself contain comment markers.
        const header = c === '<' && /^\s*#\s*include\s*$/.test(code.padEnd(start) + raw.slice(start, i));
        if (header || c === '"' || c === "'") {
          const close = header ? '>' : c;
          for (i++; i < raw.length && raw[i] !== close; i++) {
            if (!header && raw[i] === '\\') i++;
          }
        }
      }
      code = code.padEnd(start) + raw.slice(start, i);
      if (i >= raw.length || raw[i + 1] === '/') break;
      block = { line: n + 1, col: i + 1 };
      i += 2;
    }
    if (block && /^\s*#/.test(code)) {
      throw new CompileError('multiline comments in preprocessor directives are not supported; close the comment on this line', block);
    }
    lines[n] = code;
  }
  if (block) throw new CompileError('unterminated /* comment', block);
  return lines;
}

/** Scan one line. Without a macro table, collect an unexpanded replacement list. */
function scan(
  src: string,
  line: number,
  col: number,
  out: Token[],
  warnings: Diagnostic[],
  macros?: Map<string, Token[]>,
): Token | undefined {
  let i = 0;
  let last: Token | undefined;
  const n = src.length;
  while (i < n) {
    const c = src[i];
    if (c === ' ' || c === '\t' || c === '\r') {
      i++;
      col++;
      continue;
    }
    if (/[A-Za-z_]/.test(c)) {
      let j = i;
      while (j < n && isIdent(src[j])) j++;
      last = { kind: 'ident', text: src.slice(i, j), value: 0, double: false, line, col };
    } else if (isDigit(c) || (c === '.' && isDigit(src[i + 1] ?? ''))) {
      last = scanNumber(src, i, line, col, warnings);
    } else if (c === '"' || c === "'") {
      if (out.at(-1)?.text === '(' && out.at(-2)?.text === 'printf') {
        throw new CompileError('printf is not supported here, but after a run you can click any lane in the Threads panel to see its variables at that step', {
          line,
          col,
        });
      }
      throw new CompileError('string and character literals are not supported', { line, col });
    } else {
      const p = PUNCTS.find((s) => src.startsWith(s, i));
      if (!p) throw new CompileError(`unexpected character '${c}'`, { line, col });
      last = { kind: 'punct', text: p, value: 0, double: false, line, col };
    }
    emit(last, out, macros);
    i += last.text.length;
    col += last.text.length;
  }
  return last;
}

/** Round a positive decimal directly to binary32, without a binary64 tie changing the result. */
function float32(body: string): number {
  const x = Number(body);
  const rounded = Math.fround(x);
  if (rounded === x || x >= 2 ** 128) return rounded;

  // Only a midpoint has another binary32 neighbor exactly opposite the rounded one.
  // At the overflow boundary the upper neighbor rounds to infinity.
  const other = 2 * x - Math.min(rounded, 2 ** 128);
  if (Math.fround(other) !== other) return rounded;

  // Every midpoint is a multiple of 2^-150. Compare in units of 10^-150,
  // keeping any nonzero decimal tail to distinguish just above from exactly on the tie.
  const [mantissa, exponent = '0'] = body.split(/[eE]/);
  const [whole, fraction = ''] = mantissa.split('.');
  const digits = whole + fraction;
  const end = whole.length + Number(exponent) + 150;
  const decimal = BigInt(digits.slice(0, end).padEnd(end, '0'));
  const midpoint = BigInt(x * 2 ** 150) * 5n ** 150n;
  if (decimal < midpoint) return Math.min(rounded, other);
  if (decimal > midpoint || /[1-9]/.test(digits.slice(end))) return Math.max(rounded, other);
  return rounded; // exact tie: round to even
}

function scanNumber(src: string, start: number, line: number, col: number, warnings: Diagnostic[]): Token {
  let j = start;
  const loc = { line, col };
  const integer = (value: number, decimal: boolean): Token => {
    const suffixed = src[j] === 'u' || src[j] === 'U';
    if (suffixed) j++;
    if (src[j] === 'l' || src[j] === 'L') throw new CompileError('long integer literals are not supported', loc);
    if (isIdent(src[j] ?? '')) throw new CompileError(`invalid suffix '${src[j]}' on integer literal`, loc);
    if (value > 0xffffffff) throw new CompileError('integer literal does not fit in 32 bits', loc);
    // Unsuffixed decimal literals widen to a signed long, unlike hex and octal.
    if (decimal && !suffixed && value > 0x7fffffff) {
      throw new CompileError('decimal literal needs a wider signed type; add u for a 32-bit unsigned value', loc);
    }
    const unsigned = suffixed || value > 0x7fffffff;
    return { kind: 'int', text: src.slice(start, j), value: value | 0, unsigned, double: false, line, col };
  };
  if (src[j] === '0' && (src[j + 1] === 'x' || src[j + 1] === 'X')) {
    j += 2;
    const digitsStart = j;
    while (j < src.length && /[0-9a-fA-F]/.test(src[j])) j++;
    if (j === digitsStart) throw new CompileError('hex literal needs digits after 0x', loc);
    return integer(parseInt(src.slice(digitsStart, j), 16), false);
  }
  let isFloat = false;
  while (j < src.length && isDigit(src[j])) j++;
  if (src[j] === '.') {
    isFloat = true;
    j++;
    while (j < src.length && isDigit(src[j])) j++;
  }
  if (src[j] === 'e' || src[j] === 'E') {
    let k = j + 1;
    if (src[k] === '+' || src[k] === '-') k++;
    if (!isDigit(src[k] ?? '')) throw new CompileError('exponent has no digits', loc);
    while (k < src.length && isDigit(src[k])) k++;
    j = k;
    isFloat = true;
  }
  const body = src.slice(start, j);
  if (src[j] === 'f' || src[j] === 'F') {
    if (!isFloat) throw new CompileError(`'${body}f' is not a valid literal; write ${body}.0f`, loc);
    j++;
    if (isIdent(src[j] ?? '')) throw new CompileError(`invalid suffix on float literal`, loc);
    return { kind: 'float', text: src.slice(start, j), value: float32(body), double: false, line, col };
  }
  if (isFloat) {
    if (isIdent(src[j] ?? '')) throw new CompileError(`invalid suffix '${src[j]}' on float literal`, loc);
    warnings.push({
      severity: 'warning',
      message: `${body} is a double literal in CUDA; write ${body}f to keep the math in float`,
      line,
      col,
    });
    return { kind: 'float', text: body, value: Math.fround(parseFloat(body)), double: true, line, col };
  }
  const octal = body.length > 1 && body[0] === '0';
  if (octal && /[89]/.test(body)) throw new CompileError('invalid digit in octal literal', loc);
  return integer(parseInt(body, octal ? 8 : 10), !octal);
}

export interface LexResult {
  tokens: Token[];
  warnings: Diagnostic[];
  lines: number;
}

/**
 * Tokenize a CUDA source file. Handles comments, `#include` and `#pragma`
 * (ignored) and object-like `#define` and `#undef` in source order.
 */
export function lex(src: string): LexResult {
  // C splices lines before stripping comments, so even a trailing // can hide a directive.
  const splice = /\\[ \t]*\r?\n/.exec(src);
  if (splice) {
    const lines = src.slice(0, splice.index).split('\n');
    throw new CompileError('line continuations are not supported', { line: lines.length, col: lines.at(-1)!.length + 1 });
  }
  const warnings: Diagnostic[] = [];
  const tokens: Token[] = [];
  const source = sourceLines(src);
  const macros = new Map<string, Token[]>();
  let last: Token | undefined;
  let lines = 0;
  for (let i = 0; i < source.length; i++) {
    const text = source[i];
    const first = text.search(/[^ \t\r]/);
    if (first < 0) continue;
    if (text[first] === '#') {
      const name = directive(text.slice(first), i + 1, first + 1, macros, warnings);
      if (name !== 'include' && name !== 'pragma') lines++;
    } else {
      last = scan(text, i + 1, 1, tokens, warnings, macros);
      // Score the source, not the expansion: a macro can even expand to nothing.
      if (/[^{};\s]/.test(text)) lines++;
    }
  }
  tokens.push({
    kind: 'eof',
    text: '',
    value: 0,
    double: false,
    line: last ? last.line : 1,
    col: last ? last.col + last.text.length : 1,
  });
  return { tokens, warnings, lines };
}

function directive(
  text: string,
  line: number,
  col: number,
  macros: Map<string, Token[]>,
  warnings: Diagnostic[],
): string {
  const m = /^#\s*([A-Za-z_][A-Za-z0-9_]*|$)/.exec(text);
  if (!m) throw new CompileError('expected a preprocessor directive after #', { line, col });
  const name = m[1];
  const rest = text.slice(m[0].length);
  if (name === 'pragma' && /^\s*(push|pop)_macro\b/.test(rest)) {
    throw new CompileError('saving and restoring macros is not supported; use #define and #undef', { line, col });
  }
  if (name === 'include' || name === 'pragma' || name === '') return name;
  if (name !== 'define' && name !== 'undef') {
    throw new CompileError(`#${name} is not supported (only #define, #undef, #include and #pragma)`, { line, col });
  }
  const dm = /^\s+([A-Za-z_][A-Za-z0-9_]*)/.exec(rest);
  if (!dm) throw new CompileError(`#${name} needs a name`, { line, col });
  const after = rest.slice(dm[0].length);
  if (name === 'define' && after.startsWith('(')) {
    throw new CompileError('function-like macros are not supported; use a const int or write the expression out', { line, col });
  }
  const body: Token[] = [];
  scan(after, line, col + m[0].length + dm[0].length, body, warnings);
  if (name === 'undef') {
    if (body.length) throw new CompileError('#undef takes only a macro name', body[0]);
    macros.delete(dm[1]);
  } else {
    macros.set(dm[1], body);
  }
  return name;
}

/** Rescan aliases at the use site, not when their replacement lists were defined. */
function emit(tok: Token, out: Token[], macros?: Map<string, Token[]>, at = tok, active?: Set<string>): void {
  const body = tok.kind === 'ident' && macros?.get(tok.text);
  if (!body) {
    out.push(tok === at ? tok : { ...tok, line: at.line, col: at.col });
    return;
  }
  active ??= new Set();
  if (active.has(tok.text)) throw new CompileError(`recursive macro '${tok.text}' is not supported`, at);
  active.add(tok.text);
  for (const t of body) emit(t, out, macros, at, active);
  active.delete(tok.text);
}
