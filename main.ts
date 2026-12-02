// Memory retrieval for the make.fun Memory Systems Challenge (memeval / PMB).
//
// Approach: strict eligibility filtering (the gold rule) + BM25 lexical ranking
// with field boosts and fuzzy token matching, plus a calibrated empty-result
// decision. No network, no models, no files read besides the case input.
// Node 22 standard library only. Deterministic: fixed tie-breaks, no
// randomness, no clock use.
//
// How it works, per case:
//   1. Eligibility: an event can be evidence only if it is the asking user's
//      own, not superseded/archived, not resolved, not an open question, not
//      pinned, not user:universal in scope, and its scope shares a domain
//      with the query's scope (an event with no scope attribute is in every
//      scope; a query with no scope restricts nothing).
//   2. Ranking: BM25 over the eligible events. The document is the event's
//      content plus its canonical_name and aliases (repeated twice, so a
//      name/alias hit counts more than a body hit). IDF is computed over ALL
//      events of the case, not just the eligible ones, so a small eligible
//      set does not collapse the IDF. Query tokens match document tokens
//      exactly, by prefix, or by small Damerau-Levenshtein distance, which
//      handles the fuzzy/typo queries (e.g. "typsecript", "mongod") and
//      alias spellings (e.g. "Mongoose" vs the alias "moongoose").
//   3. Empty result: answer [] when the query is blank, when there is no
//      eligible event, when the best eligible score is below THRESHOLD, or
//      when the best INELIGIBLE event outscores the best eligible one by
//      more than INEL_RATIO (the query is really about a pinned fact, an
//      open question, a superseded belief or another user's belief, so the
//      correct answer is empty). Otherwise return the top 10 eligible ids.
//
// Invocation (all supported; the grader uses the env-var form):
//   node main.ts                                  (reads $MAKEFUN_INPUT_DIR or /input,
//                                                  writes $MAKEFUN_OUTPUT_DIR or /output)
//   node main.ts <input-dir-or-file>              (output dir from env, else /output)
//   node main.ts <input> <output>                 (single case)
//   node main.ts <input> <expected> <output>      (checker-style; <expected> is ignored)
import { existsSync, mkdirSync, readFileSync, readdirSync, statSync, writeFileSync } from "node:fs";
import { basename, join } from "node:path";

// ---- tuned constants (calibrated on the 77 public dev cases) ----
const THRESHOLD = 3.45; // minimum top BM25 score to answer non-empty
const INEL_RATIO = 3.0; // top ineligible score above this multiple of the top eligible score -> []
const INEL_FLOOR = 3.5; // ...and only when the ineligible score itself is this high
const NAME_BOOST = 2; // extra copies of canonical_name / alias tokens in a document
const K1 = 1.2;
const BM25_B = 0.75;

// ---- text handling ----
// Words that carry no retrieval signal in this corpus. "any" matters: it is
// both a quantifier in queries ("any open questions?") and TypeScript's `any`
// type in content. "user" is in canonical names ("other_user_secret") and in
// queries ("my user model") without naming a belief.
const STOP = new Set(
  ("a an the is are was were do does did how what when where which who whom whose why " +
    "my i me you your yours we our it its this that these those there here to of in on for with " +
    "and or but not no as at by from be been being have has had will would should could can may " +
    "might must shall then than so such if any user their they them he she his her him " +
    "s t re ve ll d m").split(" ")
);

// Light stemmer: plural -s, -ies -> -y, and verb/noun suffixes -ing, -ed,
// -ment, -ation, -tion. Deliberately NOT stripping a trailing -e, so "write"
// and "writing" stay distinct (the corpus has "Writes TypeScript" as a fact
// and "writing" as a domain word; conflating them misfires).
function stem(t) {
  if (t.length > 4 && t.endsWith("ies")) return t.slice(0, -3) + "y";
  if (t.length > 3 && t.endsWith("s") && !t.endsWith("ss") && !t.endsWith("us") && !t.endsWith("is")) t = t.slice(0, -1);
  if (t.length > 5 && t.endsWith("ing")) t = t.slice(0, -3);
  else if (t.length > 4 && t.endsWith("ed")) t = t.slice(0, -2);
  if (t.length > 6 && t.endsWith("ment")) t = t.slice(0, -4);
  else if (t.length > 6 && t.endsWith("ation")) t = t.slice(0, -5);
  else if (t.length > 5 && t.endsWith("tion")) t = t.slice(0, -4);
  return t;
}

function tokenize(text) {
  return (String(text || "").toLowerCase().match(/[a-z0-9]+/g) || [])
    .filter((t) => t.length >= 2 || /^\d$/.test(t))
    .filter((t) => !STOP.has(t))
    .map(stem);
}

// ---- eligibility (the gold rule) ----
function isEligible(ev, req) {
  const a = ev.attributes || {};
  if (ev.owner !== req.user) return false;
  if (a.epistemic_status === "superseded" || a.epistemic_status === "archived") return false;
  if (a.superseded_by) return false;
  if (a.resolved_at) return false;
  if (a.type === "open_question") return false;
  if (a.pinned) return false;
  const sc = a.scope;
  if (sc && sc.includes("user:universal")) return false;
  if (!sc || sc.length === 0) return true; // no scope attribute: in every scope
  const qs = req.scope || [];
  if (qs.length === 0) return true; // query with no scope restricts nothing
  return sc.some((s) => qs.includes(s));
}

// ---- fuzzy token matching ----
// Optimal-string-alignment Damerau-Levenshtein, capped: length differs by
// more than 2, or either token is short, and the distance is over the cap.
function dla(a, b) {
  const m = a.length;
  const n = b.length;
  if (Math.abs(m - n) > 2) return 3;
  const d = [];
  for (let i = 0; i <= m; i++) {
    d.push(new Array(n + 1).fill(0));
    d[i][0] = i;
  }
  for (let j = 0; j <= n; j++) d[0][j] = j;
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      let v = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost);
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) v = Math.min(v, d[i - 2][j - 2] + 1);
      d[i][j] = v;
    }
  }
  return d[m][n];
}

// 1.0 exact, 0.8 prefix (either direction, both tokens at least 4 chars),
// 0.7 one edit, 0.5 two edits (long tokens only), else 0.
function matchWeight(q, t) {
  if (q === t) return 1.0;
  if (q.length >= 4 && t.length >= 4 && (t.startsWith(q) || q.startsWith(t))) return 0.8;
  if (q.length >= 5 && t.length >= 5) {
    const d = dla(q, t);
    const maxD = Math.max(q.length, t.length) >= 8 ? 2 : 1;
    if (d <= maxD) return d === 1 ? 0.7 : 0.5;
  }
  return 0;
}

// ---- scoring ----
function docTokens(ev) {
  const a = ev.attributes || {};
  let toks = tokenize(ev.content || "");
  const name = tokenize(a.canonical_name || "");
  const aliases = (a.aliases || []).flatMap((x) => tokenize(x));
  for (let i = 0; i < NAME_BOOST; i++) toks = toks.concat(name, aliases);
  return toks;
}

function answerCase(input) {
  const req = input.request || {};
  const query = String(req.query || "").trim();
  const topK = Number.isInteger(req.budget?.top_k) && req.budget.top_k > 0 ? req.budget.top_k : 10;
  const events = Array.isArray(input.events) ? input.events : [];
  if (!query) return [];
  const qToks = tokenize(query);
  if (qToks.length === 0) return [];

  const docs = events.map((ev) => ({ id: ev.id, toks: docTokens(ev), elig: isEligible(ev, req) }));
  const n = docs.length;
  if (n === 0) return [];
  const eligible = docs.filter((d) => d.elig);
  if (eligible.length === 0) return [];

  // Match weights are cached per (query token, document token) pair.
  const mwCache = new Map();
  const mw = (q, t) => {
    const k = q + "|" + t;
    let v = mwCache.get(k);
    if (v === undefined) {
      v = matchWeight(q, t);
      mwCache.set(k, v);
    }
    return v;
  };

  // Document frequency over ALL events, so a small eligible set does not
  // collapse the IDF.
  const df = new Map();
  for (const qt of qToks) {
    let c = 0;
    for (const d of docs) {
      for (const t of d.toks) {
        if (mw(qt, t) > 0) {
          c++;
          break;
        }
      }
    }
    df.set(qt, c);
  }
  const avgLen = docs.reduce((s, d) => s + d.toks.length, 0) / n;

  const score = (d) => {
    const tf = new Map();
    for (const t of d.toks) tf.set(t, (tf.get(t) || 0) + 1);
    let s = 0;
    for (const qt of qToks) {
      let best = 0;
      let bestF = 0;
      for (const [t, f] of tf) {
        const w = mw(qt, t);
        if (w > best) {
          best = w;
          bestF = f;
        }
      }
      if (!best) continue;
      const dfi = df.get(qt) || 0;
      const idf = Math.log(1 + (n - dfi + 0.5) / (dfi + 0.5));
      const f = bestF * best;
      s += (idf * (f * (K1 + 1))) / (f + K1 * (1 - BM25_B + (BM25_B * d.toks.length) / avgLen));
    }
    return s;
  };

  const ranked = eligible
    .map((d) => [d.id, score(d)])
    .sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1));
  const topScore = ranked.length ? ranked[0][1] : 0;
  if (topScore < THRESHOLD) return [];

  // The query is really about an ineligible tier (pinned fact, open
  // question, superseded belief, another user): the correct answer is [].
  let topInel = 0;
  for (const d of docs) {
    if (d.elig) continue;
    const s = score(d);
    if (s > topInel) topInel = s;
  }
  if (topInel > INEL_FLOOR && topInel > topScore * INEL_RATIO) return [];

  return ranked.slice(0, topK).map(([id]) => id);
}

// ---- io ----
// Process one case file, writing its answer. Never throws: on any failure
// the case gets [] rather than no output file.
function runCase(inPath, outPath) {
  try {
    const input = JSON.parse(readFileSync(inPath, "utf8"));
    writeFileSync(outPath, JSON.stringify(answerCase(input)), "utf8");
  } catch {
    try {
      writeFileSync(outPath, "[]", "utf8");
    } catch {
      // output directory itself is unusable; nothing more can be done.
    }
  }
}

function main() {
  const args = process.argv.slice(2);
  const inputDir = process.env.MAKEFUN_INPUT_DIR || "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";
  let inPath = null;
  let outPath = null;
  if (args.length >= 3) {
    inPath = args[0]; // checker-style: <input> <expected> <output>; expected ignored
    outPath = args[2];
  } else if (args.length === 2) {
    inPath = args[0];
    outPath = args[1];
  } else if (args.length === 1) {
    inPath = args[0];
  }

  if (inPath && outPath) {
    runCase(inPath, outPath);
    return;
  }
  if (inPath) {
    const st = existsSync(inPath) ? statSync(inPath) : null;
    mkdirSync(outputDir, { recursive: true });
    if (st && st.isFile()) {
      const id = basename(inPath).replace(/\.in$/, "");
      runCase(inPath, join(outputDir, id + ".out"));
    } else if (st && st.isDirectory()) {
      for (const f of readdirSync(inPath).sort()) {
        if (f.endsWith(".in")) runCase(join(inPath, f), join(outputDir, f.replace(/\.in$/, ".out")));
      }
    }
    return;
  }
  mkdirSync(outputDir, { recursive: true });
  for (const f of readdirSync(inputDir).sort()) {
    if (f.endsWith(".in")) runCase(join(inputDir, f), join(outputDir, f.replace(/\.in$/, ".out")));
  }
}

main();
