#!/usr/bin/env node
'use strict';

/*
 * Boreal: a self-hosted AI chat website.
 *
 *   node server.js
 *
 * No npm packages are needed. Requires Node 18 or newer.
 * Your API keys stay on this server and are never sent to the browser.
 * Settings live in a `.env` file (see `.env.example`) or in real environment variables.
 */

const http = require('node:http');
const fs = require('node:fs');
const path = require('node:path');
const crypto = require('node:crypto');
const zlib = require('node:zlib');

const VERSION = '1.0.0';

// ---------------------------------------------------------------------------
// Limits that protect the server (the UI enforces friendlier versions of these)
// ---------------------------------------------------------------------------
const MAX_MESSAGES = 600;
const MAX_SYSTEM_CHARS = 20000;
const HARD_MAX_CHARS = 2000000; // all text in one request
const MAX_IMAGES_PER_REQUEST = 20;
const MAX_IMAGE_B64_CHARS = 8000000; // about 6 MB of image data
const IMAGE_TYPES = new Set(['image/png', 'image/jpeg', 'image/webp', 'image/gif']);
const COOKIE_NAME = 'boreal_session';
const HEARTBEAT_MS = 15000;
const RETRYABLE_NET = new Set(['ECONNRESET', 'ETIMEDOUT', 'EAI_AGAIN', 'EPIPE', 'UND_ERR_SOCKET', 'UND_ERR_CONNECT_TIMEOUT']);

const DEFAULT_SYSTEM_PROMPT = [
  'You are a helpful, honest assistant chatting with someone in a web app called {{app}}. Today is {{date}}.',
  '',
  'How to answer:',
  '- Be direct. Lead with the answer, then explain. Ask a clarifying question only when you cannot proceed without one.',
  '- Format with Markdown when it helps: short paragraphs, lists, tables for comparisons, and fenced code blocks with a language tag for all code.',
  '- The app cannot render LaTeX. Write math in plain text or Unicode (for example x\u00b2, \u221a2, \u2264, \u03c0), never with $...$ or \\(...\\).',
  '- If you are not sure about something, say so instead of guessing. If asked which model you are, say you are an AI assistant, and name the underlying model only if you know it.',
].join('\n');

// ---------------------------------------------------------------------------
// Providers. Add your key and the provider switches on.
// Model list syntax for the *_MODELS variables:  id|Display name|vision, id2, id3|Name
// ---------------------------------------------------------------------------
const PRESETS = [
  {
    id: 'anthropic', label: 'Anthropic', kind: 'anthropic',
    keyEnv: 'ANTHROPIC_API_KEY', baseEnv: 'ANTHROPIC_BASE_URL', base: 'https://api.anthropic.com', modelsEnv: 'ANTHROPIC_MODELS',
    version: '2026-10-21', // the "anthropic-version" header; override with ANTHROPIC_VERSION
    vision: true, contextChars: 600000,
    models: [['claude-sonnet-5-5', 'Claude Sonnet 5.5'], ['claude-opus-5-5', 'Claude Opus 5.5'], ['claude-haiku-5-5', 'Claude Haiku 5.5']],
  },
  {
    id: 'openai', label: 'OpenAI', kind: 'openai',
    keyEnv: 'OPENAI_API_KEY', baseEnv: 'OPENAI_BASE_URL', base: 'https://api.openai.com/v1', modelsEnv: 'OPENAI_MODELS',
    vision: true, contextChars: 400000,
    models: [['gpt-6.2-sol', 'GPT-6.2 Sol'], ['gpt-6.3-astra', 'GPT-6.3 Astra'], ['gpt-6-luna', 'GPT-6 Luna']],
  },
  {
    id: 'gemini', label: 'Google', kind: 'openai',
    keyEnv: 'GEMINI_API_KEY', base: 'https://generativelanguage.googleapis.com/v1beta/openai', modelsEnv: 'GEMINI_MODELS',
    vision: true, contextChars: 400000,
    models: [['gemini-3.8-flash', 'Gemini 3.8 Flash']],
  },
  {
    id: 'groq', label: 'Groq', kind: 'openai',
    keyEnv: 'GROQ_API_KEY', base: 'https://api.groq.com/openai/v1', modelsEnv: 'GROQ_MODELS',
    vision: false, contextChars: 30000,
    models: [['llama-3.3-70b-versatile', 'Llama 3.3 70B'], ['openai/gpt-oss-120b', 'GPT-OSS 120B'], ['openai/gpt-oss-20b', 'GPT-OSS 20B']],
  },
  {
    id: 'openrouter', label: 'OpenRouter', kind: 'openai',
    keyEnv: 'OPENROUTER_API_KEY', base: 'https://openrouter.ai/api/v1', modelsEnv: 'OPENROUTER_MODELS',
    vision: false, contextChars: 60000,
    models: [['openrouter/free', 'Free models router']],
  },
  {
    // Any other OpenAI-compatible server: Ollama, LM Studio, vLLM, DeepSeek, Mistral, Together, ...
    id: 'custom', label: 'Custom', kind: 'openai',
    keyEnv: 'CUSTOM_API_KEY', baseEnv: 'CUSTOM_BASE_URL', base: '', modelsEnv: 'CUSTOM_MODELS',
    vision: false, contextChars: 100000, models: [],
  },
];

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------
const envStr = (v) => (typeof v === 'string' ? v.trim() : '');
const stripQuotes = (s) => {
  s = String(s || '').trim();
  if (s.length >= 2 && ((s[0] === '"' && s[s.length - 1] === '"') || (s[0] === "'" && s[s.length - 1] === "'"))) return s.slice(1, -1).trim();
  return s;
};
// Whole numbers only (1,000 and 1_000 are accepted). Anything else falls back to the default and is
// reported through onProblem, because a limit that quietly turns into 0 would switch its protection off.
function envInt(v, dflt, min, max, onProblem) {
  let s = String(v == null ? '' : v).trim();
  if (s === '') return dflt;
  if (/^\d{1,3}([,_]\d{3})+$/.test(s)) s = s.replace(/[,_]/g, '');
  if (!/^\d{1,15}$/.test(s)) { if (onProblem) onProblem('format', dflt); return dflt; }
  const n = parseInt(s, 10);
  const used = Math.min(max, Math.max(min, n));
  if (used !== n && onProblem) onProblem('range', used);
  return used;
}
const envBool = (v) => /^(1|true|yes|on)$/i.test(String(v == null ? '' : v).trim());
const isPlainObject = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);
const sha256 = (s) => crypto.createHash('sha256').update(s).digest();

function abortError() {
  const e = new Error('Aborted');
  e.name = 'AbortError';
  return e;
}
function sleep(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal && signal.aborted) return reject(abortError());
    const onAbort = () => { clearTimeout(t); reject(abortError()); };
    const t = setTimeout(() => { if (signal) signal.removeEventListener('abort', onAbort); resolve(); }, ms);
    if (signal) signal.addEventListener('abort', onAbort, { once: true });
  });
}
function safeEqual(a, b) {
  const ab = Buffer.from(String(a));
  const bb = Buffer.from(String(b));
  return ab.length === bb.length && crypto.timingSafeEqual(ab, bb);
}

class HttpError extends Error {
  constructor(status, code, message, headers) {
    super(message);
    this.status = status;
    this.code = code;
    this.headers = headers || {};
  }
}

class ProviderError extends Error {
  constructor({ status = 0, code = 'provider_error', message, retryAfter, log }) {
    super(message);
    this.status = status;
    this.code = code;
    this.retryAfter = retryAfter;
    this.log = log;
  }
}

// ---------------------------------------------------------------------------
// .env loading (tiny parser, so no dependency is needed)
// ---------------------------------------------------------------------------
function parseDotEnv(text) {
  const out = {};
  text = String(text).replace(/^\uFEFF/, '');
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line[0] === '#') continue;
    const m = /^(?:export\s+)?([A-Za-z_][A-Za-z0-9_.-]*)\s*=\s*(.*)$/.exec(line);
    if (!m) continue;
    let val = m[2];
    if (val[0] === '"') {
      let end = -1;
      for (let i = 1; i < val.length; i++) {
        if (val[i] === '\\') { i++; continue; }
        if (val[i] === '"') { end = i; break; }
      }
      const inner = end > 0 ? val.slice(1, end) : val.slice(1);
      val = inner.replace(/\\n/g, '\n').replace(/\\r/g, '\r').replace(/\\t/g, '\t').replace(/\\(["\\])/g, '$1');
    } else if (val[0] === "'") {
      const end = val.indexOf("'", 1);
      val = end > 0 ? val.slice(1, end) : val.slice(1);
    } else {
      val = val.replace(/\s+#.*$/, '').trim();
    }
    out[m[1]] = val;
  }
  return out;
}

function loadDotEnv(file, env) {
  env = env || process.env;
  let text;
  try { text = fs.readFileSync(file, 'utf8'); } catch { return false; }
  const parsed = parseDotEnv(text);
  for (const [k, v] of Object.entries(parsed)) if (env[k] === undefined) env[k] = v; // real environment wins
  return true;
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------
function parseModelList(str) {
  const out = [];
  const seen = new Set();
  for (const part of String(str || '').split(',')) {
    const bits = part.split('|').map((s) => s.trim());
    const id = bits[0];
    if (!id || seen.has(id)) continue;
    seen.add(id);
    let name = bits[1] || '';
    let flag = (bits[2] || '').toLowerCase();
    if (!bits[2] && /^(vision|text)$/i.test(name)) { flag = name.toLowerCase(); name = ''; }
    out.push({ id, name: name || id, vision: flag === 'vision' ? true : flag === 'text' ? false : undefined });
  }
  return out;
}

// The hosting service this server runs on, when it puts its own proxy in front of the app.
function detectHost(env) {
  if (env.REPL_ID || env.REPL_SLUG || env.REPLIT_DEV_DOMAIN || env.REPLIT_DB_URL || env.REPLIT_DEPLOYMENT) return 'Replit';
  if (env.RENDER || env.RENDER_SERVICE_ID) return 'Render';
  if (env.RAILWAY_ENVIRONMENT || env.RAILWAY_PROJECT_ID) return 'Railway';
  if (env.FLY_APP_NAME) return 'Fly.io';
  if (env.DYNO) return 'Heroku';
  if (env.KOYEB_APP_NAME) return 'Koyeb';
  return '';
}

// Websites allowed to show this site inside a frame. Normally none. Replit's preview pane is a frame.
function parseFrameAncestors(value, host, warnings) {
  const out = [];
  for (const raw of String(value || '').split(/[\s,]+/)) {
    if (!raw) continue;
    if (/^https?:\/\/(\*\.)?[a-z0-9-]+(\.[a-z0-9-]+)*(:\d{1,5})?$/i.test(raw)) out.push(raw.toLowerCase());
    else warnings.push(`FRAME_ANCESTORS: "${raw.slice(0, 40)}" is not a site address such as https://replit.com, so it was ignored.`);
  }
  if (host === 'Replit') for (const o of ['https://replit.com', 'https://*.replit.com']) if (!out.includes(o)) out.push(o);
  return out;
}

// Firebase sign-in: email and password accounts that live in the owner's own Firebase project.
// A mistake here must never leave the site open, so a bad setting turns into { broken } and nobody can sign in.
function parseEmailList(value) {
  const out = new Set();
  for (const raw of String(value || '').split(/[\s,;]+/)) {
    const e = raw.trim().toLowerCase();
    if (e && e.length <= 254 && /^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(e)) out.add(e);
  }
  return out;
}
function parseFirebase(env, warnings) {
  const apiKey = stripQuotes(envStr(env.FIREBASE_API_KEY));
  const projectId = stripQuotes(envStr(env.FIREBASE_PROJECT_ID));
  if (!apiKey && !projectId) return null;
  const broken = (message) => {
    warnings.push(message + ' Nobody can sign in until this is fixed.');
    return { broken: 'Sign-in is not set up correctly on the server. The owner needs to check the Firebase settings.', allowed: new Set() };
  };
  if (!apiKey || !projectId) return broken('To use Firebase sign-in, set both FIREBASE_API_KEY and FIREBASE_PROJECT_ID.');
  if (!/^[\x21-\x7e]{20,200}$/.test(apiKey)) return broken('FIREBASE_API_KEY does not look like a Firebase web API key (it starts with AIza).');
  if (!/^[a-z0-9][a-z0-9-]{3,40}$/.test(projectId)) return broken('FIREBASE_PROJECT_ID should be the project ID from Firebase project settings, for example my-app-1a2b3.');
  const listed = envStr(env.ALLOWED_EMAILS);
  const allowed = parseEmailList(listed);
  if (listed && !allowed.size) return broken('ALLOWED_EMAILS has no valid email address in it.');
  if (!allowed.size) warnings.push('ALLOWED_EMAILS is not set, so every account in your Firebase project can sign in. Boreal never creates accounts itself.');
  return { apiKey, projectId, allowed: allowed.size ? allowed : null, secret: stripQuotes(envStr(env.SESSION_SECRET)) };
}

function buildConfig(env) {
  env = env || process.env;
  const warnings = [];
  const int = (name, dflt, min, max) => envInt(env[name], dflt, min, max, (kind, used) => {
    const shown = String(env[name]).trim().slice(0, 24);
    warnings.push(kind === 'format'
      ? `${name} is "${shown}", which is not a whole number. Using ${used}.`
      : `${name} is ${shown}, outside the allowed range ${min} to ${max}. Using ${used}.`);
  });

  const rawProxy = envStr(env.TRUST_PROXY);
  let trustProxy = 0;
  if (/^\d+$/.test(rawProxy)) trustProxy = int('TRUST_PROXY', 0, 0, 10);
  else if (envBool(rawProxy)) trustProxy = 1;
  else if (rawProxy && !/^(0|false|no|off)$/i.test(rawProxy)) warnings.push(`TRUST_PROXY "${rawProxy.slice(0, 20)}" is not understood. Use 1 behind a host's proxy, or 0.`);
  const hostName = detectHost(env);
  if (hostName && !rawProxy) warnings.push(`This looks like ${hostName}. Set TRUST_PROXY to 1, or the rate limits and the sign-in lockout treat every visitor as one person.`);

  let password = env.ACCESS_PASSWORD ? stripQuotes(String(env.ACCESS_PASSWORD)) : '';
  if (env.ACCESS_PASSWORD && !password) warnings.push('ACCESS_PASSWORD is set but blank, so the site has no password.');
  const firebase = parseFirebase(env, warnings);
  if (firebase && password) {
    warnings.push('Firebase sign-in is on, so ACCESS_PASSWORD is ignored.');
    password = '';
  }
  const forceDemo = envBool(env.DEMO_MODE);
  const rawOutput = envStr(env.MAX_OUTPUT_TOKENS);

  const cfg = {
    version: VERSION,
    port: int('PORT', 3000, 0, 65535),
    host: envStr(env.HOST) || '0.0.0.0',
    appName: envStr(env.APP_NAME).replace(/[\r\n]+/g, ' ').slice(0, 40) || 'Boreal',
    password,
    firebase,
    sessionDays: int('SESSION_DAYS', 30, 1, 365),
    trustProxy,
    hostName,
    frameAncestors: parseFrameAncestors(env.FRAME_ANCESTORS, hostName, warnings),
    rateLimitPerMin: int('RATE_LIMIT_PER_MIN', 30, 0, 100000),
    maxConcurrentPerIp: int('MAX_CONCURRENT_PER_IP', 4, 0, 1000),
    dailyLimit: int('DAILY_LIMIT', 0, 0, 100000000),
    maxBodyBytes: int('MAX_BODY_MB', 12, 1, 100) * 1024 * 1024,
    maxOutputTokens: int('MAX_OUTPUT_TOKENS', 16000, 256, 128000),
    // Anthropic requires a cap, so it always has one. Other providers only get one when the owner asks for it:
    // some free plans count the cap against their per-minute allowance and would refuse a large one.
    outputCapExplicit: /^\d[\d,_]*$/.test(rawOutput),
    upstreamIdleMs: int('UPSTREAM_IDLE_SECONDS', 120, 5, 280) * 1000,
    demoDelayMs: int('DEMO_DELAY_MS', 18, 0, 2000),
    systemPrompt: env.SYSTEM_PROMPT ? String(env.SYSTEM_PROMPT).replace(/\\n/g, '\n') : DEFAULT_SYSTEM_PROMPT,
    demoForced: forceDemo,
    providers: [],
    models: [],
    warnings,
  };
  const contextOverride = int('MAX_CONTEXT_CHARS', 0, 0, 100000000);

  for (const p of PRESETS) {
    if (forceDemo) break; // DEMO_MODE means demo only, even when keys are present
    const key = stripQuotes(envStr(env[p.keyEnv]));
    let base = stripQuotes(envStr(p.baseEnv ? env[p.baseEnv] : '')) || p.base;
    let label = p.label;
    if (p.id === 'custom') {
      const hasModels = !!envStr(env.CUSTOM_MODELS);
      if (!base && !hasModels && !key) continue;
      if (!base || !hasModels) {
        warnings.push('To use a custom provider, set both CUSTOM_BASE_URL and CUSTOM_MODELS.');
        continue;
      }
      label = envStr(env.CUSTOM_NAME).slice(0, 30) || 'Custom';
    } else if (!key) {
      continue;
    }
    // A curly dash or quote that a phone adds when pasting would make every request fail with a confusing network error.
    if (key && !/^[\x21-\x7e]+$/.test(key)) {
      warnings.push(`${label}: the API key contains a space or a character that keys never have (a curly dash or quote added by pasting, for example). Copy the key again.`);
    }
    let u;
    try { u = new URL(base); } catch { u = null; }
    if (!u || (u.protocol !== 'http:' && u.protocol !== 'https:')) {
      warnings.push(`${label}: "${base}" is not a valid http(s) URL, so this provider was skipped.`);
      continue;
    }
    let cleanBase = u.origin + u.pathname.replace(/\/+$/, '');
    if (p.kind === 'anthropic') cleanBase = cleanBase.replace(/\/v1$/, '');
    else if (u.pathname === '/' || u.pathname === '') cleanBase = u.origin + '/v1';

    const provider = {
      id: p.id, label, kind: p.kind, base: cleanBase, key,
      version: p.kind === 'anthropic' ? (stripQuotes(envStr(env.ANTHROPIC_VERSION)) || p.version) : '',
    };
    const listed = parseModelList(env[p.modelsEnv]);
    const entries = listed.length ? listed : p.models.map(([id, name]) => ({ id, name }));
    for (const e of entries) {
      cfg.models.push({
        key: p.id + ':' + e.id,
        id: e.id,
        name: e.name,
        provider,
        vision: e.vision === undefined ? p.vision : e.vision,
        contextChars: contextOverride || p.contextChars,
      });
    }
    cfg.providers.push(provider);
  }

  cfg.demo = forceDemo || cfg.models.length === 0;
  if (cfg.demo) {
    cfg.models.push({
      key: 'demo:demo', id: 'demo', name: 'Demo (no AI connected)',
      provider: { id: 'demo', label: 'Demo', kind: 'demo', base: '', key: '' },
      vision: false, contextChars: contextOverride || 100000,
    });
  }
  const wanted = envStr(env.DEFAULT_MODEL);
  if (wanted) {
    const i = cfg.models.findIndex((m) => m.key === wanted || m.id === wanted);
    if (i > 0) cfg.models.unshift(cfg.models.splice(i, 1)[0]);
    else if (i < 0) warnings.push(`DEFAULT_MODEL "${wanted}" does not match any configured model.`);
  }
  cfg.modelsByKey = new Map(cfg.models.map((m) => [m.key, m]));
  return cfg;
}

// ---------------------------------------------------------------------------
// Request validation
// ---------------------------------------------------------------------------
const bad = (message, code) => new HttpError(400, code || 'bad_request', message);

function normalizePart(part, model) {
  if (!isPlainObject(part)) throw bad('Message content has an invalid part.');
  if (part.type === 'text') {
    if (typeof part.text !== 'string') throw bad('A text part needs a "text" string.');
    return { type: 'text', text: part.text };
  }
  if (part.type === 'image') {
    if (!IMAGE_TYPES.has(part.mime)) throw bad('Images must be PNG, JPEG, WebP or GIF.');
    if (typeof part.data !== 'string' || !part.data.length) throw bad('An image part needs base64 "data".');
    if (part.data.length > MAX_IMAGE_B64_CHARS) throw bad('An image is too large. Try a smaller one.', 'image_too_large');
    if (!/^[A-Za-z0-9+/]+={0,2}$/.test(part.data)) throw bad('An image is not valid base64 data.');
    if (!model.vision) throw bad(`${model.name} cannot read images. Pick a different model or remove the image.`, 'no_vision');
    return { type: 'image', mime: part.mime, data: part.data };
  }
  throw bad('Unsupported content type.');
}

function validateChatBody(body, cfg) {
  if (!isPlainObject(body)) throw bad('The request body must be a JSON object.');
  const model = cfg.modelsByKey.get(String(body.model || ''));
  if (!model) throw bad('That model is not available. Reload the page and pick another.', 'unknown_model');
  const system = body.system == null ? '' : body.system;
  if (typeof system !== 'string') throw bad('"system" must be a string.');
  if (system.length > MAX_SYSTEM_CHARS) throw bad(`Custom instructions are too long (limit ${MAX_SYSTEM_CHARS} characters).`);
  const raw = body.messages;
  if (!Array.isArray(raw) || raw.length === 0) throw bad('"messages" must be a non-empty array.');
  if (raw.length > MAX_MESSAGES) throw bad('This chat has too many messages. Start a new chat.', 'too_many_messages');

  // The page keeps a chat to about 90% of the model's context, so twice that only stops hand-made requests.
  const charLimit = Math.min(HARD_MAX_CHARS, Math.max(model.contextChars * 2, 100000));
  let chars = system.length;
  let images = 0;
  const msgs = [];
  for (const m of raw) {
    if (!isPlainObject(m) || (m.role !== 'user' && m.role !== 'assistant')) throw bad('Each message needs a role of "user" or "assistant".');
    let parts;
    if (typeof m.content === 'string') parts = [{ type: 'text', text: m.content }];
    else if (Array.isArray(m.content)) parts = m.content.map((p) => normalizePart(p, model));
    else throw bad('Message "content" must be a string or an array.');
    parts = parts.filter((p) => p.type !== 'text' || p.text.trim() !== '');
    if (!parts.length) continue; // empty messages are dropped, providers reject them
    if (m.role === 'assistant' && parts.some((p) => p.type !== 'text')) throw bad('Assistant messages can only contain text.');
    for (const p of parts) {
      if (p.type === 'text') chars += p.text.length;
      else images++;
    }
    if (chars > charLimit) throw new HttpError(413, 'too_large', 'This conversation is too long for this model. Start a new chat.');
    if (images > MAX_IMAGES_PER_REQUEST) throw bad(`Too many images in this chat (limit ${MAX_IMAGES_PER_REQUEST}). Start a new chat.`, 'too_many_images');
    const last = msgs[msgs.length - 1];
    if (last && last.role === m.role) { for (const p of parts) last.parts.push(p); } // a loop: spreading a huge array overflows the stack
    else msgs.push({ role: m.role, parts });
  }
  while (msgs.length && msgs[0].role !== 'user') msgs.shift();
  if (!msgs.length || msgs[msgs.length - 1].role !== 'user') throw bad('The conversation must end with a message from you.');
  return { model, system: system.trim(), messages: msgs };
}

function buildSystemPrompt(cfg, custom) {
  const date = new Date().toISOString().slice(0, 10);
  let s = cfg.systemPrompt.split('{{app}}').join(cfg.appName).split('{{date}}').join(date);
  if (custom) s += '\n\nThe user set these custom instructions for this chat. Follow them where reasonable:\n' + custom;
  return s;
}

// ---------------------------------------------------------------------------
// Streaming helpers
// ---------------------------------------------------------------------------
function parseSseBlock(block) {
  let event = '';
  const data = [];
  let has = false;
  for (const line of block.split('\n')) {
    if (!line || line[0] === ':') continue;
    const i = line.indexOf(':');
    const field = i === -1 ? line : line.slice(0, i);
    let value = i === -1 ? '' : line.slice(i + 1);
    if (value[0] === ' ') value = value.slice(1);
    if (field === 'data') { data.push(value); has = true; } else if (field === 'event') event = value;
  }
  return has ? { event, data: data.join('\n') } : null;
}

function readWithTimeout(reader, ms) {
  return new Promise((resolve, reject) => {
    const t = setTimeout(() => reject(new ProviderError({
      code: 'timeout',
      message: `The AI provider stopped responding for ${Math.round(ms / 1000)} seconds.`,
    })), ms);
    reader.read().then((v) => { clearTimeout(t); resolve(v); }, (e) => { clearTimeout(t); reject(e); });
  });
}

async function* readSse(body, idleMs) {
  const reader = body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buf = '';
  try {
    for (;;) {
      const chunk = await readWithTimeout(reader, idleMs);
      if (chunk.done) break;
      buf += decoder.decode(chunk.value, { stream: true });
      // Normalise CRLF, but hold back a trailing CR: its LF may arrive in the next chunk.
      const cut = buf.endsWith('\r') ? buf.length - 1 : buf.length;
      buf = buf.slice(0, cut).replace(/\r\n?/g, '\n') + buf.slice(cut);
      let idx;
      while ((idx = buf.indexOf('\n\n')) !== -1) {
        const block = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        const ev = parseSseBlock(block);
        if (ev) yield ev;
      }
    }
    buf = (buf + decoder.decode()).replace(/\r\n?/g, '\n');
    if (buf.trim()) {
      const ev = parseSseBlock(buf);
      if (ev) yield ev;
    }
  } finally {
    try { await reader.cancel(); } catch { /* already closed */ }
  }
}

// Keep API keys out of the console output. Hosting dashboards store these logs.
function scrub(text, secrets) {
  let s = String(text);
  for (const k of secrets || []) if (k && k.length >= 8) s = s.split(k).join('[key]');
  return s
    .replace(/\b(?:sk|gsk|rk|pk)[-_][A-Za-z0-9_-]{8,}/g, '[key]')
    .replace(/\bAIza[A-Za-z0-9_-]{16,}/g, '[key]')
    .replace(/\bBearer\s+[A-Za-z0-9._~+\/-]{8,}=*/gi, 'Bearer [key]');
}

function pickDetail(j) {
  if (!j) return '';
  if (Array.isArray(j)) j = j[0];
  const e = j && j.error !== undefined ? j.error : j;
  if (typeof e === 'string') return e.slice(0, 300);
  return String((e && e.message) || (j && j.message) || '').slice(0, 300);
}

// Reads a response body as text, giving up if it goes quiet and keeping at most maxChars.
async function readTextBounded(resp, idleMs, maxChars) {
  if (!resp.body) return '';
  const reader = resp.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let out = '';
  try {
    for (;;) {
      const chunk = await readWithTimeout(reader, idleMs);
      if (chunk.done) break;
      out += decoder.decode(chunk.value, { stream: true });
      if (out.length >= maxChars) return out.slice(0, maxChars);
    }
    return out + decoder.decode();
  } finally {
    try { await reader.cancel(); } catch { /* already closed */ }
  }
}

async function providerErrorFromResponse(resp, provider, idleMs) {
  let raw = '';
  try { raw = await readTextBounded(resp, idleMs, 4000); } catch { /* ignore */ }
  let detail = '';
  try { detail = pickDetail(JSON.parse(raw)); } catch { detail = /<\s*html/i.test(raw) ? '' : raw.replace(/\s+/g, ' ').slice(0, 200); }
  const s = resp.status;
  const retryAfter = parseInt(resp.headers.get('retry-after') || '', 10) || undefined;
  let message;
  let code = 'provider_error';
  if (s === 401 || s === 403) { code = 'bad_key'; message = `${provider.label} rejected the API key. Check the key you set on the server.`; detail = ''; }
  else if (s === 402) { code = 'billing'; message = `${provider.label} says this account is out of credit.`; }
  else if (s === 404) { code = 'model_not_found'; message = `${provider.label} could not find that model. Check the model name in your settings.`; }
  else if (s === 413) { code = 'too_large'; message = 'The conversation is too long for this model. Start a new chat.'; }
  else if (s === 429) { code = 'provider_rate_limit'; message = `${provider.label} is rate limiting this key${retryAfter ? ` (try again in ${retryAfter}s)` : ''}. Wait a moment and try again.`; }
  else if (s >= 500) { message = `${provider.label} had a problem (status ${s}). Try again in a moment.`; }
  else { message = `${provider.label} returned an error (status ${s}).`; }
  if (detail) message += ' Details: ' + detail;
  return new ProviderError({ status: s, code, message, retryAfter, log: `${provider.id} ${s} ${raw.slice(0, 300)}` });
}

// fetch refuses a header value with a character that cannot be sent, such as a curly dash inside an API key.
function isBadHeaderError(err) {
  if (!(err instanceof TypeError)) return false;
  if (/ByteString|header/i.test(String(err.message))) return true;
  return !!(err.cause && err.cause.code === 'UND_ERR_INVALID_ARG' && /header/i.test(String(err.cause.message)));
}

// Sends the request and returns the response once its headers arrive. `signal` is the visitor's connection:
// it keeps governing the reply body, so closing the tab stops the upstream request too.
// idleMs is a deadline for the headers; redirects are never followed, because they could carry the key elsewhere.
async function upstreamFetch(fetchFn, url, init, signal, provider, idleMs) {
  const MAX_RETRIES = 1;
  for (let attempt = 0; ; attempt++) {
    const ctl = new AbortController();
    const relay = () => ctl.abort();
    if (signal.aborted) ctl.abort(); else signal.addEventListener('abort', relay, { once: true });
    let timedOut = false;
    const timer = idleMs ? setTimeout(() => { timedOut = true; ctl.abort(); }, idleMs) : null;
    let resp;
    try {
      resp = await fetchFn(url, Object.assign({}, init, { signal: ctl.signal, redirect: 'manual' }));
    } catch (err) {
      signal.removeEventListener('abort', relay);
      if (signal.aborted) throw err;
      if (timedOut) {
        throw new ProviderError({ code: 'timeout', message: `${provider.label} did not answer within ${Math.round(idleMs / 1000)} seconds. Try again in a moment.` });
      }
      if (isBadHeaderError(err)) {
        throw new ProviderError({
          code: 'bad_key',
          message: `The ${provider.label} API key on the server has a character that cannot be sent (a curly dash or a space added by pasting, for example). Copy the key again and paste it into the server settings.`,
          log: `${provider.id} the API key has a character that cannot be sent in a header`,
        });
      }
      const code = (err && err.cause && err.cause.code) || (err && err.code) || '';
      if (attempt < MAX_RETRIES && RETRYABLE_NET.has(code)) { await sleep(600, signal); continue; }
      const hint = provider.id === 'custom' ? ' and CUSTOM_BASE_URL' : '';
      throw new ProviderError({
        code: 'network',
        message: `Couldn't reach ${provider.label}${code ? ' (' + code + ')' : ''}. Check the server's internet connection${hint}.`,
        log: String((err && err.cause && err.cause.message) || (err && err.message) || err),
      });
    } finally {
      if (timer) clearTimeout(timer);
    }
    if (resp.status >= 300 && resp.status < 400) {
      signal.removeEventListener('abort', relay);
      try { if (resp.body) await resp.body.cancel(); } catch { /* ignore */ }
      let where = '';
      try { where = ' to ' + new URL(String(resp.headers.get('location') || ''), url).host; } catch { /* no usable Location */ }
      throw new ProviderError({
        status: resp.status,
        code: 'redirect',
        message: `${provider.label} redirected the request${where}. Change the server's base URL to the final address.`,
        log: `${provider.id} redirect ${resp.status}${where}`,
      });
    }
    if (resp.ok) return resp; // the relay stays attached, so a visitor who leaves still stops the body
    const perr = await providerErrorFromResponse(resp, provider, idleMs);
    signal.removeEventListener('abort', relay);
    if (attempt < MAX_RETRIES && [500, 502, 503, 504, 529].includes(resp.status)) { await sleep(700, signal); continue; }
    throw perr;
  }
}

// ---------------------------------------------------------------------------
// Provider adapters. Each yields {type:'text', text} and finally {type:'done', stop}.
// stop is one of: 'end', 'length', 'refusal'
// ---------------------------------------------------------------------------
function anthropicContent(parts) {
  const images = parts.filter((p) => p.type === 'image');
  const texts = parts.filter((p) => p.type === 'text');
  if (!images.length && texts.length === 1) return texts[0].text;
  return [
    ...images.map((p) => ({ type: 'image', source: { type: 'base64', media_type: p.mime, data: p.data } })),
    ...texts.map((p) => ({ type: 'text', text: p.text })),
  ];
}

function mapAnthropicStop(reason) {
  if (reason === 'max_tokens' || reason === 'model_context_window_exceeded') return 'length';
  if (reason === 'refusal') return 'refusal';
  return 'end';
}

async function* streamAnthropic(ctx) {
  const { model, system, messages, signal, cfg, fetchFn } = ctx;
  const p = model.provider;
  const body = {
    model: model.id,
    max_tokens: cfg.maxOutputTokens,
    stream: true,
    messages: messages.map((m) => ({ role: m.role, content: anthropicContent(m.parts) })),
  };
  if (system) body.system = system;
  const resp = await upstreamFetch(fetchFn, p.base + '/v1/messages', {
    method: 'POST',
    headers: {
      'content-type': 'application/json',
      accept: 'text/event-stream',
      'x-api-key': p.key,
      'anthropic-version': p.version,
    },
    body: JSON.stringify(body),
  }, signal, p, cfg.upstreamIdleMs);
  if (!resp.body) throw new ProviderError({ code: 'empty', message: `${p.label} sent an empty response.` });

  let stop = null;
  let finished = false;
  for await (const ev of readSse(resp.body, cfg.upstreamIdleMs)) {
    let data;
    try { data = JSON.parse(ev.data); } catch { continue; }
    if (!data || typeof data !== 'object') continue;
    if (data.type === 'content_block_delta') {
      if (data.delta && data.delta.type === 'text_delta' && data.delta.text) yield { type: 'text', text: data.delta.text };
    } else if (data.type === 'content_block_start') {
      if (data.content_block && data.content_block.type === 'text' && data.content_block.text) yield { type: 'text', text: data.content_block.text };
    } else if (data.type === 'message_delta') {
      if (data.delta && data.delta.stop_reason) stop = data.delta.stop_reason;
    } else if (data.type === 'message_stop') {
      finished = true;
      break;
    } else if (data.type === 'error') {
      const e = data.error || {};
      throw new ProviderError({
        code: 'provider_error',
        message: e.type === 'overloaded_error'
          ? `${p.label} is overloaded right now. Try again in a moment.`
          : `${p.label} stopped the reply: ${String(e.message || e.type || 'unknown error').slice(0, 300)}`,
        log: `${p.id} stream error ${JSON.stringify(e).slice(0, 300)}`,
      });
    }
  }
  if (!finished) throw new ProviderError({ code: 'incomplete', message: `The reply from ${p.label} ended unexpectedly. What arrived is shown above.` });
  yield { type: 'done', stop: mapAnthropicStop(stop) };
}

function openaiContent(parts) {
  const images = parts.filter((p) => p.type === 'image');
  const texts = parts.filter((p) => p.type === 'text');
  if (!images.length) return texts.map((p) => p.text).join('\n\n');
  return [
    ...texts.map((p) => ({ type: 'text', text: p.text })),
    ...images.map((p) => ({ type: 'image_url', image_url: { url: `data:${p.mime};base64,${p.data}` } })),
  ];
}

function mapOpenAIStop(reason) {
  if (reason === 'length') return 'length';
  if (reason === 'content_filter') return 'refusal';
  return 'end';
}

async function* streamOpenAI(ctx) {
  const { model, system, messages, signal, cfg, fetchFn } = ctx;
  const p = model.provider;
  const outMessages = [];
  if (system) outMessages.push({ role: 'system', content: system });
  for (const m of messages) outMessages.push({ role: m.role, content: openaiContent(m.parts) });
  const body = { model: model.id, messages: outMessages, stream: true };
  // Only when the owner set MAX_OUTPUT_TOKENS. OpenAI's newer models want max_completion_tokens; other servers know max_tokens.
  if (cfg.outputCapExplicit) body[p.id === 'openai' ? 'max_completion_tokens' : 'max_tokens'] = cfg.maxOutputTokens;
  const headers = { 'content-type': 'application/json', accept: 'text/event-stream' };
  if (p.key) headers.authorization = 'Bearer ' + p.key;
  const resp = await upstreamFetch(fetchFn, p.base + '/chat/completions', { method: 'POST', headers, body: JSON.stringify(body) }, signal, p, cfg.upstreamIdleMs);
  if (!resp.body) throw new ProviderError({ code: 'empty', message: `${p.label} sent an empty response.` });

  const ctype = String(resp.headers.get('content-type') || '').toLowerCase();
  if (ctype.includes('text/html')) {
    throw new ProviderError({ code: 'bad_response', message: `${p.label} answered with a web page instead of a chat reply. Check the base URL.` });
  }
  if (ctype.includes('application/json')) {
    // Some servers ignore stream:true and send the whole reply at once.
    let j;
    try { j = JSON.parse(await readTextBounded(resp, cfg.upstreamIdleMs, 4000000)); } catch (e) {
      if (e instanceof ProviderError && e.code === 'timeout') throw e;
      throw new ProviderError({ code: 'bad_response', message: `${p.label} sent a reply that could not be read.` });
    }
    if (j && j.error) throw new ProviderError({ code: 'provider_error', message: `${p.label} returned an error: ${pickDetail(j)}` });
    const choice = j && j.choices && j.choices[0];
    const text = choice && choice.message && typeof choice.message.content === 'string' ? choice.message.content : '';
    if (text) yield { type: 'text', text };
    yield { type: 'done', stop: mapOpenAIStop(choice && choice.finish_reason) };
    return;
  }

  let stop = null;
  let finished = false;
  for await (const ev of readSse(resp.body, cfg.upstreamIdleMs)) {
    const d = ev.data.trim();
    if (d === '[DONE]') { finished = true; break; }
    let data;
    try { data = JSON.parse(d); } catch { continue; }
    if (!data || typeof data !== 'object') continue;
    if (data.error) {
      throw new ProviderError({
        code: 'provider_error',
        message: `${p.label} stopped the reply: ${pickDetail(data)}`,
        log: `${p.id} stream error ${JSON.stringify(data.error).slice(0, 300)}`,
      });
    }
    const choice = Array.isArray(data.choices) ? data.choices[0] : null;
    if (!choice) continue;
    const delta = choice.delta;
    if (delta && typeof delta.content === 'string' && delta.content) yield { type: 'text', text: delta.content };
    if (choice.finish_reason) { stop = choice.finish_reason; finished = true; }
  }
  if (!finished) throw new ProviderError({ code: 'incomplete', message: `The reply from ${p.label} ended unexpectedly. What arrived is shown above.` });
  yield { type: 'done', stop: mapOpenAIStop(stop) };
}

function demoReply(messages) {
  const last = messages[messages.length - 1];
  const text = last ? last.parts.filter((p) => p.type === 'text').map((p) => p.text).join('\n').trim() : '';
  const quote = text.slice(0, 240).split('\n').map((l) => '> ' + l).join('\n');
  return [
    "**Demo mode.** No AI model is connected yet, so this reply is scripted and doesn't answer your question.",
    '',
    text ? 'You wrote:\n\n' + quote + (text.length > 240 ? ' ...' : '') + '\n' : '',
    '### Connect a real model',
    '',
    '1. Get an API key from Anthropic, OpenAI, Google Gemini, Groq or OpenRouter.',
    '2. Save it as a setting. On your own computer, put this line in a file named `.env` next to `server.js`. On a host such as Replit, Render or Railway, add the same name and value under Secrets or Environment variables instead:',
    '',
    '```bash',
    'ANTHROPIC_API_KEY=your-key-here',
    '```',
    '',
    '3. Restart the server (or redeploy on a host). Your models will appear in the picker at the top.',
    '',
    'The README lists the variable name for each provider, including free options.',
  ].join('\n');
}

async function* streamDemo(ctx) {
  const { messages, signal, cfg } = ctx;
  const text = demoReply(messages);
  const pieces = text.match(/\S+\s*|\s+/g) || [];
  for (let i = 0; i < pieces.length; i += 2) {
    if (signal.aborted) throw abortError();
    yield { type: 'text', text: pieces.slice(i, i + 2).join('') };
    if (cfg.demoDelayMs) await sleep(cfg.demoDelayMs, signal);
  }
  yield { type: 'done', stop: 'end' };
}

function adapterFor(model) {
  if (model.provider.kind === 'anthropic') return streamAnthropic;
  if (model.provider.kind === 'openai') return streamOpenAI;
  return streamDemo;
}

// ---------------------------------------------------------------------------
// Rate limiting (in memory)
// ---------------------------------------------------------------------------
class Windowed {
  constructor(limit, windowMs) { this.limit = limit; this.windowMs = windowMs; this.map = new Map(); }
  entry(key, now) {
    let e = this.map.get(key);
    if (!e || now >= e.reset) { e = { count: 0, reset: now + this.windowMs }; this.map.set(key, e); }
    return e;
  }
  blockedFor(key) {
    if (!this.limit) return 0;
    const now = Date.now();
    const e = this.entry(key, now);
    return e.count >= this.limit ? Math.max(1, Math.ceil((e.reset - now) / 1000)) : 0;
  }
  add(key) { this.entry(key, Date.now()).count++; }
  reset(key) { this.map.delete(key); }
  sweep() { const now = Date.now(); for (const [k, e] of this.map) if (now >= e.reset) this.map.delete(k); }
}

// ---------------------------------------------------------------------------
// The page (index.html): served with a strict Content-Security-Policy.
// Inline <script>/<style> blocks are allowed by hash, so nothing injected can run.
// ---------------------------------------------------------------------------
function makePageLoader(file, frameAncestors) {
  const ancestors = frameAncestors && frameAncestors.length ? frameAncestors.join(' ') : "'none'";
  let cached = null;
  return function load() {
    const st = fs.statSync(file);
    if (cached && cached.mtimeMs === st.mtimeMs && cached.size === st.size) return cached;
    // A browser reads every line break as a single LF before it checks an inline script's hash,
    // so a file saved with Windows line endings must be hashed (and served) the same way.
    const html = fs.readFileSync(file, 'utf8').replace(/\r\n?/g, '\n');
    const hashes = { script: [], style: [] };
    html.replace(/<(script|style)\b([^>]*)>([\s\S]*?)<\/\1\s*>/gi, (m, tag, attrs, body) => {
      tag = tag.toLowerCase();
      if (tag === 'script' && (/\bsrc\s*=/i.test(attrs) || /type\s*=\s*["']?application\/(ld\+)?json/i.test(attrs))) return m;
      hashes[tag].push("'sha256-" + crypto.createHash('sha256').update(body).digest('base64') + "'");
      return m;
    });
    const csp = [
      "default-src 'none'",
      "script-src " + (hashes.script.join(' ') || "'none'"),
      "style-src " + (hashes.style.join(' ') || "'none'"),
      "img-src 'self' data: blob:",
      "font-src data:",
      "connect-src 'self'",
      "base-uri 'none'",
      "form-action 'self'",
      'frame-ancestors ' + ancestors,
      "object-src 'none'",
    ].join('; ');
    const buf = Buffer.from(html, 'utf8');
    cached = {
      mtimeMs: st.mtimeMs,
      size: st.size,
      buf,
      gz: zlib.gzipSync(buf, { level: 9 }),
      etag: 'W/"' + crypto.createHash('sha1').update(buf).digest('hex').slice(0, 20) + '"',
      csp,
    };
    return cached;
  };
}

// ---------------------------------------------------------------------------
// The app
// ---------------------------------------------------------------------------
function createApp(cfg, deps) {
  deps = deps || {};
  const fetchFn = deps.fetch || globalThis.fetch;
  if (typeof fetchFn !== 'function') throw new Error('This server needs Node 18 or newer (the built-in fetch is missing).');
  const indexFile = deps.indexFile || path.join(__dirname, 'index.html');
  const loadPage = makePageLoader(indexFile, cfg.frameAncestors);

  const chatLimiter = new Windowed(cfg.rateLimitPerMin, 60000);
  const loginLimiter = new Windowed(8, 10 * 60000);
  const inflight = new Map();
  const activeStreams = new Set(); // replies being written right now, so a shutdown can tell their readers
  const daily = { day: '', count: 0 };
  const passwordHash = cfg.password ? sha256(cfg.password) : null;
  // Derived from the password with a slow hash, so a stolen cookie cannot be used to guess the password offline.
  // Restarts keep everyone signed in; changing the password signs everyone out.
  const sessionKey = cfg.password ? crypto.scryptSync(cfg.password, 'boreal-session-v1', 32) : null;
  const secrets = cfg.providers.map((p) => p.key).filter(Boolean);
  const sweeper = setInterval(() => { chatLimiter.sweep(); loginLimiter.sweep(); }, 60000);
  sweeper.unref();

  // ----- small response helpers -----
  const baseHeaders = {
    'X-Content-Type-Options': 'nosniff',
    'Referrer-Policy': 'no-referrer',
    'Cross-Origin-Opener-Policy': 'same-origin',
    'Permissions-Policy': 'camera=(), microphone=(), geolocation=(), payment=()',
  };
  // X-Frame-Options cannot name a site, so it is left out when some site (Replit's preview pane) may frame this one.
  if (!(cfg.frameAncestors || []).length) baseHeaders['X-Frame-Options'] = 'DENY';
  function sendJson(res, status, obj, extra) {
    const body = Buffer.from(JSON.stringify(obj));
    res.writeHead(status, Object.assign({}, baseHeaders, {
      'Content-Type': 'application/json; charset=utf-8',
      'Content-Length': body.length,
      'Cache-Control': 'no-store',
    }, extra || {}));
    res.end(body);
  }
  const sendError = (res, status, code, message, extra) => sendJson(res, status, { error: { code, message } }, extra);

  let warnedProxy = false;
  function clientIp(req) {
    let ip = req.socket.remoteAddress || 'unknown';
    if (cfg.trustProxy) {
      const xff = String(req.headers['x-forwarded-for'] || '').split(',').map((s) => s.trim()).filter(Boolean);
      if (xff.length) ip = xff[Math.max(0, xff.length - cfg.trustProxy)];
    } else if (!warnedProxy && req.headers['x-forwarded-for']) {
      warnedProxy = true;
      console.warn('[server] Requests are arriving through a proxy, but TRUST_PROXY is 0, so every visitor counts as one person for the rate limits and the sign-in lockout. Set TRUST_PROXY=1 if this site runs on Replit, Render, Railway, Fly.io or a similar host.');
    }
    return ip.replace(/^::ffff:/, '');
  }
  const isHttps = (req) => !!req.socket.encrypted || /https/i.test(String(req.headers['x-forwarded-proto'] || ''));

  // ----- auth (a signed cookie; changing ACCESS_PASSWORD signs everyone out) -----
  const sign = (exp) => crypto.createHmac('sha256', sessionKey).update(String(exp)).digest('base64url');
  function parseCookies(header) {
    const out = {};
    for (const part of String(header || '').split(';')) {
      const i = part.indexOf('=');
      if (i > 0) out[part.slice(0, i).trim()] = part.slice(i + 1).trim();
    }
    return out;
  }
  function isAuthed(req) {
    if (!cfg.password) return true;
    const v = parseCookies(req.headers.cookie)[COOKIE_NAME];
    if (!v) return false;
    const dot = v.indexOf('.');
    if (dot < 1) return false;
    const exp = v.slice(0, dot);
    if (!/^\d{1,12}$/.test(exp) || Number(exp) < Date.now() / 1000) return false;
    return safeEqual(v.slice(dot + 1), sign(exp));
  }
  function sessionCookie(req, clear) {
    const exp = Math.floor(Date.now() / 1000) + cfg.sessionDays * 86400;
    const value = clear ? '' : exp + '.' + sign(exp);
    return `${COOKIE_NAME}=${value}; Path=/; HttpOnly; SameSite=Lax; Max-Age=${clear ? 0 : cfg.sessionDays * 86400}${isHttps(req) ? '; Secure' : ''}`;
  }

  // ----- Firebase sign-in and per-account chat storage -----
  // Accounts live in the owner's Firebase project. The server signs people in through Firebase's REST API, so the
  // page needs no Firebase code and the Content-Security-Policy stays as strict as before. The browser only ever holds
  // an encrypted cookie. Chats are kept in the owner's Firestore under users/<id>/chats/<chat id>, and every call to
  // Firestore carries the signed-in person's own Firebase token, so the Firestore rules (see the README) decide access.
  const fb = cfg.firebase || null;
  const fbLive = !!(fb && !fb.broken);
  const FB_TIMEOUT_MS = 15000;
  const FS_MAX_DOC_BYTES = 900000; // Firestore stops at 1 MiB per document
  const FS_ROOT = fbLive ? 'https://firestore.googleapis.com/v1/projects/' + encodeURIComponent(fb.projectId) + '/databases/(default)/documents' : '';
  const idTokens = new Map();   // account id -> { token, exp (ms), refresh }
  const refreshing = new Map(); // account id -> the refresh in progress
  const syncLimiter = new Windowed(600, 60000);
  // Cookie contents are encrypted (AES-GCM) because they hold the person's Firebase refresh token.
  const fbSealKey = fbLive ? crypto.scryptSync(fb.secret || (fb.apiKey + '|' + fb.projectId), 'boreal-firebase-session-v1', 32) : null;
  function sealSession(obj) {
    const iv = crypto.randomBytes(12);
    const c = crypto.createCipheriv('aes-256-gcm', fbSealKey, iv);
    const ct = Buffer.concat([c.update(JSON.stringify(obj), 'utf8'), c.final()]);
    return Buffer.concat([iv, c.getAuthTag(), ct]).toString('base64url');
  }
  function openSession(text) {
    try {
      const b = Buffer.from(String(text), 'base64url');
      if (b.length < 30) return null;
      const d = crypto.createDecipheriv('aes-256-gcm', fbSealKey, b.subarray(0, 12));
      d.setAuthTag(b.subarray(12, 28));
      const o = JSON.parse(Buffer.concat([d.update(b.subarray(28)), d.final()]).toString('utf8'));
      return isPlainObject(o) ? o : null;
    } catch { return null; }
  }
  function fbCookie(req, sess) {
    const maxAge = sess ? cfg.sessionDays * 86400 : 0;
    const value = sess ? sealSession({ u: sess.u, e: sess.e, r: sess.r, x: Math.floor(Date.now() / 1000) + maxAge }) : '';
    return `${COOKIE_NAME}=${value}; Path=/; HttpOnly; SameSite=Lax; Max-Age=${maxAge}${isHttps(req) ? '; Secure' : ''}`;
  }
  function sessionOf(req) {
    if (!fbLive) return null;
    const v = parseCookies(req.headers.cookie)[COOKIE_NAME];
    if (!v) return null;
    const o = openSession(v);
    if (!o || typeof o.u !== 'string' || typeof o.e !== 'string' || typeof o.r !== 'string' || !(Number(o.x) > Date.now() / 1000)) return null;
    if (fb.allowed && !fb.allowed.has(o.e)) return null;
    return o;
  }
  async function fbFetch(url, init) {
    try {
      return await fetchFn(url, Object.assign({ redirect: 'manual', signal: AbortSignal.timeout(FB_TIMEOUT_MS) }, init));
    } catch (err) {
      const code = (err && err.cause && err.cause.code) || (err && err.code) || '';
      console.error('[firebase] could not reach Google' + (code ? ' (' + code + ')' : '') + ': ' + String((err && err.cause && err.cause.message) || (err && err.message) || err).slice(0, 200));
      throw new HttpError(502, 'auth_unreachable', "Couldn't reach Firebase. Check the server's internet connection and try again.");
    }
  }
  async function fbJson(resp, maxChars) {
    try { return JSON.parse(await readTextBounded(resp, FB_TIMEOUT_MS, maxChars || 400000)); } catch { return null; }
  }
  function jwtClaims(token) {
    try { return JSON.parse(Buffer.from(String(token).split('.')[1] || '', 'base64url').toString('utf8')); } catch { return null; }
  }
  const BAD_LOGIN = 'That email or password is not correct.';
  const NOT_APPROVED = 'This email is not approved for this site. Ask the owner to add it.';
  const NOT_VERIFIED = 'Check your email for a verification link from Firebase, open it, then sign in. Look in spam too.';
  // Asks Firebase to email a verification link. Best effort: a failure here must not block anything else.
  async function sendVerifyEmail(idToken) {
    try {
      const resp = await fbFetch('https://identitytoolkit.googleapis.com/v1/accounts:sendOobCode?key=' + encodeURIComponent(fb.apiKey), {
        method: 'POST', headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ requestType: 'VERIFY_EMAIL', idToken }),
      });
      if (!resp.ok) console.error('[firebase] could not send the verification email: ' + resp.status);
      await fbJson(resp, 20000);
    } catch (e) { /* already logged */ }
  }
  async function isEmailVerified(idToken) {
    const resp = await fbFetch('https://identitytoolkit.googleapis.com/v1/accounts:lookup?key=' + encodeURIComponent(fb.apiKey), {
      method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ idToken }),
    });
    const j = await fbJson(resp, 100000);
    if (!resp.ok || !j || !Array.isArray(j.users) || !j.users[0]) throw new HttpError(502, 'auth_failed', 'Firebase could not sign you in right now. Try again in a moment.');
    return j.users[0].emailVerified === true;
  }
  async function firebaseSignIn(email, password) {
    const resp = await fbFetch('https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword?key=' + encodeURIComponent(fb.apiKey), {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ email, password, returnSecureToken: true }),
    });
    const j = await fbJson(resp, 100000);
    if (resp.ok && j && typeof j.idToken === 'string' && typeof j.refreshToken === 'string' && typeof j.localId === 'string') return j;
    const msg = String((j && j.error && j.error.message) || '');
    const word = msg.split(/[\s:]/)[0];
    console.error(`[firebase] sign-in was refused: ${resp.status} ${msg.slice(0, 120)}`);
    if (['INVALID_LOGIN_CREDENTIALS', 'EMAIL_NOT_FOUND', 'INVALID_PASSWORD', 'INVALID_EMAIL', 'MISSING_PASSWORD', 'MISSING_EMAIL'].includes(word)) throw new HttpError(401, 'bad_login', BAD_LOGIN);
    if (word === 'USER_DISABLED') throw new HttpError(403, 'account_disabled', 'This account has been disabled.');
    if (word === 'TOO_MANY_ATTEMPTS_TRY_LATER') throw new HttpError(429, 'rate_limited', 'Too many attempts. Try again later.');
    if (word === 'OPERATION_NOT_ALLOWED') throw new HttpError(503, 'auth_not_enabled', 'Email and password sign-in is turned off in the Firebase project.');
    if (/API key|API_KEY|referer|referrer/i.test(msg)) throw new HttpError(502, 'auth_config', "Firebase rejected the server's API key. The owner needs to check FIREBASE_API_KEY.");
    throw new HttpError(502, 'auth_failed', 'Firebase could not sign you in right now. Try again in a moment.');
  }
  // Returns { token, exp, refresh }, or null when Firebase says the sign-in is over (account disabled or deleted, token revoked).
  function refreshIdToken(sess) {
    let p = refreshing.get(sess.u);
    if (p) return p;
    p = (async () => {
      const resp = await fbFetch('https://securetoken.googleapis.com/v1/token?key=' + encodeURIComponent(fb.apiKey), {
        method: 'POST',
        headers: { 'content-type': 'application/x-www-form-urlencoded' },
        body: 'grant_type=refresh_token&refresh_token=' + encodeURIComponent(sess.r),
      });
      const j = await fbJson(resp, 100000);
      if (resp.ok && j && typeof j.id_token === 'string' && j.id_token && (!j.user_id || j.user_id === sess.u)) {
        const entry = {
          token: j.id_token,
          exp: Date.now() + (parseInt(j.expires_in, 10) || 3600) * 1000,
          refresh: typeof j.refresh_token === 'string' && j.refresh_token ? j.refresh_token : sess.r,
        };
        idTokens.set(sess.u, entry);
        return entry;
      }
      const msg = String((j && j.error && j.error.message) || '');
      console.error(`[firebase] token refresh was refused: ${resp.status} ${msg.slice(0, 120)}`);
      idTokens.delete(sess.u);
      if (resp.status >= 500 || resp.status === 429) throw new HttpError(502, 'auth_unreachable', 'Firebase could not check your sign-in right now. Try again in a moment.');
      return null;
    })().finally(() => refreshing.delete(sess.u));
    refreshing.set(sess.u, p);
    return p;
  }
  // The signed-in person, or null. About once an hour this asks Firebase whether the account still exists and is enabled.
  async function userFor(req) {
    const sess = sessionOf(req);
    if (!sess) return null;
    let entry = idTokens.get(sess.u);
    if (!entry || entry.exp - Date.now() < 120000) entry = await refreshIdToken(sess);
    if (!entry) return null;
    return { uid: sess.u, email: sess.e, token: entry.token, sess, req };
  }
  const signedOutHeaders = (req) => (fbLive ? { 'Set-Cookie': fbCookie(req, null) } : {});
  // The signed-in person (Firebase mode), or true (no Firebase), or null after answering 401.
  async function requireUser(req, res) {
    if (!fb) {
      if (isAuthed(req)) return true;
      sendError(res, 401, 'auth_required', 'Please sign in again.');
      return null;
    }
    const u = await userFor(req);
    if (!u) { sendError(res, 401, 'auth_required', 'Please sign in again.', signedOutHeaders(req)); return null; }
    return u;
  }

  async function handleFirebaseLogin(req, res) {
    if (!fbLive) throw new HttpError(503, 'auth_misconfigured', fb.broken);
    const ip = clientIp(req);
    const wait = loginLimiter.blockedFor(ip);
    if (wait) return sendError(res, 429, 'rate_limited', `Too many attempts. Try again in ${wait} seconds.`, { 'Retry-After': String(wait) });
    // Count the try now, before the body arrives, so many parallel connections cannot all pass the check above.
    loginLimiter.add(ip);
    const body = await readJson(req, 4096);
    const email = isPlainObject(body) && typeof body.email === 'string' ? body.email.trim().toLowerCase() : '';
    const password = isPlainObject(body) && typeof body.password === 'string' ? body.password : '';
    const refuse = async () => { await sleep(350); return sendError(res, 401, 'bad_login', BAD_LOGIN); };
    if (!email || email.length > 254 || !/^[^\s@]+@[^\s@]+$/.test(email) || !password || password.length > 512) return refuse();
    // An email that is not on the list never reaches Firebase, so strangers cannot use the project's sign-in quota.
    if (fb.allowed && !fb.allowed.has(email)) return sendError(res, 403, 'not_approved', NOT_APPROVED);
    let j;
    try { j = await firebaseSignIn(email, password); } catch (e) {
      if (e instanceof HttpError && e.code === 'bad_login') return refuse();
      throw e;
    }
    const claims = jwtClaims(j.idToken);
    if (!claims || claims.aud !== fb.projectId) {
      console.error('[firebase] the API key belongs to a different project than FIREBASE_PROJECT_ID');
      throw new HttpError(502, 'auth_config', 'FIREBASE_PROJECT_ID does not match the API key. The owner needs to check both settings.');
    }
    const uid = j.localId;
    if (!/^[A-Za-z0-9_-]{1,128}$/.test(uid)) throw new HttpError(502, 'auth_failed', 'Firebase sent an account id this server cannot use.');
    const mail = String(j.email || email).trim().toLowerCase();
    if (fb.allowed && !fb.allowed.has(mail)) return sendError(res, 403, 'not_approved', NOT_APPROVED);
    // Only people who proved they own the address (by opening Firebase's emailed link) get in.
    if (!(await isEmailVerified(j.idToken))) {
      await sendVerifyEmail(j.idToken);
      loginLimiter.reset(ip);
      return sendError(res, 403, 'not_verified', NOT_VERIFIED);
    }
    loginLimiter.reset(ip);
    idTokens.set(uid, { token: j.idToken, exp: Date.now() + (parseInt(j.expiresIn, 10) || 3600) * 1000, refresh: j.refreshToken });
    return sendJson(res, 200, { ok: true }, { 'Set-Cookie': fbCookie(req, { u: uid, e: mail, r: j.refreshToken }) });
  }

  // A reasonable, believable date of birth: a real calendar date, not in the future, and old enough to sign up.
  const MIN_SIGNUP_AGE = 13;
  function parseBirthday(value) {
    if (typeof value !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(value)) return null;
    const [y, m, d] = value.split('-').map(Number);
    const date = new Date(Date.UTC(y, m - 1, d));
    if (date.getUTCFullYear() !== y || date.getUTCMonth() !== m - 1 || date.getUTCDate() !== d) return null;
    if (y < 1905) return null;
    const now = new Date();
    const today = new Date(Date.UTC(now.getUTCFullYear(), now.getUTCMonth(), now.getUTCDate()));
    if (date.getTime() > today.getTime()) return null;
    let age = today.getUTCFullYear() - y;
    const hadBirthday = today.getUTCMonth() > m - 1 || (today.getUTCMonth() === m - 1 && today.getUTCDate() >= d);
    if (!hadBirthday) age--;
    return { value, age };
  }
  function parseFullName(value) {
    if (typeof value !== 'string') return '';
    // eslint-disable-next-line no-control-regex
    const name = value.replace(/[\x00-\x1f\x7f]/g, '').trim().replace(/\s+/g, ' ');
    return name.slice(0, 80);
  }
  // Best effort only: a new account is never refused because one of these follow-up calls failed.
  async function setDisplayName(idToken, name) {
    try {
      const resp = await fbFetch('https://identitytoolkit.googleapis.com/v1/accounts:update?key=' + encodeURIComponent(fb.apiKey), {
        method: 'POST', headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ idToken, displayName: name, returnSecureToken: false }),
      });
      if (!resp.ok) console.error('[firebase] could not set the display name: ' + resp.status);
      await fbJson(resp, 1000);
    } catch (e) { /* already logged */ }
  }
  const profilePath = (uid) => '/users/' + encodeURIComponent(uid) + '/profile/info';
  async function writeProfileDoc(idToken, uid, name, birthday) {
    try {
      const resp = await fbFetch(FS_ROOT + profilePath(uid), {
        method: 'PATCH', headers: { authorization: 'Bearer ' + idToken, 'content-type': 'application/json' },
        body: JSON.stringify({ fields: {
          name: { stringValue: name },
          birthday: { stringValue: birthday },
          created: { integerValue: String(Date.now()) },
        } }),
      });
      if (!resp.ok) console.error('[firebase] could not save the new profile: ' + resp.status);
      await fbJson(resp, 1000);
    } catch (e) { /* already logged */ }
  }

  async function handleFirebaseSignup(req, res) {
    if (!fbLive) throw new HttpError(503, 'auth_misconfigured', fb.broken);
    const ip = clientIp(req);
    const wait = loginLimiter.blockedFor(ip);
    if (wait) return sendError(res, 429, 'rate_limited', `Too many attempts. Try again in ${wait} seconds.`, { 'Retry-After': String(wait) });
    loginLimiter.add(ip);
    const body = await readJson(req, 4096);
    const email = isPlainObject(body) && typeof body.email === 'string' ? body.email.trim().toLowerCase() : '';
    const password = isPlainObject(body) && typeof body.password === 'string' ? body.password : '';
    const name = parseFullName(isPlainObject(body) ? body.name : '');
    const birthday = parseBirthday(isPlainObject(body) ? body.birthday : '');
    if (!email || email.length > 254 || !/^[^\s@]+@[^\s@]+$/.test(email)) return sendError(res, 400, 'bad_email', 'Enter a valid email address.');
    // Sign-up is only ever open to emails the owner listed. With no list, nobody can sign up.
    if (!fb.allowed) return sendError(res, 403, 'signups_closed', 'Sign-up is closed. The owner has to list approved emails first.');
    if (!fb.allowed.has(email)) return sendError(res, 403, 'not_approved', NOT_APPROVED);
    if (!name) return sendError(res, 400, 'bad_name', 'Enter your name.');
    if (!birthday) return sendError(res, 400, 'bad_birthday', 'Enter a valid date of birth.');
    if (birthday.age < MIN_SIGNUP_AGE) return sendError(res, 403, 'too_young', `You must be at least ${MIN_SIGNUP_AGE} years old to create an account.`);
    if (password.length < 8 || password.length > 512) return sendError(res, 400, 'weak_password', 'Use a password with at least 8 characters.');
    const resp = await fbFetch('https://identitytoolkit.googleapis.com/v1/accounts:signUp?key=' + encodeURIComponent(fb.apiKey), {
      method: 'POST', headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ email, password, returnSecureToken: true }),
    });
    const j = await fbJson(resp, 100000);
    if (resp.ok && j && typeof j.idToken === 'string') {
      await Promise.all([
        sendVerifyEmail(j.idToken),
        setDisplayName(j.idToken, name),
        writeProfileDoc(j.idToken, j.localId, name, birthday.value),
      ]);
      loginLimiter.reset(ip);
      return sendJson(res, 200, { ok: true, verify: true });
    }
    const msg = String((j && j.error && j.error.message) || '');
    const word = msg.split(/[\s:]/)[0];
    console.error(`[firebase] sign-up was refused: ${resp.status} ${msg.slice(0, 120)}`);
    if (word === 'EMAIL_EXISTS') return sendError(res, 409, 'account_exists', 'An account with this email already exists. Sign in instead.');
    if (word === 'WEAK_PASSWORD') return sendError(res, 400, 'weak_password', 'Use a stronger password with at least 8 characters.');
    if (word === 'OPERATION_NOT_ALLOWED') return sendError(res, 503, 'auth_not_enabled', 'Email and password sign-in is turned off in the Firebase project.');
    if (word === 'TOO_MANY_ATTEMPTS_TRY_LATER') return sendError(res, 429, 'rate_limited', 'Too many attempts. Try again later.');
    if (/API key|API_KEY|referer|referrer/i.test(msg)) return sendError(res, 502, 'auth_config', "Firebase rejected the server's API key. The owner needs to check FIREBASE_API_KEY.");
    return sendError(res, 502, 'auth_failed', 'Firebase could not create the account right now. Try again in a moment.');
  }

  async function handleFirebaseReset(req, res) {
    if (!fbLive) throw new HttpError(503, 'auth_misconfigured', fb.broken);
    const ip = clientIp(req);
    const wait = loginLimiter.blockedFor(ip);
    if (wait) return sendError(res, 429, 'rate_limited', `Too many attempts. Try again in ${wait} seconds.`, { 'Retry-After': String(wait) });
    loginLimiter.add(ip);
    const body = await readJson(req, 4096);
    const email = isPlainObject(body) && typeof body.email === 'string' ? body.email.trim().toLowerCase() : '';
    // The answer is the same whether or not the account exists or is approved, so nobody can use this to find out.
    const done = () => sendJson(res, 200, { ok: true });
    if (!email || email.length > 254 || !/^[^\s@]+@[^\s@]+$/.test(email)) return done();
    if (fb.allowed && !fb.allowed.has(email)) return done();
    try {
      const resp = await fbFetch('https://identitytoolkit.googleapis.com/v1/accounts:sendOobCode?key=' + encodeURIComponent(fb.apiKey), {
        method: 'POST', headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ requestType: 'PASSWORD_RESET', email }),
      });
      const j = await fbJson(resp, 100000);
      if (!resp.ok) console.error('[firebase] could not send the reset email: ' + resp.status + ' ' + JSON.stringify((j && j.error && j.error.message) || '').slice(0, 120));
    } catch (e) { /* already logged by fbFetch; the answer stays the same either way */ }
    return done();
  }

  // ----- chats in Firestore -----
  async function fsCall(user, method, rel, payload, maxChars) {
    let token = user.token;
    for (let attempt = 0; ; attempt++) {
      const init = { method, headers: { authorization: 'Bearer ' + token } };
      if (payload !== undefined) { init.headers['content-type'] = 'application/json'; init.body = JSON.stringify(payload); }
      const resp = await fbFetch(FS_ROOT + rel, init);
      const j = await fbJson(resp, maxChars || 400000);
      if (resp.ok) return j || {};
      if (resp.status === 401 && attempt === 0) {
        idTokens.delete(user.uid);
        const entry = await refreshIdToken(user.sess);
        if (!entry) throw new HttpError(401, 'auth_required', 'Please sign in again.', signedOutHeaders(user.req));
        token = entry.token;
        continue;
      }
      throw fsError(resp.status, j);
    }
  }
  function fsError(status, j) {
    const e = (j && j.error) || {};
    const st = String(e.status || '');
    const msg = String(e.message || '').slice(0, 200);
    console.error(`[sync] Firestore answered ${status} ${st} ${msg}`);
    if (st === 'NOT_FOUND' && /database/i.test(msg) && /does not exist/i.test(msg)) return new HttpError(502, 'storage_missing', 'The Firestore database has not been created yet. Create it in the Firebase console, then try again.');
    if (status === 404) return new HttpError(404, 'not_found', 'That chat was not found.');
    if (status === 403 || st === 'PERMISSION_DENIED') return new HttpError(502, 'storage_rules', 'Firebase refused to store the chat. Check that Firestore is turned on and that the security rules from the README are published.');
    if (status === 429 || st === 'RESOURCE_EXHAUSTED') return new HttpError(503, 'storage_quota', "Firebase's free limit for today is used up. Chats will sync again later.");
    if (status >= 500) return new HttpError(502, 'storage_down', 'Firebase had a problem. Try again in a moment.');
    return new HttpError(502, 'storage_error', 'Firebase could not store the chat.');
  }
  const fsInt = (f) => (f && f.integerValue !== undefined ? Number(f.integerValue) || 0 : 0);
  const fsStr = (f) => (f && typeof f.stringValue === 'string' ? f.stringValue : '');
  const chatsPath = (user) => '/users/' + encodeURIComponent(user.uid) + '/chats';
  // Lists up to 2,000 chats (title, dates only). `truncated` tells the page not to treat a missing chat as deleted.
  async function listChats(user) {
    const chats = [];
    let token = '';
    let truncated = false;
    for (let page = 0; ; page++) {
      if (page >= 7) { truncated = true; break; }
      const qs = 'pageSize=300&mask.fieldPaths=title&mask.fieldPaths=created&mask.fieldPaths=updated' + (token ? '&pageToken=' + encodeURIComponent(token) : '');
      const j = await fsCall(user, 'GET', chatsPath(user) + '?' + qs);
      for (const d of Array.isArray(j.documents) ? j.documents : []) {
        const id = String(d.name || '').split('/').pop();
        if (!/^[A-Za-z0-9_-]{1,40}$/.test(id)) continue;
        const f = d.fields || {};
        chats.push({ id, title: fsStr(f.title).slice(0, 80), created: fsInt(f.created), updated: fsInt(f.updated) });
      }
      token = typeof j.nextPageToken === 'string' ? j.nextPageToken : '';
      if (!token) break;
    }
    if (chats.length > 2000) { chats.length = 2000; truncated = true; }
    return { chats, truncated };
  }
  function storedChat(body, id) {
    const chat = isPlainObject(body) ? body.chat : null;
    if (!isPlainObject(chat) || chat.id !== id || !Array.isArray(chat.messages) || !chat.messages.length) throw bad('That chat is not valid.');
    if (chat.messages.length > 5000) throw new HttpError(413, 'too_large', 'This chat is too long to save to your account.');
    const data = JSON.stringify(chat);
    if (Buffer.byteLength(data) > FS_MAX_DOC_BYTES) throw new HttpError(413, 'too_large', 'This chat is too long to save to your account. It stays on this device.');
    const whole = (v) => (Number.isFinite(v) && v >= 0 ? String(Math.round(v)) : '0');
    return {
      fields: {
        title: { stringValue: String(chat.title || 'New chat').slice(0, 80) },
        created: { integerValue: whole(chat.created) },
        updated: { integerValue: whole(chat.updated) },
        data: { stringValue: data },
      },
    };
  }
  async function handleChats(req, res, p) {
    const user = await requireUser(req, res);
    if (!user) return;
    const wait = syncLimiter.blockedFor(user.uid);
    if (wait) return sendError(res, 429, 'rate_limited', `You're syncing too fast. Try again in ${wait} seconds.`, { 'Retry-After': String(wait) });
    syncLimiter.add(user.uid);
    const one = /^\/api\/chats\/([A-Za-z0-9_-]{1,40})$/.exec(p);
    if (p !== '/api/chats' && !one) return sendError(res, 404, 'not_found', 'Not found.');
    const id = one ? one[1] : '';
    if (id && /^__.*__$/.test(id)) throw bad('That chat id cannot be used.');

    if (!id) {
      if (req.method === 'GET') return sendJson(res, 200, await listChats(user));
      if (req.method === 'DELETE') {
        let deleted = 0;
        for (let round = 0; round < 10; round++) {
          const { chats } = await listChats(user);
          if (!chats.length) break;
          for (let i = 0; i < chats.length; i += 200) {
            const writes = chats.slice(i, i + 200).map((c) => ({ delete: 'projects/' + fb.projectId + '/databases/(default)/documents' + chatsPath(user) + '/' + c.id }));
            await fsCall(user, 'POST', ':commit', { writes });
            deleted += writes.length;
          }
        }
        return sendJson(res, 200, { ok: true, deleted });
      }
      return sendError(res, 405, 'method_not_allowed', 'Method not allowed.', { Allow: 'GET, DELETE' });
    }
    if (req.method === 'GET') {
      const j = await fsCall(user, 'GET', chatsPath(user) + '/' + id, undefined, 1500000);
      let chat = null;
      try { chat = JSON.parse(fsStr((j.fields || {}).data)); } catch { chat = null; }
      if (!isPlainObject(chat)) throw new HttpError(502, 'storage_error', 'That chat could not be read from your account.');
      return sendJson(res, 200, { chat });
    }
    if (req.method === 'PUT') {
      const doc = storedChat(await readJson(req, 1200000), id);
      await fsCall(user, 'PATCH', chatsPath(user) + '/' + id, doc);
      return sendJson(res, 200, { ok: true });
    }
    if (req.method === 'DELETE') {
      await fsCall(user, 'DELETE', chatsPath(user) + '/' + id);
      return sendJson(res, 200, { ok: true });
    }
    return sendError(res, 405, 'method_not_allowed', 'Method not allowed.', { Allow: 'GET, PUT, DELETE' });
  }

  // ----- the signed-in person's own profile (name, date of birth) -----
  async function handleProfile(req, res) {
    const user = await requireUser(req, res);
    if (!user) return;
    if (req.method !== 'GET') return sendError(res, 405, 'method_not_allowed', 'Method not allowed.', { Allow: 'GET' });
    const wait = syncLimiter.blockedFor(user.uid);
    if (wait) return sendError(res, 429, 'rate_limited', `Too many requests. Try again in ${wait} seconds.`, { 'Retry-After': String(wait) });
    syncLimiter.add(user.uid);
    let j;
    try {
      j = await fsCall(user, 'GET', profilePath(user.uid));
    } catch (e) {
      // An account made before this feature existed, or whose profile save failed, simply has none yet.
      if (e instanceof HttpError && e.code === 'not_found') return sendJson(res, 200, { profile: null });
      throw e;
    }
    const f = j.fields || {};
    const name = fsStr(f.name);
    const birthday = fsStr(f.birthday);
    const created = fsInt(f.created);
    return sendJson(res, 200, { profile: name ? { name, birthday: /^\d{4}-\d{2}-\d{2}$/.test(birthday) ? birthday : null, created: created || null } : null });
  }

  // ----- body reading -----
  function readBody(req, limit) {
    return new Promise((resolve, reject) => {
      const declared = Number(req.headers['content-length']);
      if (Number.isFinite(declared) && declared > limit) return reject(new HttpError(413, 'too_large', 'That message is too large to send.', { Connection: 'close' }));
      const chunks = [];
      let size = 0;
      let failed = false;
      req.on('data', (c) => {
        if (failed) return;
        size += c.length;
        if (size > limit) { failed = true; chunks.length = 0; reject(new HttpError(413, 'too_large', 'That message is too large to send.', { Connection: 'close' })); return; }
        chunks.push(c);
      });
      req.on('end', () => { if (!failed) resolve(Buffer.concat(chunks)); });
      req.on('error', (e) => { if (!failed) { failed = true; reject(e); } });
      req.on('aborted', () => { if (!failed) { failed = true; reject(new HttpError(400, 'aborted', 'The request was cancelled.')); } });
    });
  }
  async function readJson(req, limit) {
    const type = String(req.headers['content-type'] || '').toLowerCase();
    if (!type.startsWith('application/json')) throw new HttpError(415, 'bad_content_type', 'Send JSON with the application/json content type.');
    const buf = await readBody(req, limit);
    try { return JSON.parse(buf.toString('utf8')); } catch { throw bad('The request body is not valid JSON.'); }
  }

  // ----- routes -----
  function servePage(req, res) {
    let page;
    try { page = loadPage(); } catch {
      return sendError(res, 500, 'missing_page', 'index.html is missing. Keep it in the same folder as server.js.');
    }
    const headers = Object.assign({}, baseHeaders, {
      'Content-Type': 'text/html; charset=utf-8',
      'Cache-Control': 'no-cache',
      ETag: page.etag,
      Vary: 'Accept-Encoding',
      'Content-Security-Policy': page.csp,
    });
    const inm = String(req.headers['if-none-match'] || '').split(',').map((s) => s.trim());
    if (inm.includes(page.etag)) { res.writeHead(304, headers); return res.end(); }
    const gzip = /\bgzip\b/i.test(String(req.headers['accept-encoding'] || ''));
    const body = gzip ? page.gz : page.buf;
    if (gzip) headers['Content-Encoding'] = 'gzip';
    headers['Content-Length'] = body.length;
    res.writeHead(200, headers);
    res.end(body);
  }

  function publicConfig(authed, user) {
    const out = { appName: cfg.appName, authRequired: !!(cfg.password || fb), authed };
    if (fb) out.authMode = 'firebase';
    if (!authed) return out;
    if (fb && user) { out.user = { id: user.uid, email: user.email }; out.sync = true; }
    out.demo = cfg.demo;
    out.models = cfg.models.map((m) => ({ id: m.key, name: m.name, provider: m.provider.label, vision: m.vision, contextChars: m.contextChars }));
    out.defaultModel = cfg.models[0].key;
    return out;
  }

  async function handleChat(req, res) {
    if (!(await requireUser(req, res))) return;
    const ip = clientIp(req);
    const wait = chatLimiter.blockedFor(ip);
    if (wait) return sendError(res, 429, 'rate_limited', `You're sending messages too fast. Try again in ${wait} seconds.`, { 'Retry-After': String(wait) });
    chatLimiter.add(ip);

    const body = await readJson(req, cfg.maxBodyBytes);
    const { model, system, messages } = validateChatBody(body, cfg);

    if (cfg.dailyLimit) {
      const day = new Date().toISOString().slice(0, 10);
      if (daily.day !== day) { daily.day = day; daily.count = 0; }
      if (daily.count >= cfg.dailyLimit) return sendError(res, 429, 'daily_limit', 'This site has reached its daily message limit. Try again tomorrow.');
    }
    if (cfg.maxConcurrentPerIp && (inflight.get(ip) || 0) >= cfg.maxConcurrentPerIp) {
      return sendError(res, 429, 'too_many_streams', 'Too many replies are being written at once. Wait for one to finish.', { 'Retry-After': '5' });
    }
    if (cfg.dailyLimit) daily.count++;
    inflight.set(ip, (inflight.get(ip) || 0) + 1);

    const ac = new AbortController();
    let finished = false;
    res.on('close', () => { if (!finished) ac.abort(); });
    res.writeHead(200, Object.assign({}, baseHeaders, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache, no-transform',
      Connection: 'keep-alive',
      'X-Accel-Buffering': 'no',
    }));
    res.flushHeaders();
    const send = (obj) => {
      if (res.writableEnded || res.destroyed) return;
      try { res.write('data: ' + JSON.stringify(obj) + '\n\n'); } catch { /* client went away */ }
    };
    send({ type: 'open' });
    const stream = { send, abort: () => ac.abort() };
    activeStreams.add(stream);
    const heartbeat = setInterval(() => {
      if (!res.writableEnded && !res.destroyed) { try { res.write(': ping\n\n'); } catch { /* ignore */ } }
    }, HEARTBEAT_MS);

    try {
      const adapter = adapterFor(model);
      let stop = 'end';
      for await (const ev of adapter({ model, system: buildSystemPrompt(cfg, system), messages, signal: ac.signal, cfg, fetchFn })) {
        if (ev.type === 'text') send({ type: 'delta', text: ev.text });
        else if (ev.type === 'done') stop = ev.stop;
      }
      send({ type: 'done', stop });
    } catch (err) {
      if (!ac.signal.aborted) {
        if (err instanceof ProviderError) {
          console.error(`[chat] ${model.key}: ${scrub(err.log || err.message, secrets)}`);
          send({ type: 'error', code: err.code, message: scrub(err.message, secrets), retryAfter: err.retryAfter });
        } else {
          console.error('[chat] unexpected error:', err && err.stack ? err.stack : err);
          send({ type: 'error', code: 'server_error', message: 'Something went wrong on the server while writing the reply.' });
        }
      }
    } finally {
      finished = true;
      activeStreams.delete(stream);
      clearInterval(heartbeat);
      const n = (inflight.get(ip) || 1) - 1;
      if (n <= 0) inflight.delete(ip); else inflight.set(ip, n);
      if (!res.writableEnded) res.end();
    }
  }

  async function handle(req, res) {
    req.on('error', () => {});
    res.on('error', () => {});
    if (typeof req.url !== 'string' || req.url[0] !== '/') return sendError(res, 400, 'bad_request', 'Bad request.');
    const q = req.url.indexOf('?');
    const p = q === -1 ? req.url : req.url.slice(0, q);

    if (p === '/api/profile') {
      if (!fb) return sendError(res, 404, 'not_found', 'Not found.');
      return handleProfile(req, res);
    }
    if (p === '/api/chats' || p.indexOf('/api/chats/') === 0) {
      if (!fb) return sendError(res, 404, 'not_found', 'Not found.');
      if (req.method !== 'GET') {
        const site = req.headers['sec-fetch-site'];
        if (site && site !== 'same-origin' && site !== 'none') return sendError(res, 403, 'cross_site', 'Cross-site requests are not allowed.');
      }
      return handleChats(req, res, p);
    }
    if (req.method === 'GET' || req.method === 'HEAD') {
      if (p === '/' || p === '/index.html') return servePage(req, res);
      if (p === '/healthz') return sendJson(res, 200, { ok: true });
      if (p === '/api/config') {
        if (!fb) return sendJson(res, 200, publicConfig(isAuthed(req)));
        const user = await userFor(req);
        return sendJson(res, 200, publicConfig(!!user, user), user || !parseCookies(req.headers.cookie)[COOKIE_NAME] ? {} : signedOutHeaders(req));
      }
      if (p === '/favicon.ico') { res.writeHead(204, baseHeaders); return res.end(); }
      return sendError(res, 404, 'not_found', 'Not found.');
    }
    if (req.method === 'POST') {
      const site = req.headers['sec-fetch-site'];
      if (site && site !== 'same-origin' && site !== 'none') return sendError(res, 403, 'cross_site', 'Cross-site requests are not allowed.');
      if (p === '/api/chat') return handleChat(req, res);
      if (p === '/api/signup') {
        if (!fb) return sendError(res, 404, 'not_found', 'Not found.');
        return handleFirebaseSignup(req, res);
      }
      if (p === '/api/reset-password') {
        if (!fb) return sendError(res, 404, 'not_found', 'Not found.');
        return handleFirebaseReset(req, res);
      }
      if (p === '/api/login') {
        if (fb) return handleFirebaseLogin(req, res);
        if (!cfg.password) return sendJson(res, 200, { ok: true });
        const ip = clientIp(req);
        const wait = loginLimiter.blockedFor(ip);
        if (wait) return sendError(res, 429, 'rate_limited', `Too many attempts. Try again in ${wait} seconds.`, { 'Retry-After': String(wait) });
        // Count the try now, before the body arrives, so many parallel connections cannot all pass the check above.
        loginLimiter.add(ip);
        const body = await readJson(req, 4096);
        const given = isPlainObject(body) && typeof body.password === 'string' ? body.password : '';
        if (!crypto.timingSafeEqual(sha256(given), passwordHash)) {
          await sleep(350);
          return sendError(res, 401, 'bad_password', 'That password is not correct.');
        }
        loginLimiter.reset(ip);
        return sendJson(res, 200, { ok: true }, { 'Set-Cookie': sessionCookie(req, false) });
      }
      if (p === '/api/logout') {
        if (fb) {
          const s = sessionOf(req);
          if (s) idTokens.delete(s.u);
          return sendJson(res, 200, { ok: true }, { 'Set-Cookie': fbLive ? fbCookie(req, null) : '' });
        }
        return sendJson(res, 200, { ok: true }, { 'Set-Cookie': sessionCookie(req, true) });
      }
      return sendError(res, 404, 'not_found', 'Not found.');
    }
    return sendError(res, 405, 'method_not_allowed', 'Method not allowed.', { Allow: 'GET, HEAD, POST' });
  }

  const server = http.createServer((req, res) => {
    handle(req, res).catch((err) => {
      if (res.headersSent) { try { res.end(); } catch { /* ignore */ } return; }
      if (err instanceof HttpError) {
        sendError(res, err.status, err.code, err.message, err.headers);
        if (err.headers && err.headers.Connection === 'close') res.on('finish', () => req.destroy());
        return;
      }
      console.error('[server] unexpected error:', err && err.stack ? err.stack : err);
      sendError(res, 500, 'server_error', 'Something went wrong on the server.');
    });
  });
  server.keepAliveTimeout = 65000;
  server.headersTimeout = 66000;
  server.on('close', () => clearInterval(sweeper));
  // Tells everyone who is reading a reply that the server is stopping, then ends those replies.
  function closeStreams() {
    for (const s of [...activeStreams]) {
      s.send({ type: 'error', code: 'server_restarting', message: 'The server is restarting. Send your message again in a moment.' });
      s.abort();
    }
  }
  return { server, cfg, closeStreams };
}

// ---------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------
async function listModels(cfg) {
  if (!cfg.providers.length) {
    console.log('No provider is configured yet. Add an API key to .env first (see .env.example).');
    return;
  }
  for (const p of cfg.providers) {
    try {
      const url = p.kind === 'anthropic' ? p.base + '/v1/models?limit=100' : p.base + '/models';
      const headers = p.kind === 'anthropic' ? { 'x-api-key': p.key, 'anthropic-version': p.version } : (p.key ? { authorization: 'Bearer ' + p.key } : {});
      const r = await fetch(url, { headers, signal: AbortSignal.timeout(20000), redirect: 'manual' });
      if (r.status >= 300 && r.status < 400) throw new Error('the address redirects elsewhere; use the final address as the base URL');
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const j = await r.json();
      const list = Array.isArray(j.data) ? j.data : Array.isArray(j.models) ? j.models : [];
      const ids = list.map((m) => String(m.id || m.name || '').replace(/^models\//, '')).filter(Boolean).sort();
      console.log(`\n${p.label}: ${ids.length} models available to your key`);
      for (const id of ids) console.log('  ' + id);
    } catch (e) {
      console.log(`\n${p.label}: could not list models (${e.message})`);
    }
  }
  console.log('\nCopy the ones you want into the matching *_MODELS line in .env.');
}

function printBanner(cfg, port) {
  const line = '-'.repeat(54);
  console.log('\n' + line);
  console.log(`  ${cfg.appName} is running`);
  console.log(line);
  console.log(`  Open:      http://localhost:${port}`);
  if (cfg.demo && cfg.demoForced) {
    console.log('  Models:    DEMO MODE (DEMO_MODE is on). Replies are scripted.');
    console.log('             Remove DEMO_MODE and restart to use your API key.');
  } else if (cfg.demo) {
    console.log('  Models:    DEMO MODE (no API key found). Replies are scripted.');
    console.log("             Add a key to .env (or to your host's Secrets or Environment");
    console.log('             variables) and restart to connect a real AI.');
  } else {
    const byProvider = cfg.providers.map((p) => `${p.label} (${cfg.models.filter((m) => m.provider === p).length})`).join(', ');
    console.log(`  Models:    ${cfg.models.length} from ${byProvider}`);
  }
  if (cfg.firebase) {
    const f = cfg.firebase;
    const mode = f.broken ? 'Firebase is set up wrongly, so NOBODY can sign in (' + f.broken + ')'
      : f.allowed ? 'Firebase, ' + f.allowed.size + ' approved email' + (f.allowed.size === 1 ? '' : 's')
      : 'Firebase, any account in the project';
    console.log('  Sign-in:   ' + mode);
  } else {
    console.log(`  Password:  ${cfg.password ? 'on' : 'off'}`);
  }
  console.log(line);
  for (const w of cfg.warnings) console.log('  Note: ' + w);
  if (!cfg.demo && !cfg.password && !cfg.firebase) {
    console.log('  WARNING: ACCESS_PASSWORD is not set. Anyone who can open this site');
    console.log('  can chat using YOUR API key and spend your credit. Set ACCESS_PASSWORD');
    console.log("  (in .env or your host's settings) before you put this on the internet.");
  }
  if (!cfg.demo && !cfg.password && !cfg.firebase) console.log(line);
  console.log('  Stop the server with Ctrl+C.\n');
}

function main() {
  loadDotEnv(path.join(__dirname, '.env'));
  const cfg = buildConfig(process.env);
  if (process.argv.includes('--list-models')) { listModels(cfg); return; }
  if (!fs.existsSync(path.join(__dirname, 'index.html'))) {
    console.error('index.html was not found. Keep it in the same folder as server.js.');
    process.exit(1);
  }
  process.on('unhandledRejection', (e) => console.error('[server] unhandled rejection:', e));
  const app = createApp(cfg);
  app.server.on('error', (err) => {
    if (err && err.code === 'EADDRINUSE') console.error(`Port ${cfg.port} is already in use. Set a different PORT in .env, or stop the other program.`);
    else console.error('Server error:', err);
    process.exit(1);
  });
  app.server.listen(cfg.port, cfg.host, () => printBanner(cfg, app.server.address().port));
  const stop = () => {
    console.log('\nShutting down...');
    app.closeStreams();
    app.server.close(() => process.exit(0));
    if (app.server.closeIdleConnections) app.server.closeIdleConnections();
    setTimeout(() => { if (app.server.closeAllConnections) app.server.closeAllConnections(); process.exit(0); }, 4000).unref();
  };
  process.on('SIGINT', stop);
  process.on('SIGTERM', stop);
}

if (require.main === module) main();

module.exports = { createApp, buildConfig, parseEmailList, parseFirebase, parseDotEnv, parseModelList, validateChatBody, readSse, scrub, PRESETS, DEFAULT_SYSTEM_PROMPT };
