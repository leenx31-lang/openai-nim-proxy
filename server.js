// OpenAI-compatible Janitor AI proxy: NVIDIA NIM + SandBase.
// Keep credentials in Vercel environment variables, never in this file.
const express = require('express');
const cors = require('cors');
const { randomUUID } = require('node:crypto');
const { once } = require('node:events');
const app = express();
const PORT = process.env.PORT || 3000;
const NIM_API_BASE = (process.env.NIM_API_BASE || 'https://integrate.api.nvidia.com/v1').replace(/\/+$/, '');
const SANDBASE_API_BASE = 'https://api.sandbase.ai/v1';
const PROXY_API_KEY = process.env.PROXY_API_KEY;
const SHOW_PROMPT_PREVIEW = process.env.SHOW_PROMPT_PREVIEW !== 'false';
const SHOW_REASONING = process.env.SHOW_REASONING !== 'false';
const ENABLE_THINKING_MODE = process.env.ENABLE_THINKING_MODE !== 'false';
const MODEL_MAPPING = {
  'gpt-3.5-turbo': 'stepfun-ai/step-5-preview',
  'gpt-5': 'z-ai/glm-5.3-flash',
  'gpt-5-turbo': 'z-ai/glm-4.7',
  'gpt-4': 'qwen/qwen3.5-122b-a10b',
  'gpt-4.5': 'qwen/qwen3.5-397b-a17b',
  'gpt-4-turbo': 'deepseek-ai/deepseek-v3.2',
  'gpt444': 'deepseek-ai/deepseek-v4-pro',
  'gpt-5.4': 'deepseek-ai/deepseek-v4-pro',
  'gpt-4o-mini': 'deepseek-ai/deepseek-v4.1-flash',
  'claude-3-opus': 'openai/gpt-oss-120b',
  'claude-3-sonnet': 'openai/gpt-oss-20b',
  'gemini-pro': 'moonshotai/kimi-k3_1-pro'
};
const SANDBASE_MAPPING = {
  '4.1 flash': 'deepseek/deepseek-v4.1-flash:free',
  '4.1': 'deepseek/deepseek-v4.1-flash-1214:free'
};
const PREVIEW_START = '=== PROMPT PREVIEW ===\n';
const PREVIEW_END = '\n=== END PROMPT PREVIEW ===\n\n';
app.use(cors({
  origin: '*',
  methods: ['GET', 'POST', 'OPTIONS'],
  allowedHeaders: ['Authorization', 'Content-Type'],
  maxAge: 86400
}));
app.use(express.json({ limit: '50mb' }));
app.use((req, res, next) => {
  res.setHeader('Cache-Control', 'no-store');
  next();
});

function fail(res, status, message) {
  return res.status(status).json({ error: {
    message, type: status === 401 ? 'authentication_error' : status >= 500 ? 'upstream_error' : 'invalid_request_error',
    code: status
  }});
}
function requireKey(req, res, next) {
  if (!PROXY_API_KEY) return fail(res, 500, 'Set PROXY_API_KEY on the server');
  if (req.get('Authorization') !== `Bearer ${PROXY_API_KEY}`) {
    return fail(res, 401, 'Invalid proxy API key');
  }
  next();
}
// Only remove complete, leading previews that this proxy added to assistant turns.
function stripPreview(text) {
  if (typeof text !== 'string') return text;
  const candidate = text.replace(/\r\n/g, '\n');
  if (!candidate.startsWith(PREVIEW_START)) return text;
  const end = candidate.indexOf(PREVIEW_END, PREVIEW_START.length);
  return end < 0 ? text : candidate.slice(end + PREVIEW_END.length);
}
function cleanMessages(messages) {
  return messages.map(m => {
    if (!m || m.role !== 'assistant') return m;
    if (typeof m.content === 'string') return { ...m, content: stripPreview(m.content) };
    if (Array.isArray(m.content)) return { ...m, content: m.content.map(p =>
      p && p.type === 'text' ? { ...p, text: stripPreview(p.text) } : p
    ) };
    return m;
  });
}
function makePreview(messages) {
  if (!SHOW_PROMPT_PREVIEW) return '';
  // JSON preserves roles, order, names and multipart content. Use a fence longer
  // than any embedded backtick sequence so Markdown cannot close it early.
  const json = JSON.stringify(messages, null, 2);
  let longest = 2;
  for (const run of json.matchAll(/`+/g)) longest = Math.max(longest, run[0].length);
  const fence = '`'.repeat(longest + 1);
  return PREVIEW_START + fence + 'json\n' + json + '\n' + fence + PREVIEW_END;
}
app.get('/health', (req, res) => res.json({
  status: 'ok', service: 'NIM + SandBase proxy',
  prompt_preview: SHOW_PROMPT_PREVIEW, reasoning_display: SHOW_REASONING,
  thinking_mode: ENABLE_THINKING_MODE
}));
app.get('/v1/models', requireKey, (req, res) => {
  const names = [
    ...(SHOW_PROMPT_PREVIEW ? ['prompt'] : []),
    ...(process.env.NIM_API_KEY ? Object.keys(MODEL_MAPPING) : []),
    ...(process.env.SANDBASE_API_KEY ? Object.keys(SANDBASE_MAPPING) : [])
  ];
  res.json({ object: 'list', data: names.map(id => ({
    id, object: 'model', created: 0,
    owned_by: id === 'prompt' ? 'proxy' : Object.hasOwn(SANDBASE_MAPPING, id) ? 'sandbase' : 'nvidia-nim'
  })) });
});
function selectProvider(model) {
  // Only these two exact aliases go to SandBase. All other IDs go to NIM.
  if (Object.hasOwn(SANDBASE_MAPPING, model)) return {
    base: SANDBASE_API_BASE, key: process.env.SANDBASE_API_KEY,
    keyName: 'SANDBASE_API_KEY', model: SANDBASE_MAPPING[model], sandbase: true
  };
  const mapped = Object.hasOwn(MODEL_MAPPING, model) ? MODEL_MAPPING[model] : model;
  return { base: NIM_API_BASE, key: process.env.NIM_API_KEY,
    keyName: 'NIM_API_KEY', model: mapped, sandbase: false };
}
function requestBody(input, provider, messages) {
  const body = { model: provider.model, messages,
    temperature: input.temperature ?? 0.6,
    max_tokens: input.max_tokens ?? input.max_completion_tokens ?? 9024,
    stream: input.stream === true };
  for (const k of ['top_p', 'frequency_penalty', 'presence_penalty', 'stop']) {
    if (input[k] !== undefined) body[k] = input[k];
  }
  if (!provider.sandbase && ENABLE_THINKING_MODE) {
    body.chat_template_kwargs = { enable_thinking: true };
    if (!body.stream && !SHOW_REASONING) body.include_reasoning = false;
  }
  return body;
}
// Normalizes the existing reasoning display for both providers.
function formatDelta(delta, state) {
  let out = '';
  if (SHOW_REASONING && delta.reasoning_content) {
    if (!state.open) { out += '<think>\n'; state.open = true; }
    out += delta.reasoning_content;
  }
  if (typeof delta.content === 'string' && delta.content) {
    if (state.open) { out += '\n</think>\n\n'; state.open = false; }
    out += delta.content;
  }
  delete delta.reasoning_content;
  if (out || Object.hasOwn(delta, 'content')) delta.content = out;
}
async function writeSSE(res, value) {
  if (res.destroyed || res.writableEnded) return;
  if (!res.write(`data: ${typeof value === 'string' ? value : JSON.stringify(value)}\n\n`)) {
    // Avoid waiting forever if the browser closes while backpressure is active.
    const controller = new AbortController();
    const close = () => controller.abort();
    res.once('close', close);
    try { if (!res.destroyed) await once(res, 'drain', { signal: controller.signal }); }
    catch (err) { if (!res.destroyed) throw err; }
    finally { res.removeListener('close', close); }
  }
}
async function relayStream(upstream, res, model, preview) {
  res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
  res.setHeader('X-Accel-Buffering', 'no');
  const id = 'chatcmpl-' + randomUUID();
  const created = Math.floor(Date.now() / 1000);
  const base = { id, object: 'chat.completion.chunk', created, model };
  const state = { open: false };
  const chunk = (delta, finish_reason = null) => ({
    ...base, choices: [{ index: 0, delta, finish_reason }]
  });
  let started = false;
  let done = false;
  const start = async () => {
    if (started) return;
    started = true;
    await writeSSE(res, chunk({ role: 'assistant', content: preview }));
  };
  const closeThinking = async () => {
    if (state.open) {
      state.open = false;
      await writeSSE(res, chunk({ content: '\n</think>\n\n' }));
    }
  };
  const handleLine = async line => {
    if (done || !line.startsWith('data:')) return;
    const raw = line.slice(5).trim();
    if (!raw) return;
    if (raw === '[DONE]') {
      await start(); await closeThinking(); await writeSSE(res, '[DONE]');
      done = true; return;
    }
    const data = JSON.parse(raw);
    if (data.error) { await writeSSE(res, data); done = true; return; }
    await start();
    for (const choice of data.choices || []) {
      if (choice.delta) {
        delete choice.delta.role;
        formatDelta(choice.delta, state);
      }
      if (choice.finish_reason) await closeThinking();
    }
    await writeSSE(res, { ...data, ...base });
  };
  let buffer = '';
  const decoder = new TextDecoder();
  for await (const bytes of upstream.body) {
    if (res.destroyed || done) break;
    buffer += decoder.decode(bytes, { stream: true });
    const lines = buffer.split(/\r?\n/);
    buffer = lines.pop();
    for (const line of lines) await handleLine(line);
  }
  if (!done && !res.destroyed) {
    buffer += decoder.decode();
    if (buffer) await handleLine(buffer);
    if (!done) { await start(); await closeThinking(); await writeSSE(res, '[DONE]'); }
  }
  if (!res.destroyed) res.end();
}
app.post('/v1/chat/completions', requireKey, async (req, res) => {
  const input = req.body || {};
  if (typeof input.model !== 'string' || !input.model.trim() || !Array.isArray(input.messages)) {
    return fail(res, 400, 'model and messages are required');
  }
  const messages = cleanMessages(input.messages);

  // Local debug model: return the submitted prompt without calling a provider.
  if (input.model === 'prompt') {
    if (!SHOW_PROMPT_PREVIEW) return fail(res, 403, 'Prompt preview is disabled');
    const content = makePreview(messages);
    const id = 'chatcmpl-' + randomUUID();
    const created = Math.floor(Date.now() / 1000);
    const base = { id, created, model: 'prompt' };

    if (input.stream === true) {
      res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
      res.setHeader('X-Accel-Buffering', 'no');
      const chunk = (delta, finish_reason = null) => ({
        ...base, object: 'chat.completion.chunk',
        choices: [{ index: 0, delta, finish_reason }]
      });
      await writeSSE(res, chunk({ role: 'assistant', content }));
      await writeSSE(res, chunk({}, 'stop'));
      await writeSSE(res, '[DONE]');
      return res.end();
    }

    return res.json({
      ...base, object: 'chat.completion',
      choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' }],
      usage: { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0 }
    });
  }

  // All actual AI models continue without a prompt preview.
  const provider = selectProvider(input.model);
  if (!provider.key) return fail(res, 500, `Set ${provider.keyName} on the server`);
  const body = requestBody(input, provider, messages);
  const preview = '';
  const abort = new AbortController();
  const cancel = () => { if (!res.writableEnded) abort.abort(); };
  res.once('close', cancel);
  try {
    const upstream = await fetch(`${provider.base}/chat/completions`, {
      method: 'POST', headers: {
        Authorization: `Bearer ${provider.key}`, 'Content-Type': 'application/json',
        Accept: body.stream ? 'text/event-stream' : 'application/json'
      }, body: JSON.stringify(body), signal: abort.signal, redirect: 'error'
    });
    if (!upstream.ok) {
      // No request bodies or upstream error bodies are written to deployment logs.
      let detail;
      try { detail = await upstream.json(); } catch { /* non-JSON provider error */ }
      let message = detail?.error?.message || detail?.message || `Provider returned HTTP ${upstream.status}`;
      if (typeof message !== 'string') message = `Provider returned HTTP ${upstream.status}`;
      for (const secret of [provider.key, PROXY_API_KEY]) {
        if (secret) message = message.split(secret).join('[REDACTED]');
      }
      return fail(res, upstream.status, message);
    }
    if (body.stream) {
      if (!upstream.body || !upstream.headers.get('content-type')?.includes('text/event-stream')) {
        return fail(res, 502, 'Provider did not return an event stream');
      }
      await relayStream(upstream, res, input.model, preview);
      return;
    }
    const data = await upstream.json();
    if (!Array.isArray(data.choices)) return fail(res, 502, 'Invalid provider completion');
    for (const choice of data.choices) {
      const msg = choice.message;
      if (!msg) continue;
      const reasoning = SHOW_REASONING && msg.reasoning_content
        ? `<think>\n${msg.reasoning_content}\n</think>\n\n` : '';
      msg.content = preview + reasoning + (msg.content || '');
      delete msg.reasoning_content;
    }
    res.json({ ...data, model: input.model });
  } catch (err) {
    if (res.destroyed) return;
    if (!res.headersSent) return fail(res, 502, 'Provider connection or response failed');
    await writeSSE(res, { error: { message: 'Provider stream interrupted', type: 'upstream_error' } });
    res.end();
  } finally {
    res.removeListener('close', cancel);
  }
});
app.use((req, res) => fail(res, 404, 'Endpoint not found'));
app.use((err, req, res, next) => {
  if (res.headersSent) return next(err);
  return fail(res, err.status || 400, 'Invalid request body');
});
// Existing start command continues to work; exported app is usable by Vercel.
if (require.main === module) app.listen(PORT, () => console.log(`Proxy running on port ${PORT}`));
module.exports = app;
