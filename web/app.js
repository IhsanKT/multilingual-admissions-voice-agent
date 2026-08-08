// web/app.js
// Mic -> WebSocket -> assistant -> WebSocket -> speakers.
//
// Nothing here is hardcoded to an institution or a language: the header, the
// language list and the example questions all come from GET /config, which is
// built from institution.yaml and languages.py.

const SAMPLE_RATE = 16000;
const LANG_STORAGE_KEY = 'assistant.language';
const THEME_STORAGE_KEY = 'assistant.theme';

const els = {
  mic: document.getElementById('mic'),
  state: document.getElementById('state'),
  hint: document.getElementById('hint'),
  transcript: document.getElementById('transcript'),
  banner: document.getElementById('banner'),
  language: document.getElementById('language'),
  theme: document.getElementById('theme'),
  chips: document.getElementById('chips'),
  assistantName: document.getElementById('assistant-name'),
  institutionLine: document.getElementById('institution-line'),
  footer: document.getElementById('footer-note'),
};

let ws = null;
let audioCtx = null;
let workletNode = null;
let micStream = null;
let running = false;

// Playback scheduling: server audio arrives in 40 ms chunks, so each is queued
// at the end of the previous rather than played on arrival (which would
// produce gaps and overlaps).
let playhead = 0;

// Smoothed mic level, fed to the orb via a CSS custom property.
let level = 0;

let assistantName = 'Assistant';
let languagesByCode = new Map();

const STATES = {
  idle:       ['Tap to begin',  'Ask about courses, fees, cut-offs or placements'],
  connecting: ['Connecting…',   'Setting up the audio channel'],
  listening:  ['Listening',     'Speak now, then pause when you are done'],
  thinking:   ['Thinking…',     'Looking through the admissions records'],
  speaking:   ['Speaking',      'Listen, or just start talking again'],
  error:      ['Something went wrong', 'Check the message above'],
};

function setState(value) {
  const [label, hint] = STATES[value] || [value, ''];
  els.state.textContent = value === 'speaking' ? `${assistantName} is speaking` : label;
  els.hint.textContent = hint;
  document.body.dataset.state = value;
}

function addLine(speaker, text) {
  const empty = els.transcript.querySelector('.empty');
  if (empty) empty.remove();

  const row = document.createElement('div');
  row.className = `line ${speaker}`;

  const who = document.createElement('span');
  who.className = 'who';
  who.textContent = speaker === 'user' ? 'You' : assistantName;

  const body = document.createElement('p');
  body.textContent = text; // textContent, never innerHTML — this is model output

  row.append(who, body);
  els.transcript.appendChild(row);
  els.transcript.scrollTop = els.transcript.scrollHeight;
}

function showBanner(message, kind = 'error') {
  els.banner.textContent = message;
  els.banner.className = `banner ${kind}`;
  els.banner.hidden = false;
}

// --- Bootstrap from /config ----------------------------------------------

function currentLang() {
  return els.language.value || '';
}

function renderChips(code) {
  if (!els.chips) return;
  const lang = languagesByCode.get(code);
  els.chips.replaceChildren();
  (lang?.questions || []).forEach((q) => {
    const chip = document.createElement('span');
    chip.textContent = q;
    els.chips.appendChild(chip);
  });
}

async function bootstrap() {
  let cfg;
  try {
    cfg = await (await fetch('/config')).json();
  } catch {
    showBanner('Could not load /config — is the server running?');
    return;
  }

  const inst = cfg.institution || {};
  assistantName = inst.assistant || 'Assistant';

  els.assistantName.textContent = assistantName;
  els.institutionLine.textContent = [inst.short_name, inst.tagline].filter(Boolean).join(' · ');
  document.title = `${assistantName} · ${inst.short_name || 'Admissions'}`;
  els.footer.textContent =
    `Speak naturally, then pause — ${assistantName} replies after about a second of silence.`;

  languagesByCode = new Map((cfg.languages || []).map((l) => [l.code, l]));

  const saved = localStorage.getItem(LANG_STORAGE_KEY);
  const initial = languagesByCode.has(saved) ? saved : cfg.default_language;

  els.language.replaceChildren();
  for (const lang of cfg.languages || []) {
    const opt = document.createElement('option');
    opt.value = lang.code;
    // Native name first — this menu is read by someone looking for their own
    // language, not by someone reading English.
    opt.textContent = lang.native === lang.name ? lang.native : `${lang.native} · ${lang.name}`;
    els.language.appendChild(opt);
  }
  els.language.value = initial;
  renderChips(initial);

  setState('idle');

  const health = await fetch('/health').then((r) => r.json()).catch(() => null);
  if (health && !health.ready) {
    showBanner(`Not configured: ${health.missing.join(', ')}`, 'warn');
  }
}

els.language.addEventListener('change', () => {
  const code = currentLang();
  localStorage.setItem(LANG_STORAGE_KEY, code);
  renderChips(code);
});

// --- Theme ----------------------------------------------------------------
// The initial value is stamped by the inline script in <head> so there is no
// flash of the wrong palette. Here we only handle switching it afterwards.

function applyTheme(theme) {
  document.documentElement.dataset.theme = theme;
  els.theme.setAttribute(
    'aria-label',
    theme === 'light' ? 'Switch to dark theme' : 'Switch to light theme',
  );
}

els.theme.addEventListener('click', () => {
  const next = document.documentElement.dataset.theme === 'light' ? 'dark' : 'light';
  applyTheme(next);
  try {
    localStorage.setItem(THEME_STORAGE_KEY, next);
  } catch {
    /* private browsing — the choice just will not persist */
  }
});

// Follow the OS if the user has never picked a theme here. Once they have,
// their choice wins and system changes are ignored.
window.matchMedia('(prefers-color-scheme: light)').addEventListener('change', (e) => {
  let chosen = null;
  try {
    chosen = localStorage.getItem(THEME_STORAGE_KEY);
  } catch { /* ignore */ }
  if (!chosen) applyTheme(e.matches ? 'light' : 'dark');
});

applyTheme(document.documentElement.dataset.theme || 'dark');

// --- Playback -------------------------------------------------------------

function playPcm(arrayBuffer) {
  if (!audioCtx) return;

  const pcm = new Int16Array(arrayBuffer);
  if (!pcm.length) return;

  const buffer = audioCtx.createBuffer(1, pcm.length, SAMPLE_RATE);
  const channel = buffer.getChannelData(0);
  for (let i = 0; i < pcm.length; i++) channel[i] = pcm[i] / 32768;

  const source = audioCtx.createBufferSource();
  source.buffer = buffer;
  source.connect(audioCtx.destination);

  // Never schedule in the past; a small lead absorbs network jitter.
  const now = audioCtx.currentTime;
  if (playhead < now + 0.05) playhead = now + 0.05;
  source.start(playhead);
  playhead += buffer.duration;
}

// --- Session --------------------------------------------------------------

async function start() {
  setState('connecting');
  els.banner.hidden = true;

  try {
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
  } catch (err) {
    showBanner(`Microphone access denied: ${err.message}`);
    setState('error');
    return;
  }

  audioCtx = new AudioContext();
  await audioCtx.resume();
  playhead = audioCtx.currentTime;

  await audioCtx.audioWorklet.addModule('/static/worklet.js');
  const source = audioCtx.createMediaStreamSource(micStream);
  workletNode = new AudioWorkletNode(audioCtx, 'capture-processor');

  workletNode.port.onmessage = (e) => {
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(e.data);
    updateLevel(e.data);
  };

  source.connect(workletNode);
  // A zero-gain sink keeps the worklet pulling frames without echoing the mic
  // back to the speakers.
  const sink = audioCtx.createGain();
  sink.gain.value = 0;
  workletNode.connect(sink).connect(audioCtx.destination);

  // The language is fixed for the life of the session, so it goes on the
  // handshake rather than in a message the server would have to wait for.
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  ws = new WebSocket(`${proto}//${location.host}/web/stream?lang=${encodeURIComponent(currentLang())}`);
  ws.binaryType = 'arraybuffer';

  ws.onopen = () => {
    running = true;
    workletNode.port.postMessage({ type: 'mute', value: false });
    els.mic.classList.add('active');
    els.mic.setAttribute('aria-label', 'Stop');
    // Changing language mid-session would desync STT from TTS; make the user
    // stop first.
    els.language.disabled = true;
    setState('listening');
  };

  ws.onmessage = (event) => {
    if (event.data instanceof ArrayBuffer) {
      playPcm(event.data);
      return;
    }
    const msg = JSON.parse(event.data);
    if (msg.event === 'transcript') addLine(msg.speaker, msg.text);
    else if (msg.event === 'state') setState(msg.value);
    else if (msg.event === 'error') showBanner(msg.message);
    else if (msg.event === 'ready') console.log('Session', msg.session, msg.language);
  };

  ws.onerror = () => showBanner('WebSocket error — is the server still running?');
  ws.onclose = () => { if (running) stop(); };
}

function stop() {
  running = false;

  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ event: 'stop' }));
    ws.close();
  }
  ws = null;

  if (workletNode) {
    workletNode.port.postMessage({ type: 'mute', value: true });
    workletNode.disconnect();
    workletNode = null;
  }
  if (micStream) {
    micStream.getTracks().forEach((t) => t.stop());
    micStream = null;
  }
  if (audioCtx) {
    audioCtx.close();
    audioCtx = null;
  }

  els.mic.classList.remove('active');
  els.mic.setAttribute('aria-label', 'Start talking');
  els.language.disabled = false;
  setLevel(0);
  setState('idle');
}

// --- Mic level ------------------------------------------------------------

function setLevel(value) {
  document.documentElement.style.setProperty('--level', value.toFixed(3));
}

function updateLevel(buffer) {
  const pcm = new Int16Array(buffer);
  let peak = 0;
  for (let i = 0; i < pcm.length; i++) {
    const v = Math.abs(pcm[i]);
    if (v > peak) peak = v;
  }
  const target = Math.min(1, (peak / 32768) * 3.2);
  // Asymmetric smoothing: jump to a loud syllable, ease back down. A
  // symmetric filter makes the orb look sluggish on speech onsets.
  level += (target - level) * (target > level ? 0.55 : 0.12);
  setLevel(level);
}

els.mic.addEventListener('click', () => (running ? stop() : start()));

setState('idle');
bootstrap();
