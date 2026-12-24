/* "Real Atari" mode: the original Atari 2600 Pong running in the Arcade Learning Environment
   compiled to WebAssembly (Farama Foundation, @farama/ale-wasm, GPL-2.0), loaded from the jsDelivr CDN.
   The ROM is part of that npm package (/roms/pong.bin); this site never hosts or ships a ROM.
   The AI = the same CNN trained in Python (pongmind/), exported to ONNX, run with ONNX Runtime Web,
   fed with the same DeepMind preprocessing: grayscale, max of the last 2 frames, 84x84 area resize,
   4 stacked frames, one decision every 4 frames.
   Human vs AI: ALE only gives commands to the right paddle. The left one is driven through the console
   memory, exactly like in training (pongmind/duel.py):
     RAM 23, bit 4 = "the left player is the computer": cleared, the cartridge stops moving that paddle;
     RAM 59 = position of the left player's controller, which the game itself copies to the paddle.
   Bounces, collisions and serves stay the original game's. */
(function () {
  const ALE_CDN = "https://cdn.jsdelivr.net/npm/@farama/ale-wasm@0.12.0/";
  const ORT_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
  const ACTIONS = [0, 1, 3, 4, 11, 12];          // Pong minimal action set (NOOP FIRE RIGHT LEFT RIGHTFIRE LEFTFIRE)
  const SERVE = 11, FLAGS = 23, LEFT_Y = 21, LEFT_POT = 59, Y_MIN = 38, Y_MAX = 202, SPEED = 6;   // the AI paddle also tops out near 6 rows per frame
  const loadScript = src => new Promise((ok, ko) => { const s = document.createElement("script"); s.src = src; s.crossOrigin = "anonymous"; s.onload = ok; s.onerror = ko; document.head.appendChild(s); });

  // Exact INTER_AREA style resize 160x210 -> 84x84 (box filter with fractional overlaps), like cv2.resize
  function areaWeights(src, dst) {
    const sc = src / dst, w = [];
    for (let d = 0; d < dst; d++) {
      const a = d * sc, b = a + sc, row = [];
      for (let s = Math.floor(a); s < Math.ceil(b); s++) { const ov = Math.min(b, s + 1) - Math.max(a, s); if (ov > 1e-9) row.push([s, ov / sc]); }
      w.push(row);
    }
    return w;
  }
  const WX = areaWeights(160, 84), WY = areaWeights(210, 84);
  function resize(gray) {                       // gray: Float32Array 210*160 -> Uint8 84*84
    const tmp = new Float32Array(210 * 84), out = new Uint8Array(84 * 84);
    for (let y = 0; y < 210; y++) for (let x = 0; x < 84; x++) { let v = 0; for (const [s, k] of WX[x]) v += gray[y * 160 + s] * k; tmp[y * 84 + x] = v; }
    for (let y = 0; y < 84; y++) for (let x = 0; x < 84; x++) { let v = 0; for (const [s, k] of WY[y]) v += tmp[s * 84 + x] * k; out[y * 84 + x] = Math.round(v); }
    return out;
  }

  const A = { ready: false, hasModel: false, running: false, mode: "play", score: [0, 0], q: null };
  let ale, session, ctx, img, stack = [], prev = null, frame = 0, action = 0, humanY = 120, keys = {}, pointerY = null;

  A.init = async function (canvas, onStatus) {
    ctx = canvas.getContext("2d"); img = ctx.createImageData(160, 210);
    const file = await window.atariModel;         // atari/model.json: null until the trained network is published
    if (!file) return onStatus("nomodel");        // nothing to play yet: skip the emulator download
    const MODEL = "atari/" + file;
    onStatus("loading");
    await loadScript(ALE_CDN + "ale.js");
    const M = await window.createALEModule({ locateFile: p => ALE_CDN + p });
    ale = new M.ALEInterface();
    ale.setInt("random_seed", (Math.random() * 1e6) | 0);
    ale.setFloat("repeat_action_probability", 0.0);
    ale.loadROM("/roms/pong.bin");
    try {
      await loadScript(ORT_CDN + "ort.wasm.min.js");
      ort.env.wasm.wasmPaths = ORT_CDN; ort.env.wasm.numThreads = 1;
      session = await ort.InferenceSession.create(MODEL, { executionProviders: ["wasm"] });
      A.hasModel = true;
    } catch (e) { console.warn("AI model not available", e); }
    A.ready = true; onStatus(A.hasModel ? "ready" : "nomodel");
  };

  function obsFrame() {
    const g = ale.getScreenGrayscale(), f = new Float32Array(g.length);
    for (let i = 0; i < g.length; i++) f[i] = prev ? Math.max(g[i], prev[i]) : g[i];   // max-pool last 2 frames
    return resize(f);
  }
  let busy = Promise.resolve();
  async function decide() {
    const o = obsFrame();
    if (!stack.length) stack = [o, o, o, o]; else { stack.shift(); stack.push(o); }
    if (!A.hasModel) return 0;
    const x = new Float32Array(4 * 84 * 84); stack.forEach((s, c) => x.set(s, c * 7056));
    const run = busy.then(() => session.run({ frames: new ort.Tensor("float32", x, [1, 4, 84, 84]) }));   // one at a time
    busy = run.catch(() => {}); const out = await run;
    const q = Array.from(out.q.data); A.q = q;
    return q.indexOf(Math.max(...q));
  }
  let speed = 0;
  function movePaddle() {                        // same rules as LeftPaddle in pongmind/duel.py
    let d = 0;
    if (pointerY != null) { d = Math.trunc(Math.max(-SPEED, Math.min(SPEED, pointerY + 7 - humanY)) / 2) * 2; speed = 0; }
    else {
      const dir = (keys.arrowdown || keys.s ? 1 : 0) - (keys.arrowup || keys.w || keys.z ? 1 : 0);
      speed = dir === 0 ? 0 : speed * dir > 0 ? Math.min(SPEED, Math.abs(speed) + 2) * dir : 2 * dir;   // 2, 4, 6 rows: a tap is precise, holding is fast
      d = speed;
    }
    humanY = Math.max(Y_MIN, Math.min(Y_MAX, humanY + d));
  }
  function driveLeftPaddle() {                   // returns true on the one frame that launches a serve
    movePaddle();
    const ram = ale.getRAM();
    if (ram[SERVE] === 1) return true;           // left untouched: the game recentres the paddle for that frame, so we don't show it
    ale.setRAM(LEFT_Y, humanY); ale.setRAM(LEFT_POT, humanY); ale.setRAM(FLAGS, ram[FLAGS] & ~16);
    return false;
  }
  function draw() {
    const rgb = ale.getScreenRGB();
    for (let i = 0, j = 0; i < rgb.length; i += 3, j += 4) { img.data[j] = rgb[i]; img.data[j + 1] = rgb[i + 1]; img.data[j + 2] = rgb[i + 2]; img.data[j + 3] = 255; }
    ctx.putImageData(img, 0, 0);
  }
  let nextT = 0, looping = false, thinking = null, match = 0;
  async function loop(now) {
    if (!A.running) { looping = false; return; }
    if (now < nextT - 2) return requestAnimationFrame(loop);      // keep 60 Hz on 120/144 Hz screens
    nextT = Math.max(nextT + 1000 / 60, now);
    if (A.paused) return requestAnimationFrame(loop);             // phone held upright: the rally waits
    if (ale.gameOver()) newGame();
    if (thinking) {
      const m = match, best = await thinking;
      if (m !== match) return requestAnimationFrame(loop);         // Restart was pressed meanwhile: that answer is for the old game
      thinking = null; action = best;
    }
    const hide = A.mode === "play" && driveLeftPaddle();          // the key or finger is read here, right before the game moves
    if (frame % 4 === 3) prev = ale.getScreenGrayscale();
    const r = ale.act(ACTIONS[action]); frame++;
    if (r > 0) A.score[1]++; else if (r < 0) A.score[0]++;
    if (!hide) draw();
    if (frame % 4 === 0) thinking = decide();                     // think after drawing: the picture never waits for the AI
    if (A.onFrame) A.onFrame(A);
    requestAnimationFrame(loop);
  }
  function newGame() {
    ale.resetGame(); A.score = [0, 0]; stack = []; prev = null; frame = 0; action = 0; humanY = 120; speed = 0; match++;
    for (let i = Math.floor(Math.random() * 31); i > 0; i--) ale.act(0);      // random start, like in training
    thinking = decide();
  }
  A.start = function (mode) {
    A.mode = mode; newGame(); A.running = true;
    if (!looping) { looping = true; requestAnimationFrame(loop); }   // never two loops at once
  };
  A.stop = function () { A.running = false; };
  A.setPointer = y => pointerY = y == null ? null : y;   // centre wanted for the paddle, in Atari screen rows (0..210)
  addEventListener("keydown", e => { const k = e.key.toLowerCase(); keys[k] = 1; if (/^(arrowup|arrowdown|w|s|z)$/.test(k)) pointerY = null; if (A.running && (k === "arrowup" || k === "arrowdown")) e.preventDefault(); });
  addEventListener("keyup", e => keys[e.key.toLowerCase()] = 0);
  window.AtariMode = A;
  (window.PongBackends = window.PongBackends || {}).atari = A;
})();
