"use strict";
(() => {
  const el = id => document.getElementById('nn-' + id);
  const FEATURE_LABELS = {
    x1: 'x₁', x2: 'x₂', x1_sq: 'x₁²', x2_sq: 'x₂²',
    x1_x2: 'x₁·x₂', sin_x1: 'sin(x₁)', sin_x2: 'sin(x₂)'
  };
  const PRESETS = {
    perceptron: { dataset: 'xor', features: ['x1', 'x2'], hidden: [], activation: 'tanh', optimizer: 'adam', lr: 0.08, l2: 0, epochs: 120, noise: 0.12 },
    xor:        { dataset: 'xor', features: ['x1', 'x2'], hidden: [4, 4], activation: 'tanh', optimizer: 'adam', lr: 0.05, l2: 0, epochs: 160, noise: 0.12 },
    circle:     { dataset: 'circle', features: ['x1', 'x2'], hidden: [6, 4], activation: 'tanh', optimizer: 'adam', lr: 0.05, l2: 0, epochs: 160, noise: 0.10 },
    spiral:     { dataset: 'spiral', features: ['x1', 'x2'], hidden: [8, 8, 6], activation: 'tanh', optimizer: 'adam', lr: 0.04, l2: 0.001, epochs: 300, noise: 0.08 }
  };

  let hiddenLayers = [4, 4];
  let points = [], labels = [];
  let training = null, frameIdx = 0, timer = null, revision = 0, playback = 0, pending = null;
  let probe = null;

  const setStatus = msg => { el('status').textContent = msg; };
  const stop = () => { clearTimeout(timer); timer = null; playback++; };

  function readNum(id) {
    const input = el(id);
    if (!input.checkValidity() || input.value === '') {
      throw Error('Sprawdź pole: ' + input.parentElement.textContent.trim());
    }
    return Number(input.value);
  }

  function selectedFeatures() {
    return [...el('features').querySelectorAll('input:checked')].map(i => i.value);
  }

  function paramCount(sizes) {
    let total = 0;
    for (let i = 0; i < sizes.length - 1; i++) total += sizes[i] * sizes[i + 1] + sizes[i + 1];
    return total;
  }

  function renderLayersEditor() {
    const list = el('layers-list');
    list.replaceChildren();
    el('layer-count').textContent = hiddenLayers.length;
    el('add-layer').disabled = hiddenLayers.length >= 4;
    el('remove-layer').disabled = hiddenLayers.length === 0;

    hiddenLayers.forEach((units, idx) => {
      const row = document.createElement('div');
      row.className = 'nn-layer-row';
      const title = document.createElement('span');
      title.textContent = `Warstwa ${idx + 1}`;
      const ctrl = document.createElement('div');
      ctrl.className = 'nn-layer-ctrl';
      const minus = document.createElement('button');
      minus.type = 'button'; minus.textContent = '−'; minus.disabled = units <= 1;
      minus.onclick = () => { if (hiddenLayers[idx] > 1) { hiddenLayers[idx]--; onArchChange(); } };
      const count = document.createElement('strong');
      count.textContent = units;
      const plus = document.createElement('button');
      plus.type = 'button'; plus.textContent = '+'; plus.disabled = units >= 8;
      plus.onclick = () => { if (hiddenLayers[idx] < 8) { hiddenLayers[idx]++; onArchChange(); } };
      ctrl.append(minus, count, plus);
      row.append(title, ctrl);
      list.append(row);
    });

    const feats = selectedFeatures();
    const sizes = [feats.length, ...hiddenLayers, 1];
    el('arch-summary').textContent = `Architektura: ${sizes.join(' → ')} · ${paramCount(sizes)} parametrów`;
  }

  function resetTraining(message = 'Gotowe. Kliknij „Trenuj / Odtwórz”, aby uruchomić uczenie.') {
    stop();
    revision++;
    training = null;
    frameIdx = 0;
    el('timeline').max = 0;
    el('timeline').value = 0;
    el('epoch-label').textContent = '0';
    setStatus(message);
    drawAll();
  }

  function onArchChange() {
    renderLayersEditor();
    resetTraining('Zmieniono architekturę sieci. Uruchom trening ponownie.');
  }

  async function postJson(url, body) {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    const data = await res.json();
    if (!res.ok) throw Error(data.error || 'Błąd serwera.');
    return data;
  }

  async function generateData() {
    try {
      setStatus('Generowanie zbioru danych…');
      const body = {
        dataset: el('dataset').value,
        n_samples: readNum('samples'),
        noise: readNum('noise'),
        seed: readNum('seed')
      };
      const res = await postJson('/api/nn/generate', body);
      points = res.points;
      labels = res.labels;
      probe = null;
      resetTraining('Wygenerowano nowe dane. Zaprojektuj sieć i uruchom trening.');
    } catch (err) {
      setStatus(err.message);
    }
  }

  async function ensureTrained() {
    if (training) return true;
    if (pending && pending.rev === revision) return pending.task;
    const feats = selectedFeatures();
    if (!feats.length) throw Error('Wybierz co najmniej jedną cechę wejściową.');
    const rev = revision;
    const body = {
      points, labels,
      features: feats,
      hidden_layers: [...hiddenLayers],
      activation: el('activation').value,
      optimizer: el('optimizer').value,
      learning_rate: readNum('lr'),
      l2: readNum('l2'),
      epochs: readNum('epochs'),
      seed: readNum('seed'),
      resolution: 32
    };
    setStatus('Trenowanie sieci neuronowej…');
    const task = (async () => {
      const res = await postJson('/api/nn/train', body);
      if (rev !== revision) return false;
      training = res;
      frameIdx = 0;
      el('timeline').max = Math.max(0, training.snapshots.length - 1);
      el('timeline').value = 0;
      setStatus(res.diverged
        ? 'Trening przerwał się z powodu rozbieżności — zmniejsz learning rate.'
        : 'Trening zakończony. Odtwarzanie historii uczenia.');
      drawAll();
      return true;
    })();
    pending = { rev, task };
    try { return await task; } finally { if (pending && pending.rev === rev) pending = null; }
  }

  function surface(id) {
    const canvas = el(id);
    const rect = canvas.getBoundingClientRect();
    const ratio = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.round(rect.width * ratio));
    canvas.height = Math.max(1, Math.round(rect.height * ratio));
    const ctx = canvas.getContext('2d');
    ctx.scale(ratio, ratio);
    return { canvas, ctx, w: rect.width, h: rect.height };
  }

  function computeFeatureVec(x1, x2, feats) {
    const map = {
      x1, x2, x1_sq: x1 * x1, x2_sq: x2 * x2,
      x1_x2: x1 * x2, sin_x1: Math.sin(Math.PI * x1), sin_x2: Math.sin(Math.PI * x2)
    };
    return feats.map(f => map[f]);
  }

  function activateScalar(z, name) {
    if (name === 'tanh') return Math.tanh(z);
    if (name === 'relu') return Math.max(0, z);
    if (name === 'leaky_relu') return z > 0 ? z : 0.1 * z;
    return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
  }

  function forwardProbe(pt, snap) {
    if (!pt || !training || !snap) return null;
    const acts = [computeFeatureVec(pt[0], pt[1], training.features)];
    const last = snap.weights.length - 1;
    for (let l = 0; l < snap.weights.length; l++) {
      const W = snap.weights[l], b = snap.biases[l], prev = acts[l];
      const next = [];
      for (let j = 0; j < b.length; j++) {
        let z = b[j];
        for (let i = 0; i < prev.length; i++) z += prev[i] * W[i][j];
        next.push(l === last ? activateScalar(z, 'sigmoid') : activateScalar(z, training.activation));
      }
      acts.push(next);
    }
    return acts;
  }

  function colorForValue(v, alpha = 1) {
    const clamped = Math.max(-1, Math.min(1, v));
    if (clamped >= 0) {
      const t = clamped;
      return `rgba(${Math.round(240 - 232 * t)}, ${Math.round(245 - 119 * t)}, ${Math.round(244 - 132 * t)}, ${alpha})`;
    }
    const t = -clamped;
    return `rgba(${Math.round(245 - 32 * t)}, ${Math.round(240 - 123 * t)}, ${Math.round(235 - 197 * t)}, ${alpha})`;
  }

  function drawNetwork() {
    const { ctx, w, h } = surface('graph');
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, w, h);

    const feats = training ? training.features : selectedFeatures();
    const sizes = training ? training.layer_sizes : [Math.max(1, feats.length), ...hiddenLayers, 1];
    const snap = training ? training.snapshots[frameIdx] : null;
    const probeActs = forwardProbe(probe, snap);

    const padX = 52, padY = 34;
    const cols = sizes.length;
    const colX = i => cols === 1 ? w / 2 : padX + (i / (cols - 1)) * (w - 2 * padX);
    const positions = sizes.map((count, l) => {
      const usableH = h - 2 * padY - 14;
      const step = usableH / (count + 1);
      return Array.from({ length: count }, (_, j) => [colX(l), padY + step * (j + 1)]);
    });

    ctx.font = '11px system-ui';
    ctx.fillStyle = '#657682';
    ctx.textAlign = 'center';
    for (let l = 0; l < cols; l++) {
      const title = l === 0 ? 'Wejście' : (l === cols - 1 ? 'Wyjście' : `Ukryta ${l}`);
      ctx.fillText(title, colX(l), 18);
    }

    for (let l = 0; l < cols - 1; l++) {
      const W = snap ? snap.weights[l] : null;
      let maxAbs = 1;
      if (W) {
        for (const row of W) for (const val of row) maxAbs = Math.max(maxAbs, Math.abs(val));
      }
      for (let i = 0; i < sizes[l]; i++) {
        for (let j = 0; j < sizes[l + 1]; j++) {
          const [x1, y1] = positions[l][i];
          const [x2, y2] = positions[l + 1][j];
          ctx.beginPath();
          ctx.moveTo(x1, y1);
          ctx.lineTo(x2, y2);
          if (W) {
            const val = W[i][j];
            const strength = Math.min(1, Math.abs(val) / Math.max(0.5, maxAbs));
            ctx.strokeStyle = val >= 0
              ? `rgba(8, 126, 112, ${0.18 + 0.77 * strength})`
              : `rgba(213, 117, 38, ${0.18 + 0.77 * strength})`;
            ctx.lineWidth = 0.7 + 3.0 * strength;
          } else {
            ctx.strokeStyle = '#dce4e8';
            ctx.lineWidth = 1;
          }
          ctx.stroke();
        }
      }
    }

    const maxNodes = Math.max(...sizes);
    const radius = Math.max(12, Math.min(18, (h - 70) / (maxNodes * 2.5)));
    ctx.textBaseline = 'middle';

    for (let l = 0; l < cols; l++) {
      for (let j = 0; j < sizes[l]; j++) {
        const [cx, cy] = positions[l][j];
        let fill = '#f4f6f8';
        let labelText = '';
        let textColor = '#182b39';

        if (l === 0) {
          const fname = feats[j];
          labelText = fname ? (FEATURE_LABELS[fname] || fname) : '—';
          if (probeActs) {
            const val = probeActs[0][j];
            fill = colorForValue(val, 0.9);
            textColor = Math.abs(val) > 0.55 ? '#ffffff' : '#182b39';
          }
        } else if (probeActs) {
          const val = probeActs[l][j];
          const norm = l === cols - 1 ? (val * 2 - 1) : Math.tanh(val);
          fill = colorForValue(norm, 0.95);
          textColor = Math.abs(norm) > 0.5 ? '#ffffff' : '#182b39';
          labelText = val.toFixed(2);
        } else if (snap) {
          const bias = snap.biases[l - 1][j];
          const norm = Math.tanh(bias);
          fill = colorForValue(norm, 0.85);
          textColor = Math.abs(norm) > 0.55 ? '#ffffff' : '#182b39';
          labelText = bias.toFixed(1);
        } else {
          labelText = l === cols - 1 ? 'ŷ' : '';
        }

        ctx.beginPath();
        ctx.arc(cx, cy, radius, 0, Math.PI * 2);
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.lineWidth = 1.6;
        ctx.strokeStyle = l === cols - 1 ? '#087e70' : '#324858';
        ctx.stroke();

        ctx.fillStyle = textColor;
        ctx.font = `600 ${radius < 14 ? 9 : 10}px system-ui`;
        ctx.textAlign = 'center';
        ctx.fillText(labelText, cx, cy);
      }
    }

    if (probe && probeActs) {
      const pOut = probeActs[probeActs.length - 1][0];
      el('probe-info').textContent = `Punkt (${probe[0].toFixed(2)}, ${probe[1].toFixed(2)}) → P(klasa 1) = ${(pOut * 100).toFixed(1)}%`;
    } else {
      el('probe-info').textContent = snap
        ? 'Najedź na wykres po prawej, aby podejrzeć aktywacje neuronów'
        : 'Podgląd projektowanej architektury (przed treningiem)';
    }
  }

  function boundaryLayout() {
    const canvas = el('boundary');
    const rect = canvas.getBoundingClientRect();
    const padL = 36, padR = 16, padT = 16, padB = 34;
    const side = Math.min(rect.width - padL - padR, rect.height - padT - padB);
    const left = padL + (rect.width - padL - padR - side) / 2;
    const top = padT + (rect.height - padT - padB - side) / 2;
    const lo = -1.25, hi = 1.25;
    const toPx = ([x, y]) => [
      left + ((x - lo) / (hi - lo)) * side,
      top + ((hi - y) / (hi - lo)) * side
    ];
    const toData = ([px, py]) => [
      lo + ((px - left) / side) * (hi - lo),
      hi - ((py - top) / side) * (hi - lo)
    ];
    return { rect, left, top, side, lo, hi, toPx, toData };
  }

  function drawBoundary() {
    const { ctx, w, h } = surface('boundary');
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, w, h);
    const { left, top, side, lo, hi, toPx } = boundaryLayout();
    if (side <= 0) return;

    const snap = training ? training.snapshots[frameIdx] : null;
    if (snap && snap.grid) {
      const n = snap.grid.length;
      const off = document.createElement('canvas');
      off.width = n; off.height = n;
      const octx = off.getContext('2d');
      const img = octx.createImageData(n, n);
      for (let row = 0; row < n; row++) {
        for (let col = 0; col < n; col++) {
          const p = snap.grid[row][col] / 100;
          let r, g, b;
          if (p >= 0.5) {
            const t = (p - 0.5) * 2;
            r = Math.round(252 - (252 - 8) * t * 0.55);
            g = Math.round(253 - (253 - 126) * t * 0.55);
            b = Math.round(253 - (253 - 112) * t * 0.55);
          } else {
            const t = (0.5 - p) * 2;
            r = Math.round(252 - (252 - 225) * t * 0.55);
            g = Math.round(252 - (252 - 139) * t * 0.55);
            b = Math.round(250 - (250 - 67) * t * 0.55);
          }
          if (Math.abs(p - 0.5) < 0.035) { r = 255; g = 255; b = 255; }
          const py = n - 1 - row;
          const idx = (py * n + col) * 4;
          img.data[idx] = r; img.data[idx + 1] = g; img.data[idx + 2] = b; img.data[idx + 3] = 255;
        }
      }
      octx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(off, left, top, side, side);
    }

    ctx.strokeStyle = '#cdd9dd';
    ctx.lineWidth = 1;
    ctx.strokeRect(left, top, side, side);
    ctx.font = '10px system-ui';
    ctx.fillStyle = '#657682';
    for (let i = 0; i <= 4; i++) {
      const val = lo + (i / 4) * (hi - lo);
      const px = left + (i / 4) * side;
      const py = top + (1 - i / 4) * side;
      ctx.textAlign = 'center';
      ctx.fillText(val.toFixed(1), px, top + side + 14);
      ctx.textAlign = 'right';
      ctx.fillText(val.toFixed(1), left - 5, py + 3);
    }
    ctx.textAlign = 'center';
    ctx.fillText('x₁', left + side / 2, top + side + 28);

    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top, side, side);
    ctx.clip();
    points.forEach((pt, i) => {
      const [px, py] = toPx(pt);
      const cls = labels[i];
      ctx.strokeStyle = '#ffffff';
      ctx.lineWidth = 1.4;
      if (cls === 1) {
        ctx.fillStyle = '#087e70';
        ctx.beginPath();
        ctx.arc(px, py, 4.3, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      } else {
        ctx.fillStyle = '#d57526';
        ctx.fillRect(px - 3.8, py - 3.8, 7.6, 7.6);
        ctx.strokeRect(px - 3.8, py - 3.8, 7.6, 7.6);
      }
    });

    if (probe) {
      const [px, py] = toPx(probe);
      ctx.strokeStyle = '#182b39';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(px, py, 7, 0, Math.PI * 2);
      ctx.stroke();
    }
    ctx.restore();
    el('count').textContent = `(${points.length} pkt)`;
  }

  function drawLoss() {
    const { ctx, w, h } = surface('loss');
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(0, 0, w, h);
    const padL = 46, padR = 46, padT = 22, padB = 30;
    if (!training) {
      ctx.fillStyle = '#657682';
      ctx.font = '13px system-ui';
      ctx.fillText('Uruchom trening, aby zobaczyć spadek straty BCE i wzrost dokładności.', padL, h / 2);
      return;
    }

    const losses = training.loss_curve;
    const accs = training.acc_curve;
    const totalEpochs = Math.max(1, losses.length - 1);
    const maxLoss = Math.max(0.5, ...losses);
    const currentEpoch = training.snapshots[frameIdx].epoch;

    const toX = ep => padL + (ep / totalEpochs) * (w - padL - padR);
    const toYLoss = v => h - padB - (v / maxLoss) * (h - padT - padB);
    const toYAcc = v => h - padB - v * (h - padT - padB);

    ctx.strokeStyle = '#e7eef0';
    ctx.lineWidth = 1;
    ctx.font = '10px system-ui';
    for (let i = 0; i <= 4; i++) {
      const y = h - padB - (i / 4) * (h - padT - padB);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
      ctx.fillStyle = '#087e70'; ctx.textAlign = 'right';
      ctx.fillText(((i / 4) * maxLoss).toFixed(2), padL - 6, y + 3);
      ctx.fillStyle = '#6574cd'; ctx.textAlign = 'left';
      ctx.fillText(`${i * 25}%`, w - padR + 6, y + 3);
    }

    ctx.textAlign = 'left';
    ctx.fillStyle = '#087e70'; ctx.fillText('━ Strata BCE (lewa oś)', padL, 12);
    ctx.fillStyle = '#6574cd'; ctx.fillText('━ Dokładność % (prawa oś)', padL + 145, 12);
    ctx.fillStyle = '#657682'; ctx.textAlign = 'center';
    ctx.fillText(`Epoka (0 – ${totalEpochs})`, w / 2, h - 8);

    ctx.strokeStyle = '#087e70';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let ep = 0; ep <= currentEpoch; ep++) {
      const px = toX(ep), py = toYLoss(losses[ep]);
      if (ep === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();

    ctx.strokeStyle = '#6574cd';
    ctx.lineWidth = 2;
    ctx.beginPath();
    for (let ep = 0; ep <= currentEpoch; ep++) {
      const px = toX(ep), py = toYAcc(accs[ep]);
      if (ep === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.stroke();

    const mx = toX(currentEpoch);
    ctx.strokeStyle = '#9aaab5';
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(mx, padT); ctx.lineTo(mx, h - padB); ctx.stroke();
    ctx.setLineDash([]);
  }

  function drawAll() {
    if (document.getElementById('nn').hidden) return;
    if (training) {
      const snap = training.snapshots[frameIdx];
      el('timeline').value = frameIdx;
      el('epoch-label').textContent = `${snap.epoch} / ${training.loss_curve.length - 1}`;
      el('metrics').textContent = `Epoka ${snap.epoch} · Strata BCE: ${snap.loss.toFixed(4)} · Dokładność: ${(snap.accuracy * 100).toFixed(1)}% · Parametry: ${training.param_count}`;
    } else {
      el('metrics').textContent = `Gotowe do treningu · ${points.length} punktów · ${paramCount([selectedFeatures().length, ...hiddenLayers, 1])} parametrów`;
    }
    drawNetwork();
    drawBoundary();
    drawLoss();
  }

  function tick() {
    if (!training) return;
    if (frameIdx < training.snapshots.length - 1) {
      frameIdx++;
      drawAll();
      timer = setTimeout(tick, 660 - readNum('speed'));
    } else {
      stop();
      setStatus('Odtwarzanie zakończone. Przesuwaj suwak epok lub najedź na wykres, aby badać aktywacje.');
    }
  }

  el('play').onclick = async () => {
    try {
      stop();
      const tok = playback;
      if (!await ensureTrained() || tok !== playback) return;
      if (frameIdx >= training.snapshots.length - 1) frameIdx = 0;
      drawAll();
      timer = setTimeout(tick, 660 - readNum('speed'));
    } catch (err) { setStatus(err.message); }
  };
  el('pause').onclick = () => { stop(); setStatus('Animacja zatrzymana.'); };
  el('step').onclick = async () => {
    try {
      stop();
      const tok = playback;
      if (!await ensureTrained() || tok !== playback) return;
      frameIdx = Math.min(frameIdx + 1, training.snapshots.length - 1);
      drawAll();
    } catch (err) { setStatus(err.message); }
  };
  el('reset').onclick = () => resetTraining('Trening zresetowany.');
  el('timeline').oninput = () => {
    stop();
    frameIdx = Number(el('timeline').value);
    drawAll();
  };

  el('add-layer').onclick = () => { if (hiddenLayers.length < 4) { hiddenLayers.push(4); onArchChange(); } };
  el('remove-layer').onclick = () => { if (hiddenLayers.length > 0) { hiddenLayers.pop(); onArchChange(); } };
  el('features').onchange = event => {
    if (!selectedFeatures().length) {
      event.target.checked = true;
      setStatus('Sieć musi mieć co najmniej jedną cechę wejściową.');
      return;
    }
    onArchChange();
  };
  ['activation', 'optimizer', 'lr', 'l2', 'epochs'].forEach(id => {
    el(id).addEventListener('change', () => resetTraining('Zmieniono hiperparametry. Uruchom trening ponownie.'));
  });
  el('generate').onclick = generateData;
  el('dataset').onchange = generateData;

  document.querySelectorAll('[data-nn-preset]').forEach(btn => {
    btn.onclick = async () => {
      const cfg = PRESETS[btn.dataset.nnPreset];
      if (!cfg) return;
      el('dataset').value = cfg.dataset;
      el('noise').value = cfg.noise;
      el('activation').value = cfg.activation;
      el('optimizer').value = cfg.optimizer;
      el('lr').value = cfg.lr;
      el('l2').value = cfg.l2;
      el('epochs').value = cfg.epochs;
      hiddenLayers = [...cfg.hidden];
      el('features').querySelectorAll('input').forEach(cb => { cb.checked = cfg.features.includes(cb.value); });
      renderLayersEditor();
      await generateData();
    };
  });

  const bCanvas = el('boundary');
  bCanvas.onpointermove = event => {
    const { rect, left, top, side, toData } = boundaryLayout();
    const px = event.clientX - rect.left, py = event.clientY - rect.top;
    if (px < left || px > left + side || py < top || py > top + side) {
      if (probe) { probe = null; drawNetwork(); drawBoundary(); }
      return;
    }
    probe = toData([px, py]);
    drawNetwork();
    drawBoundary();
  };
  bCanvas.onpointerleave = () => {
    if (probe) { probe = null; drawNetwork(); drawBoundary(); }
  };
  bCanvas.onclick = event => {
    const mode = el('edit-mode').value;
    const { rect, left, top, side, toData, toPx } = boundaryLayout();
    const px = event.clientX - rect.left, py = event.clientY - rect.top;
    if (px < left || px > left + side || py < top || py > top + side) return;
    const pt = toData([px, py]);
    if (mode === 'inspect') {
      probe = pt;
      drawNetwork();
      drawBoundary();
      return;
    }
    if (mode === 'add1' || mode === 'add0') {
      if (points.length >= 600) return setStatus('Limit wynosi 600 punktów.');
      points.push([Number(pt[0].toFixed(4)), Number(pt[1].toFixed(4))]);
      labels.push(mode === 'add1' ? 1 : 0);
      resetTraining('Dodano punkt treningowy.');
    } else if (mode === 'remove') {
      if (points.length <= 4) return setStatus('Zachowaj co najmniej 4 punkty.');
      let best = -1, dist = 14;
      points.forEach((p, i) => {
        const [x, y] = toPx(p);
        const d = Math.hypot(px - x, py - y);
        if (d < dist) { dist = d; best = i; }
      });
      if (best >= 0) {
        points.splice(best, 1);
        labels.splice(best, 1);
        resetTraining('Usunięto punkt treningowy.');
      }
    }
  };

  function routeNN() {
    if (location.hash === '#nn') {
      document.querySelectorAll('.page').forEach(p => { p.hidden = p.id !== 'nn'; });
      document.querySelectorAll('nav a').forEach(a => { a.classList.toggle('selected', a.hash === '#nn'); });
      renderLayersEditor();
      if (!points.length) generateData(); else drawAll();
    } else {
      stop();
    }
  }

  window.addEventListener('hashchange', routeNN);
  window.addEventListener('resize', drawAll);
  renderLayersEditor();
  routeNN();
})();
