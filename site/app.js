/* Results site interactions: reveal, nav, pipeline tabs, video wipe, charts. */
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ---------- tooltip ---------- */
  const tip = document.createElement('div'); tip.className = 'tip'; document.body.appendChild(tip);
  const showTip = (e, html) => { tip.innerHTML = html; tip.style.opacity = 1; moveTip(e); };
  const moveTip = e => { tip.style.left = Math.min(e.clientX + 14, innerWidth - 270) + 'px'; tip.style.top = (e.clientY + 14) + 'px'; };
  const hideTip = () => { tip.style.opacity = 0; };
  const hover = (el, html) => {
    el.addEventListener('mouseenter', e => showTip(e, html));
    el.addEventListener('mousemove', moveTip);
    el.addEventListener('mouseleave', hideTip);
  };

  /* ---------- reveal + count-up ---------- */
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (!e.isIntersecting) return;
    e.target.classList.add('in-view');
    e.target.dispatchEvent(new Event('inview'));
    io.unobserve(e.target);
  }), { threshold: .18 });
  $$('.reveal, .chart-card, .timeline, .heat-wrap').forEach(el => io.observe(el));

  $$('[data-count]').forEach(b => {
    const to = +b.dataset.count, from = +b.dataset.from, dec = (b.dataset.count.split('.')[1] || '').length;
    if (reduce) return;
    b.textContent = from.toFixed(dec);
    setTimeout(() => {
      const t0 = performance.now(), D = 1600;
      const step = t => { const k = Math.min(1, (t - t0) / D), e = 1 - Math.pow(1 - k, 3);
        b.textContent = (from + (to - from) * e).toFixed(dec); if (k < 1) requestAnimationFrame(step); };
      requestAnimationFrame(step);
    }, 500);
  });

  /* ---------- hero: crossfade plain AesFA <-> ours, auto until clicked ---------- */
  const arch = $('#heroArch'), ha = $('.h-a', arch), hb = $('.h-b', arch);
  const hbtn = $$('.hero-toggle button');
  const setHero = k => { arch.classList.toggle('show-a', k === 'a'); hbtn.forEach(b => b.setAttribute('aria-pressed', b.dataset.h === k)); };
  let auto = reduce ? null : setInterval(() => setHero(arch.classList.contains('show-a') ? 'b' : 'a'), 3200);
  hbtn.forEach(b => b.addEventListener('click', () => { clearInterval(auto); setHero(b.dataset.h); }));
  const hlock = () => { if (Math.abs(hb.currentTime - ha.currentTime) > .06) hb.currentTime = ha.currentTime; requestAnimationFrame(hlock); };
  requestAnimationFrame(hlock);

  /* ---------- nav ---------- */
  const top = $('.top');
  addEventListener('scroll', () => top.classList.toggle('scrolled', scrollY > 10), { passive: true });
  const links = $$('.top nav a');
  const spy = () => {
    let cur = null;
    links.forEach(a => { const s = $(a.hash); if (s && s.getBoundingClientRect().top < innerHeight * .4) cur = a; });
    links.forEach(a => a.classList.toggle('on', a === cur));
  };
  addEventListener('scroll', spy, { passive: true }); spy();

  /* ---------- pipeline tabs ---------- */
  const tabs = $$('.pipe [role=tab]');
  const select = t => {
    tabs.forEach(x => { const on = x === t; x.setAttribute('aria-selected', on); x.tabIndex = on ? 0 : -1;
      $('#' + x.getAttribute('aria-controls')).hidden = !on; });
  };
  tabs.forEach((t, i) => {
    t.addEventListener('click', () => select(t));
    t.addEventListener('keydown', e => {
      const d = e.key === 'ArrowRight' || e.key === 'ArrowDown' ? 1 : e.key === 'ArrowLeft' || e.key === 'ArrowUp' ? -1 : 0;
      if (d) { e.preventDefault(); const n = tabs[(i + d + tabs.length) % tabs.length]; select(n); n.focus(); }
    });
  });

  /* ---------- lightbox ---------- */
  const lb = $('#lightbox');
  $$('.zoomable img').forEach(im => im.addEventListener('click', () => { lb.querySelector('img').src = im.src; lb.querySelector('img').alt = im.alt; lb.hidden = false; }));
  lb.addEventListener('click', () => { lb.hidden = true; });
  addEventListener('keydown', e => { if (e.key === 'Escape') lb.hidden = true; });

  /* ---------- video wipe ---------- */
  const VERSIONS = [
    ['orig', 'Original video'],
    ['aesfa', 'AesFA, no repair'],
    ['m2g', '+ text restoration'],
    ['skip', '+ skip + text restoration'],
  ];
  const wipe = $('#wipe'), vl = $('.wl', wipe), vr = $('.wr', wipe), range = $('input', wipe);
  const pickL = $('#pickL'), pickR = $('#pickR');
  for (const sel of [pickL, pickR]) VERSIONS.forEach(([k, n]) => sel.add(new Option(n, k)));
  pickL.value = 'aesfa'; pickR.value = 'skip';
  let clip = 'great_wave_Video_129_2_9';
  const src = k => `assets/vid/z_${clip}_${k}.mp4`;
  const load = () => {
    vl.src = src(pickL.value); vr.src = src(pickR.value);
    vl.poster = src(pickL.value).replace('.mp4', '.jpg'); vr.poster = src(pickR.value).replace('.mp4', '.jpg');
    const t = vl.currentTime || 0;
    Promise.all([vl, vr].map(v => new Promise(r => v.addEventListener('loadeddata', r, { once: true }))))
      .then(() => { vr.currentTime = vl.currentTime; if (wipeVisible) { vl.play(); vr.play(); } });
  };
  range.addEventListener('input', () => wipe.style.setProperty('--x', range.value + '%'));
  [pickL, pickR].forEach(s => s.addEventListener('change', load));
  $$('.wipe-ui .seg button').forEach(b => b.addEventListener('click', () => {
    $$('.wipe-ui .seg button').forEach(x => x.setAttribute('aria-pressed', x === b));
    clip = b.dataset.clip; load();
  }));
  // keep the right video locked to the left one
  const lock = () => { if (Math.abs(vr.currentTime - vl.currentTime) > .06) vr.currentTime = vl.currentTime; requestAnimationFrame(lock); };
  requestAnimationFrame(lock);
  let wipeVisible = false;
  new IntersectionObserver(es => es.forEach(e => {
    wipeVisible = e.isIntersecting;
    [vl, vr].forEach(v => wipeVisible ? v.play().catch(() => {}) : v.pause());
  }), { threshold: .2 }).observe(wipe);
  load();

  /* ---------- FTR comparison: four synced videos, two visible at a time ---------- */
  const ftr = $('#ftr'), fvs = $$('.fv', ftr), fmaster = fvs[0];
  let ftrVisible = false;
  $$('.seg button', ftr).forEach(b => b.addEventListener('click', () => {
    $$('.seg button', ftr).forEach(x => x.setAttribute('aria-pressed', x === b));
    fvs.forEach(v => { v.hidden = v.dataset.v !== b.dataset.v; });
  }));
  const flock = () => {
    fvs.forEach(v => { if (v !== fmaster && Math.abs(v.currentTime - fmaster.currentTime) > .06) v.currentTime = fmaster.currentTime; });
    requestAnimationFrame(flock);
  };
  requestAnimationFrame(flock);
  new IntersectionObserver(es => es.forEach(e => {
    ftrVisible = e.isIntersecting;
    fvs.forEach(v => ftrVisible ? v.play().catch(() => {}) : v.pause());
  }), { threshold: .25 }).observe(ftr);

  /* ---------- phone pair: play together ---------- */
  const ph = $$('.sync-a');
  new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) { ph.forEach(v => { v.currentTime = 0; v.play().catch(() => {}); }); }
    else ph.forEach(v => v.pause());
  }), { threshold: .3 }).observe($('.phones'));

  /* labelled clips: play only while on screen */
  $$('.vid-card video').forEach(v => new IntersectionObserver(es => es.forEach(e => {
    e.isIntersecting ? (v.preload = 'auto', v.play().catch(() => {})) : v.pause();
  }), { threshold: .35 }).observe(v));

  /* ---------- readability bars ---------- */
  const METHODS = [
    { n: 'AesFA', s: 'no repair', read: .485, word: 20.8, small: .258 },
    { n: '+ text restoration', s: 'OCR → gate → high frequencies', read: .812, word: 53.7, small: .774 },
    { n: 'Real-text skip only', s: 'no OCR or repair at run time', read: .858, word: 64.2, small: .849 },
    { n: '+ synthetic-text skip', s: 'with text restoration', read: .863, word: 65.8, small: .853 },
    { n: '+ real-text skip', s: 'with text restoration · final', read: .883, word: 68.4, small: .888, ours: 1 },
    { n: 'Original video', s: 'ceiling: OCR on the source', read: .916, word: 77.1, small: .943, ceil: 1 },
  ];
  const fmt = (m, v) => m === 'word' ? v.toFixed(1) + '%' : v.toFixed(3);
  const max = m => m === 'word' ? 100 : 1;
  const chart = $('#barChart');
  METHODS.forEach(d => {
    const row = document.createElement('div'); row.className = 'bar-row';
    row.innerHTML = `<div class="lbl">${d.n}<small>${d.s}</small></div><div class="track"><div class="fill ${d.ours ? 'ours' : ''} ${d.ceil ? 'ceil' : ''}"></div><span class="val"></span></div>`;
    chart.appendChild(row); d.row = row;
  });
  let metric = 'read';
  const draw = () => METHODS.forEach(d => {
    const p = 100 * d[metric] / max(metric);
    d.row.querySelector('.fill').style.width = p + '%';
    const v = d.row.querySelector('.val'); v.style.left = p + '%'; v.textContent = fmt(metric, d[metric]);
  });
  METHODS.forEach(d => hover(d.row, `<b>${d.n}</b><br>${d.s}<br>Readability ${d.read.toFixed(3)} · words ${d.word}% · small ${d.small.toFixed(3)}`));
  $$('#metricSeg button').forEach(b => b.addEventListener('click', () => {
    $$('#metricSeg button').forEach(x => x.setAttribute('aria-pressed', x === b));
    metric = b.dataset.m; draw();
    chart.setAttribute('aria-label', 'Bar chart: ' + b.textContent + ' by method');
  }));
  $('.chart-card').addEventListener('inview', draw);

  /* ---------- per-painting heat table ---------- */
  const P = ['Composition VII', 'Grande Jatte', 'Great Wave', 'Starry Night', 'The Scream', 'Water Lilies'];
  const H = [
    ['AesFA, no repair', [.481, .517, .428, .505, .485, .492]],
    ['+ text restoration', [.762, .841, .743, .821, .861, .844]],
    ['+ synthetic-text skip', [.828, .883, .840, .861, .894, .871]],
    ['+ real-text skip', [.865, .888, .870, .881, .901, .893]],
  ];
  const lerp = (a, b, t) => a.map((x, i) => Math.round(x + (b[i] - x) * t));
  const lo = [241, 238, 230], hi = [63, 110, 88];
  const heat = $('#heat');
  heat.innerHTML = `<thead><tr><th></th>${P.map(p => `<th>${p}</th>`).join('')}</tr></thead><tbody>` +
    H.map(([n, v]) => `<tr><td>${n}</td>${v.map((x, i) => {
      const t = Math.max(0, Math.min(1, (x - .4) / .52)); const c = lerp(lo, hi, t);
      return `<td style="background:rgb(${c});color:${t > .55 ? '#F8F6F0' : '#22232B'}" data-p="${P[i]}" data-n="${n}">${x.toFixed(3)}</td>`;
    }).join('')}</tr>`).join('') + '</tbody>';
  $$('td[data-p]', heat).forEach(td => hover(td, `<b>${td.dataset.p}</b><br>${td.dataset.n}<br>readability ${td.textContent}`));

  /* ---------- flicker bars ---------- */
  const FL = [
    ['Text regions', [['no stabilisation', 12.57, ''], ['with FTR', 9.13, 'ours'], ['original video', 6.33, 'ceil']]],
    ['Whole frame', [['no stabilisation', 14.66, ''], ['with FTR', 8.12, 'ours'], ['original video', 3.16, 'ceil']]],
  ];
  const fc = $('#flickerChart'), fmax = 16;
  FL.forEach(([g, rows]) => {
    fc.insertAdjacentHTML('beforeend', `<div class="grp">${g}</div>`);
    rows.forEach(([n, v, cls]) => {
      const row = document.createElement('div'); row.className = 'bar-row';
      row.innerHTML = `<div class="lbl">${n}</div><div class="track"><div class="fill ${cls}" data-w="${100 * v / fmax}"></div><span class="val" style="left:${100 * v / fmax}%">${v.toFixed(2)}</span></div>`;
      fc.appendChild(row);
      hover(row, `<b>${g}</b> · ${n}<br>error ${v.toFixed(2)} (mean of 36 videos)`);
    });
  });
  const fio = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { $$('.fill', fc).forEach(f => f.style.width = f.dataset.w + '%'); fio.disconnect(); } }), { threshold: .3 });
  fio.observe(fc);

  /* ---------- phone timing ---------- */
  const T = [
    ['Style transfer', 'AesFA · GPU', 19, 68, 'gpu'],
    ['Text restoration', 'CPU, 960 × 720', 8, 16, ''],
    ['Stabilisation', 'Neural Engine', 40, 47, 'ane'],
    ['OCR', 'Vision · background, not per frame', 0, 100, 'bg', '550–870 ms →'],
  ];
  const tmax = 100, tl = $('#timeChart');
  T.forEach(([n, s, a, b, cls, lab]) => {
    const row = document.createElement('div'); row.className = 'tl-row';
    const grid = [0, 25, 50, 75, 100].map(x => `<i class="grid" style="left:${x}%"></i>`).join('');
    const lp = lab ? `right:0;background:var(--card);padding:0 6px` : `left:${b / tmax * 100}%`;
    row.innerHTML = `<div class="lbl">${n}<small>${s}</small></div><div class="tl-track">${grid}<i class="budget" style="left:66.7%"></i>` +
      `<div class="tl-range ${cls}" style="left:${a}%;width:${(b - a) / tmax * 100}%"></div><em class="tl-val" style="${lp}">${lab || a + '–' + b + ' ms'}</em></div>`;
    tl.appendChild(row);
    hover(row, `<b>${n}</b> · ${s}<br>${lab ? '550–870 ms per OCR run, asynchronous' : a + '–' + b + ' ms per frame'}`);
  });
  tl.insertAdjacentHTML('beforeend', `<div class="tl-axis"><div></div><div>${[0, 25, 50, 75, 100].map(x => `<span style="left:${x}%">${x}${x === 100 ? ' ms' : ''}</span>`).join('')}<b class="budget-lbl" style="left:66.7%">66 ms = one frame at 15 fps</b></div></div>`);
})();
