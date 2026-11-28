const I18N = {
  en: {
    t1: '01 · Interactive xT Pitch & SHAP', t2: '02 · VAEP & xPass Leaderboard', t3: '03 · Teams & 10-Visual Gallery',
    h_xt: 'Interactive 12×8 Learned Markov Chain Expected Threat (xT) Pitch', h_shap: 'Top-10 VAEP Action Value Drivers',
    h_pl: 'VAEP, Markov xT (Pass vs Carry) & xPass Risk-Reward Leaderboard', h_tm: 'Top-14 Teams: Pass xT vs Carry xT per Match',
    h_gal: 'Full Tactical Pitch & ML Proof Gallery (10 Figures)',
  },
  ar: {
    t1: '01 · خريطة xT التفاعلية و SHAP', t2: '02 · جدول VAEP و xPass للاعبين', t3: '03 · الفرق ومعرض الـ 10 رسوم',
    h_xt: 'خريطة التهديد المتوقع التفاعلية (12×8 Markov xT)', h_shap: 'أقوى 10 متغيرات في نموذج VAEP (TreeSHAP)',
    h_pl: 'ترتيب اللاعبين حسب VAEP و xT (تمرير مقابل حمل كرة) و xPass', h_tm: 'أفضل 14 فريقاً: التهديد بالتمرير مقابل حمل الكرة',
    h_gal: 'معرض الرسوم التكتيكية الكامل (10 رسوم AMOLED)',
  },
};
const FIGURES = [
  ['01_markov_xt_pitch_surface.png', '01 · Learned 12×8 Markov Chain xT Pitch Surface & Bellman Convergence'],
  ['02_vaep_model_benchmark_shap.png', '02 · Match-Grouped VAEP Calibration & TreeSHAP Feature Drivers'],
  ['03_vaep_player_leaderboard.png', '03 · Top-15 VAEP/90 Outfield Players & Pass vs Carry Creator DNA'],
  ['04_xpass_calibration_risk_reward.png', '04 · Expected Pass Completion (xPass) Calibration & Risk-Reward Quadrant'],
  ['05_elite_playmaker_xt_heatmaps.png', '05 · Pitch Threat Profiles of Top-3 Highest xT/90 Playmakers'],
  ['06_team_action_value_profile.png', '06 · Team Pass vs Carry xT/Match & Offensive vs Defensive VAEP Balance'],
  ['07_positional_vaep_xt_distributions.png', '07 · Positional Action Valuation Blueprint Across 7 Tactical Roles'],
  ['08_pass_type_height_pressure_impact.png', '08 · Pass Mechanics, Height & Defensive Pressure Completion vs xT Reward'],
  ['09_vaep_action_type_breakdown.png', '09 · Match-Flow Threat Surge (0–90\') & Pass Distance Risk-Reward Curve'],
  ['10_competition_comparison_wc_euro_bl.png', '10 · WC 2022 vs Euro 2024 vs Bundesliga 23/24 & Pure Non-Shot VAEP Creators'],
];

let DATA = null, lang = 'en', startCell = { r: 3, c: 6 }, endCell = { r: 3, c: 10 }, pickNext = 'start';
const charts = {};

function renderXtGrid() {
  const wrap = document.getElementById('xtGrid');
  if (!wrap || !DATA) return;
  const g = DATA.xt_grid;
  const maxV = DATA.xt_meta.max_zone_xt || 0.25;
  wrap.innerHTML = '';
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 12; c++) {
      const v = g[r][c];
      const norm = Math.min(1, v / maxV);
      const cell = document.createElement('button');
      cell.type = 'button';
      cell.className = 'xt-cell';
      if (r === startCell.r && c === startCell.c) cell.classList.add('sel-start');
      if (r === endCell.r && c === endCell.c) cell.classList.add('sel-end');
      const alpha = (0.12 + norm * 0.85).toFixed(2);
      cell.style.background = norm > 0.5 ? `rgba(245,158,11,${alpha})` : `rgba(16,185,129,${alpha})`;
      cell.textContent = v.toFixed(3);
      cell.title = `Zone (${c + 1}, ${r + 1}) · xT = ${v.toFixed(4)}`;
      cell.addEventListener('click', () => {
        if (pickNext === 'start') { startCell = { r, c }; pickNext = 'end'; }
        else { endCell = { r, c }; pickNext = 'start'; }
        renderXtGrid();
      });
      wrap.appendChild(cell);
    }
  }
  const vs = g[startCell.r][startCell.c], ve = g[endCell.r][endCell.c], dv = ve - vs;
  document.getElementById('simStart').textContent = `${vs.toFixed(4)} (C${startCell.c + 1},R${startCell.r + 1})`;
  document.getElementById('simEnd').textContent = `${ve.toFixed(4)} (C${endCell.c + 1},R${endCell.r + 1})`;
  const dEl = document.getElementById('simDelta');
  dEl.textContent = `${dv >= 0 ? '+' : ''}${dv.toFixed(4)} xT`;
  dEl.className = dv >= 0 ? 'emerald' : 'rose';
}

function renderCharts() {
  Object.values(charts).forEach((ch) => ch.destroy());
  const light = document.documentElement.getAttribute('data-theme') === 'light';
  const muted = light ? '#475569' : '#94a3b8', grid = light ? 'rgba(15,23,42,0.08)' : 'rgba(255,255,255,0.07)';

  const sh = DATA.vaep.shap.slice(0, 8);
  charts.shap = new Chart(document.getElementById('chartShap'), {
    type: 'bar',
    data: {
      labels: sh.map((s) => s.feature),
      datasets: [{ data: sh.map((s) => s.mean_abs_shap), backgroundColor: sh.map((s) => (s.direction === 'increases_threat' ? '#10b981' : '#f43f5e')), borderRadius: 5 }],
    },
    options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { ticks: { color: muted }, grid: { color: grid } }, y: { ticks: { color: muted, font: { family: 'JetBrains Mono', size: 10 } }, grid: { display: false } } } },
  });

  const tms = DATA.teams.slice(0, 14);
  charts.teams = new Chart(document.getElementById('chartTeams'), {
    type: 'bar',
    data: {
      labels: tms.map((t) => t.team),
      datasets: [
        { label: 'Pass xT / Match', data: tms.map((t) => t.p_xt), backgroundColor: '#00e5ff', borderRadius: 4 },
        { label: 'Carry xT / Match', data: tms.map((t) => t.c_xt), backgroundColor: '#10b981', borderRadius: 4 },
      ],
    },
    options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { labels: { color: muted } } }, scales: { x: { stacked: true, ticks: { color: muted }, grid: { display: false } }, y: { stacked: true, ticks: { color: muted }, grid: { color: grid } } } },
  });
}

function renderPlayers() {
  const q = (document.getElementById('plSearch')?.value || '').trim().toLowerCase();
  const sortKey = document.getElementById('plSort')?.value || 'vaep';
  const rows = [...DATA.players]
    .filter((p) => !q || p.name.toLowerCase().includes(q) || p.team.toLowerCase().includes(q) || p.pos.toLowerCase().includes(q))
    .sort((a, b) => b[sortKey] - a[sortKey])
    .slice(0, 120);
  document.getElementById('plBody').innerHTML = rows
    .map((p) => `<tr>
      <td><strong>${p.name}</strong></td><td>${p.team}</td><td>${p.pos.slice(0, 20)}</td><td>${p.mins}'</td>
      <td><span class="pill pill-em">${p.vaep.toFixed(3)}</span></td><td>${p.v_off.toFixed(3)}</td><td>${p.v_def.toFixed(3)}</td>
      <td class="violet">${p.v_ns.toFixed(3)}</td><td><span class="pill pill-cy">${p.xt.toFixed(3)}</span></td>
      <td>${p.p_xt.toFixed(3)}</td><td>${p.c_xt.toFixed(3)}</td><td>${p.comp.toFixed(1)}%</td>
      <td class="${p.pcoe >= 0 ? 'emerald' : 'rose'}">${p.pcoe >= 0 ? '+' : ''}${p.pcoe.toFixed(1)}</td>
    </tr>`).join('');
}

function renderGallery() {
  const rawBase = 'https://raw.githubusercontent.com/mostafasaad91/football-vaep-xt-action-valuation/main/outputs/figures/';
  document.getElementById('galGrid').innerHTML = FIGURES.map(([f, cap]) => `
    <div class="gal-card"><a href="${rawBase}${f}" target="_blank" rel="noopener"><img src="${rawBase}${f}" alt="${cap}" loading="lazy" /></a><div class="gal-cap mono">${cap}</div></div>
  `).join('');
}

document.addEventListener('DOMContentLoaded', async () => {
  if (new URLSearchParams(window.location.search).get('embed') === '1') document.body.classList.add('embed-mode');
  document.querySelectorAll('.tab-btn').forEach((b) => b.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach((x) => x.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach((x) => x.classList.remove('active'));
    b.classList.add('active');
    document.getElementById(`panel-${b.dataset.tab}`)?.classList.add('active');
  }));
  document.getElementById('themeToggle')?.addEventListener('click', () => {
    const l = document.documentElement.getAttribute('data-theme') === 'light';
    document.documentElement.setAttribute('data-theme', l ? 'dark' : 'light');
    renderCharts();
  });
  document.getElementById('langToggle')?.addEventListener('click', () => {
    lang = lang === 'en' ? 'ar' : 'en';
    document.documentElement.dir = lang === 'ar' ? 'rtl' : 'ltr';
    document.getElementById('langToggle').textContent = lang === 'ar' ? 'EN' : 'عربي';
    document.querySelectorAll('[data-i18n]').forEach((el) => { if (I18N[lang][el.dataset.i18n]) el.textContent = I18N[lang][el.dataset.i18n]; });
  });
  document.getElementById('plSearch')?.addEventListener('input', renderPlayers);
  document.getElementById('plSort')?.addEventListener('change', renderPlayers);

  DATA = await (await fetch('dashboard_data.json')).json();
  document.getElementById('kEvents').textContent = `${(DATA.scale.total_events / 1000).toFixed(0)}K+`;
  document.getElementById('kXtMax').textContent = DATA.xt_meta.max_zone_xt.toFixed(4);
  document.getElementById('kXtIter').textContent = `Converged in ${DATA.xt_meta.bellman_iterations} iters`;
  document.getElementById('kVaepAuc').textContent = DATA.vaep.score_auc.toFixed(4);
  document.getElementById('kVaepBrier').textContent = `Brier ${DATA.vaep.score_brier.toFixed(4)}`;
  document.getElementById('kXpassAuc').textContent = DATA.xpass.lightgbm_test_auc.toFixed(4);
  document.getElementById('kXpassCnt').textContent = `${DATA.xpass.total_passes_modeled.toLocaleString()} passes`;
  document.getElementById('kPlayers').textContent = String(DATA.scale.eligible_outfield_players_270min);
  renderXtGrid();
  renderCharts();
  renderPlayers();
  renderGallery();
});
