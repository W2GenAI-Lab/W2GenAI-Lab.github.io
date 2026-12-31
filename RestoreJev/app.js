// Recorded MiO100 trajectories from the supplement. The reference is for display only.
const TRACES = {
  "dog": {
    "goal": "Fidelity goal",
    "gain": "+8.40 dB · SSIM 0.942 · MUSIQ 53.8",
    "steps": [
      {
        "caption": "Input",
        "alt": "Rain and haze on a golden retriever",
        "psnr": "13.39 dB · MUSIQ 31.5",
        "img": "assets/img/t0_s0.jpg",
        "headline": "Remove rain with MPRNet",
        "explain": "All three leading tools remove rain. Together they receive 72% of the probability.",
        "bars": [
          {
            "name": "MPRNet (rain)",
            "p": 0.25
          },
          {
            "name": "Restormer (rain)",
            "p": 0.24
          },
          {
            "name": "X-Rest. (rain)",
            "p": 0.23
          }
        ]
      },
      {
        "caption": "After deraining",
        "alt": "Rain and haze on a golden retriever, after deraining",
        "psnr": "14.52 dB",
        "img": "assets/img/t0_s1.jpg",
        "headline": "Remove haze with DehazeFormer",
        "explain": "After deraining, DehazeFormer is the leading option, followed by X-Restormer for haze.",
        "bars": [
          {
            "name": "DehazeFormer",
            "p": 0.33
          },
          {
            "name": "X-Rest. (haze)",
            "p": 0.27
          },
          {
            "name": "X-Rest. (rain)",
            "p": 0.10
          }
        ]
      },
      {
        "caption": "After dehazing",
        "alt": "Rain and haze on a golden retriever, after dehazing",
        "psnr": "21.78 dB · MUSIQ 53.8",
        "img": "assets/img/t0_s2.jpg",
        "headline": "Stop after two edits",
        "explain": "STOP is the most likely choice after two edits (PSNR +8.40 dB, SSIM 0.942, LPIPS 0.142, MUSIQ 53.82).",
        "bars": [
          {
            "name": "STOP",
            "p": 0.25
          },
          {
            "name": "X-Rest. (mot.)",
            "p": 0.07
          },
          {
            "name": "FBCNN",
            "p": 0.06
          }
        ]
      }
    ],
    "ref": "assets/img/t0_gt.jpg"
  },
  "dog_per": {
    "goal": "Perceptual goal",
    "gain": "22.08 dB · MUSIQ 74.8 (+20.9 vs Fid.)",
    "steps": [
      {
        "caption": "Input",
        "alt": "Rain and haze on a golden retriever",
        "psnr": "13.39 dB · MUSIQ 31.5",
        "img": "assets/img/t0_s0.jpg",
        "headline": "Remove rain with Restormer",
        "explain": "Under the perceptual goal, the model prefers Restormer over MPRNet for the first deraining step.",
        "bars": [
          {
            "name": "Restormer (rain)",
            "p": 0.22
          },
          {
            "name": "X-Rest. (rain)",
            "p": 0.21
          },
          {
            "name": "MPRNet (rain)",
            "p": 0.17
          }
        ]
      },
      {
        "caption": "After deraining",
        "alt": "Golden retriever after Restormer deraining",
        "psnr": "14.54 dB · MUSIQ 48.8",
        "img": "assets/img/t0_per_s1.jpg",
        "headline": "Remove haze with DehazeFormer",
        "explain": "DehazeFormer leads next, while OSEDiff already rises to third place in anticipation of perceptual enhancement.",
        "bars": [
          {
            "name": "DehazeFormer",
            "p": 0.22
          },
          {
            "name": "X-Rest. (haze)",
            "p": 0.20
          },
          {
            "name": "OSEDiff",
            "p": 0.16
          }
        ]
      },
      {
        "caption": "After dehazing",
        "alt": "Golden retriever after DehazeFormer dehazing",
        "psnr": "22.85 dB · MUSIQ 54.7",
        "img": "assets/img/t0_per_s2.jpg",
        "headline": "Enhance detail with OSEDiff",
        "explain": "Instead of stopping like Fidelity mode, Perceptual mode assigns 54% combined mass to generative enhancers (OSEDiff + PiSA-SR).",
        "bars": [
          {
            "name": "OSEDiff",
            "p": 0.28
          },
          {
            "name": "PiSA-SR",
            "p": 0.25
          },
          {
            "name": "STOP",
            "p": 0.12
          }
        ]
      },
      {
        "caption": "After OSEDiff",
        "alt": "Golden retriever after OSEDiff perceptual enhancement",
        "psnr": "22.08 dB · MUSIQ 74.8",
        "img": "assets/img/t0_per_s3.jpg",
        "headline": "Stop decisively after three edits",
        "explain": "OSEDiff lifts MUSIQ from 54.67 to 74.75 (+20.93 over Fidelity), CLIP-IQA to 0.561, and MANIQA to 0.430. STOP dominates at 62%.",
        "bars": [
          {
            "name": "STOP",
            "p": 0.62
          },
          {
            "name": "Restormer (mot.)",
            "p": 0.04
          },
          {
            "name": "X-Rest. (mot.)",
            "p": 0.03
          }
        ]
      }
    ],
    "ref": "assets/img/t0_gt.jpg"
  },
  "mountain": {
    "goal": "Fidelity goal",
    "gain": "+10.32 dB",
    "steps": [
      {
        "caption": "Input",
        "alt": "A noisy mountain scene in low light",
        "psnr": "14.70 dB",
        "img": "assets/img/t1_s0.jpg",
        "headline": "Denoise with X-Restormer",
        "explain": "The model chooses to suppress noise before increasing brightness.",
        "bars": [
          {
            "name": "X-Rest. (den.)",
            "p": 0.32
          },
          {
            "name": "RIDCP",
            "p": 0.24
          },
          {
            "name": "SwinIR (s=15)",
            "p": 0.07
          }
        ]
      },
      {
        "caption": "After denoising",
        "alt": "A noisy mountain scene in low light, after denoising",
        "psnr": "16.58 dB",
        "img": "assets/img/t1_s1.jpg",
        "headline": "Brighten with gamma correction",
        "explain": "Gamma correction and a constant brightness shift are now the two leading actions.",
        "bars": [
          {
            "name": "Gamma",
            "p": 0.23
          },
          {
            "name": "Shift (+40)",
            "p": 0.22
          },
          {
            "name": "STOP",
            "p": 0.1
          }
        ]
      },
      {
        "caption": "After brightening",
        "alt": "A noisy mountain scene in low light, after brightening",
        "psnr": "25.02 dB",
        "img": "assets/img/t1_s2.jpg",
        "headline": "Stop after two edits",
        "explain": "After gamma correction, PSNR reaches 25.02 dB. STOP has the highest probability.",
        "bars": [
          {
            "name": "STOP",
            "p": 0.23
          },
          {
            "name": "FBCNN",
            "p": 0.06
          },
          {
            "name": "X-Rest. (mot.)",
            "p": 0.06
          }
        ]
      }
    ],
    "ref": "assets/img/t1_gt.jpg"
  }
};
let activeTrace = 'dog';
let activeStep = 0;
const get = id => document.getElementById(id);
const stepper = get('traceStepper');
function renderTrace() {
  const trace = TRACES[activeTrace];
  const n = trace.steps.length;
  if (activeStep >= n) activeStep = n - 1;
  const chosen = trace.steps[activeStep];
  const goalEl = get('traceGoalLabel');
  if (goalEl) goalEl.textContent = trace.goal || 'Fidelity goal';
  get('traceGain').textContent = trace.gain;
  get('referenceLink').href = trace.ref;
  stepper.classList.toggle('steps-4', n === 4);
  stepper.innerHTML = trace.steps.map((step, index) => `
    <button class="frame" data-step="${index}" aria-pressed="${index === activeStep}" aria-controls="traceDetails">
      <img src="${step.img}" width="480" height="360" alt="${step.alt}" />
      <span class="step-caption"><b>${step.caption}</b><span class="psnr">${step.psnr}</span></span>
    </button>`).join('');
  stepper.querySelectorAll('[data-step]').forEach((button, i) => {
    button.addEventListener('click', () => {
      activeStep = i;
      renderTrace();
    });
  });
  get('traceStepBadge').textContent = `Decision ${activeStep+1} of ${n}`;
  get('traceHeadline').textContent = chosen.headline;
  get('traceExplain').textContent = chosen.explain;
  get('traceProbBars').innerHTML = chosen.bars.map((bar, i) => `
    <div class="pbar-row ${i ? '' : bar.name === 'STOP' ? 'top stop-top' : 'top'}">
      <div class="pbar-label">${bar.name}</div>
      <div class="pbar-track"><div class="pbar-fill" style="width:${bar.p * 100}%"></div></div>
      <div class="pbar-val">${bar.p.toFixed(2)}</div>
    </div>`).join('');
}
for (const attr of ['trace', 'scene']) {
  const controls = document.querySelectorAll('[data-' + attr + ']');
  controls.forEach(button => {
    button.setAttribute('aria-pressed', button.classList.contains('active'));
    button.addEventListener('click', () => {
      controls.forEach(b => {
        b.classList.toggle('active', b === button);
        b.setAttribute('aria-pressed', b === button);
      });
      if (attr === 'trace') {
        activeTrace = button.dataset.trace;
        activeStep = 0;
        renderTrace();
      } else {
        activeScene = button.dataset.scene;
        renderCompare();
      }
    });
  });
}
// 2. Interactive Before/After Visual Comparison Slider (all 4 real MiO100 scenes)
const SCENES = {
  c0: {
    prefix: 'c0',
    title: 'Mountain (Group A: Noise + JPEG)',
    methods: {
      lq:  { name: 'Degraded Input', psnr: '25.47 dB', path: 'Input image', calls: '0 calls' },
      air: { name: 'AgenticIR', psnr: '17.51 dB', path: 'FBCNN -> X-Rest. -> bright.', calls: '8 calls' },
      '4ka': { name: '4KAgent', psnr: '17.49 dB', path: 'FBCNN -> Rest. -> DiffPlugin', calls: '17 calls' },
      fid: { name: 'RestoreJev (Fidelity)', psnr: '27.02 dB', path: 'X-Restormer', calls: '1 call' },
      bal: { name: 'RestoreJev (Balanced)', psnr: '27.02 dB', path: 'X-Restormer', calls: '1 call' },
      per: { name: 'RestoreJev (Perceptual)', psnr: '20.46 dB', path: 'PiSA-SR', calls: '1 call' },
      gt:  { name: 'Ground Truth', psnr: 'Reference', path: 'Clean GT', calls: '--' }
    }
  },
  c3: {
    prefix: 'c3',
    title: 'Dragon Scales (Group C: Rain + Noise + Low Res.)',
    methods: {
      lq:  { name: 'Degraded Input', psnr: '18.82 dB*', path: 'Bicubic-upscaled input', calls: '0 calls' },
      air: { name: 'AgenticIR', psnr: '18.55 dB', path: 'Rest. -> SwinIR -> DiffBIR', calls: '9 calls' },
      '4ka': { name: '4KAgent', psnr: '18.03 dB', path: 'X-Rest. -> MPR. -> OSEDiff', calls: '17 calls' },
      fid: { name: 'RestoreJev (Fidelity)', psnr: '21.44 dB', path: 'HAT-G. -> X-Rest. -> HAT-L', calls: '3 calls' },
      bal: { name: 'RestoreJev (Balanced)', psnr: '21.14 dB', path: 'HAT-G. -> X-Rest.', calls: '2 calls' },
      per: { name: 'RestoreJev (Perceptual)', psnr: '19.15 dB', path: 'PiSA-SR -> X-Rest.', calls: '2 calls' },
      gt:  { name: 'Ground Truth', psnr: 'Reference', path: 'Clean GT', calls: '--' }
    }
  },
  c1: {
    prefix: 'c1',
    title: 'Snowy River (Group B: Haze + Noise)',
    methods: {
      lq:  { name: 'Degraded Input', psnr: '15.14 dB', path: 'Input image', calls: '0 calls' },
      air: { name: 'AgenticIR', psnr: '21.43 dB', path: 'SwinIR -> X-Rest.', calls: '5 calls' },
      '4ka': { name: '4KAgent', psnr: '18.31 dB', path: 'MAXIM -> X-Rest.', calls: '12 calls' },
      fid: { name: 'RestoreJev (Fidelity)', psnr: '22.08 dB', path: 'X-Rest. (den.) -> DehazeF. -> Gamma', calls: '3 calls' },
      bal: { name: 'RestoreJev (Balanced)', psnr: '19.84 dB', path: 'RIDCP -> OSEDiff', calls: '2 calls' },
      per: { name: 'RestoreJev (Perceptual)', psnr: '18.33 dB', path: 'OSEDiff -> RIDCP', calls: '2 calls' },
      gt:  { name: 'Ground Truth', psnr: 'Reference', path: 'Clean GT', calls: '--' }
    }
  },
  c2: {
    prefix: 'c2',
    title: 'Workshop Label (Group C: Haze + Motion Blur + Low Res.)',
    methods: {
      lq:  { name: 'Degraded Input', psnr: '9.63 dB*', path: 'Bicubic-upscaled input', calls: '0 calls' },
      air: { name: 'AgenticIR', psnr: '17.72 dB', path: 'RIDCP -> SwinIR-GAN', calls: '12 calls' },
      '4ka': { name: '4KAgent', psnr: '17.24 dB', path: 'DehazeF. -> DiffBIR', calls: '10 calls' },
      fid: { name: 'RestoreJev (Fidelity)', psnr: '18.49 dB', path: 'DehazeF. -> X-Rest. (haze) -> Rest. (mot.)', calls: '3 calls' },
      bal: { name: 'RestoreJev (Balanced)', psnr: '16.56 dB', path: 'DehazeF. -> OSEDiff', calls: '2 calls' },
      per: { name: 'RestoreJev (Perceptual)', psnr: '17.31 dB', path: 'X-Rest. (haze) -> OSEDiff', calls: '2 calls' },
      gt:  { name: 'Ground Truth', psnr: 'Reference', path: 'Clean GT', calls: '--' }
    }
  }
};

let activeScene = 'c1';
let activeLeft = 'bal';
let activeRight = 'per';
let activeView = 'crop';

function syncChips() {
  document.querySelectorAll('#leftChips .chip').forEach(b => {
    const on = b.dataset.left === activeLeft;
    b.classList.toggle('active', on);
    b.setAttribute('aria-pressed', String(on));
  });
  document.querySelectorAll('#rightChips .chip').forEach(b => {
    const on = b.dataset.right === activeRight;
    b.classList.toggle('active', on);
    b.setAttribute('aria-pressed', String(on));
  });
  document.querySelectorAll('#viewToggle .vbtn').forEach(b => {
    const on = b.dataset.view === activeView;
    b.classList.toggle('active', on);
    b.setAttribute('aria-pressed', String(on));
  });
}

function renderCompare() {
  const sc = SCENES[activeScene];
  const lm = sc.methods[activeLeft];
  const rm = sc.methods[activeRight];
  const suffix = activeView === 'crop' ? 'crop' : 'full';
  const stage = get('sliderStage');

  get('imgLeft').src = `assets/img/${sc.prefix}_${activeLeft}_${suffix}.jpg`;
  get('imgRight').src = `assets/img/${sc.prefix}_${activeRight}_${suffix}.jpg`;
  get('contextImg').src = `assets/img/${sc.prefix}_${activeRight}_full.jpg`;
  get('contextImg').alt = `${sc.title} — ${rm.name}, full scene with marked region`;
  get('sceneDescription').textContent = sc.title;
  get('stageCaption').textContent = activeView === 'crop' ? 'Enlarged red-box detail' : 'Full image comparison';
  get('imgLeft').alt = sc.title + ' — ' + lm.name;
  get('imgRight').alt = sc.title + ' — ' + rm.name;
  stage.classList.toggle('view-full', activeView === 'full');
  stage.classList.toggle('ratio-c0', activeScene === 'c0');
  const shortName = m => m.name.replace('RestoreJev (','').replace(')','').replace('Degraded Input','Input');
  get('tagLeft').textContent = `${shortName(lm)} · ${lm.psnr}`;
  get('tagRight').textContent = `${shortName(rm)} · ${rm.psnr}`;
  get('compareMeta').innerHTML = [
    [lm, 'meta-left'],
    [rm, 'meta-right']
  ].map(([m, cls]) => `
    <div class="meta-pill ${cls}">
      <strong>${m.name}</strong>
      <span class="meta-stat">${m.psnr}${m.calls === '--' ? '' : ' · ' + m.calls}</span>
      <code>${m.path.replaceAll('->','→')}</code>
    </div>`).join('');
  syncChips();
  setSplit(stage);
}

document.querySelectorAll('#leftChips .chip').forEach(btn => {
  btn.addEventListener('click', () => {
    activeLeft = btn.dataset.left;
    renderCompare();
  });
});
document.querySelectorAll('#rightChips .chip').forEach(btn => {
  btn.addEventListener('click', () => {
    activeRight = btn.dataset.right;
    renderCompare();
  });
});
document.querySelectorAll('#viewToggle .vbtn').forEach(btn => {
  btn.addEventListener('click', () => {
    activeView = btn.dataset.view;
    renderCompare();
  });
});

function setSplit(stage) {
  const range = stage.querySelector('.slider-range');
  const value = Number(range.value);
  stage.querySelector('.slider-overlay').style.clipPath = `inset(0 ${100-value}% 0 0)`;
  stage.querySelector('.slider-handle').style.left = `${value}%`;
  const left = stage.querySelector('.stage-tag-left, .g-badge-left');
  const right = stage.querySelector('.stage-tag-right, .g-badge-right');
  if (left) left.hidden = value < 22;
  if (right) right.hidden = value > 78;
  range.setAttribute('aria-valuetext', `${value}% ${left?.textContent ?? 'input'}, ${100-value}% ${right?.textContent ?? 'restored'}`);
}

document.querySelectorAll('.slider-stage').forEach(stage => {
  stage.querySelector('.slider-range').addEventListener('input', () => setSplit(stage));
  setSplit(stage);
});

// 3. Copy BibTeX
document.getElementById('copyBibBtn').addEventListener('click', async () => {
  const text = document.getElementById('bibtexCode').textContent;
  try {
    await navigator.clipboard.writeText(text);
    const btn = document.getElementById('copyBibBtn');
    btn.textContent = 'Copied!';
    setTimeout(() => { btn.textContent = 'Copy BibTeX'; }, 1800);
  } catch {
    const selection = window.getSelection();
    selection.selectAllChildren(get('bibtexCode'));
    get('copyBibBtn').textContent = 'Selected · press Ctrl/Cmd+C';
    setTimeout(() => { get('copyBibBtn').textContent = 'Copy BibTeX'; }, 3000);
  }
});

// Framework 2-tab diagram switcher (System One Inference / Lookahead Training)
const FW_VIEWS = {
  infer: {
    src: 'assets/img/method.png',
    alt: 'System Two candidate-evaluation agents vs RestoreJev System One single-pass closed loop',
    caption: 'At each step, RestoreJev scores all 23 tools and STOP in one forward pass, runs only the selected tool, and repeats until STOP.',
    cue: '4.30',
    link: '▶ Watch walkthrough'
  },
  train: {
    src: 'assets/img/data_tree.png',
    alt: 'Offline lookahead value backup, group-first soft targets, and Jev training',
    caption: 'Offline trajectories pass each path’s net gain back to its first action, and group-first soft targets keep larger tool families from crowding out a better single tool.',
    cue: '30.10',
    link: '▶ Watch lookahead example'
  }
};
document.querySelectorAll('#fwTabs [data-fw]').forEach(btn => {
  btn.addEventListener('click', () => {
    const view = FW_VIEWS[btn.dataset.fw];
    if (!view) return;
    document.querySelectorAll('#fwTabs [data-fw]').forEach(b => {
      const on = b === btn;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', String(on));
    });
    const img = get('fwImg');
    img.src = view.src;
    img.alt = view.alt;
    get('fwCaption').textContent = view.caption;
    const link = get('fwVideoLink');
    link.href = `assets/video/RestoreJev-film-1080p.mp4#t=${view.cue}`;
    link.dataset.film = view.cue;
    link.textContent = view.link;
  });
});

// Initial renders
renderTrace();
const startScene = new URLSearchParams(location.search).get('scene');
const initialTab = [...document.querySelectorAll('[data-scene]')].find(tab => tab.dataset.scene === startScene);
if (initialTab) {
  activeRight = 'gt';
  initialTab.click();
} else {
  renderCompare();
}

// One-page navigation.
const menu = get('sectionNav');
const toggle = get('navToggle');
function closeSections() {
  toggle.setAttribute('aria-expanded', 'false');
  menu.classList.remove('open');
}
toggle.addEventListener('click', () => {
  toggle.setAttribute('aria-expanded', String(menu.classList.toggle('open')));
});
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeSections(); });
document.addEventListener('click', e => { if (!toggle.contains(e.target)) closeSections(); });
const anchors = [...menu.querySelectorAll('a')];
function currentSection() {
  const bottom = window.innerHeight + scrollY >= document.documentElement.scrollHeight-2;
  const active = bottom ? anchors.at(-1) : anchors.filter(a => get(a.hash.slice(1)).getBoundingClientRect().top < 128).at(-1);
  anchors.forEach(a => {
    if (a === active) a.setAttribute('aria-current','location');
    else a.removeAttribute('aria-current');
  });
}
window.addEventListener('scroll', currentSection, {passive:true});
window.addEventListener('load', currentSection);
currentSection();

// Offline video player. Embedded MP4 subtitles are inconsistently supported
// across browsers on file: URLs, so render the timed text below the photo.
(() => {
  const dialog = get('filmDialog');
  if (typeof dialog.showModal !== 'function') return;
  const player = get('film');
  const chapters = Array.from(dialog.querySelectorAll('[data-cue]'));
  const cc = get('filmCC');
  const line = get('filmCaption');
  const subtitles = [[0,1680,"同一张照片里，雨丝和雾同时出现。"],
    [1710,4270,"应该先去雨，还是先去雾？"],
    [4340,7130,"RestoreJev 根据当前图像和目标直接决策，省去文本规划和工具试跑。"],
    [7150,10720,"每一步，只需一次前向计算，就能从 23 个工具和停止选项中选择。"],
    [10760,12440,"保真目标下，排名前三的工具都能去雨。"],
    [12470,14980,"先用 MPRNet 去雨。"],
    [15000,17270,"再根据去雨后的图像，选择 DehazeFormer 去雾。"],
    [17300,19290,"两步后选择停止，PSNR 提升 8.40 dB，SSIM 达 0.942。"],
    [19370,22150,"同一张小狗照片切换为感知目标，模型先改用 Restormer 去雨、DehazeFormer 去雾。"],
    [22180,26150,"两步后模型没有停止，而是继续调用 OSEDiff 恢复毛发与质感，随后停止。"],
    [26180,30020,"相比保真模式，MUSIQ 从 53.82 跃升至 74.75，CLIP-IQA 与 MANIQA 同步大幅提升。"],
    [30100,32210,"再看这张低光雨景，怎样判断先做哪一步？"],
    [32240,34360,"第一步去雨得分更高。继续修复，还会领先吗？"],
    [34400,36390,"第二步补上另一项操作，两条路径都达到 2.23 分。"],
    [36420,38660,"继续探索，先提亮的路径得分更高，但多用了一步。"],
    [38710,40760,"扣除每步代价后，先提亮的净收益仍然更高。"],
    [40790,42940,"训练时，把每条路径的净收益传回第一步的工具。"],
    [43000,46940,"离线搜索中，保真目标下的最佳序列先去雾，再去除散焦模糊。"],
    [47000,51520,"感知目标下，先去除散焦模糊，再去雾，最后用超分辨率恢复细节。"],
    [51610,54430,"单张 H200 预加载模型，均衡模式平均每张用时 2.06 秒。"],
    [54440,57980,"在这 48 张图像上，速度约为 AgenticIR 的 15 倍、4KAgent 的 60 倍。"],
    [58100,62250,"RestoreJev 通过 System One 决策，按目标逐步完成图像修复。"]];
  let current = -1;
  function sync() {
    const ms = Math.round(player.currentTime*1000);
    const index = chapters.filter(b => Number(b.dataset.cue)*1000 <= ms).length-1;
    if (current !== index) {
      chapters.forEach((b,i) => i === index ? b.setAttribute('aria-current','true') : b.removeAttribute('aria-current'));
      current=index;
    }
    if (!line.hidden) line.textContent = subtitles.find(([a,b])=>a<=ms && ms<b)?.[2] || '';
  }
  function showAt(seconds,play=true) {
    if (!dialog.open) dialog.showModal();
    if (!play && player.readyState === 0) {
      player.preload = 'metadata';
      player.load();
    }
    player.currentTime=Number(seconds);
    if (play) player.play().catch(()=>{ /* Native controls remain available. */ });
    sync();
  }
  document.querySelectorAll('[data-film]').forEach(a=>a.addEventListener('click', event=>{
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    showAt(a.dataset.film);
  }));
  chapters.forEach(b=>b.addEventListener('click',()=>showAt(b.dataset.cue)));
  player.addEventListener('timeupdate',sync);
  player.addEventListener('seeked',sync);
  player.addEventListener('loadedmetadata',()=>{
    for (const track of player.textTracks) track.mode='disabled';
    sync();
  });
  cc.addEventListener('click',()=>{
    line.hidden=!line.hidden;
    cc.setAttribute('aria-pressed',String(!line.hidden));
    sync();
  });
  get('closeFilm').addEventListener('click',()=>dialog.close());
  dialog.addEventListener('close',()=>{
    player.pause();
    if (location.hash === '#video') history.replaceState(null, '', location.pathname + location.search);
  });
  dialog.addEventListener('click',event=>{
    if (event.target!==dialog) return;
    const r=dialog.getBoundingClientRect();
    if (event.clientX<r.left || event.clientX>r.right || event.clientY<r.top || event.clientY>r.bottom) dialog.close();
  });
  function openVideoLink() {
    if (location.hash === '#video') showAt(0, false);
  }
  window.addEventListener('hashchange', openVideoLink);
  openVideoLink();
})();
