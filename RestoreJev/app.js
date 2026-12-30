// Recorded MiO100 trajectories from the supplement. The reference is for display only.
const TRACES = {
  "dog": {
    "gain": "+8.40 dB",
    "steps": [
      {
        "caption": "Input",
        "alt": "Rain and haze on a golden retriever",
        "psnr": "13.39 dB",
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
            "p": 0.32
          },
          {
            "name": "X-Rest. (haze)",
            "p": 0.27
          },
          {
            "name": "X-Rest. (rain)",
            "p": 0.09
          }
        ]
      },
      {
        "caption": "After dehazing",
        "alt": "Rain and haze on a golden retriever, after dehazing",
        "psnr": "21.79 dB",
        "img": "assets/img/t0_s2.jpg",
        "headline": "Stop after two edits",
        "explain": "STOP is the most likely choice after two edits. PSNR has risen by 8.40 dB.",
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
  "mountain": {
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
const frames = [...document.querySelectorAll('[data-step]')];
function renderTrace() {
  const trace = TRACES[activeTrace];
  const chosen = trace.steps[activeStep];
  get('traceGain').textContent = trace.gain;
  get('referenceLink').href = trace.ref;
  frames.forEach((frame, index) => {
    const step = trace.steps[index];
    const img = frame.querySelector('img');
    if (img.getAttribute('src') !== step.img) img.src = step.img;
    img.alt = step.alt;
    frame.querySelector('b').textContent = step.caption;
    frame.querySelector('.psnr').textContent = step.psnr;
    frame.setAttribute('aria-pressed', index === activeStep);
  });
  get('traceStepBadge').textContent = `Decision ${activeStep+1} of ${frames.length}`;
  get('traceHeadline').textContent = chosen.headline;
  get('traceExplain').textContent = chosen.explain;
  get('traceProbBars').innerHTML = chosen.bars.map((bar, i) => `
    <div class="pbar-row ${i ? '' : bar.name === 'STOP' ? 'top stop-top' : 'top'}">
      <div class="pbar-label">${bar.name}</div>
      <div class="pbar-track"><div class="pbar-fill" style="width:${bar.p * 100}%"></div></div>
      <div class="pbar-val">${bar.p.toFixed(2)}</div>
    </div>`).join('');
}
frames.forEach((button, i) => button.addEventListener('click', () => {
  activeStep = i;
  renderTrace();
}));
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

function renderCompare() {
  const sc = SCENES[activeScene];
  const lKey = document.getElementById('leftSelect').value;
  const rKey = document.getElementById('rightSelect').value;
  const lm = sc.methods[lKey];
  const rm = sc.methods[rKey];

  document.getElementById('imgLeft').src = `assets/img/${sc.prefix}_${lKey}_full.jpg`;
  document.getElementById('imgRight').src = `assets/img/${sc.prefix}_${rKey}_full.jpg`;
  get('sceneDescription').textContent = sc.title;
  get('imgLeft').alt = sc.title + ' — ' + lm.name;
  get('imgRight').alt = sc.title + ' — ' + rm.name;
  get('sliderStage').style.aspectRatio = activeScene === 'c0' ? '420 / 327' : '420 / 262';
  const name = m => m.name.replace('RestoreJev (','').replace(')','').replace('Degraded Input','Input');
  get('tagLeft').textContent = name(lm);
  get('tagRight').textContent = name(rm);
  for (const [side, key, method] of [['Left', lKey, lm], ['Right', rKey, rm]]) {
    const detail = get('detail' + side);
    detail.src = `assets/img/${sc.prefix}_${key}_crop.jpg`;
    detail.alt = sc.title + ' — ' + method.name + ', enlarged detail';
    get('detail' + side + 'Name').textContent = name(method);
  }
  get('compareMeta').innerHTML = [lm,rm].map(m => `
    <div class="meta-pill">
      <strong>${m.name}</strong>
      <span>${m.psnr}${m.calls === '--' ? '' : ' · ' + m.calls}</span>
      <code>${m.path.replaceAll('->','→')}</code>
    </div>`).join('');
  setSplit(get('sliderStage'));
}

document.getElementById('leftSelect').addEventListener('change', renderCompare);
document.getElementById('rightSelect').addEventListener('change', renderCompare);

function setSplit(stage) {
  const range = stage.querySelector('.slider-range');
  const value = Number(range.value);
  stage.querySelector('.slider-overlay').style.clipPath = `inset(0 ${100-value}% 0 0)`;
  stage.querySelector('.slider-handle').style.left = `${value}%`;
  const left = stage.querySelector('.stage-tag-left');
  const right = stage.querySelector('.stage-tag-right');
  if (left) left.hidden = value < 25;
  if (right) right.hidden = value > 75;
  range.setAttribute('aria-valuetext', `${value}% ${left?.textContent ?? 'input'}, ${100-value}% ${right?.textContent ?? 'balanced'}`);
}

document.querySelectorAll('.slider-stage').forEach(stage => {
  stage.querySelector('.slider-range').addEventListener('input', () => setSplit(stage));
  setSplit(stage);
});
document.querySelectorAll('[data-compare]').forEach(link => {
  link.addEventListener('click', () => {
    get('leftSelect').value = 'lq';
    get('rightSelect').value = 'bal';
    get('sliderRange').value = '50';
    document.querySelector(`[data-scene="${link.dataset.compare}"]`).click();
  });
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

// Initial renders
renderTrace();
const startScene = new URLSearchParams(location.search).get('scene');
const initialTab = [...document.querySelectorAll('[data-scene]')].find(tab => tab.dataset.scene === startScene);
if (initialTab) {
  get('rightSelect').value = 'gt';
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
function revealDetails() {
  const target = get(location.hash.slice(1));
  if (target instanceof HTMLDetailsElement) target.open = true;
}
window.addEventListener('hashchange', revealDetails);
revealDetails();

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
    [10760,12440,"这次，排名前三的工具都能去雨。"],
    [12470,14980,"先用 MPRNet 去雨。"],
    [15000,17270,"再根据去雨后的图像，选择 DehazeFormer 去雾。"],
    [17300,19290,"此时，模型选择停止。"],
    [19360,21470,"再看这张低光雨景，怎样判断先做哪一步？"],
    [21500,23620,"第一步去雨得分更高。继续修复，还会领先吗？"],
    [23660,25650,"第二步补上另一项操作，两条路径都达到 2.23 分。"],
    [25680,27920,"继续探索，先提亮的路径得分更高，但多用了一步。"],
    [27970,30020,"扣除每步代价后，先提亮的净收益仍然更高。"],
    [30050,32200,"训练时，把每条路径的净收益传回第一步的工具。"],
    [32260,36200,"离线搜索中，保真目标下的最佳序列先去雾，再去除散焦模糊。"],
    [36260,40780,"感知目标下，先去除散焦模糊，再去雾，最后用超分辨率恢复细节。"],
    [40870,43690,"单张 H200 预加载模型，均衡模式平均每张用时 2.06 秒。"],
    [43700,47240,"在这 48 张图像上，速度约为采用替代规划器的 4KAgent 的 60 倍。"],
    [47360,51500,"RestoreJev 通过 System One 决策，逐步完成图像修复。"]];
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
