// Settings window, light and dark mode, and the sections that fold.
// Runs inside gr.HTML, which provides element, props, watch and server.
const root = element.querySelector('.themes');
const byId = id => document.getElementById(id);
const calm = matchMedia('(prefers-reduced-motion: reduce)'), system = matchMedia('(prefers-color-scheme: dark)');
const ease = 'cubic-bezier(.22, 1, .36, 1)';
let look = {theme: '', mode: 'auto', open: []}, themes = [], shown = '', asked = 0, saving = 0, ready = false;

const isDark = () => look.mode === 'auto' ? system.matches : look.mode === 'dark';
function save() {
  clearTimeout(saving);
  saving = setTimeout(() => server.save_look(look).catch(() => {}), 400);
}

// --- Colours. The whole page fades from one state to the next, where the browser can do it.
const sheet = document.createElement('style');
sheet.id = 'anima-theme';
const motion = document.createElement('style');
motion.textContent = '::view-transition-old(root),::view-transition-new(root){animation-duration:.32s;animation-timing-function:ease}';
document.getElementById('anima-theme')?.remove();
document.head.append(motion, sheet);

function paint() {
  const dark = isDark();
  for (const node of [document.documentElement, document.body]) if (node.classList.contains('dark') !== dark) node.classList.toggle('dark', dark);
  const button = byId('mode-button');
  if (button) {
    button.dataset.mode = dark ? 'dark' : 'light';
    button.setAttribute('aria-label', dark ? 'Cambiar a modo claro' : 'Cambiar a modo oscuro');
    button.title = button.getAttribute('aria-label');
  }
  for (const item of root.querySelectorAll('[data-theme]')) item.setAttribute('aria-pressed', item.dataset.theme === look.theme);
}
function fade(change) {
  if (ready && document.startViewTransition && !calm.matches && !document.hidden) document.startViewTransition(change);
  else change();
}
async function wear(name) {
  if (name === shown) return paint();
  const turn = ++asked;
  let css;
  try { css = await server.theme_css(name); } catch { css = ''; }
  if (turn !== asked) return;  // Another theme was chosen meanwhile.
  if (!css) { look.theme = shown; return paint(); }
  fade(() => { sheet.textContent = css; shown = name; paint(); });
}
system.addEventListener('change', () => fade(paint));
// Gradio also follows the system: the choice made here wins.
new MutationObserver(() => { if (ready && document.body.classList.contains('dark') !== isDark()) paint(); })
  .observe(document.body, {attributes: true, attributeFilter: ['class']});

function sample(colors) {
  const box = document.createElement('span');
  box.className = 'theme-sample';
  box.style.background = colors[0];
  for (const color of colors.slice(1)) {
    const dot = document.createElement('i');
    dot.style.background = color;
    box.append(dot);
  }
  return box;
}
function drawThemes() {
  const groups = [['Anima Studio', themes.filter(t => t.own)], ['Gradio', themes.filter(t => !t.own)]];
  root.replaceChildren(...groups.map(([title, list]) => {
    const group = document.createElement('div'), name = document.createElement('p'), grid = document.createElement('div');
    group.setAttribute('role', 'group');
    group.setAttribute('aria-label', 'Temas de ' + title);
    name.className = 'theme-group';
    name.textContent = title;
    grid.className = 'theme-grid';
    for (const theme of list) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'theme';
      button.dataset.theme = theme.id;
      const samples = document.createElement('span');
      samples.className = 'theme-samples';
      samples.append(sample(theme.light), sample(theme.dark));
      button.append(samples, theme.name);
      button.addEventListener('click', () => { look.theme = theme.id; paint(); wear(theme.id); save(); });
      grid.append(button);
    }
    group.append(name, grid);
    return group;
  }));
}

// --- Windows over a dimmed page: settings and training configuration
const WINDOWS = {settings: 'Configuración', recipes: 'Configuración de entrenamiento'};
const panel = () => document.querySelector('#settings.open, #recipes.open');
const veil = document.createElement('div');
veil.className = 'settings-veil';
function openPanel(name) {
  if (!veil.isConnected) byId('settings').before(veil);
  byId(name).classList.add('open');
  veil.classList.add('open');
  byId(name + '-button').setAttribute('aria-expanded', true);
  document.documentElement.style.overflow = 'hidden';
  byId(name + '-close')?.focus({preventScroll: true});
}
function closePanel() {
  const now = panel();
  if (!now) return;
  now.classList.remove('open');
  veil.classList.remove('open');
  document.documentElement.style.overflow = '';
  byId(now.id + '-button').setAttribute('aria-expanded', false);
  byId(now.id + '-button').focus({preventScroll: true});
}
function keepInside(event) {  // Tab goes round the window while it is open.
  const stops = [...panel().querySelectorAll('button, input, textarea, a[href], [tabindex="0"]')].filter(e => !e.disabled && e.checkVisibility());
  const first = stops[0], last = stops.at(-1), now = document.activeElement;
  const target = !panel().contains(now) ? first : event.shiftKey && now === first ? last : !event.shiftKey && now === last ? first : null;
  if (target) { event.preventDefault(); target.focus(); }
}

// --- Sections that fold
function fold(name, open, animate = true) {
  const body = byId(name + '-body'), button = document.querySelector(`#${name} .fold`);
  if (!body || !button || body.classList.contains('open') === open) return;
  button.setAttribute('aria-expanded', open);
  const from = body.getBoundingClientRect().height;
  for (const running of body.getAnimations()) running.cancel();
  body.classList.add('open');
  const full = body.getBoundingClientRect().height, start = open ? Math.min(from, full) : from;
  body.dataset.wanted = open;
  if (!open) body.inert = true;
  const settle = () => {
    if (body.dataset.wanted !== String(open)) return;
    body.classList.toggle('open', open);
    body.inert = !open;
  };
  if (!animate || calm.matches) return settle();
  const run = body.animate(
    [{height: start + 'px', opacity: open ? 0 : 1, overflow: 'hidden'}, {height: (open ? full : 0) + 'px', opacity: open ? 1 : 0, overflow: 'hidden'}],
    {duration: open ? 380 : 260, easing: ease});
  run.onfinish = settle;
}
function restore(tries = 0) {  // This window is drawn before the sections, so they may not exist yet.
  if (document.querySelectorAll('.fold, .fold-body').length < 4 && tries < 200) return setTimeout(restore, 50, tries + 1);
  for (const name of ['picker', 'advanced']) fold(name, look.open.includes(name), false);
}
function setFold(name, open, animate) {
  fold(name, open, animate);
  look.open = ['picker', 'advanced'].filter(id => id === name ? open : look.open.includes(id));
  save();
}

document.addEventListener('click', event => {
  const target = event.target;
  if (!(target instanceof Element)) return;
  if (target.closest('#mode-button')) {
    look.mode = isDark() ? 'light' : 'dark';
    fade(paint);
    return save();
  }
  const opener = target.closest('#settings-button, #recipes-button');
  if (opener) return openPanel(opener.id.replace('-button', ''));
  if (target.closest('#settings-close, #recipes-close') || target === veil) return closePanel();
  const header = target.closest('#picker .fold, #advanced .fold');
  if (header) setFold(header.closest('#picker') ? 'picker' : 'advanced', header.getAttribute('aria-expanded') !== 'true');
  const link = target.closest('.jump a')?.getAttribute('href');
  if (link === '#picker' || link === '#advanced') setFold(link.slice(1), true, false);
});
document.addEventListener('keydown', event => {
  if (!panel()) return;
  if (event.key === 'Escape') return closePanel();
  if (event.key === 'Tab') keepInside(event);
});

function update() {
  const value = props.value;
  if (!value?.look) return;
  themes = value.themes;
  shown ||= value.served;
  look = {...value.look, open: [...value.look.open]};
  drawThemes();
  for (const [name, label] of Object.entries(WINDOWS)) {
    byId(name)?.setAttribute('role', 'dialog');
    byId(name)?.setAttribute('aria-modal', 'true');
    byId(name)?.setAttribute('aria-label', label);
  }
  restore();
  paint();
  wear(look.theme);
  setTimeout(() => { ready = true; }, 300);
}
watch('value', update);
update();
