// Gallery of the dataset: choose which images are trained and see them enlarged.
// Runs inside gr.HTML, which provides element, props, trigger, watch and server.
const root = element.querySelector('.gallery');
const make = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  if (tag === 'button') node.type = 'button';
  return node;
};
const idOf = item => JSON.stringify([item.folder, item.name]);
const labelOf = item => (item.folder === '.' ? '' : item.folder + '/') + item.name;

let project = '', items = [], filter = 'todas';
const wanted = new Map();   // Changes shown at once and not confirmed by the server yet.
let sent = new Set(), sentValues = new Map(), timer = 0;
const tiles = new Map(), thumbs = new Map();
const included = item => wanted.get(idOf(item)) ?? item.included;

// --- Fixed parts
const bar = make('div', 'gallery-bar');
const count = make('p', 'gallery-count');
count.setAttribute('aria-live', 'polite');
const filters = make('div', 'gallery-filters');
filters.setAttribute('role', 'group');
filters.setAttribute('aria-label', 'Mostrar');
for (const [key, text] of [['todas', 'Todas'], ['incluidas', 'Incluidas'], ['excluidas', 'Excluidas']]) {
  const button = make('button', '', text);
  button.dataset.key = key;
  button.addEventListener('click', () => { filter = key; draw(); });
  filters.append(button);
}
const all = make('button', 'gallery-action', 'Incluir todas'), none = make('button', 'gallery-action', 'Excluir todas');
all.addEventListener('click', () => setMany(items, true));
none.addEventListener('click', () => setMany(items, false));
bar.append(count, filters, all, none);
const grid = make('div', 'gallery-grid');
const empty = make('p', 'gallery-empty');
root.replaceChildren(bar, grid, empty);

// --- Thumbnails, asked for in small groups as they come into view
const queue = new Set();
let running = 0;
const observer = new IntersectionObserver(entries => {
  for (const entry of entries) {
    if (!entry.isIntersecting) continue;
    observer.unobserve(entry.target);
    queue.add(entry.target.dataset.id);
  }
  setTimeout(load, 40);
}, {root: grid, rootMargin: '400px'});

async function load() {
  while (running < 2 && queue.size) {
    const group = [...queue].slice(0, 12), from = project;
    group.forEach(id => queue.delete(id));
    running++;
    server.pictures({project: from, pairs: group.map(id => JSON.parse(id))}).catch(() => []).then(images => {
      running--;
      if (from === project) group.forEach((id, i) => {
        if (images[i]) thumbs.set(id, images[i]);
        show(id, images[i]);
      });
      load();
    });
  }
}

function show(id, source) {
  const tile = tiles.get(id);
  if (!tile) return;
  tile.view.classList.toggle('missing', !source);
  if (source) tile.image.src = source;
}

function tileFor(item) {
  const id = idOf(item);
  let tile = tiles.get(id);
  if (!tile) {
    const node = make('div', 'gallery-tile'), view = make('button', 'gallery-view'), image = make('img');
    node.dataset.id = id;
    image.alt = '';
    view.setAttribute('aria-label', 'Ampliar ' + labelOf(item));
    view.addEventListener('click', () => enlarge(id));
    view.append(image);
    const label = make('label'), box = make('input'), state = make('span', 'gallery-state');
    box.type = 'checkbox';
    box.setAttribute('aria-label', 'Incluir ' + labelOf(item));
    box.addEventListener('change', () => setMany([find(id)], box.checked));
    label.append(box, state);
    const name = make('span', 'gallery-name', labelOf(item));
    name.title = labelOf(item);
    node.append(view, label, name);
    tile = {node, view, image, box, state};
    tiles.set(id, tile);
    observer.observe(node);
  }
  paint(item, tile);
  return tile.node;
}

function paint(item, tile = tiles.get(idOf(item))) {
  if (!tile) return;
  const inside = included(item);
  tile.node.classList.toggle('out', !inside);
  tile.box.checked = inside;
  tile.state.textContent = !inside ? 'Excluida' : item.caption ? 'Incluida' : 'Incluida, sin caption';
}

const find = id => items.find(item => idOf(item) === id);
const visible = () => items.filter(item => filter === 'todas' || included(item) === (filter === 'incluidas'));

function numbers() {
  const n = items.filter(included).length;
  count.replaceChildren(make('b', '', String(n)), ` de ${items.length} imágenes entran al entrenamiento`);
  const note = document.getElementById('picker-note');
  if (note) note.textContent = items.length ? `${n} de ${items.length} incluidas` : 'Elija qué imágenes se entrenan';
  const totals = {todas: items.length, incluidas: n, excluidas: items.length - n};
  for (const button of filters.children) {
    button.setAttribute('aria-pressed', button.dataset.key === filter);
    button.textContent = {todas: 'Todas', incluidas: 'Incluidas', excluidas: 'Excluidas'}[button.dataset.key] + ` (${totals[button.dataset.key]})`;
  }
  all.disabled = n === items.length;
  none.disabled = !n;
}

function draw() {
  const list = visible(), top = grid.scrollTop, focused = document.activeElement;
  bar.hidden = !items.length;
  numbers();
  grid.replaceChildren(...list.map(tileFor));
  grid.hidden = !list.length;
  grid.scrollTop = top;
  if (grid.contains(focused)) focused.focus({preventScroll: true});
  empty.hidden = !!list.length;
  empty.textContent = !project ? 'Abra un proyecto para ver sus imágenes.'
    : !items.length ? 'Este proyecto no tiene imágenes. Impórtelas en la columna Dataset.'
    : filter === 'incluidas' ? 'No hay ninguna imagen incluida. Sin ellas no se puede entrenar.' : 'No hay imágenes excluidas.';
}

// --- Choosing. Quick consecutive clicks travel together.
function setMany(list, value) {
  for (const item of list) {
    wanted.set(idOf(item), value);
    paint(item);
  }
  numbers();
  refreshDialog();
  clearTimeout(timer);
  timer = setTimeout(send, 500);
}

function send() {
  const changed = items.filter(item => !sent.has(idOf(item)) && wanted.has(idOf(item)) && wanted.get(idOf(item)) !== item.included);
  if (sent.size) {  // One request at a time: the next one leaves when the server answers.
    timer = setTimeout(send, 300);
    return;
  }
  if (!changed.length) {
    wanted.clear();
    return;
  }
  sent = new Set(changed.map(idOf));
  const pairs = value => changed.filter(item => wanted.get(idOf(item)) === value).map(item => [item.folder, item.name]);
  sentValues = new Map(changed.map(item => [idOf(item), wanted.get(idOf(item))]));
  trigger('choose', {include: pairs(true), exclude: pairs(false)});
}

// --- Enlarged view
const dialog = make('dialog', 'gallery-dialog');
const figure = make('div', 'gallery-stage'), big = make('img'), wait = make('p', 'gallery-wait', 'Cargando…');
const side = make('div', 'gallery-side'), title = make('h2'), text = make('p', 'gallery-caption');
const choice = make('label', 'gallery-choice'), box = make('input');
box.type = 'checkbox';
choice.append(box, 'Incluir en el entrenamiento');
const steps = make('div', 'gallery-steps'), previous = make('button', 'gallery-action', 'Anterior'), next = make('button', 'gallery-action', 'Siguiente');
const close = make('button', 'gallery-action', 'Cerrar');
steps.append(previous, next, close);
figure.append(big, wait);
side.append(title, choice, text, steps);
dialog.append(figure, side);
dialog.setAttribute('aria-label', 'Imagen ampliada');
document.querySelectorAll('.gallery-dialog').forEach(old => old.remove());
(element.closest('.contain') ?? document.body).append(dialog);  // Gradio limits the style sheet to its container.
let current = '', order = [];

async function enlarge(id) {
  if (!dialog.open) {
    order = visible().map(idOf);  // Excluding an image does not change the sequence while the view is open.
    dialog.showModal();
  }
  current = id;
  const item = find(id);
  title.textContent = labelOf(item);
  big.alt = labelOf(item);
  big.src = thumbs.get(id) || '';
  big.hidden = !thumbs.has(id);
  wait.hidden = false;
  wait.textContent = 'Cargando…';
  text.textContent = '';
  refreshDialog();
  try {
    const answer = await server.enlarge({project, pair: JSON.parse(id), extension: props.value.extension});
    if (current !== id) return;
    big.src = answer.image;
    big.hidden = false;
    wait.hidden = true;
    text.textContent = answer.caption || 'Sin caption.';
  } catch {
    if (current === id) wait.textContent = 'No se pudo abrir la imagen.';
  }
}

function refreshDialog() {
  const item = find(current);
  if (!item) return;
  box.checked = included(item);
  previous.disabled = order.indexOf(current) <= 0;
  next.disabled = order.indexOf(current) >= order.length - 1;
}
const step = by => { const id = order[order.indexOf(current) + by]; if (id && find(id)) enlarge(id); };
box.addEventListener('change', () => setMany([find(current)], box.checked));
previous.addEventListener('click', () => step(-1));
next.addEventListener('click', () => step(1));
close.addEventListener('click', () => dialog.close());
dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });
dialog.addEventListener('keydown', event => {
  if (event.key === 'ArrowLeft') step(-1);
  if (event.key === 'ArrowRight') step(1);
});
dialog.addEventListener('close', () => {
  big.removeAttribute('src');
  tiles.get(current)?.view.focus();
});

// --- New data from the server
function update() {
  const value = props.value || {project: '', items: []};
  if (value.project !== project) {
    tiles.clear(); thumbs.clear(); queue.clear(); wanted.clear();
    observer.disconnect();
    filter = 'todas';
    if (dialog.open) dialog.close();
  }
  project = value.project;
  items = value.items;
  // What was sent is settled now, whether the server accepted it or not. Later clicks are still waiting.
  for (const id of sent) if (wanted.get(id) === sentValues.get(id)) wanted.delete(id);
  sent = new Set();
  const known = new Set(items.map(idOf));
  for (const id of tiles.keys()) if (!known.has(id)) { tiles.delete(id); thumbs.delete(id); }
  draw();
  if (dialog.open) find(current) ? refreshDialog() : dialog.close();
}
watch('value', update);
update();
