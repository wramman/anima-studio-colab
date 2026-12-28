// Window «Crear dataset»: choose a source, download, curate, reduce and store.
// Runs inside gr.HTML, which provides element, props, trigger, watch and server.
const root = element.querySelector('.maker');
const make = (tag, className, ...content) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (tag === 'button') node.type = 'button';
  node.append(...content.filter(part => part !== ''));
  return node;
};
const button = (text, act, main) => {
  const node = make('button', 'maker-button' + (main ? ' main' : ''), text);
  node.addEventListener('click', act);
  return node;
};
const megas = bytes => bytes < 1048576 ? Math.ceil(bytes / 1024) + ' KB' : (bytes / 1048576).toLocaleString('es', {maximumFractionDigits: bytes < 10485760 ? 1 : 0}) + ' MB';
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;
let serial = 0;
function field(label, input, help) {
  input.id = 'maker-' + ++serial;
  const name = make('label', 'maker-label', label), box = make('div', 'maker-field', name, input);
  name.htmlFor = input.id;
  if (help) {
    const note = make('p', '', help);
    note.id = input.id + '-help';
    input.setAttribute('aria-describedby', note.id);
    box.append(note);
  }
  return box;
}
function input(type, value = '', more = {}) {
  const node = make('input');
  Object.assign(node, {type, ...more, value});  // The value goes last: the limits of a slider would change it.
  return node;
}

// --- State
const catalog = props.value.catalog, STEPS = ['Fuente', 'Descargar', 'Curar', 'Reducir y guardar'];
let project = '', step = 0, own = false, source = 'danbooru', items = [], job = {active: false, message: ''}, polling = 0, turn = 0;
let chosen = new Set(), repeated = new Map(), reviewing = false, ran = false, compared = false, stored = false, message = '';
const thumbs = new Map();

async function call(action, more = {}) {
  const answer = await server.maker_call({action, project, own, ...more}).catch(() => ({error: 'Se perdió la conexión con Colab. Inténtelo otra vez.'}));
  if (answer.error) throw new Error(answer.error);
  return answer;
}
async function attempt(work) {  // Errors are shown at the foot of the window.
  say('');
  try { return await work(); } catch (error) { say(error.message); }
}

// --- Button in the column Dataset
const opener = make('button', 'maker-button main', 'Crear dataset'), hint = make('p', '', '');
opener.type = 'button';
opener.id = 'maker-open';
opener.setAttribute('aria-haspopup', 'dialog');
root.replaceChildren(make('h3', '', '¿No tiene imágenes?'), hint, opener);

// --- Window
const dialog = make('dialog', 'maker-dialog'), title = make('h2', '', 'Crear dataset');
title.id = 'maker-title';
title.tabIndex = -1;
const close = make('button', 'tool', '✕');
close.setAttribute('aria-label', 'Cerrar');
close.addEventListener('click', () => dialog.close());
const track = make('ol', 'maker-steps', ...STEPS.map((name, i) => make('li', '', `${i + 1}. ${name}`)));
const pages = STEPS.map(() => make('div', 'maker-page'));
const back = button('Atrás', () => go(step === 2 && own ? 0 : step - 1)), next = button('', () => forward(), true), status = make('p', 'maker-status');
status.setAttribute('role', 'status');
const say = text => { message = text; foot(); };
dialog.setAttribute('aria-labelledby', title.id);
dialog.append(make('div', 'maker-head', title, close), track, make('div', 'maker-body', ...pages), make('div', 'maker-foot', back, status, next));
document.querySelectorAll('.maker-dialog').forEach(old => old.remove());
(element.closest('.contain') ?? document.body).append(dialog);  // Gradio limits the style sheet to its container.

// --- Thumbnails, asked for in small groups as they come into view
const waiting = new Map();
let asking = false;
const observer = new IntersectionObserver(entries => {
  for (const {target, isIntersecting} of entries) if (isIntersecting) {
    observer.unobserve(target);
    waiting.set(target, target.dataset.id);
  }
  setTimeout(loadThumbs, 30);
}, {root: dialog, rootMargin: '300px'});
async function loadThumbs() {
  if (asking || !waiting.size) return;
  asking = true;
  const group = [...waiting].slice(0, 12), key = (own ? 'own:' : 'web:') + project + ':';
  group.forEach(([image]) => waiting.delete(image));
  const ids = [...new Set(group.map(([, id]) => id))];
  const answer = await call('pictures', {ids}).catch(() => ({pictures: []}));
  ids.forEach((id, i) => { if (answer.pictures[i]) thumbs.set(key + id, answer.pictures[i]); });
  for (const [image, id] of group) thumbs.has(key + id) ? image.src = thumbs.get(key + id) : image.parentElement.classList.add('missing');
  asking = false;
  loadThumbs();
}
function picture(id) {
  const image = make('img'), known = thumbs.get((own ? 'own:' : 'web:') + project + ':' + id);
  image.alt = '';
  image.dataset.id = id;
  if (known) image.src = known; else observer.observe(image);
  return image;
}

// --- 1. Source
const cards = make('div', 'maker-cards'), pending = make('div', 'maker-note');
const more = make('select'), query = input('text', '', {maxLength: 2000, autocomplete: 'off', spellcheck: false}), access = make('details', 'maker-access');
for (const site of catalog.more) more.append(new Option(site.name, site.id));
const moreField = field('Sitio', more), queryField = field('Etiquetas o enlace', query, ' ');
const cookies = input('file', '', {accept: '.txt,text/plain'});
let accountInputs = {};
const siteId = () => source === 'more' ? more.value : source;
const siteData = () => [...catalog.sources, ...catalog.more].find(site => site.id === siteId());
function card(id, name, note) {
  const node = make('button', 'maker-card', make('b', '', name), make('span', '', note));
  node.dataset.id = id;
  node.addEventListener('click', () => { source = id; drawSource(); foot(); });
  return node;
}
cards.append(...catalog.sources.map(site => card(site.id, site.name, site.note)), card('more', 'Más fuentes', 'Elija un sitio o pegue un enlace'),
  card('own', 'Mi dataset', 'Cure y reduzca las imágenes que ya están en el proyecto'));
cards.lastChild.classList.add('wide');
more.addEventListener('change', () => { drawSource(); foot(); });
query.addEventListener('keydown', event => { if (event.key === 'Enter') { event.preventDefault(); forward(); } });
query.addEventListener('input', () => message && say(''));
pages[0].append(pending, cards, moreField, queryField, access);

function drawSource() {
  for (const node of cards.children) node.setAttribute('aria-pressed', node.dataset.id === source);
  const mine = source === 'own', site = mine ? null : siteData();
  moreField.hidden = source !== 'more';
  queryField.hidden = access.hidden = mine;
  if (mine) return;
  query.placeholder = !site.search ? 'https://…' : /booru|konachan|yandere|e621/.test(site.id) ? 'landscape forest -text' : 'forest landscape';
  queryField.querySelector('p').textContent = !site.search ? 'Pegue la dirección de una galería, un perfil o una imagen.'
    : 'Separe las etiquetas con espacios' + (/booru|konachan|yandere|e621/.test(site.id) ? ' y ponga un guion delante de las que no quiere.' : '.') + ' También puede pegar un enlace del sitio.';
  const saved = accounts.includes(site.id);
  accountInputs = Object.fromEntries(site.fields.map(([key]) => [key, input(key === 'username' || key === 'user-id' ? 'text' : 'password', '', {autocomplete: 'off', spellcheck: false})]));
  const summary = make('summary', '', 'Datos de acceso ' + (site.id === 'pixiv' ? '' : '(solo si el sitio los pide)'));
  const note = {pixiv: 'El refresh token se obtiene en su computador con el comando «gallery-dl oauth:pixiv».',
    gelbooru: 'Ambos datos están en Gelbooru, en Options, API Access Credentials.',
    danbooru: 'La clave API se crea en su perfil de Danbooru. Sin cuenta solo se pueden combinar dos etiquetas.'}[site.id];
  cookies.value = '';
  access.replaceChildren(summary, make('div', 'maker-fields', ...site.fields.map(([key, name]) => field(name, accountInputs[key])),
    ...(site.id === 'pixiv' ? [] : [field('Archivo cookies.txt', cookies, 'Expórtelo desde el navegador donde inició sesión.')])),
    make('p', '', (note ? note + ' ' : '') + 'Se guardan solo en la memoria de esta sesión.' + (saved ? ' Ya hay datos guardados para este sitio.' : '')));
  access.open = site.id === 'pixiv' && !saved;
}
let accounts = [];

// --- 2. Download
const what = make('p', 'maker-what'), limit = input('number', '200', {min: 1, max: 2000}), smallest = input('number', '768', {min: 0, max: 8192});
const start = button('Descargar', () => job.active ? attempt(() => call('stop')) : download(), true);
const wipe = button('Borrar las descargadas', () => attempt(async () => {
  await call('discard');
  await refresh();
}));
const railText = make('div', 'maker-rail-text'), rail = make('div', 'rail', make('i')), gathered = make('div', 'maker-grid small'), none = make('p', 'maker-empty');
const sourceName = make('h3');
pages[1].append(make('div', 'maker-two', make('div', 'maker-cell', sourceName, what, field('Máximo de imágenes', limit),
  field('Lado mínimo (px)', smallest, 'Descarta las imágenes más pequeñas.'), start, wipe), make('div', 'maker-main', railText, rail, none, gathered)));

async function download() {
  await attempt(async () => {
    const account = Object.fromEntries(Object.entries(accountInputs).map(([key, node]) => [key, node.value]));
    const jar = cookies.files?.[0] ? await cookies.files[0].text() : '';
    ran = true;
    await call('download', {site: siteId(), query: query.value, limit: Number(limit.value), smallest: Number(smallest.value), account, cookies: jar});
    for (const node of Object.values(accountInputs)) node.value = '';
    cookies.value = '';
    await refresh();
  });
}
function drawDownload() {
  const working = job.active && job.kind === 'download';
  sourceName.textContent = siteData()?.name ?? '';
  what.textContent = query.value;
  start.textContent = working ? 'Detener descarga' : items.length ? 'Descargar más' : 'Descargar';
  start.classList.toggle('main', !working && !items.length);
  limit.disabled = smallest.disabled = working;
  wipe.hidden = working || !items.length;
  rail.hidden = railText.hidden = !working;
  railText.replaceChildren(make('span', '', job.stage || 'Descargando'), make('span', '', `${job.done} de ${job.total}`));
  rail.firstChild.style.width = 100 * job.done / Math.max(1, job.total) + '%';
  none.hidden = !!items.length;
  none.textContent = working ? 'Las imágenes aparecerán aquí a medida que lleguen.' : 'Todavía no hay imágenes. Ajuste el máximo y pulse «Descargar».';
  const there = new Map([...gathered.children].map(node => [node.dataset.id, node])), wanted = items.map(item => item.id);
  for (const [id, node] of there) if (!wanted.includes(id)) node.remove();
  for (const id of wanted) if (!there.has(id)) {
    const tile = make('div', 'maker-tile', picture(id));
    tile.dataset.id = id;
    gathered.append(tile);
  }
}

// --- 3. Curate
const grid = make('div', 'maker-grid'), threshold = input('range', '0.98', {min: .9, max: 1, step: .01}), level = make('output', '', '0.98');
const search = button('Buscar duplicados', () => attempt(async () => {
  if (job.active) return call('stop');
  await call('compare');
  ran = true;
  compared = 'waiting';
  await refresh();
})), found = make('div', 'maker-found'), review = make('button', 'maker-link', 'Revisar');
review.type = 'button';
review.addEventListener('click', () => { reviewing = !reviewing; drawCurate(); });
const allButton = button('Marcar todas', () => { chosen = new Set(items.map(item => item.id)); drawCurate(); });
const noneButton = button('Quitar todas', () => { chosen.clear(); drawCurate(); });
const levelField = field('Parecido mínimo', threshold, 'Más alto señala solo copias casi idénticas. Recomendado: 0.97 a 0.99.');
levelField.querySelector('label').append(level);
const zoom = make('button', 'maker-zoom'), zoomed = make('img'), curateNote = make('p', '');
zoom.type = 'button';
zoom.setAttribute('aria-label', 'Cerrar la imagen ampliada');
zoom.hidden = true;
zoom.append(zoomed);
zoom.addEventListener('click', () => shut());
dialog.append(zoom);
let origin = null;
const shut = () => { zoom.hidden = true; zoomed.removeAttribute('src'); origin?.focus(); };
pages[2].append(make('div', 'maker-two right', make('div', 'maker-main', grid), make('div', 'maker-cell', make('h3', '', 'Duplicados'), levelField, search, found,
  curateNote, make('div', 'maker-pair', allButton, noneButton))));
threshold.addEventListener('input', () => {
  level.textContent = Number(threshold.value).toFixed(2);
  clearTimeout(threshold.timer);
  if (compared === true) threshold.timer = setTimeout(() => attempt(group), 200);
});
async function group() {
  const mine = ++turn, {groups} = await call('groups', {threshold: Number(threshold.value)});
  if (mine !== turn) return;
  const before = repeated;
  repeated = new Map(groups.flatMap(([kept, ...others]) => others.map(id => [id, kept])));
  for (const id of before.keys()) if (!repeated.has(id)) chosen.add(id);  // They come back when they stop being duplicates.
  for (const id of repeated.keys()) if (!before.has(id)) chosen.delete(id);
  compared = true;
  drawCurate();
}
function tile(item) {
  const node = make('div', 'maker-tile'), toggle = make('button', 'maker-toggle', picture(item.id)), look = make('button', 'maker-look', '⤢');
  node.dataset.id = item.id;
  toggle.type = look.type = 'button';
  toggle.setAttribute('aria-label', 'Incluir ' + item.id);
  look.setAttribute('aria-label', 'Ampliar ' + item.id);
  look.title = 'Ampliar';
  toggle.addEventListener('click', () => { chosen.has(item.id) ? chosen.delete(item.id) : chosen.add(item.id); paint(node); foot(); });
  look.addEventListener('click', async () => {
    origin = look;
    zoomed.src = thumbs.get((own ? 'own:' : 'web:') + project + ':' + item.id) ?? '';
    zoomed.alt = item.id;
    zoom.hidden = false;
    zoom.focus();
    const answer = await call('enlarge', {ids: [item.id]}).catch(() => null);
    if (answer?.pictures[0] && !zoom.hidden && zoomed.alt === item.id) zoomed.src = answer.pictures[0];
  });
  node.append(toggle, look, make('span', 'maker-badge', 'Duplicada'), make('span', 'maker-size', `${item.width} × ${item.height}`));
  return node;
}
function paint(node) {
  const id = node.dataset.id, inside = chosen.has(id);
  node.classList.toggle('out', !inside);
  node.classList.toggle('repeated', repeated.has(id));
  node.querySelector('.maker-toggle').setAttribute('aria-pressed', inside);
}
const tiles = new Map();
function drawCurate() {
  const working = job.active && job.kind === 'compare';
  if (!repeated.size) reviewing = false;
  let list = items;
  if (reviewing) {  // Each kept image goes before its copies.
    const by = Map.groupBy ? Map.groupBy(repeated, ([, kept]) => kept) : [...repeated].reduce((all, row) => all.set(row[1], [...(all.get(row[1]) ?? []), row]), new Map());
    const order = [...by].flatMap(([kept, rows]) => [kept, ...rows.map(([id]) => id)]);
    list = order.map(id => items.find(item => item.id === id)).filter(Boolean);
  }
  for (const id of tiles.keys()) if (!items.some(item => item.id === id)) tiles.delete(id);
  for (const item of list) if (!tiles.has(item.id)) tiles.set(item.id, tile(item));
  const nodes = list.map(item => tiles.get(item.id));
  if (nodes.length !== grid.children.length || nodes.some((node, i) => grid.children[i] !== node)) grid.replaceChildren(...nodes);
  nodes.forEach(paint);
  search.textContent = working ? 'Detener' : compared === true ? 'Buscar otra vez' : 'Buscar duplicados';
  search.disabled = items.length < 2;
  found.replaceChildren(...(working ? [make('span', '', job.stage + (job.done ? ` · ${job.done} de ${job.total}` : '…'))]
    : compared === true ? [make('span', '', make('b', '', String(repeated.size)), repeated.size === 1 ? ' duplicada' : ' duplicadas'), ...(repeated.size ? [review] : [])] : []));
  review.textContent = reviewing ? 'Ver todas' : 'Revisar';
  curateNote.textContent = (own ? 'Las que quite pasarán a la carpeta «excluidas»: no se borran.' : 'Las que quite no se guardarán en el dataset.') + ' Pulse una imagen para cambiarla.';
  foot();
}

// --- 4. Reduce and store
const convert = input('checkbox', '', {checked: true}), shrink = input('checkbox', '', {checked: true}), quality = input('range', '95', {min: 60, max: 100, step: 1}), qualityText = make('output', '', '95');
const place = make('select'), placeField = field('Guardar en la carpeta', place), qualityField = field('Calidad JPEG', quality), result = make('div', 'maker-result');
qualityField.querySelector('label').append(qualityText);
const option = (box, name, note) => {
  const node = make('label', 'maker-option', box, make('span', '', make('b', '', name), make('small', '', note)));
  box.addEventListener('change', () => estimate());
  return node;
};
quality.addEventListener('input', () => { qualityText.textContent = quality.value; clearTimeout(quality.timer); quality.timer = setTimeout(estimate, 300); });
const keepNote = make('p', '', 'Los originales de las imágenes reducidas quedan en la carpeta «.archive» del proyecto.');
const done = make('div', 'maker-done'), driveSlot = make('div');
const finalTwo = make('div', 'maker-two even', make('div', 'maker-cell', make('h3', '', 'Reducir peso'), option(convert, 'Convertir PNG a JPEG', 'La transparencia se rellena con blanco.'),
  option(shrink, 'Reducir las que pesan más de 2 MB', 'Quedan a la mitad de ancho y alto, sin bajar de 1024 px por lado.'), qualityField), make('div', 'maker-cell', make('h3', '', 'Resultado'), result, placeField, keepNote, driveSlot));
pages[3].classList.add('still');
pages[3].append(finalTwo, done);
const options = () => ({chosen: items.filter(item => chosen.has(item.id)).map(item => item.id), convert: convert.checked, shrink: shrink.checked, quality: Number(quality.value)});
// The panel is always there: only the figures and the length of the bars change.
const meter = (name, big) => {
  const text = make('b'), rail = make('div', 'rail', make('i'));
  result.append(make('div', 'maker-line' + (big ? ' big' : ''), make('span', '', name), text), rail);
  return (value, share) => { text.textContent = value; rail.firstChild.style.width = 100 * share + '%'; };
};
const before = meter('Ahora'), after = meter('Después', true), affected = make('p');
result.append(affected);
const waitText = 'Calculando cuánto pesarán…';
function emptyResult() {
  before('0 KB', 0);
  after('…', 0);
  affected.textContent = waitText;
  result.getBoundingClientRect();  // Start from empty bars, so that they fill when the figures arrive.
}
async function estimate() {
  const mine = ++turn, now = items.reduce((sum, item) => sum + (chosen.has(item.id) ? item.size : 0), 0);
  before(megas(now), now ? 1 : 0);
  affected.textContent = waitText;
  result.setAttribute('aria-busy', 'true');
  const plan = await attempt(() => call('estimate', options()));
  if (mine !== turn) return;
  result.removeAttribute('aria-busy');
  if (!plan) { after('—', 0); affected.textContent = 'No se pudo calcular el resultado.'; return; }
  before(megas(plan.now), 1);
  after((plan.exact ? '' : '≈ ') + megas(plan.after), plan.after / Math.max(1, plan.now));
  affected.textContent = plan.affected ? `Se reducen hasta ${plan.affected} de ${plural(plan.count, 'imagen', 'imágenes')}.` : 'Ninguna imagen necesita reducirse con estas opciones.';
}

// The copy in Drive belongs to the project, so it applies as soon as it is ticked.
const inDrive = input('checkbox', ''), driveText = make('small'), driveBox = make('div', 'maker-drive', make('label', 'maker-option', inDrive, make('span', '', make('b', '', 'Guardar el dataset en Drive'), driveText)));
let drive = {available: false, on: false, left: 0, error: ''}, driveTimer;
function drawDrive() {
  driveBox.hidden = !drive.available;
  inDrive.checked = drive.on;
  driveText.classList.toggle('bad', !!drive.error);
  driveText.textContent = !drive.on && drive.captions
    ? drive.error ? `No se pudieron guardar los captions en Drive: ${drive.error}. Se volverá a intentar.`
      : 'Conserva imágenes y captions para otra sesión. Sin marcar, solo se guardan los captions de las imágenes que ya están en Drive.'
    : !drive.on ? 'Conserva imágenes y captions para otra sesión. Sin marcar, solo quedan en Colab y se pierden al cerrarlo.'
    : drive.error ? `No se pudo guardar en Drive: ${drive.error}. Se volverá a intentar.`
    : drive.left ? `Guardando en Drive. ${plural(drive.left, 'archivo pendiente', 'archivos pendientes')}.` : 'Al día. Los cambios en imágenes y captions se guardan solos.';
  hint.classList.toggle('bad', drive.on && !!drive.error);
  hint.textContent = !project ? 'Abra primero un proyecto para descargarlas y curarlas.' : drive.on
    ? drive.error ? 'El dataset no se está guardando en Drive. Abra esta ventana, paso 4, para ver el motivo.' : drive.left ? 'Guardando el dataset en Drive…' : 'El dataset se guarda en Drive.'
    : 'Descárguelas, cúrelas y reduzca su peso.';
}
async function askDrive(on) {
  clearTimeout(driveTimer);
  const from = project;
  if (!from) return;
  try {
    const answer = await call('drive', on === undefined ? {} : {on});
    if (from !== project) return;
    drive = answer;
  } catch (error) { if (on !== undefined) say(error.message); }
  drawDrive();
  if (drive.on) driveTimer = setTimeout(askDrive, drive.left ? 1500 : 8000);
}
inDrive.addEventListener('change', async () => {
  const on = inDrive.checked;
  inDrive.disabled = true;
  await askDrive(on);
  inDrive.disabled = false;
  if (dialog.open) inDrive.focus({preventScroll: true});
});
driveSlot.replaceWith(driveBox);
function drawStore() {
  placeField.hidden = own;
  keepNote.hidden = !own;
  const working = job.active && job.kind === 'store';
  finalTwo.hidden = working || stored;
  done.hidden = !finalTwo.hidden;
  if (working) {
    const node = make('div', 'rail', make('i'));
    node.firstChild.style.width = 100 * job.done / Math.max(1, job.total) + '%';
    done.replaceChildren(make('h3', '', 'Guardando en el dataset'), node, make('p', '', `${job.done} de ${plural(job.total, 'imagen', 'imágenes')}`));
  } else if (stored) done.replaceChildren(make('h3', '', job.failed ? 'Terminó con avisos' : 'Dataset listo'), make('p', '', job.message),
    ...(own ? [] : [make('p', '', 'El siguiente paso es describirlas: en «Captions», la pestaña «Automático» puede hacerlo por usted.')]));
}

// --- Moving between steps
function foot() {
  const count = items.filter(item => chosen.has(item.id)).length, saving = job.active && job.kind === 'store';
  [...track.children].forEach((node, i) => { node.classList.toggle('past', i <= step); i === step ? node.setAttribute('aria-current', 'step') : node.removeAttribute('aria-current'); });
  pages.forEach((page, i) => { page.hidden = i !== step; });
  back.hidden = !step;
  back.disabled = saving || stored;
  next.textContent = stored ? 'Cerrar' : [source === 'own' ? 'Siguiente: curar' : 'Siguiente: descargar', 'Siguiente: curar', 'Siguiente: reducir peso', own ? 'Aplicar al dataset' : `Guardar ${plural(count, 'imagen', 'imágenes')}`][step];
  next.disabled = !stored && (job.active || step === 1 && !items.length || step > 1 && !count);
  const text = [`Paso ${step + 1} de 4`, job.active ? 'Para seguir con las que ya bajaron, detenga la descarga' : plural(items.length, 'imagen', 'imágenes'),
    `${count} de ${items.length} elegidas`, `${plural(count, 'imagen elegida', 'imágenes elegidas')}`][step];
  const ended = ran && !job.active && job.message && (step === 1 && job.kind === 'download' || step === 2 && job.kind === 'compare' && job.failed) ? job.message : '';
  status.textContent = message || ended || (stored || saving ? '' : text);
  status.classList.toggle('bad', !!message || !!ended && job.failed);
}
function draw() {
  [drawSource0, drawDownload, drawCurate, drawStore][step]();
  foot();
}
function drawSource0() {
  pending.hidden = own || !items.length;
  if (!pending.hidden) pending.replaceChildren(make('span', '', `Hay ${plural(items.length, 'imagen descargada', 'imágenes descargadas')} sin guardar.`),
    Object.assign(button('Seguir con ellas', () => go(2)), {disabled: job.active}));
}
async function refresh() {  // Ask for the state, and again while something is running.
  clearTimeout(polling);
  const from = project + own;
  let answer;
  try { answer = await call('state'); } catch (error) {
    say(error.message);
    if (job.active && dialog.open) polling = setTimeout(refresh, 4000);
    return;
  }
  if (from !== project + own) return;
  const known = new Set(items.map(item => item.id)), was = job.active;
  items = answer.items;
  accounts = answer.accounts;
  job = answer.job;
  ran ||= job.active;
  for (const item of items) if (!known.has(item.id)) chosen.add(item.id);
  if (compared === 'waiting' && !job.active) {
    compared = false;
    if (!job.failed && job.message.startsWith('Comparación terminada')) await attempt(group);
  }
  if (was && !job.active) message = '';
  draw();
  if (job.active && dialog.open) polling = setTimeout(refresh, 1000);
}
function reset() {
  items = [];
  chosen = new Set();
  repeated = new Map();
  compared = stored = ran = false;
  tiles.clear();
  gathered.replaceChildren();
  grid.replaceChildren();
}
async function go(to) {
  say('');
  if (to === 0 && own) { own = false; reset(); }
  step = to;
  draw();
  if (to === 3) { emptyResult(); estimate(); askDrive(); }
  title.focus({preventScroll: true});
  dialog.querySelector('.maker-body').scrollTop = 0;
  await refresh();
}
async function forward() {
  if (next.disabled) return;
  if (stored) return dialog.close();
  if (step === 0) {
    if (source === 'own') { reset(); own = true; return go(2); }
    const fine = await attempt(() => call('check', {site: siteId(), query: query.value}));
    if (fine) go(1);
  } else if (step === 3) {
    ending = '';
    job = {active: true, kind: 'store', done: 0, total: chosen.size, message: ''};
    say('');
    draw();
    trigger('store', {project, own, ...options(), folder: place.value || '.'});
    clearTimeout(polling);
    polling = setTimeout(followStore, 700);
  } else go(step + 1);
}
let ending = '';
async function followStore() {  // The result arrives with the new value of this component; this only shows the progress.
  if (ending) return;
  const answer = await call('state').catch(() => null);
  if (ending) return;
  if (answer?.job.kind === 'store' && answer.job.active) { job = answer.job; draw(); }
  polling = setTimeout(followStore, 700);
}
function finish(end) {
  clearTimeout(polling);
  ending = end.stamp;
  job = {active: false, kind: 'store', failed: end.failed, message: end.message, done: 0, total: 0};
  if (end.error) say(end.message); else stored = true;
  draw();
}

opener.addEventListener('click', async () => {
  if (stored) { step = 0; own = false; reset(); }
  ending = '';
  dialog.showModal();
  title.focus({preventScroll: true});
  document.documentElement.style.overflow = 'hidden';
  drawSource();
  draw();
  if (!(job.active && job.kind === 'store')) await refresh();
});
dialog.addEventListener('close', () => { document.documentElement.style.overflow = ''; clearTimeout(polling); opener.focus({preventScroll: true}); });
dialog.addEventListener('cancel', event => { if (!zoom.hidden) { event.preventDefault(); shut(); } });

let seen = '';
function update() {
  const value = props.value;
  if (!value) return;
  if (value.project !== project) {
    project = value.project;
    step = 0;
    own = false;
    reset();
    job = {active: false, message: ''};
    if (dialog.open) dialog.close();
    drive = {available: false, on: false, left: 0, error: ''};
    clearTimeout(driveTimer);
    if (project) askDrive();
  }
  opener.disabled = !project;
  drawDrive();
  const last = place.value;
  place.replaceChildren(...value.folders.map(name => new Option(name === '.' ? 'Raíz' : name, name)));
  place.value = value.folders.includes(last) ? last : value.folder;
  if (value.end && value.end.stamp !== seen) {
    seen = value.end.stamp;
    if (job.active && job.kind === 'store') finish(value.end);
  }
}
watch('value', update);
update();
