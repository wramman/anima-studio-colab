// Window «Configuración de entrenamiento»: export, automatic copies and import by picking or dropping a file.
// Runs inside gr.HTML, which provides element, props, trigger, watch and server.
const root = element.querySelector('.recipes');
const LIMIT = 256 * 1024;
let text = '', source = '', seen = props.value?.stamp ?? '', waiting = 0;

function el(tag, name, content) {
  const node = document.createElement(tag);
  if (name) node.className = name;
  if (content !== undefined) node.textContent = content;
  return node;
}
function button(label, act, kind = '') {
  const node = el('button', 'recipe-button ' + kind, label);
  node.type = 'button';
  node.addEventListener('click', act);
  return node;
}
function drawing(paths, size) {
  const box = el('span', 'recipe-icon');
  box.innerHTML = `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths}</svg>`;
  return box;
}

// --- Export and automatic copies
const out = el('section'), into = el('section');
const formats = el('div', 'recipe-row');
for (const form of ['json', 'toml']) formats.append(button('Descargar ' + form.toUpperCase(), () => {
  say('Preparando el archivo.');
  wait();
  trigger('save_as', {form});
}, 'main'));
const kept = el('ul', 'recipe-list');
kept.tabIndex = 0;
kept.setAttribute('aria-label', 'Configuraciones guardadas');
const place = el('p', 'recipe-note');
out.append(el('h3', '', 'Exportar'), el('p', 'recipe-note', 'Descarga los ajustes que hay ahora en la página, con el trigger y los repeats por carpeta. Los tokens nunca se incluyen.'),
  formats, el('h3', '', 'Guardadas al entrenar'), place, kept);

async function list() {
  const answer = await server.recipes_saved(null).catch(() => ({error: 'No se pudo leer la lista. Cierre la ventana y ábrala otra vez.'}));
  place.textContent = answer.error ?? `Cada entrenamiento guarda aquí su configuración al empezar: ${answer.place}`;
  const items = answer.items ?? [];
  kept.hidden = !items.length;
  kept.replaceChildren(...items.map(item => {
    const row = el('li'), about = el('span');
    about.append(el('b', '', item.name.replace(/\.(json|toml)$/i, '')), el('small', '', new Date(item.when * 1000).toLocaleString('es', {dateStyle: 'medium', timeStyle: 'short'})));
    const use = button('Usar', async () => {
      const got = await server.recipes_load(item.name).catch(() => ({error: 'Se perdió la conexión con Colab. Inténtelo otra vez.'}));
      if (got.error) say(got.error, 'bad'); else review(got.text, item.name);
    });
    use.setAttribute('aria-label', 'Usar ' + item.name);
    row.append(about, use);
    return row;
  }));
}

// --- Import
const picker = el('input');
picker.type = 'file';
picker.accept = '.json,.toml';
picker.hidden = true;
const drop = button('', () => picker.click(), 'recipe-drop');
drop.append(drawing('<path d="M12 15V4M8 8l4-4 4 4M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>', 34),
  el('b', '', 'Arrastre aquí una configuración'), el('span', '', 'o pulse para elegir un archivo JSON o TOML'));
const state = el('p', 'recipe-state'), result = el('div', 'recipe-review');
state.setAttribute('role', 'status');
into.append(el('h3', '', 'Importar'), drop, picker, state, result);
root.replaceChildren(out, into);

function say(message, kind = '') {
  state.textContent = message;
  state.className = 'recipe-state ' + kind;
}
function wait() {
  clearTimeout(waiting);
  waiting = setTimeout(() => say('Colab no responde. Compruebe la conexión e inténtelo otra vez.', 'bad'), 30000);
}
function review(content, name) {
  text = content;
  source = name;
  result.replaceChildren();
  say('Leyendo ' + name + '.');
  wait();
  trigger('review', {text});
}
async function take(files) {
  const file = files?.[0];
  if (!file) return;
  result.replaceChildren();
  if (files.length > 1) return say('Suelte un solo archivo.', 'bad');
  if (!/\.(json|toml)$/i.test(file.name)) return say('Use un archivo .json o .toml.', 'bad');
  if (file.size > LIMIT) return say('El archivo es demasiado grande para ser una configuración.', 'bad');
  try { review(await file.text(), file.name); } catch { say('El navegador no pudo leer el archivo.', 'bad'); }
}
picker.addEventListener('change', () => { take(picker.files); picker.value = ''; });

// A file dropped anywhere over the open window counts; outside the zone the browser would open it.
const open = () => document.getElementById('recipes')?.classList.contains('open');
const carries = event => open() && [...(event.dataTransfer?.types ?? [])].includes('Files');
let leaving = 0;
document.addEventListener('dragover', event => {
  if (!carries(event)) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = 'copy';
  drop.classList.add('over');
  clearTimeout(leaving);
  leaving = setTimeout(() => drop.classList.remove('over'), 180);
});
document.addEventListener('drop', event => {
  if (!carries(event)) return;
  event.preventDefault();
  event.stopPropagation();
  drop.classList.remove('over');
  take(event.dataTransfer.files);
}, true);

function show(value) {
  say('');
  const notes = value.notes.map(note => el('p', 'recipe-note ' + (note.kind ?? ''), note.text));
  const head = el('p', 'recipe-title');
  head.append(el('b', '', source), el('span', '', value.about));
  if (!value.changes.length) return result.replaceChildren(head, el('p', 'recipe-state ok', 'La página ya tiene estos mismos ajustes.'), ...notes);
  const table = el('ul', 'recipe-changes');
  table.tabIndex = 0;
  table.setAttribute('aria-label', 'Ajustes que cambian');
  table.append(...value.changes.map(change => {
    const row = el('li'), values = el('span');
    values.append(el('del', '', change.before), ' ', el('ins', '', change.after));
    row.append(el('b', '', change.label), values);
    return row;
  }));
  const n = value.changes.length, actions = el('div', 'recipe-row');
  actions.append(button(n === 1 ? 'Aplicar 1 cambio' : `Aplicar ${n} cambios`, () => { wait(); trigger('adopt', {text}); }, 'main'),
    button('Cancelar', () => { result.replaceChildren(); say(''); drop.focus(); }));
  result.replaceChildren(head, ...notes, table, actions);
}
function update() {
  const value = props.value;
  if (!value?.stamp || value.stamp === seen) return;
  seen = value.stamp;
  clearTimeout(waiting);
  if (value.kind === 'file') {
    const link = el('a'), address = URL.createObjectURL(new Blob([value.text], {type: 'text/plain'}));
    link.href = address;
    link.download = value.name;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(address), 10000);
    say('Descargado: ' + value.name, 'ok');
  } else if (value.kind === 'review') show(value);
  else {
    result.replaceChildren();
    say(value.text, value.kind === 'done' ? 'ok' : 'bad');
  }
}
watch('value', update);
document.addEventListener('click', event => {
  if (event.target instanceof Element && event.target.closest('#recipes-button')) { say(''); result.replaceChildren(); list(); }
});
