import { firstCount, ranked } from "./rank.js";

const SERIOUS = {
  flooding_structures: "Flooded buildings",
  buildings_minor_or_greater: "Damaged buildings",
  roads_damage: "Damaged road",
};
const OTHER_DAMAGE = { flooding_any: "flooded land", debris_any: "debris", trees_damage: "damaged trees" };
const SAMPLES = ["1", "2", "3", "4", "5", "6"].map((name) => `/static/samples/${name}.jpg`);
const MAX_PHOTOS = 50;
const MAX_BYTES = 20 * 1024 * 1024;
const SLOW_AFTER = 8000;

const $ = (id) => document.getElementById(id);
const percent = (value) => `${Math.round(value * 100)}%`;
let photos = [];
let open = null;
let busy = false;

function notice(text) {
  $("notice").textContent = text;
  $("notice").hidden = !text;
}

async function add(files) {
  notice("");
  const room = MAX_PHOTOS - photos.length;
  if (files.length > room) {
    notice(`This page holds ${MAX_PHOTOS} photos. ${files.length - room} were left out. Reload to start again.`);
  }
  for (const file of files.slice(0, room)) {
    const photo = { file, name: file.name, state: "waiting", mark: null, tile: makeTile() };
    photo.tile.button.onclick = () => (photo.state === "failed" ? retry(photo) : show(photo));
    photos.push(photo);
    if (file.size > MAX_BYTES) fail(photo, "This photo is over 20 MB.");
  }
  render();
  work();
}

// One photo at a time: the free host has memory for one.
async function work() {
  if (busy) return;
  busy = true;
  let photo;
  while ((photo = photos.find((each) => each.state === "waiting"))) {
    photo.state = "scoring";
    photo.preview ??= await preview(photo.file);
    render();
    await score(photo);
    render();
  }
  busy = false;
  render();
}

async function score(photo) {
  const slow = setTimeout(() => notice("Still working. The server may be waking up, which takes about a minute."), SLOW_AFTER);
  try {
    const form = new FormData();
    form.append("file", photo.file);
    const response = await fetch("/predict", { method: "POST", body: form });
    const answer = await response.json().catch(() => ({}));
    if (response.ok) Object.assign(photo, answer, { state: "scored" });
    else fail(photo, typeof answer.detail === "string" ? answer.detail : "The server could not score this photo.");
  } catch {
    fail(photo, "Could not reach the server.");
  } finally {
    clearTimeout(slow);
    if ($("notice").textContent.startsWith("Still working")) notice("");
  }
}

function fail(photo, problem) {
  Object.assign(photo, { state: "failed", problem });
}

function retry(photo) {
  if (photo.file.size > MAX_BYTES) return;
  photo.state = "waiting";
  render();
  work();
}

// A smaller copy for the screen, so 50 camera photos do not fill the browser's memory.
async function preview(file) {
  if (file.size < 1024 * 1024) return URL.createObjectURL(file);
  try {
    const bitmap = await createImageBitmap(file, { resizeWidth: 1400, resizeQuality: "medium" });
    const canvas = Object.assign(document.createElement("canvas"), { width: bitmap.width, height: bitmap.height });
    canvas.getContext("2d").drawImage(bitmap, 0, 0);
    bitmap.close();
    return URL.createObjectURL(await new Promise((done) => canvas.toBlob(done, "image/jpeg", 0.85)));
  } catch {
    return null; // the server says what is wrong with the file
  }
}

function makeTile() {
  const item = document.createElement("li");
  item.innerHTML = `<button><img alt="" hidden><span class="caption"><b></b><span></span></span></button>`;
  return {
    item,
    button: item.firstChild,
    image: item.querySelector("img"),
    label: item.querySelector("b"),
    value: item.querySelector(".caption span"),
  };
}

function render() {
  const order = ranked(photos);
  const scored = photos.filter((photo) => photo.state === "scored").length;
  const left = photos.filter((photo) => ["waiting", "scoring"].includes(photo.state)).length;
  const first = firstCount(scored);
  const focused = document.activeElement;
  order.forEach((photo, place) => {
    const { item, button, image, label, value } = photo.tile;
    if (photo.preview && image.hidden) Object.assign(image, { src: photo.preview, hidden: false });
    const isFirst = photo.state === "scored" && place < first;
    item.className = `${photo.state} ${isFirst ? "first" : ""}`;
    label.textContent = {
      waiting: "Waiting",
      scoring: "Scoring",
      failed: photo.problem,
      scored: isFirst ? SERIOUS[photo.top_reason] : "Lower priority",
    }[photo.state];
    value.textContent = photo.state === "scored" ? percent(photo.score) : photo.state === "failed" && photo.file.size <= MAX_BYTES ? "Try again" : "";
    if (photo.mark) value.textContent += `, ${photo.mark.toLowerCase()}`;
    button.disabled = ["waiting", "scoring"].includes(photo.state);
    button.title = photo.name;
    if ($("wall").children[place] !== item) $("wall").insertBefore(item, $("wall").children[place] ?? null);
  });
  if (focused?.isConnected && focused !== document.activeElement) focused.focus({ preventScroll: true });
  if (!photos.length) return;
  $("title").textContent = scored ? (first === 1 ? "Check this one first" : `Check these ${first} first`) : left ? "Scoring your photos" : "No photos scored";
  $("status").textContent = left
    ? `Scored ${scored} of ${photos.length}. The order can still change.`
    : `${scored} of ${photos.length} photos scored, most likely serious damage first.`;
}

function show(photo) {
  open = photo;
  const order = ranked(photos).filter((each) => each.state === "scored");
  const place = order.indexOf(photo);
  $("large").src = photo.preview ?? "";
  $("large").alt = photo.name;
  $("reason").textContent = `${SERIOUS[photo.top_reason]}: ${percent(photo.score)}`;
  $("position").textContent = `Number ${place + 1} of ${order.length}. ${photo.name}`;
  $("scores").replaceChildren(
    ...Object.entries(SERIOUS)
      .sort(([a], [b]) => photo.labels[b] - photo.labels[a])
      .flatMap(([label, text]) => {
        const term = Object.assign(document.createElement("dt"), { textContent: text });
        const value = Object.assign(document.createElement("dd"), { textContent: percent(photo.labels[label]) });
        value.style.setProperty("--value", percent(photo.labels[label]));
        return [term, value];
      }),
  );
  const also = Object.keys(OTHER_DAMAGE).filter((label) => photo.labels[label] >= 0.5).map((label) => OTHER_DAMAGE[label]);
  $("also").textContent = also.length ? `May also show ${also.join(", ")}.` : "";
  $("place").replaceChildren();
  if (photo.location) {
    const { lat, lon } = photo.location;
    const link = Object.assign(document.createElement("a"), {
      href: `https://www.openstreetmap.org/?mlat=${lat}&mlon=${lon}#map=14/${lat}/${lon}`,
      target: "_blank",
      rel: "noreferrer",
      textContent: "See where the aircraft was",
    });
    $("place").append(link);
  } else $("place").textContent = "This photo has no location.";
  for (const button of document.querySelectorAll("[data-mark]")) {
    button.setAttribute("aria-pressed", button.dataset.mark === photo.mark);
  }
  $("previous").disabled = place === 0;
  $("next").disabled = place === order.length - 1;
  if (!$("viewer").open) $("viewer").showModal();
}

function move(step) {
  const order = ranked(photos).filter((each) => each.state === "scored");
  const next = order[order.indexOf(open) + step];
  if (next) show(next);
}

$("files").onchange = (event) => {
  add([...event.target.files]);
  event.target.value = "";
};
$("samples").onclick = async () => {
  $("samples").disabled = true;
  try {
    add(await Promise.all(SAMPLES.map(async (url, index) => {
      const response = await fetch(url);
      if (!response.ok) throw new Error(url);
      return new File([await response.blob()], `sample ${index + 1}.jpg`, { type: "image/jpeg" });
    })));
  } catch {
    notice("Could not load the sample photos. Try again.");
    $("samples").disabled = false;
  }
};
document.ondragover = (event) => event.preventDefault();
document.ondrop = (event) => {
  event.preventDefault();
  add([...event.dataTransfer.files]);
};
for (const button of document.querySelectorAll("[data-mark]")) {
  button.onclick = () => {
    open.mark = open.mark === button.dataset.mark ? null : button.dataset.mark;
    render();
    show(open);
  };
}
$("previous").onclick = () => move(-1);
$("next").onclick = () => move(1);
$("close").onclick = () => $("viewer").close();
$("viewer").onclick = (event) => event.target === $("viewer") && $("viewer").close();
$("viewer").onkeydown = (event) => {
  if (event.key === "ArrowLeft") move(-1);
  if (event.key === "ArrowRight") move(1);
};
