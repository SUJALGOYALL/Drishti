"use strict";

const $ = id => document.getElementById(id);
const controls = {
  form: $("capture-form"), clip: $("clip"), camera: $("camera"), record: $("record"), ai: $("ai"), voice: $("voice"),
  start: $("start"), stop: $("stop"), import: $("import"), frameMode: $("frame-mode")
};
const tabs = Array.from(document.querySelectorAll('[role="tab"]'));
const states = {idle:"Ready", starting:"Starting", active:"Running", limited:"Limited view", stale:"Analysis delayed",
                ended:"Finished", stopped:"Stopped", error:"Run error"};
let state = {state:"idle", can_start:true};
let activeTab = "objects";
let pendingAction = false;
let view = "preview";
let imageKey = "";
let imageUrl = "";
let loadingImage = false;
let sceneKey = "";
let displayedScene = null;
let lastFinished = null;
let narrationId = "";
let voiceBusy = false;
let currentUtterance = null;

function show(element, visible) { element.hidden = !visible; }
function text(id, value) { const element = $(id); if (element.textContent !== String(value)) element.textContent = value; }
function mode() { return controls.form.elements.mode.value; }

function feedback(message, error=false) {
  text("feedback", message);
  $("feedback").dataset.error = String(error);
  show($("feedback"), Boolean(message));
}

async function api(path, data, options={}) {
  const response = await fetch(path, data === undefined ? {cache:"no-store"} : {
    method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data), ...options
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "Dashboard request failed.");
  return result;
}

async function refreshVideos(selectId) {
  const previous = selectId || controls.clip.value;
  const library = await api("/api/videos");
  const sections = new Map();
  for (const item of library.videos) {
    const folder = item.folder === "." ? "Local clips" : item.folder.replaceAll("-", " ");
    if (!sections.has(folder)) {
      const group = document.createElement("optgroup");
      group.label = folder;
      sections.set(folder, group);
    }
    sections.get(folder).append(new Option(item.name, item.id));
  }
  controls.clip.replaceChildren(...sections.values());
  if (library.videos.some(item => item.id === previous)) controls.clip.value = previous;
  else if (library.default) controls.clip.value = library.default;
  if (!library.videos.length) controls.clip.append(new Option("Add a video to replay", ""));
  updateControls();
}

function updateControls() {
  const camera = mode() === "camera";
  const busy = pendingAction || !state.can_start;
  show($("camera-fields"), camera);
  show($("replay-fields"), !camera);
  for (const item of controls.form.querySelectorAll("input, select")) item.disabled = busy;
  controls.ai.disabled = busy;
  controls.start.disabled = busy || (!camera && !controls.clip.value);
  controls.stop.disabled = !state.id || state.can_start || pendingAction || ["ended","stopped","error"].includes(state.state);
  text("start", camera ? (controls.record.checked ? "Start recording" : "Start camera") : "Play replay");
}

for (const input of controls.form.querySelectorAll('input[name="mode"]')) input.addEventListener("change", updateControls);
controls.record.addEventListener("change", updateControls);
controls.clip.addEventListener("change", updateControls);

controls.form.addEventListener("submit", async event => {
  event.preventDefault();
  if (pendingAction || controls.start.disabled) return;
  pendingAction = true;
  updateControls();
  feedback("");
  cancelVoice();
  try {
    const result = await api("/api/start", {
      mode:mode(), camera:Number(controls.camera.value), video:controls.clip.value,
      record:controls.record.checked, ai:controls.ai.checked
    });
    state = {id:result.id, state:"starting", can_start:false};
    view = "preview";
    imageKey = sceneKey = narrationId = "";
    displayedScene = null;
    resetImage();
    text("narration", "Waiting for the first description.");
    text("speech-provider", "");
    render();
  } catch (error) {
    feedback(error.message, true);
  } finally {
    pendingAction = false;
    updateControls();
  }
});

controls.stop.addEventListener("click", async () => {
  if (pendingAction || controls.stop.disabled) return;
  pendingAction = true;
  updateControls();
  cancelVoice();
  try {
    await api("/api/stop", {run:state.id});
    feedback("Finishing the run and saving its files.");
  } catch (error) {
    feedback(error.message, true);
  } finally {
    pendingAction = false;
    updateControls();
  }
});

controls.import.addEventListener("change", async () => {
  const file = controls.import.files[0];
  if (!file || pendingAction) return;
  pendingAction = true;
  updateControls();
  feedback("Adding video to the local library.");
  try {
    const result = await api("/api/import", {}, {headers:{
      "Content-Type":"application/octet-stream", "X-Clip-Name":encodeURIComponent(file.name)
    }, body:file});
    await refreshVideos(result.id);
    feedback("");
  } catch (error) {
    feedback(error.message, true);
  } finally {
    controls.import.value = "";
    pendingAction = false;
    updateControls();
  }
});

function resetImage() {
  if (imageUrl) URL.revokeObjectURL(imageUrl);
  imageUrl = "";
  $("picture").removeAttribute("src");
  show($("picture"), false);
  show($("placeholder"), true);
  show($("frame-tag"), false);
}

async function loadImage() {
  const run = state.id, kind = view;
  const index = kind === "evidence" ? state.depth?.sample : state.frame;
  if (!run || index === undefined || index === null || loadingImage) return;
  const key = run + "/" + kind + "/" + index;
  if (key === imageKey) return;
  loadingImage = true;
  try {
    const url = kind === "evidence" ? "/api/evidence.jpg" : "/api/preview.jpg";
    const response = await fetch(url + "?run=" + encodeURIComponent(run) + "&sample=" + index, {cache:"no-store"});
    if (response.status !== 200) return;
    const blob = await response.blob();
    if (state.id !== run || view !== kind) return;
    const next = URL.createObjectURL(blob);
    if (imageUrl) URL.revokeObjectURL(imageUrl);
    imageUrl = next;
    imageKey = key;
    $("picture").src = next;
    show($("picture"), true);
    show($("placeholder"), false);
    show($("frame-tag"), true);
    text("frame-tag", kind === "evidence" ? "Depth evidence · " + timeString(state.depth?.seconds) :
         state.mode === "camera" ? "Live camera" : "Replay");
  } catch (_) {
    // Keep displaying the preceding frame until the connection recovers.
  } finally {
    loadingImage = false;
  }
}

function timeString(seconds) {
  if (!Number.isFinite(seconds)) return "—";
  return String(Math.floor(seconds / 60)).padStart(2,"0") + ":" + (seconds % 60).toFixed(1).padStart(4,"0");
}
function distance(m) { return Number.isFinite(m) ? m.toFixed(2) + " m" : "—"; }
function vector(values) { return values ? values.map(value => value.toFixed(2)).join(", ") : "—"; }

function tableRows(target, rows, columns, empty) {
  target.replaceChildren();
  if (!rows.length) {
    const cell = target.insertRow().insertCell();
    cell.colSpan = columns;
    cell.classList.add("empty");
    cell.textContent = empty;
    return;
  }
  for (const values of rows) {
    const row = target.insertRow();
    for (const value of values) {
      const cell = row.insertCell();
      if (Array.isArray(value)) {
        cell.textContent = value[0];
        const detail = document.createElement("small");
        detail.textContent = value[1];
        cell.append(detail);
      } else {
        cell.textContent = value;
        if (value.includes(" m") || value.includes(", ")) cell.classList.add("num");
      }
    }
  }
}

function renderScene(record) {
  const target = $("target");
  const previous = target.value;
  const objects = record?.objects || [];
  const labels = new Map(objects.map(obj => [obj.track_id, obj.label + " #" + obj.track_id]));
  tableRows($("objects"), objects.map(obj => [
    [obj.label, "#" + obj.track_id + " · " + Math.round(obj.score * 100) + "%"], obj.region,
    distance(obj.camera_range_m), vector(obj.camera_xyz_m)
  ]), 4, "No objects in this observation.");
  tableRows($("pairs"), (record?.relationships || []).map(pair => [
    labels.get(pair.from) + " ↔ " + labels.get(pair.to), distance(pair.separation_m), vector(pair.delta_xyz_m)
  ]), 3, "Pairs appear after detecting at least two objects.");
  text("data", record && activeTab === "json" ? JSON.stringify(record, null, 2) : "Waiting for a scene record.");
  const measurable = objects.filter(obj => obj.camera_range_m !== null);
  target.replaceChildren(new Option("Select an object", ""), ...measurable.map(obj =>
    new Option(labels.get(obj.track_id), String(obj.track_id))));
  target.value = measurable.some(obj => String(obj.track_id) === previous) ? previous : "";
}

function chooseTab(tab) {
  activeTab = tab.id.replace("-tab", "");
  for (const button of tabs) {
    const chosen = button === tab;
    button.setAttribute("aria-selected", String(chosen));
    button.tabIndex = chosen ? 0 : -1;
    show($(button.getAttribute("aria-controls")), chosen);
  }
  if (activeTab === "json") text("data", displayedScene ? JSON.stringify(displayedScene, null, 2) : "Waiting for a scene record.");
}
for (const tab of tabs) {
  tab.addEventListener("click", () => chooseTab(tab));
  tab.addEventListener("keydown", event => {
    if (!["ArrowLeft","ArrowRight","Home","End"].includes(event.key)) return;
    event.preventDefault();
    const offset = event.key === "ArrowLeft" ? -1 : 1;
    const next = event.key === "Home" ? 0 : event.key === "End" ? tabs.length - 1 :
      (tabs.indexOf(tab) + offset + tabs.length) % tabs.length;
    chooseTab(tabs[next]);
    tabs[next].focus();
  });
}

$("copy-json").addEventListener("click", async () => {
  if (!displayedScene) return;
  try {
    await navigator.clipboard.writeText(JSON.stringify(displayedScene, null, 2));
    feedback("Scene JSON copied.");
  } catch (_) {
    feedback("Select the JSON text in the panel to copy it.", true);
  }
});

controls.frameMode.addEventListener("click", () => {
  view = view === "evidence" ? "preview" : "evidence";
  imageKey = "";
  loadImage();
  text("frame-mode", view === "evidence" ? "Live preview" : "Depth frame");
});

function updateRangeButton() {
  $("log-range").disabled = state.state !== "active" || !state.depth || !$("target").value || !$("measured").value;
}
$("target").addEventListener("change", updateRangeButton);
$("measured").addEventListener("input", updateRangeButton);
$("range-form").addEventListener("submit", async event => {
  event.preventDefault();
  if ($("log-range").disabled) return;
  try {
    const result = await api("/api/range-check", {run:state.id, sample:state.depth.sample,
      track_id:Number($("target").value), measured_m:Number($("measured").value)});
    text("range-result", result.label + " · absolute error " + distance(result.absolute_error_m));
  } catch (error) {
    text("range-result", error.message);
  }
});

function cancelVoice() {
  if ("speechSynthesis" in window) speechSynthesis.cancel();
  currentUtterance = null;
  voiceBusy = false;
}
controls.voice.addEventListener("change", () => {
  if (!controls.voice.checked) {
    cancelVoice();
    text("voice-status", "Voice off.");
  }
});

function speak(phrase, report) {
  if (!("speechSynthesis" in window)) {
    text("voice-status", "Browser speech is unavailable.");
    return false;
  }
  const voices = speechSynthesis.getVoices().filter(voice => voice.localService);
  const voice = voices.find(item => item.lang.startsWith("en")) || voices[0];
  if (!voice) {
    text("voice-status", "No local browser voice. Try Test voice after installing a Windows speech voice.");
    return false;
  }
  const utterance = new SpeechSynthesisUtterance(phrase);
  utterance.voice = voice;
  utterance.lang = voice.lang;
  voiceBusy = true;
  currentUtterance = utterance;
  utterance.onstart = () => {
    if (currentUtterance !== utterance) return;
    text("voice-status", "Speaking · " + voice.name);
    if (report) report();
  };
  utterance.onend = () => {
    if (currentUtterance !== utterance) return;
    currentUtterance = null;
    voiceBusy = false;
    text("voice-status", "Voice ready.");
  };
  utterance.onerror = event => {
    if (currentUtterance !== utterance) return;
    currentUtterance = null;
    voiceBusy = false;
    text("voice-status", "Voice could not start: " + event.error + ". Try Test voice.");
  };
  speechSynthesis.speak(utterance);
  return true;
}

$("test-voice").addEventListener("click", () => {
  cancelVoice();
  controls.voice.checked = true;
  speak("Drishti voice is ready.");
});

function narration() {
  const message = state.narration;
  if (["stopped","stale","limited","error"].includes(state.state) && voiceBusy) cancelVoice();
  if (!message) return;
  text("narration", message.text);
  text("speech-provider", message.provider);
  if (narrationId === message.id || voiceBusy || !controls.voice.checked || message.valid_for_ms < 180) return;
  narrationId = message.id;
  const run = state.id;
  speak(message.text, () => {
    api("/api/speech-start", {run, message_id:message.id}).catch(() => {});
  });
}

function render() {
  updateControls();
  const status = $("run-status");
  status.dataset.state = state.state;
  text("state-name", states[state.state] || state.state);
  text("source-name", state.source || "Local input");
  text("now", timeString(state.seconds || 0));
  text("duration", timeString(state.duration));
  $("progress").max = state.duration || 1;
  $("progress").value = state.duration ? Math.min(state.seconds || 0, state.duration) : 0;
  text("ai-state", state.ai_state && state.ai_state !== "Off" ? state.ai_state : "");
  const record = state.depth || state.scene;
  const key = [state.id, record?.sample, record?.stage, record?.status].join("/");
  if (sceneKey !== key) {
    sceneKey = key;
    displayedScene = record;
    renderScene(record);
  }
  const cameraText = record?.intrinsics_source === "camera_calibration" ? "Calibrated lens" : "Assumed lens";
  text("scene-time", record ? timeString(record.seconds) : "—");
  text("geometry-status", state.depth ? "Estimated range · " + cameraText + " · camera-relative XYZ" :
       state.depth_problem ? "Depth unavailable · " + state.depth_problem :
       record ? "Detection frame · waiting for depth" : "Waiting for a depth sample");
  controls.frameMode.disabled = !state.depth;
  if (view === "evidence" && !state.depth) {
    view = "preview";
    text("frame-mode", "Depth frame");
  }
  updateRangeButton();
  const metrics = state.metrics;
  text("analysis-count", metrics?.analysis_samples ?? "—");
  text("depth-count", metrics?.depth_samples ?? "—");
  text("scene-latency", metrics?.capture_to_scene.p95_ms == null ? "—" : Math.round(metrics.capture_to_scene.p95_ms) + " ms");
  text("speech-latency", metrics?.capture_to_browser_speech_start_report.p95_ms == null ? "—" :
       Math.round(metrics.capture_to_browser_speech_start_report.p95_ms) + " ms");
  const finished = Boolean(state.id && state.can_start);
  show($("downloads"), finished);
  show($("download-video"), state.recording_saved);
  if (finished) {
    const prefix = "/download/" + state.id + "/";
    $("download-events").href = prefix + "events.jsonl";
    $("download-summary").href = prefix + "summary.json";
    $("download-video").href = prefix + "recording.mp4";
    if (lastFinished !== state.id) {
      lastFinished = state.id;
      feedback(state.state === "error" ? state.detail : state.recording_saved ?
               "Recording saved. Select it under Video replay to play it again." : "Run files are ready below.",
               state.state === "error");
      if (state.recording_saved) refreshVideos("recordings/" + state.id).catch(() => {});
    }
  }
  if (state.state === "error" && !finished) feedback(state.detail, true);
  show($("overview"), Boolean(state.ai_summary));
  if (state.ai_summary) {
    text("overview-label", "AI summary · " + timeString(state.ai_summary.seconds));
    text("overview-text", state.ai_summary.text);
  }
  narration();
  loadImage();
}

async function poll() {
  try {
    const next = await api("/api/state");
    state = next;
    document.querySelector(".connection").dataset.live = "true";
    text("connection", "Local session");
    render();
  } catch (_) {
    document.querySelector(".connection").dataset.live = "false";
    text("connection", "Reconnecting");
  } finally {
    window.setTimeout(poll, 160);
  }
}

chooseTab(tabs[0]);
refreshVideos().catch(error => feedback(error.message, true));
poll();
