const $ = (id) => document.getElementById(id);
const statuses = {
  uploading: "待上传", queued: "排队中", running: "整理中", completed: "已完成",
  failed: "未完成", interrupted: "服务中断",
};
const stages = {
  import: "导入素材", inspect: "分析模型", edit: "整理 UV", bake: "烘焙与校验",
  review: "对照检查", export: "导出文件", done: "完成",
};
const active = new Set(["queued", "running"]);
const modelName = /\.(?:glb|gltf|fbx|obj|stl|ply|blend|dae|abc|usd[acz]?|3mf|off)$/i;
const materialsByRevision = new Map();
let files = [];
let job = null;
let version = null;
let detail = null;
let tab = "model";
let textureChannel = "basecolor";
let previewKey = "";
let jobsKey = "";
let detailKey = "";
let refreshing = false;

function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}

async function api(path, options = {}) {
  const response = await fetch("/api/" + path, { cache: "no-store", ...options });
  const value = await response.json();
  if (!response.ok) throw new Error(value.error || "本机服务请求失败");
  return value;
}

function post(path, value) {
  return api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(value) });
}

function url(path) {
  return "/api/jobs/" + job + "/files/" + path.split("/").map(encodeURIComponent).join("/");
}

function displayError(message) {
  $("notice").hidden = !message;
  $("notice").textContent = message || "";
}

function chooseFiles(selection) {
  files = Array.from(selection);
  $("selection").hidden = !files.length;
  $("model").replaceChildren(...files.map(({ name }) => new Option(name, name)));
  const model = files.find((file) => modelName.test(file.name));
  if (model) $("model").value = model.name;
  $("file-list").replaceChildren(...files.map((file) => node("li", file.name)));
}

function navigate(nextJob) {
  job = nextJob;
  version = null;
  detail = null;
  previewKey = "";
  detailKey = "";
  displayError();
  if (!job) {
    $("create").hidden = false;
    $("detail").hidden = true;
    $("preview-panes").replaceChildren();
  }
  const hash = job ? "#" + job : "";
  if (location.hash !== hash) history.replaceState(null, "", location.pathname + hash);
  void refresh();
}

function renderJobs(entries) {
  const key = JSON.stringify([job, entries]);
  if (jobsKey === key) return;
  jobsKey = key;
  const list = entries.map((entry) => {
    const item = node("button", undefined, "job-item");
    item.type = "button";
    item.title = entry.model;
    item.setAttribute("aria-current", String(entry.id === job));
    item.append(node("b", entry.model), node("small", statuses[entry.status] || entry.status));
    item.addEventListener("click", () => navigate(entry.id));
    return item;
  });
  $("jobs").replaceChildren(...(list.length ? list : [node("p", "暂无任务", "jobs-empty")]));
}

function viewer(path, label) {
  const model = node("model-viewer");
  model.setAttribute("src", url(path));
  model.setAttribute("alt", label);
  model.setAttribute("camera-controls", "");
  model.setAttribute("touch-action", "pan-y");
  model.setAttribute("interaction-prompt", "none");
  model.setAttribute("shadow-intensity", "0.4");
  model.addEventListener("error", () => {
    model.replaceWith(node("p", "此模型无法在浏览器中显示，可以下载文件查看。", "placeholder"));
  });
  return model;
}

function synchronize(model, other) {
  model.addEventListener("camera-change", (event) => {
    if (event.detail.source !== "user-interaction" || !other.loaded) return;
    const { theta, phi, radius } = model.getCameraOrbit();
    const { x, y, z } = model.getCameraTarget();
    other.cameraOrbit = `${theta}rad ${phi}rad ${radius}m`;
    other.cameraTarget = `${x}m ${y}m ${z}m`;
    other.fieldOfView = model.getFieldOfView() + "deg";
    other.jumpCameraToGoal();
  });
}

function image(path, label) {
  const preview = node("img");
  preview.alt = label;
  preview.src = url(path);
  return preview;
}

function textures(maps, label, prefix) {
  const region = node("div", undefined, "texture-picker");
  const preview = node("img");
  const size = node("span", "", "texture-size");
  function show(map) {
    size.textContent = "";
    preview.alt = `${label} ${map.label} 贴图`;
    preview.src = prefix + map.image;
  }
  preview.addEventListener("load", () => {
    size.textContent = `${preview.naturalWidth} × ${preview.naturalHeight} px`;
  });
  preview.addEventListener("error", () => { size.textContent = "浏览器无法显示这张贴图"; });
  if (maps.length > 1) {
    const select = node("select");
    select.setAttribute("aria-label", label + "材质");
    select.replaceChildren(...maps.map((map, index) => new Option(map.material, index)));
    select.addEventListener("change", () => show(maps[Number(select.value)]));
    region.append(select);
  }
  show(maps[0]);
  region.append(preview, size);
  return region;
}

function revisionMaterials(revision) {
  if (tab !== "texture" || !revision.result) return null;
  const requestJob = job;
  const key = `${requestJob}/materials/${revision.version}`;
  if (!materialsByRevision.has(key)) {
    materialsByRevision.set(key, {});
    api("jobs/" + key).then((maps) => {
      materialsByRevision.set(key, { maps });
    }).catch((error) => {
      materialsByRevision.set(key, { error: error.message });
    }).finally(() => {
      if (job === requestJob && detail) renderDetail(detail);
    });
  }
  return materialsByRevision.get(key);
}

function renderPreviews(data, revision) {
  const result = revision.result;
  const importPreview = data.revisions.flatMap((r) => r.events).find((event) => event.input_preview)?.input_preview;
  const input = importPreview || (data.model.toLowerCase().endsWith(".glb") ? "input/" + data.model : null);
  const paths = tab === "model" ? result?.models || [input, null] : result?.uv || [null, null];
  const materialState = revisionMaterials(revision);
  const maps = materialState?.maps || [[], []];
  const channels = new Map(maps.flat().map((map) => [map.channel, map.label]));
  if (!channels.has(textureChannel) && channels.size) {
    textureChannel = channels.has("basecolor") ? "basecolor" : channels.keys().next().value;
  }
  const key = JSON.stringify([job, revision.version, tab, paths, materialState, textureChannel,
    result?.source_has_uv, active.has(revision.status)]);
  if (previewKey === key) return;
  previewKey = key;
  $("channel-control").hidden = channels.size === 0;
  $("texture-channel").replaceChildren(...Array.from(channels, ([id, label]) => new Option(label, id)));
  $("texture-channel").value = textureChannel;
  const views = [];
  const beforeLabel = tab === "uv" && result?.source_has_uv === false ? "初始展开" : "整理前";
  const panes = [beforeLabel, "整理后"].map((label, index) => {
    const figure = node("figure", undefined, "pane");
    figure.append(node("figcaption", label));
    const selectedMaps = maps[index].filter((map) => map.channel === textureChannel);
    if (tab === "model" && paths[index]) {
      const model = viewer(paths[index], label + " 3D 模型");
      views.push(model);
      figure.append(model);
    } else if (tab === "uv" && paths[index]) {
      figure.append(image(paths[index], label + " UV 布局"));
    } else if (tab === "texture" && selectedMaps.length) {
      figure.append(textures(selectedMaps, label, `/api/jobs/${job}/materials/${revision.version}/${index}/`));
    } else {
      let message = active.has(revision.status) ? "等待后台生成预览" : "当前版本暂无预览";
      if (tab === "texture" && materialState) {
        message = materialState.error || (materialState.maps ? "模型未绑定可显示的此通道贴图" : "正在读取模型贴图");
      }
      figure.append(node("p", message, "placeholder"));
    }
    return figure;
  });
  $("preview-panes").replaceChildren(...panes);
  if (views.length === 2) {
    synchronize(views[0], views[1]);
    synchronize(views[1], views[0]);
  }
}

function download(path, label) {
  const link = node("a", label);
  link.href = url(path) + "?download=1";
  return link;
}

function renderReport(result) {
  $("report").hidden = !result;
  $("scope").textContent = result?.scope || "";
  if (!result) return;
  $("downloads").replaceChildren(download(result.models[1], "GLB"), download(result.package, "下载整包"),
    download(result.report, "报告"));
  $("metrics").replaceChildren(...result.metrics.map(({ label, before, after }) => {
    const metric = node("div");
    metric.append(node("dt", label), node("dd", (before ?? "—") + " → " + (after ?? "—")));
    return metric;
  }));
  $("operations").textContent = result.operations.length ? "实际操作 · " + result.operations.join(" / ") : "";
  $("agent-notes").textContent = result.notes;
}

function renderDetail(data) {
  $("create").hidden = true;
  $("detail").hidden = false;
  $("job-title").textContent = data.model;
  const revision = data.revisions.find((item) => item.version === version) || data.revisions.at(-1);
  renderPreviews(data, revision);
  const key = JSON.stringify([job, revision, data.revisions.map(({ version, status }) => [version, status])]);
  if (key === detailKey) return;
  detailKey = key;
  $("job-objective").textContent = revision.objective || "按模型情况整理 UV，保留主要特征和材质。";
  $("versions").replaceChildren(...data.revisions.slice().reverse().map((item) =>
    new Option("版本 " + item.version + " · " + statuses[item.status], item.version)));
  $("versions").value = revision.version;
  $("state").textContent = statuses[revision.status];
  $("state").dataset.status = revision.status;
  const stage = revision.events.at(-1)?.stage;
  $("stage").textContent = active.has(revision.status) && stage ? stages[stage] : statuses[revision.status];
  $("task-error").textContent = revision.error || "";
  $("task-error").hidden = !revision.error;
  $("timeline").replaceChildren(...revision.events.slice().reverse().map(({ time, message, status }) => {
    const item = node("li");
    const timestamp = node("time", new Date(time * 1000).toLocaleTimeString("zh-CN", { hour12: false }));
    item.append(timestamp, node("span", message));
    if (status) item.dataset.status = status;
    return item;
  }));
  $("continue-form").hidden = revision.status === "uploading" || data.revisions.some((r) => active.has(r.status));
  renderReport(revision.result);
}

async function refresh() {
  if (refreshing) return;
  refreshing = true;
  const requested = job;
  try {
    const [entries, current] = await Promise.all([api("jobs"), requested ? api("jobs/" + requested) : null]);
    renderJobs(entries);
    if (current && requested === job) {
      detail = current;
      renderDetail(current);
    }
  } catch (error) {
    if (requested === job) displayError(error.message);
  } finally {
    refreshing = false;
    if (requested !== job) void refresh();
  }
}

$("files").addEventListener("change", (event) => chooseFiles(event.target.files));
$("drop").addEventListener("dragover", (event) => {
  event.preventDefault();
  $("drop").classList.add("dragging");
});
$("drop").addEventListener("dragleave", () => $("drop").classList.remove("dragging"));
$("drop").addEventListener("drop", (event) => {
  event.preventDefault();
  $("drop").classList.remove("dragging");
  chooseFiles(event.dataTransfer.files);
});
$("new-job").addEventListener("click", () => navigate(null));
$("create-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  displayError();
  if (!files.length) return displayError("请选择模型和配套素材。");
  $("submit").disabled = true;
  const selection = files.slice();
  try {
    const { id } = await post("jobs", { model: $("model").value, files: selection.map((file) => file.name),
      objective: $("objective").value });
    for (const [index, file] of selection.entries()) {
      $("upload-status").textContent = "上传 " + (index + 1) + " / " + selection.length + " · " + file.name;
      await api("jobs/" + id + "/input/" + encodeURIComponent(file.name), { method: "PUT", body: file });
    }
    await post("jobs/" + id + "/submit", {});
    $("create-form").reset();
    chooseFiles([]);
    navigate(id);
  } catch (error) {
    displayError(error.message);
  } finally {
    $("upload-status").textContent = "";
    $("submit").disabled = false;
  }
});
$("versions").addEventListener("change", () => {
  version = Number($("versions").value);
  if (detail) renderDetail(detail);
});
$("tabs").addEventListener("click", (event) => {
  const choice = event.target.closest("button[data-tab]");
  if (!choice || !detail) return;
  tab = choice.dataset.tab;
  for (const button of $("tabs").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button === choice));
  }
  renderDetail(detail);
});
$("texture-channel").addEventListener("change", (event) => {
  textureChannel = event.target.value;
  if (detail) renderDetail(detail);
});
$("continue-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  displayError();
  const button = event.submitter;
  button.disabled = true;
  try {
    const result = await post("jobs/" + job + "/revisions", {
      parent: Number($("versions").value), objective: $("followup").value,
    });
    version = result.version;
    $("followup").value = "";
    await refresh();
  } catch (error) {
    displayError(error.message);
  } finally {
    button.disabled = false;
  }
});

function openHash() {
  const id = location.hash.slice(1);
  navigate(/^[a-f0-9]{32}$/.test(id) ? id : null);
}

window.addEventListener("hashchange", openHash);
openHash();
setInterval(refresh, 1400);
