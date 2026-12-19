"use strict";

const $ = (id) => document.getElementById(id);
const targets = ["1.5x", "2.0x", "3.0x", "5.0x", "10.0x"];
const label = (key) => key.replace(".0x", "x").replace("x", "×");
const pct = (value) => (value == null ? "—" : (value * 100).toFixed(1) + "%");
const score = (value) => (value == null ? "—" : value.toFixed(5));
const safe = (value) =>
  String(value ?? "—").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
let report,
  live,
  uploaded,
  target = "2.0x",
  range = 50;
let page, stream, lastUpdate, trainingTimer;

async function request(path, options) {
  const response = await fetch("/api/" + path, options);
  const data = await response.json();
  if (!response.ok || data.status === "error") {
    throw new Error(
      [data.detail || data.message, ...(data.errors || [])]
        .filter(Boolean)
        .join(" "),
    );
  }
  return data;
}

const post = (path, body = {}) =>
  request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

function message(error) {
  $("error").hidden = !error;
  $("error").textContent = error?.message || "";
  if (error) $("error").scrollIntoView({ block: "nearest" });
}

async function run(button, action) {
  button.disabled = true;
  message();
  try {
    await action();
  } catch (error) {
    message(error);
  } finally {
    button.disabled = false;
  }
}

function table(headers, rows, highlight) {
  const cells = (values, tag) =>
    values.map((v) => `<${tag}>${safe(v)}</${tag}>`).join("");
  return `<div class="table" tabindex="0"><table><thead><tr>${cells(headers, "th")}</tr></thead>
    <tbody>${rows.map((row) => `<tr class="${row[0] === highlight ? "highlight" : ""}">${cells(row, "td")}</tr>`).join("")}</tbody></table></div>`;
}

async function research() {
  let data;
  try {
    data = await request("research/two-x");
  } catch (error) {
    $("future").textContent =
      "Research scores unavailable. Check that the latest dashboard server is running.";
    return;
  }
  const { sources, future } = data;
  const archive = $("archive");
  const selected = archive.value || "Stake";
  archive.replaceChildren(...Object.keys(sources).map((s) => new Option(s, s)));
  archive.value = selected;
  archive.onchange = () => {
    const { evaluated, scores, always_below } = sources[archive.value];
    $("sample").textContent =
      `${evaluated.toLocaleString()} calls · Always below 2× got ${pct(always_below)} right.`;
    $("rollingScores").innerHTML = table(
      ["Method", "Correct", "Accuracy", "Balanced accuracy", "Brier"],
      Object.entries(scores)
        .sort((a, b) => b[1].accuracy - a[1].accuracy)
        .map(([name, s]) => [
          name, Math.round(evaluated * s.accuracy).toLocaleString(),
          pct(s.accuracy), pct(s.balanced_accuracy), score(s.brier),
        ]),
      "Fixed baseline",
    );
  };
  archive.onchange();
  if (!future) {
    $("future").textContent = "Could not verify the forecast log. Try refreshing.";
    return;
  }
  const { count, target, passed, challenger, baseline, gain_interval } = future;
  const progress = `${count.toLocaleString()} of ${target.toLocaleString()} verified. `;
  $("future").textContent = progress + (passed == null
    ? "XGBoost and the fixed baseline will be compared once the sample is complete." +
      (future.matching_model ? "" : " The frozen XGBoost model is not loaded.")
    : `XGBoost ${pct(challenger.accuracy)} vs baseline ${pct(baseline.accuracy)}. ` +
      `95% interval for the gain in percentage points: ${gain_interval.map(v => (100 * v).toFixed(2)).join(" to ")}. ` +
      `Brier scores ${score(challenger.brier)} vs ${score(baseline.brier)}. ` +
      (passed ? "Both checks passed." : "No confirmed improvement."));
}

$("refreshResearch").onclick = () => research().catch(message);

function modelTable(models) {
  return table(
    ["Model", ...targets.map(label)],
    Object.entries(models).map(([name, p]) => [
      name,
      ...targets.map((k) => pct(p[k])),
    ]),
  );
}

function estimates(probabilities, title, description) {
  const value = pct(probabilities[target]);
  return `<div class="hero">
    <div class="kicker">${safe(title)}</div>
    <div class="big">${value.slice(0, -1)}<small>%</small></div>
    <h2>Chance of reaching ${label(target)}</h2>
    <p>${safe(description)}</p>
  </div>
  <div class="panel targets">
    <div class="row"><h2>Target probabilities</h2><span class="hint">At least</span></div>
    ${targets
      .map(
        (
          k,
        ) => `<button class="target" data-target="${k}" aria-pressed="${k === target}">
      <span>${label(k)}</span><div class="track"><i style="width:${pct(probabilities[k])}"></i></div><strong>${pct(probabilities[k])}</strong>
    </button>`,
      )
      .join("")}
  </div>`;
}

function history() {
  const rows = report.recent.slice(-range);
  const threshold = parseFloat(target);
  const max = Math.max(10, ...rows.map((r) => r.multiplier));
  const height = (x) => (100 * Math.log(x)) / Math.log(max);
  const ticks = [1, 2, 5, 10, 25, 50, 100, 250, 500, 1000].filter(
    (t) => t <= max && Math.abs(height(t) - height(threshold)) > 9,
  );
  ticks.push(threshold);
  const marks = ticks.map(
    (t) =>
      `<div class="gridline ${t === threshold ? "selected" : ""}" style="bottom:${height(t)}%"><span>${t}×</span></div>`,
  );
  const bars = rows.map((r, i) => {
    const hint = `#${r.round_id} · ${r.multiplier.toFixed(2)}×`;
    return `<div class="bar ${r.multiplier >= threshold ? "hit" : ""} ${i >= rows.length / 2 ? "end" : ""}"
        tabindex="${i === 0 ? 0 : -1}" role="img" aria-label="${safe(hint)}">
        <i style="height:${height(r.multiplier)}%"></i><span class="tip">${safe(hint)}</span>
      </div>`;
  });
  const ids = Array.from(
    { length: 5 },
    (_, i) =>
      `<span>#${rows[Math.round(((rows.length - 1) * i) / 4)].round_id}</span>`,
  );
  $("chart").innerHTML =
    `<div class="plot">${marks.join("")}<div class="bars">${bars.join("")}</div><div class="ticks">${ids.join("")}</div></div>`;
  const hits = rows.filter((r) => r.multiplier >= threshold).length;
  $("count").textContent =
    `${hits} of ${rows.length} reached ${label(target)} · Log scale`;
}

$("chart").onkeydown = (event) => {
  const bar = event.target;
  if (!bar.classList.contains("bar")) return;
  if (event.key === "ArrowLeft") bar.previousElementSibling?.focus();
  if (event.key === "ArrowRight") bar.nextElementSibling?.focus();
};

function overview() {
  const metrics = report.scores[report.selected];
  const sessionDate = new Date(report.end).toLocaleDateString("en-GB", {
    day: "numeric",
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  });
  $("date").textContent =
    `Stake overnight  ·  ${sessionDate} UTC  ·  ${report.accepted} verified rounds`;
  const means = Object.fromEntries(
    targets.map((k) => [k, metrics[k].mean_probability]),
  );
  $("summary").innerHTML = estimates(
    means,
    report.selected,
    "Saved session · Average over " + report.test_count + " test rounds.",
  );
  const m = metrics[target];
  const stats = [
    ["Forecast", pct(m.mean_probability)],
    ["Observed rate", pct(m.observed)],
    ["Accuracy", pct(m.accuracy)],
    ["Brier score", score(m.brier)],
  ];
  $("performance").innerHTML = stats
    .map(([s, n]) => `<div>${s}<b>${n}</b></div>`)
    .join("");
  $("interpretation").textContent =
    `${Math.round(m.observed * report.test_count)} of ${report.test_count} test rounds reached ${label(target)}. ` +
    (report.selected === "Fixed baseline"
      ? "The baseline gives every round the same probability."
      : "The figures summarize one session.");
  history();
}

function comparison() {
  const key = $("metricTarget").value;
  const entries = Object.entries(report.scores)
    .map(([name, item]) => [name, item[key]])
    .sort((a, b) => a[1].brier - b[1].brier);
  const perTarget = key !== "overall";
  $("scoreTable").innerHTML = table(
    [
      "Model",
      "Brier score",
      "Log loss",
      "Accuracy",
      ...(perTarget ? ["AUC", "Forecast", "Observed"] : []),
    ],
    entries.map(([name, m]) => [
      name,
      score(m.brier),
      score(m.log_loss),
      pct(m.accuracy),
      ...(perTarget
        ? [score(m.auc), pct(m.mean_probability), pct(m.observed)]
        : []),
    ]),
    report.selected,
  );
  $("splitInfo").textContent =
    `${report.test_count} held-out rounds · Highlighted model chosen on development data`;
  $("method").textContent =
    `The first ${report.development_count} verified rounds were used for model selection and blend fitting. The last ${report.test_count} were reserved for evaluation. All targets receive equal weight. Rows marked “refit” are exploratory models retrained on the first block after the original comparison. They did not influence the selection. The fixed baseline uses the project assumption of 0.97 divided by the target.`;
  const [lo, hi] = report.brier_improvement_interval;
  $("interval").textContent =
    `Mean Brier reduction versus MLP was ${score(report.brier_improvement_vs_mlp)}. The 95% block bootstrap interval was ${score(lo)} to ${score(hi)}.` +
    (lo <= 0 && hi >= 0
      ? " This sample does not establish an improvement."
      : "");
  const refit = report.scores["XGBoost · refit"];
  if (refit?.brier_gain_vs_fixed_95) {
    const interval = refit.brier_gain_vs_fixed_95.map(score).join(" to ");
    $("interval").textContent +=
      " The exploratory XGBoost refit's interval against the fixed baseline was " +
      interval +
      ".";
  }
  $("audit").textContent = JSON.stringify(
    {
      session: report.session,
      start: report.start,
      end: report.end,
      excluded: report.excluded,
      missing_ids_including_exclusions: report.missing_ids,
      first_test_round: report.first_test_id,
      fingerprint: report.fingerprint,
      blend_weights: report.blend_weights,
    },
    null,
    2,
  );
}

function renderLive() {
  if (!live) return;
  const connected = live.status === "connected";
  const sample = live.source_type === "sample_stream";
  const obs = live.observer_telemetry;
  $("connect").textContent = connected ? "Disconnect" : "Connect";
  if (connected) $("source").value = live.source_type;
  $("source").disabled = connected;
  $("socket").hidden = connected || $("source").value !== "websocket";
  $("connection").textContent = !connected
    ? "Choose a data source to begin."
    : sample
      ? "Sample replay · Historical data"
      : live.source_type === "websocket"
        ? "External stream"
        : obs.diagnostic_reason;
  const next = live.next_round;
  if (next.is_valid) {
    $("liveEstimate").innerHTML = estimates(
      next.probabilities,
      `${sample ? "Replay" : "Round"} #${next.target_round_id}`,
      next.champion_model,
    );
  } else {
    const reason = !connected
      ? "No active stream"
      : next.phase === "FLYING"
        ? "Round in flight"
        : "Waiting for a forecast";
    $("liveEstimate").innerHTML =
      `<div class="hero empty"><div class="kicker">Next round</div><h2>${reason}</h2>
      <p>Forecasts are shown only before a round begins.</p></div>
      <div class="panel"><h2>Session activity</h2><div class="stats">
      <div>Scored rounds<b>${live.running_metrics.total_rounds}</b></div>
      <div>2× hit rate<b>${live.running_metrics.total_rounds ? pct(live.running_metrics.actual_hit_rate_2x) : "—"}</b></div>
      </div><p>${safe(connected ? next.last_received_event : "Connect a source or try the sample replay.")}</p></div>`;
  }
  $("resolved").innerHTML = live.evaluation_history.length
    ? table(
        ["Round", "Forecast ≥ 2×", "Result", "Brier score"],
        [...live.evaluation_history]
          .reverse()
          .map((r) => [
            r.round_id,
            pct(r.predicted_prob_2x),
            r.actual_multiplier.toFixed(2) + "×",
            score(r.brier_error),
          ]),
      )
    : "<p>Completed rounds will appear here.</p>";
  const c = live.collection_progress;
  $("record").textContent = c.is_active
    ? "Stop collection"
    : "Start collection";
  $("record").disabled =
    !c.is_active &&
    !(
      connected &&
      live.source_type === "browser_observer" &&
      obs.parsed_events
    );
  $("limit").disabled = $("hours").disabled = c.is_active;
  $("recording").textContent = c.session_status;
  $("progress").textContent =
    !c.is_active && $("record").disabled
      ? "Collection requires an active browser observer receiving game events."
      : `${c.session_rounds_collected} collected · ${c.valid_records} valid · ${c.rejected_records} rejected · ${c.incomplete_records} incomplete`;
  $("diagnostics").textContent =
    `${obs.diagnostic_reason}\nFrames received  ${obs.frames_received}\nParsed events  ${obs.parsed_events}\nGame socket  ${obs.game_socket_status}`;
  $("liveModels").innerHTML = next.is_valid
    ? modelTable(live.active_prediction.model_predictions)
    : "";
  $("ledger").textContent = JSON.stringify(
    {
      ledger: live.ledger_audit.status,
      violations: live.ledger_audit.violations.length,
      shadow_weights: live.shadow_learner_status.candidate_weights,
      recent_entries: live.recent_ledger_entries
        .slice(-5)
        .map((e) => ({
          round: e.round_id,
          model: e.pre_round_forecast?.selected_model_name,
          result: e.resolution?.actual_multiplier,
        })),
    },
    null,
    2,
  );
}

function updateLive(state) {
  live = state;
  lastUpdate = Date.now();
  $("status").textContent =
    state.status !== "connected"
      ? "Offline"
      : state.source_type === "sample_stream"
        ? "Replay"
        : state.is_live
          ? "Connected"
          : "Waiting";
  $("status").classList.toggle("on", state.is_live);
  if (page === "live") renderLive();
}

function watch() {
  if (stream) return;
  stream = new WebSocket(
    `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/live/ws`,
  );
  stream.onmessage = (e) => updateLive(JSON.parse(e.data));
  stream.onclose = () => {
    stream = null;
    if (page !== "live") return;
    $("status").textContent = "Offline";
    $("liveEstimate").replaceChildren();
    $("liveModels").replaceChildren();
    $("connection").textContent = "Server disconnected. Reconnecting…";
    setTimeout(() => {
      if (page === "live") watch();
    }, 2500);
  };
}

$("source").onchange = () => {
  $("socket").hidden = $("source").value !== "websocket";
};
$("connect").onclick = () =>
  run($("connect"), async () => {
    const disconnect = live?.status === "connected";
    if (
      disconnect &&
      live.collection_progress.is_active &&
      !confirm("Disconnect and interrupt the collection stream?")
    )
      return;
    updateLive(
      await post(disconnect ? "live/disconnect" : "live/connect", {
        source: $("source").value,
        url: $("socket").value,
      }),
    );
  });
$("collection").onsubmit = (event) => {
  event.preventDefault();
  run($("record"), async () => {
    const active = live.collection_progress.is_active;
    if (
      active &&
      !confirm("Finish this session and freeze the collected rounds?")
    )
      return;
    await post(active ? "collection/stop" : "collection/start", {
      duration_hours: Number($("hours").value),
      target_rounds: $("limit").value || null,
    });
    updateLive(await request("live/state"));
  });
};
$("copy").onclick = () =>
  run($("copy"), async () => {
    const response = await fetch("/api/live/observer.js");
    if (!response.ok) throw new Error("Script unavailable.");
    await navigator.clipboard.writeText(
      (await response.text()).replaceAll(
        "http://127.0.0.1:8000",
        location.origin,
      ),
    );
    $("copy").textContent = "Copied";
    setTimeout(() => {
      $("copy").textContent = "Copy observer script";
    }, 2000);
  });

function displayUpload() {
  const f = uploaded.next_round_prediction;
  $("uploaded").innerHTML =
    `<div class="split">${estimates(f.probabilities, "Next round estimate", f.champion_model)}</div>
    <div class="panel"><h2>Model forecasts</h2>${modelTable(uploaded.model_predictions)}</div>
    <div class="panel"><h2>Recent results</h2>${table(
      ["Round", "Timestamp", "Multiplier"],
      [...uploaded.recent_rounds]
        .reverse()
        .map((r) => [r.round_id, r.timestamp, r.multiplier.toFixed(2) + "×"]),
    )}</div>`;
}

async function analyze(file, sample) {
  const buttons = document.querySelectorAll(".upload button");
  if ($("browse").disabled) return;
  message();
  buttons.forEach((b) => (b.disabled = true));
  $("fileStatus").textContent = "Analyzing records…";
  $("uploaded").replaceChildren();
  uploaded = null;
  try {
    if (sample) uploaded = await request("sample?source=" + sample);
    else {
      const body = new FormData();
      body.append("file", file);
      uploaded = await request("upload", { method: "POST", body });
    }
    const f = uploaded.file_summary;
    $("fileStatus").textContent =
      `${f.filename} · ${f.total_rounds} rounds · Last result ${f.latest_multiplier.toFixed(2)}×`;
    displayUpload();
  } catch (error) {
    $("fileStatus").textContent = error.message;
  } finally {
    buttons.forEach((b) => (b.disabled = false));
    $("file").value = "";
  }
}
$("browse").onclick = () => $("file").click();
$("file").onchange = (e) => {
  if (e.target.files.length) analyze(e.target.files[0]);
};
document
  .querySelectorAll("[data-source]")
  .forEach((b) => (b.onclick = () => analyze(null, b.dataset.source)));
$("drop").ondragover = (e) => {
  e.preventDefault();
  $("drop").classList.add("drag");
};
$("drop").ondragleave = () => $("drop").classList.remove("drag");
$("drop").ondrop = (e) => {
  e.preventDefault();
  $("drop").classList.remove("drag");
  if (e.dataTransfer.files.length) analyze(e.dataTransfer.files[0]);
};

async function trainingStatus() {
  const data = await request("training/overnight/status");
  const job = data.training_job;
  $("rollback").disabled =
    !data.approved_version.rollback_version || job.is_training;
  $("preview").disabled = job.is_training;
  $("training").textContent = job.is_training
    ? `${job.job_logs.at(-1)} · ${pct(job.job_progress)}`
    : `Active model — ${data.approved_version.champion_model} · ${data.approved_version.active_version}`;
  clearTimeout(trainingTimer);
  if (job.is_training)
    trainingTimer = setTimeout(() => trainingStatus().catch(message), 2000);
}

$("preview").onclick = () =>
  run($("preview"), async () => {
    const info = await request("training/retrain-preview");
    if (info.insufficient_sample_warning)
      throw new Error("Not enough data for retraining.");
    if (
      !confirm(
        `Retrain six models locally on ${info.final_training_row_count} combined rows?\n${info.split_plan}\nA candidate must pass the promotion checks to replace the baseline.`,
      )
    )
      return;
    $("training").textContent = "Starting local training…";
    $("rollback").disabled = true;
    trainingTimer = setTimeout(() => trainingStatus().catch(message), 1500);
    const result = await post("training/overnight/start", {
      confirmed: true,
      confirmation_token: info.confirmation_token,
    });
    await trainingStatus();
    if (result.status !== "running")
      $("training").textContent +=
        " · " + (result.reason || result.selection_result.reason);
  });
$("rollback").onclick = () =>
  run($("rollback"), async () => {
    if (!confirm("Restore the previous model and checkpoint?")) return;
    await post("training/rollback");
    await trainingStatus();
  });

function navigate() {
  message();
  page = ["live", "models", "import"].includes(location.hash.slice(1))
    ? location.hash.slice(1)
    : "overview";
  document
    .querySelectorAll("main > section")
    .forEach((section) => (section.hidden = section.id !== page));
  document.querySelectorAll("nav a").forEach((a) => {
    if (a.hash === "#" + page) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  if (page === "live") watch();
  else stream?.close();
  if (page === "models") {
    trainingStatus().catch(message);
    research().catch(message);
  }
  if (page === "overview" && report) overview();
  if (page === "import" && uploaded) displayUpload();
  window.scrollTo(0, 0);
}

document.addEventListener("click", (event) => {
  const button = event.target.closest("[data-target]");
  if (!button) return;
  target = button.dataset.target;
  if (page === "overview") overview();
  if (page === "live") renderLive();
  if (page === "import") displayUpload();
  $(page)
    .querySelector('[aria-pressed="true"][data-target]')
    ?.focus({ preventScroll: true });
});
$("range").onclick = (e) => {
  if (!e.target.matches("button") || !report) return;
  range = Number(e.target.textContent);
  for (const b of $("range").children)
    b.setAttribute("aria-pressed", String(b === e.target));
  history();
};
document.querySelector("[data-download]").onclick = () => {
  if (!report) return;
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([JSON.stringify(report, null, 2)], { type: "application/json" }),
  );
  a.download = "stake-replay.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};

document.documentElement.classList.toggle(
  "dark",
  localStorage.getItem("theme") === "dark",
);
$("theme").onclick = () => {
  const dark = document.documentElement.classList.toggle("dark");
  localStorage.setItem("theme", dark ? "dark" : "light");
  $("theme").setAttribute("aria-pressed", String(dark));
};
window.onhashchange = navigate;
navigate();
request("research/stake")
  .then((data) => {
    report = data;
    for (const k of targets) $("metricTarget").add(new Option(label(k), k));
    $("metricTarget").onchange = comparison;
    overview();
    comparison();
  })
  .catch((error) => {
    $("date").textContent = $("splitInfo").textContent = error.message;
    document.querySelector("[data-download]").disabled = true;
  });
async function refresh() {
  try {
    if (page === "live") {
      if (
        !lastUpdate ||
        Date.now() - lastUpdate > 2000 ||
        live?.collection_progress.is_active
      ) {
        updateLive(await request("live/state"));
      }
    } else {
      const state = await request("health");
      if (page !== "live") {
        $("status").textContent = state.live_connected
          ? state.source_type === "sample_stream"
            ? "Replay"
            : "Connected"
          : "Offline";
        $("status").classList.toggle("on", state.live_connected);
      }
    }
  } catch {
    $("status").textContent = "Offline";
    $("status").classList.remove("on");
    $("liveEstimate").replaceChildren();
  } finally {
    setTimeout(refresh, page === "live" ? 2500 : 15000);
  }
}
refresh();
