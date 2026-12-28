// All windows are trailing, with no interpolation of missing losses.
const curveState = {
  axis: "step",
  window: 10,
  term: "loss",
  all: false,
  steady: false,
  secondary: "rate",
};
const ink = ["#355ec4", "#008371", "#bf5520", "#724db1", "#965377", "#008daa", "#8b781e", "#4d5761"];
const seriesSum = (a) => a.reduce((s, n) => s + n, 0);
const axisTitle = {
  step: "Optimizer update",
  minutes: "Elapsed training time (min)",
  tokens: "Cumulative valid tokens (M)",
};
const dimensions = {
  rate: "Valid tokens / s / GPU",
  grad_norm: "Preclip gradient norm",
  duration: "Seconds / update",
  power: "Board power (W / GPU)",
  efficiency: "Valid tokens / kJ",
  gpu: "GPU active (%)",
  lr: "Learning rate",
};
function trainingData(x, j) {
  const raw = x.r.training?.[x.key],
    data = raw || { loss: x.t.loss, step: x.t.loss.map((_, i) => 201 + i) };
  const telemetry = Object.values(x.r.series[x.key] || {});
  const n = data.step.length,
    first = curveState.steady ? 20 : 0;
  let total = 0;
  const tokens = data.valid_tokens?.map((v) => (total += v) / 1e6);
  const axis = { step: data.step, minutes: data.elapsed_s?.map((v) => v / 60), tokens }[curveState.axis];
  const energy = telemetry.length
    ? data.step.map((_, i) => seriesSum(telemetry.map((r) => r[i][6])) / 1000)
    : null;
  function moving(key, i) {
    const start = Math.max(first, i - curveState.window + 1);
    const slice = (a) => a.slice(start, i + 1),
      count = i - start + 1;
    const seconds = raw ? data.elapsed_s[i] - (data.elapsed_s[start - 1] || 0) : null;
    if (key === "duration") return seconds / count;
    if (key === "rate") return seriesSum(slice(data.valid_tokens)) / seconds / data.ranks[i];
    if (key === "efficiency")
      return energy ? seriesSum(slice(data.valid_tokens)) / seriesSum(slice(energy)) : null;
    if (key === "power" || key === "gpu") {
      if (!telemetry.length) return null;
      let sum = 0,
        weight = 0;
      for (const t of telemetry)
        for (const r of slice(t)) {
          sum += r[key === "power" ? 0 : 2] * r[5];
          weight += r[5];
        }
      return sum / weight;
    }
    if (data[key]?.[i] == null) return null;
    const values = slice(data[key]).filter(Number.isFinite);
    return seriesSum(values) / values.length;
  }
  function points(key) {
    if (!axis || (!raw && key !== "loss")) return [];
    return axis
      .map((u, i) => ({ x: u, y: moving(key, i), step: i + 201, count: data[key + "_count"]?.[i] }))
      .slice(first);
  }
  return { x, name: (j < 2 ? "AB"[j] + " · " : "") + x.name, color: ink[j], points };
}
function curveChart(id, title, units, lines, caption) {
  const target = $(id);
  lines = lines.filter((l) => l.values.some((p) => Number.isFinite(p.y)));
  if (!lines.length) {
    target.innerHTML = `<h2>${esc(title)}</h2><small>No measurements for this selection.</small>`;
    return;
  }
  const w = Math.max(350, target.clientWidth - 34),
    left = 60,
    right = units.length === 2 ? 67 : 20,
    top = 35,
    h = 225,
    bottom = top + h;
  const xValues = lines.flatMap((l) => l.values.map((p) => p.x));
  const x0 = Math.min(...xValues),
    x1 = Math.max(...xValues),
    X = (x) => left + ((x - x0) / (x1 - x0)) * (w - left - right);
  const yRange = units.map((_, k) => {
    const ys = lines
      .filter((l) => (l.side || 0) === k)
      .flatMap((l) => l.values.map((p) => p.y))
      .filter(Number.isFinite);
    let lo = Math.min(...ys),
      hi = Math.max(...ys);
    if (id === "difference") {
      lo = Math.min(0, lo);
      hi = Math.max(0, hi);
    }
    const pad = (hi - lo || Math.abs(hi) || 1) * 0.07;
    return [lo >= 0 ? Math.max(0, lo - pad) : lo - pad, hi + pad];
  });
  const Y = (y, k = 0) => top + (h * (yRange[k][1] - y)) / (yRange[k][1] - yRange[k][0]);
  const num = (v) => (Math.abs(v) < 0.001 && v !== 0 ? v.toExponential(1) : String(+v.toPrecision(4)));
  const text = (x, y, t, anchor = "middle", fill = "#486075", size = 11) =>
    `<text x="${x}" y="${y}" fill="${fill}" font-size="${size}" text-anchor="${anchor}">${esc(t)}</text>`;
  const rule = (x, y, x2, y2, color = "#dce4eb") =>
    `<line x1="${x}" y1="${y}" x2="${x2}" y2="${y2}" stroke="${color}"/>`;
  let svg = `<rect width="${w}" height="${bottom + 60}" fill="white"/>`;
  units.forEach((label, k) => {
    const color = units.length === 2 ? lines[k].color : "#263f53";
    svg += text(k ? w - 5 : 4, 16, label, k ? "end" : "start", color, w < 450 ? 10 : 12);
    const [a, b] = yRange[k];
    for (let i = 0; i <= 5; i++) {
      const value = a + ((b - a) * i) / 5,
        y = bottom - (h * i) / 5;
      if (!k) svg += rule(left, y, w - right, y);
      svg += text(k ? w - right + 6 : left - 7, y + 4, num(value), k ? "start" : "end", color);
    }
  });
  if (id === "difference") svg += rule(left, Y(0), w - right, Y(0), "#98a6b3");
  if (!curveState.steady && curveState.axis === "step") {
    svg += `<rect x="${left}" y="${top}" width="${X(220) - left}" height="${h}" fill="#e6a94a" opacity=".14"/>`;
    svg += rule(X(220), top, X(220), bottom, "#d7993a");
  }
  let ticks =
    curveState.axis === "step"
      ? curveState.steady
        ? [221, 250, 300, 350, 400]
        : [201, 250, 300, 350, 400]
      : Array.from({ length: 5 }, (_, i) => x0 + ((x1 - x0) * i) / 4);
  for (const n of ticks) svg += text(X(n), bottom + 19, num(n));
  svg += text((left + w - right) / 2, bottom + 43, axisTitle[curveState.axis], "middle", "#213a50", 12);
  lines.forEach((l, i) => {
    let path = "",
      cmd = "M";
    for (const p of l.values) {
      if (!Number.isFinite(p.y)) {
        cmd = "M";
        continue;
      }
      path += cmd + X(p.x).toFixed(2) + " " + Y(p.y, l.side).toFixed(2) + " ";
      cmd = "L";
    }
    svg += `<path d="${path}" stroke="${l.color}" stroke-width="${i < 2 ? 2 : 1.5}" fill="none" stroke-linejoin="round" ${l.dashed ? 'stroke-dasharray="6 3"' : ""}/>`;
  });
  const legend = lines
    .map((l) => `<b style="color:${l.color}">${l.dashed ? "┅" : "━"} ${esc(l.name)}</b>`)
    .join("　");
  target.innerHTML = `<div class="toolbar"><h2>${esc(title)}</h2><button>↓ SVG</button></div><div style="font-size:12px;margin-bottom:10px">${legend}</div>
 <svg viewBox="0 0 ${w} ${bottom + 53}" style="width:100%;cursor:crosshair;font-family:system-ui" role="img" aria-label="${esc(title)}">${svg}<g></g></svg><output></output><small>${esc(caption)}</small>`;
  const el = target.querySelector("svg");
  el.onpointermove = (e) => {
    let cursor = Math.max(
      left,
      Math.min(w - right, ((e.clientX - el.getBoundingClientRect().left) * w) / el.clientWidth),
    );
    let marks = rule(cursor, top, cursor, bottom, "#658394");
    target.querySelector("output").textContent = lines
      .map((l) => {
        const nearest = l.values.reduce((p, q) =>
          Math.abs(X(q.x) - cursor) < Math.abs(X(p.x) - cursor) ? q : p,
        );
        if (cursor > X(l.values.at(-1).x) + 1 || cursor < X(l.values[0].x) - 1) return l.name + " —";
        if (Number.isFinite(nearest.y))
          marks += `<circle cx="${X(nearest.x)}" cy="${Y(nearest.y, l.side)}" r="4" fill="${l.color}" stroke="white"/>`;
        return `${l.name} · u${nearest.step} · ${Number.isFinite(nearest.y) ? num(nearest.y) : "—"}${nearest.count != null ? " (n=" + nearest.count + ")" : ""}`;
      })
      .join("   /   ");
    el.querySelector("g").innerHTML = marks;
  };
  target.querySelector("button").onclick = () => {
    const footer = [
      caption,
      ...lines.map(
        (l) =>
          l.name +
          (id === "dual" ? "" : " · " + units[l.side || 0]) +
          (l.x ? " · " + layout(l.x.r) + " · " + (l.x.r.jobs[l.x.key] || l.x.r.path) : ""),
      ),
    ];
    const exportWidth = Math.max(650, w, ...footer.map((s) => s.length * 8 + 32));
    const result = `<svg xmlns="http://www.w3.org/2000/svg" width="${exportWidth}" height="${bottom + 155 + footer.length * 20}" font-family="sans-serif"><rect width="100%" height="100%" fill="white"/>${text(14, 25, title, "start", "#122e42", 18)}${text(14, 47, "OpenFold3  /  " + curveState.window + "-update trailing window   /   " + (curveState.steady ? "221–400" : "201–400"), "start")}<g transform="translate(${(exportWidth - w) / 2},60)">${svg}</g>${footer.map((s, i) => text(14, bottom + 135 + i * 20, s, "start", i ? lines[i - 1].color : "#486075", 12)).join("")}</svg>`;
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([result], { type: "image/svg+xml" }));
    link.download = "openfold3-" + id + ".svg";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 5000);
  };
}
function trainingView(A, B) {
  const state = curveState,
    selection = [A, B];
  if (state.all)
    for (const a of Object.keys(B.r.timing)) {
      if (a !== B.a && !(a === A.a && A.i === B.i && A.n === B.n)) selection.push(unpack([B.i, a, B.n]));
    }

  const terms = { loss: "Training loss" };
  for (const x of selection)
    for (const key of Object.keys(x.r.training?.[x.key] || {}))
      if (key.endsWith("_loss")) terms[key] = key.replaceAll("_", " ");
  if (!terms[state.term]) state.term = "loss";
  const control = (name, label, opts) =>
    `<label>${label}<br><select id="curve-${name}">${options(Object.entries(opts), state[name])}</select></label>`;
  const choices = Object.fromEntries(
    Object.entries(dimensions).filter(([k]) => B.infra || !["power", "gpu", "efficiency"].includes(k)),
  );
  if (!choices[state.secondary]) state.secondary = "rate";
  const rows = selection.map((x) => x.r.training?.[x.key]);
  const available = rows.every(Boolean);
  if (!available) state.axis = "step";
  const runs = selection.map(trainingData);
  const panel = (id) => `<section id="${id}"></section>`;
  $("body").innerHTML =
    `<section><div class="toolbar"><h2>Training curves · H100</h2>${links(B.r, (k) => k === "training.csv")}</div>
 <div class="toolbar">${control("axis", "Horizontal axis", available ? axisTitle : { step: axisTitle.step })}${control("term", "Loss component", terms)}${control("window", "Trailing window", { 1: "Raw", 5: "5 updates", 10: "10 updates", 20: "20 updates" })}
 <label><input type="checkbox" id="steady" ${state.steady ? "checked" : ""}> Hide warmup</label><label><input type="checkbox" id="all" ${state.all ? "checked" : ""}> Include B’s suite</label></div>
 <small>Updates 201–400 from a resumed checkpoint. ${!state.steady && state.axis === "step" ? "Amber marks 20 warmup updates. " : ""}Hover for nearest observations. Loss counts refer to the current update. Short continuations cannot establish convergence.</small></section>
 ${panel("objective")}
 <section><div class="toolbar"><h2>Loss and system behavior · B</h2>${control("secondary", "Right axis", choices)}</div><div id="dual"></div></section>
 ${A.i === B.i && A.n === B.n && state.axis === "step" ? panel("difference") : ""}
 <div class="grid">${["gradient", "speed", "cadence", "energy"].map(panel).join("")}</div>
 <section style="margin-top:14px"><h2>How to read the curves</h2>
 <p>Each loss point averages reporting samples across ranks. The trailing mean weights updates equally. Missing terms are gaps. Gradient norm is measured before clipping.</p>
 <p>Elapsed time is the largest cumulative trainer duration across ranks. Speed divides actual valid tokens by elapsed seconds and GPU count over the selected window. Energy sums GPU board counters across ranks. The official timing remains the synchronized 180-update measurement under Performance.</p>
 <small>${selection.map((x, i) => esc(runs[i].name + " · " + layout(x.r) + " · " + (x.r.jobs[x.key] || x.r.path))).join(" / ")}</small></section>`;
  for (const k of ["axis", "term", "window", "secondary", "steady", "all"]) {
    $(["steady", "all"].includes(k) ? k : "curve-" + k).onchange = (e) => {
      state[k] =
        e.target.type === "checkbox"
          ? e.target.checked
          : k === "window"
            ? +e.target.value
            : e.target.value;
      render();
    };
  }
  function plot(id, title, key, unit, caption) {
    const lines = runs.map((r) => ({ ...r, values: r.points(key) }));
    curveChart(id, title, [unit], lines, caption);
  }
  plot(
    "objective",
    "Loss trajectory",
    state.term,
    terms[state.term],
    "Lower loss on a minibatch does not establish better validation quality.",
  );
  if ($("difference")) {
    const ref = runs[0].points(state.term);
    const diff = runs[1]
      .points(state.term)
      .map((p, i) => ({ ...p, y: p.y == null || ref[i].y == null ? null : p.y - ref[i].y }));
    curveChart(
      "difference",
      "Matched loss difference",
      ["Δ " + terms[state.term]],
      [
        {
          name:
            B.name +
            " − " +
            A.name +
            " · " +
            layout(B.r) +
            " · " +
            (B.r.jobs[B.key] ? B.r.jobs[B.key] + " / " + A.r.jobs[A.key] : B.r.path),
          color: "#754797",
          values: diff,
        },
      ],
      "Above zero means B has higher loss on the same update.",
    );
  }
  const b = runs[1],
    other = b.points(state.secondary);
  if (
    other.some((p) => Number.isFinite(p.y)) &&
    b.points(state.term).some((p) => Number.isFinite(p.y))
  ) {
    curveChart(
      "dual",
      B.name + " · " + layout(B.r) + " · " + (B.r.jobs[B.key] || B.r.path),
      [terms[state.term], dimensions[state.secondary]],
      [
        { name: terms[state.term] + " · left", values: b.points(state.term), color: colors[1] },
        {
          name: dimensions[state.secondary] + " · right",
          values: other,
          color: "#b14b16",
          side: 1,
          dashed: true,
        },
      ],
      "Axes scale independently. Aligned changes do not imply causation.",
    );
  } else $("dual").textContent = "No paired measurements for B.";
  plot(
    "gradient",
    "Gradient stability",
    "grad_norm",
    dimensions.grad_norm,
    "Mean preclip norm across training samples.",
  );
  plot(
    "speed",
    "Throughput per GPU",
    "rate",
    dimensions.rate,
    "Includes padding effects through the valid-token count.",
  );
  plot(
    "cadence",
    "Training cadence",
    "duration",
    dimensions.duration,
    "Includes host-side training overhead.",
  );
  plot(
    "energy",
    "Energy efficiency",
    "efficiency",
    dimensions.efficiency,
    "Higher is better. Requires rank-level GPU counters.",
  );
}
