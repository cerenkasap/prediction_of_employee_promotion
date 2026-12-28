"use strict";
const $ = (id) => document.getElementById(id);
const REPO = "https://github.com/cerenkasap/prediction_of_employee_promotion";

const TYPICAL = {
  region: "region_2", education: "Bachelor's", recruitment_channel: "other", no_of_trainings: 1,
  previous_year_rating: 3, length_of_service: 5, awards_won: 0,
};
const EXAMPLES = [
  ["Top scorer in HR", { department: "HR", avg_training_score: 60 }],
  ["Same score in Technology", { department: "Technology", avg_training_score: 60 }],
  ["Award winner", { department: "Operations", avg_training_score: 66, awards_won: 1, previous_year_rating: 5 }],
  ["First-year analyst", { department: "Analytics", avg_training_score: 86, length_of_service: 1, previous_year_rating: null }],
];

let model;
let request = 0;

const percent = (p) => (p > 0 && p < 0.01 ? "<1%" : p > 0.99 && p < 1 ? ">99%" : `${Math.round(p * 100)}%`);
const region = (name) => name.replace("region_", "Region ");
const capital = (text) => text[0].toUpperCase() + text.slice(1);

function element(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

function fill(select, values, label = (v) => v) {
  select.replaceChildren(...values.map((v) => element("option", { value: v, textContent: label(v) })));
}

function rating() {
  return document.querySelector('input[name="rating"]:checked');
}

function read() {
  const firstYear = $("service").value === "1";
  return {
    department: $("department").value,
    region: $("region").value,
    education: $("education").value || null,
    recruitment_channel: $("channel").value || null,
    no_of_trainings: Number($("trainings").value),
    previous_year_rating: firstYear ? null : Number(rating().value),
    length_of_service: Number($("service").value),
    awards_won: $("award").checked ? 1 : 0,
    avg_training_score: Number($("score").value),
  };
}

function write(employee) {
  $("department").value = employee.department;
  $("region").value = employee.region;
  $("education").value = employee.education ?? "";
  $("channel").value = employee.recruitment_channel ?? "";
  $("trainings").value = employee.no_of_trainings;
  $("service").value = employee.length_of_service;
  $("award").checked = employee.awards_won === 1;
  $("score").value = employee.avg_training_score;
  const rated = employee.previous_year_rating ?? 3;
  document.querySelector(`input[name="rating"][value="${rated}"]`).checked = true;
}

function describe(employee) {
  const years = employee.length_of_service;
  return {
    training_score: `Scored ${employee.avg_training_score}, typical in ${employee.department} is ${Math.round(model.typical_scores[employee.department])}`,
    region: region(employee.region),
    education: employee.education ?? "Education not recorded",
    recruitment_channel: employee.recruitment_channel ? `Recruited: ${employee.recruitment_channel}` : "Recruitment not recorded",
    no_of_trainings: `${employee.no_of_trainings} training${employee.no_of_trainings === 1 ? "" : "s"} taken`,
    previous_year_rating: employee.previous_year_rating === null ? "No rating yet" : `Rated ${employee.previous_year_rating} of 5`,
    length_of_service: `${years} year${years === 1 ? "" : "s"} of service`,
    awards_won: employee.awards_won ? "Won an award" : "No award",
  };
}

function showInputs() {
  const { department } = read();
  const score = $("score");
  const typical = model.typical_scores[department];
  $("score-out").textContent = score.value;
  $("typical").style.setProperty("--at", (typical - score.min) / (score.max - score.min));
  $("typical-label").textContent = `Typical in ${department}: ${Math.round(typical)}`;
  $("service-out").textContent = $("service").value;
  const firstYear = $("service").value === "1";
  $("rating").hidden = firstYear;
  $("no-rating").hidden = !firstYear;
}

function showDrivers(answer, employee) {
  const names = describe(employee);
  const parts = Object.entries(answer.contributions).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const shown = parts.slice(0, 5);
  const rest = parts.slice(5).reduce((sum, [, v]) => sum + v, 0);
  const rows = [...shown.map(([key, v]) => [names[key], v]), ["Everything else", rest]];

  // Both directions share one scale. Room is kept on each side for the number.
  const low = Math.max(0, ...rows.map(([, v]) => -v));
  const high = Math.max(0, ...rows.map(([, v]) => v));
  const span = Math.max(low + high, 0.05);
  const room = 17;
  const unit = (100 - 2 * room) / span;
  const zero = room + low * unit;
  $("drivers").replaceChildren(
    ...rows.map(([name, v]) => {
      const points = Math.round(v * 100);
      const text = Math.abs(v) < 0.005 ? "0" : `${v > 0 ? "+" : "−"}${Math.max(Math.abs(points), 1)}`;
      const bar = element("span", { className: "bar" });
      bar.style.setProperty("--zero", `${zero}%`);
      const size = Math.abs(v) * unit;
      const block = element("i", { className: v >= 0 ? "up" : "down" });
      block.style.left = `${v >= 0 ? zero : zero - size}%`;
      block.style.width = `${size}%`;
      const label = element("b", { textContent: text });
      if (v >= 0) label.style.left = `calc(${zero + size}% + 6px)`;
      else label.style.right = `calc(${100 - zero + size}% + 6px)`;
      bar.append(block, label);
      return element("li", {}, element("span", { className: "name", textContent: name }), bar);
    }),
  );
  $("drivers-note").textContent =
`Percentage points added to or taken from ${percent(answer.average)}, the average for a sample of past employees.`;
}

function show(answer, employee) {
  $("verdict").textContent = answer.suggest_review ? "Suggest a review" : "No review suggested";
  $("mini").textContent = `${percent(answer.probability)} chance. ${$("verdict").textContent}.`;
  $("verdict").classList.toggle("yes", answer.suggest_review);
  $("chance").textContent = percent(answer.probability);
  $("fill").style.width = `${answer.probability * 100}%`;
  $("percentile").textContent = `Scores higher than ${Math.min(answer.percentile, 99)}% of past employees.`;
  showDrivers(answer, employee);
}

function failed(message) {
  $("verdict").textContent = message;
  $("mini").textContent = message;
  $("verdict").classList.remove("yes");
  $("chance").textContent = "–";
  $("fill").style.width = "0";
  $("percentile").textContent = "";
  $("drivers").replaceChildren();
}

async function update() {
  showInputs();
  const mine = ++request;
  const employee = read();
  try {
    const response = await fetch("/explain", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(employee),
    });
    if (!response.ok) throw new Error(response.status);
    const answer = await response.json();
    if (mine === request) show(answer, employee); // Ignore answers to older questions.
  } catch {
    if (mine === request) failed("The model didn't answer. Change a value to try again.");
  }
}

let timer;
function changed() {
  document.querySelectorAll("#examples button").forEach((b) => b.setAttribute("aria-pressed", "false"));
  showInputs();
  clearTimeout(timer);
  timer = setTimeout(update, 180);
}

function dots(id, hits, label) {
  $(id).setAttribute("aria-label", label);
  $(id).replaceChildren(...Array.from({ length: 100 }, (_, i) => element("i", { className: i < hits ? "hit" : "" })));
}

function check({ title, value, max, limit, text, ok, status }) {
  const meter = element("div", { className: "meter" });
  const bar = element("i");
  bar.style.width = `${Math.min((value / max) * 100, 100)}%`;
  const line = element("b");
  line.style.left = `${(limit / max) * 100}%`;
  meter.append(bar, line);
  const digits = value < 0.1 ? 3 : 2;
  const shown = element("p", { className: "value", textContent: `${value.toFixed(digits)} ` });
  shown.append(element("small", { textContent: status ?? (ok ? "✓ passes" : "✕ fails") }));
  if (!ok) shown.lastChild.style.color = "var(--down)";
  return element("div", {}, element("h3", { textContent: title }), shown, meter, element("p", { textContent: text }));
}

function showModel() {
  const { metrics, drift, limits, version } = model;
  $("version").textContent = version;
  if (/^model-v\d+$/.test(version)) {
    $("release").href = `${REPO}/releases/tag/${version}`;
    $("release").hidden = false;
  }
  if (metrics) {
    const right = Math.round(metrics.test.precision * 100);
    $("precision").textContent = right;
    $("recall").textContent = Math.round(metrics.test.recall * 100);
    const random = Math.round(metrics.promotion_rate * 100);
    $("base").textContent = random;
    $("test-rows").textContent = metrics.rows.test.toLocaleString("en");
    dots("dots-random", random, `${random} of 100 dots filled`);
    dots("dots-model", right, `${right} of 100 dots filled`);
  }
  const checks = [];
  if (metrics) {
    checks.push({
      title: "Ranking quality", value: metrics.test.pr_auc, max: 1, limit: limits.min_pr_auc,
      ok: metrics.test.pr_auc >= limits.min_pr_auc,
      text: `PR-AUC, higher is better. Must be at least ${limits.min_pr_auc.toFixed(2)}, and not clearly below the last release.`,
    });
    checks.push({
      title: "Honest probabilities", value: metrics.test.brier, max: 0.1, limit: limits.max_brier,
      ok: metrics.test.brier <= limits.max_brier,
      text: `Brier score, lower is better. Must be at most ${limits.max_brier}.`,
    });
  }
  if (metrics) {
    const even = metrics.lowest_impact_ratio;
    checks.push({
      title: "Even across groups", value: even, max: 1, limit: 0.8, ok: even >= 0.8,
      status: even >= 0.8 ? undefined : "! below target",
      text: "Lowest rate of suggestions for any gender or age group, compared with the highest. Target 0.80. A clear drop blocks a release.",
    });
  }
  if (drift) {
    const worst = Math.max(...Object.values(drift.psi));
    checks.push({
      title: "New data looks familiar", value: worst, max: 0.4, limit: limits.max_psi, ok: drift.status !== "alert",
      text: `Largest shift between past and current employees (PSI), lower is better. Must stay below ${limits.max_psi}.`,
    });
  }
  $("checks").replaceChildren(...checks.map(check));
}

async function start() {
  try {
    const response = await fetch("/model");
    if (!response.ok) throw new Error(response.status);
    model = await response.json();
  } catch {
    failed("The model isn't available right now. Please reload the page.");
    return;
  }
  const { choices } = model;
  const number = (name) => Number(name.split("_")[1]);
  fill($("department"), choices.department);
  fill($("region"), choices.region.sort((a, b) => number(a) - number(b)), region);
  fill($("education"), [...choices.education, ""], (v) => v || "Not recorded");
  fill($("channel"), [...choices.recruitment_channel, ""], (v) => (v ? capital(v) : "Not recorded"));
  fill($("trainings"), [1, 2, 3, 4, 5]);
  $("rating").replaceChildren(
    ...[1, 2, 3, 4, 5].map((v) =>
      element("label", {}, element("input", { type: "radio", name: "rating", value: v }), element("span", { textContent: v })),
    ),
  );
  $("examples").replaceChildren(
    ...EXAMPLES.map(([name, values]) => {
      const button = element("button", { type: "button", textContent: name });
      button.addEventListener("click", () => {
        write({ ...TYPICAL, ...values });
        document.querySelectorAll("#examples button").forEach((b) => b.setAttribute("aria-pressed", String(b === button)));
        clearTimeout(timer);
        update();
      });
      return button;
    }),
  );
  $("mark").style.left = `${model.threshold * 100}%`;
  $("mark-label").textContent = `Review suggested from ${percent(model.threshold)}`;
  $("form").addEventListener("input", changed);
  $("form").addEventListener("submit", (event) => event.preventDefault());
  showModel();
  $("examples").firstChild.click();
}

start();
