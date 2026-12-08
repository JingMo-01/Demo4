"use strict";
const model = globalThis.DDX_MODEL;
const ui = id => document.getElementById(id);
const values = {};
const labels = Object.fromEntries(model.classes.map(d => [d.id, d.label]));
const evidenceInputs = {};
let active;
const percent = number => (number * 100).toFixed(2) + "%";

function rank(evidence) {
  const scored = model.classes.map(disease => {
    const factors = Object.entries(evidence).map(([key, state]) => {
      const positive = disease.positive[key];
      return state === 1 ? positive : 1 - positive;
    });
    const logScore = factors.reduce((sum, term) => sum + Math.log(term), Math.log(disease.prior));
    return { disease, logScore, factors };
  });
  const peak = Math.max(...scored.map(result => result.logScore));
  const sum = scored.reduce((total, result) => total + Math.exp(result.logScore - peak), 0);
  return scored.map(result => ({
    ...result, posterior: Math.exp(result.logScore - peak) / sum
  })).sort((a, b) => b.posterior - a.posterior);
}

function render() {
  const known = Object.fromEntries(model.features.filter(f => values[f.id] !== undefined)
    .map(f => [f.id, values[f.id]]));
  const count = Object.keys(known).length;
  ui("progress").textContent = count ? "已知证据 " + count + " / " + model.features.length : "还未加入证据，显示训练集先验";
  ui("rank").replaceChildren();
  ui("factors").replaceChildren();
  for (const item of rank(known)) {
    const block = document.createElement("div");
    block.className = "result";
    const title = document.createElement("div");
    title.className = "result-title";
    const name = document.createElement("span");
    name.textContent = item.disease.label;
    const score = document.createElement("span");
    score.textContent = percent(item.posterior);
    title.append(name, score);
    const bar = document.createElement("div");
    bar.className = "bar";
    bar.setAttribute("aria-hidden", "true");
    const segment = document.createElement("span");
    segment.style.width = percent(item.posterior);
    bar.append(segment);
    block.append(title, bar);
    ui("rank").append(block);
    const calculation = document.createElement("p");
    calculation.textContent = item.disease.label + "："
      + [item.disease.prior, ...item.factors].map(x => x.toFixed(4)).join(" × ")
      + " → " + percent(item.posterior);
    ui("factors").append(calculation);
  }
  ui("next").disabled = ui("all").disabled = count === model.features.length;
  const original = model.features.every(f => values[f.id] === active.evidence[f.id]);
  ui("truth").textContent = original ? "数据集标签：" + labels[active.truth] : "读入完整原始证据后显示数据集标签";
}

for (const feature of model.features) {
  const row = document.createElement("label");
  row.className = "row";
  const title = document.createElement("span");
  title.textContent = feature.label;
  const select = document.createElement("select");
  for (const [value, label] of [["", "未知"], ["1", "有"], ["0", "无"]]) {
    select.add(new Option(label, value));
  }
  select.addEventListener("change", () => {
    if (select.value === "") delete values[feature.id];
    else values[feature.id] = Number(select.value);
    render();
  });
  evidenceInputs[feature.id] = select;
  row.append(title, select);
  ui("evidence").append(row);
}

function setValue(key, value) {
  values[key] = value;
  evidenceInputs[key].value = String(value);
}
function clearEvidence() {
  for (const key of Object.keys(evidenceInputs)) {
    delete values[key];
    evidenceInputs[key].value = "";
  }
  render();
}
function changeCase() {
  active = model.cases[Number(ui("case").value)];
  ui("case-ref").textContent = "来源：DDXPlus test.csv 第 " + active.line + " 行";
  clearEvidence();
}
model.cases.forEach((item, index) => ui("case").add(new Option("病例 " + (index + 1) + " · 测试集第 " + item.line + " 行", index)));
ui("case").addEventListener("change", changeCase);
ui("next").addEventListener("click", () => {
  const next = active.order.find(key => values[key] === undefined);
  if (next !== undefined) setValue(next, active.evidence[next]);
  render();
});
ui("all").addEventListener("click", () => {
  for (const key of active.order) setValue(key, active.evidence[key]);
  render();
});
ui("reset").addEventListener("click", clearEvidence);
changeCase();

