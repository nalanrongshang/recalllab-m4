"use strict";
const byId = id => document.getElementById(id);
const initialSecret = location.hash.slice(1);
if (initialSecret) {
  sessionStorage.setItem("recall-session", initialSecret);
  history.replaceState(null, "", "/");
}
const secret = sessionStorage.getItem("recall-session") || "";
const demoName = "示例空间";
const personalName = "我的项目";
const hints = {
  equal: "按语义和关键词综合查找。建议从此模式开始。",
  affine: "按学到的 15 项证据权重排序。适合需求集中的大库，只有一条问法的来源可能被压低。",
  retention: "实验模式：训练时提高已可见单条来源的权重。检索时没有人工保位规则。",
  pin_affine: "工程对照：保留语义＋词项前四中单条来源的位置，其余由轻量模型补齐。",
  adaptive: "实验模式：在前 64 个候选中重新排序。冷门、刚加入的来源可能被排低。",
  gate: "实验模式：初始和更新后的首选不同时，模型判断是否保留旧选择。",
  linear: "实验对照：用线性模型在新旧首选之间选择。",
  plain: "实验模式：用记忆中的每条问法和相互支持程度排序。",
  guard: "实验对照：训练时加强保护原本正确的样本，可能挡住新经验。",
  bm25: "只比较重合词项；没有重合时不显示候选。无需语义模型。",
  initial: "只读初始问法，不使用后来确认的教导。"
};
let current, activeView = "search", response, saving, busy = false, messageTimer;
function make(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  if (className) element.className = className;
  return element;
}
function control(text, action, className) {
  const button = make("button", text, className);
  button.type = "button";
  button.addEventListener("click", action);
  return button;
}
function message(text) {
  const element = byId("message");
  element.textContent = text;
  element.hidden = false;
  clearTimeout(messageTimer);
  messageTimer = setTimeout(() => {element.hidden = true;}, 5000);
}
async function post(action, data = {}) {
  const request = await fetch("/api", {
    method: "POST", headers: {"Content-Type": "application/json", "X-Recall": secret},
    body: JSON.stringify({project: current?.project || demoName, action, ...data})
  }).catch(() => {throw Error("服务已关闭，请双击启动文件重新打开。");});
  const value = await request.json();
  if (!request.ok) throw Error(value.error || "请求未完成");
  return value;
}
async function run(work) {
  if (busy) return;
  busy = true;
  byId("workspace").inert = true;
  byId("save").disabled = true;
  try {
    await work();
  } catch (error) {
    if (byId("dialog").open) byId("dialog").close();
    message(error.message);
  } finally {
    byId("workspace").inert = false;
    byId("save").disabled = false;
    busy = false;
  }
}
function field(name, title, placeholder, maximum, type = "input", required = true) {
  const label = make("label", title);
  label.htmlFor = name;
  const input = make(type);
  input.name = input.id = name;
  input.required = required;
  if (type !== "select") {
    input.placeholder = placeholder;
    input.maxLength = maximum;
    input.autocomplete = "off";
  }
  if (type === "textarea") input.rows = 3;
  return [label, input];
}
function modal(title, elements, saveText, callback) {
  byId("dialogTitle").textContent = title;
  byId("fields").replaceChildren(...elements);
  byId("save").textContent = saveText;
  saving = callback;
  byId("dialog").showModal();
  byId("fields").querySelector("input, select, textarea")?.focus();
}
byId("editor").onsubmit = event => {
  event.preventDefault();
  const data = Object.fromEntries(new FormData(event.currentTarget));
  run(async () => {
    await saving(data);
    byId("dialog").close();
  });
};
byId("cancel").onclick = byId("close").onclick = () => byId("dialog").close();

function blank(title, description) {
  const block = make("div", undefined, "blank");
  block.append(make("h3", title), make("p", description));
  return block;
}
function view(mode) {
  activeView = mode;
  const search = mode === "search";
  const review = mode === "review";
  byId("searchTab").classList.toggle("on", search);
  byId("listTab").classList.toggle("on", mode === "list");
  byId("reviewTab").classList.toggle("on", review);
  byId("review").hidden = !review;
  byId("searchView").hidden = !search;
  byId("library").hidden = mode !== "list";
  byId("eyebrow").textContent = search ? "来源检索" : review ? "本地回放" : "本地资料";
  byId("heading").textContent = search ? "想找回什么？" : review ? "记忆自测" : "记忆库";
  if (mode === "list") renderCatalog();
}
function options(select, choices, value) {
  select.replaceChildren(...choices.map(([key, title]) => new Option(title, key)));
  select.value = value;
}
function showState(state) {
  current = state;
  byId("score").replaceChildren();
  const entries = current.rows.filter(item => !item.hidden);
  options(byId("project"), state.projects.map(name => [name, name]), state.project);
  if (!byId("mode").options.length) {
    const sections = [["常用", ["equal", "affine", "retention", "pin_affine"]], ["对照实验", Object.keys(state.modes).slice(4)]];
    for (const [label, names] of sections) {
      const group = make("optgroup");
      group.label = label;
      group.append(...names.map(name => new Option(state.modes[name], name)));
      byId("mode").append(group);
    }
  }
  byId("help").textContent = hints[byId("mode").value];
  byId("total").textContent = entries.length;
  byId("stats").replaceChildren(
    make("strong", entries.length+" 条可用来源"),
    make("div", entries.reduce((total, row) => total+row.feedback.filter(item => item.label === "有用").length, 0)+" 次正向教导"),
    make("div", (current.rows.length-entries.length)+" 条已弃用")
  );
  byId("language").value = state.language;
  byId("demoHint").hidden = !state.demo;
  byId("reset").hidden = !state.demo;
  byId("suggestions").replaceChildren(...state.suggestions.map(query => control(query, () => {
    byId("query").value = query;
    run(() => search(query));
  })));
  if (activeView === "list") renderCatalog();
}
async function switchProject(project, action = "state") {
  const state = await post(action, {project});
  response = null;
  byId("message").hidden = true;
  byId("query").value = "";
  byId("filter").value = "";
  byId("mode").value = "equal";
  showState(state);
  view("search");
  renderResults();
}
async function change(action, data, notice) {
  showState(await post(action, data));
  if (response && activeView === "search") await search(response.query);
  else {
    response = null;
    renderResults();
  }
  if (notice) message(notice);
}
function teach(uid, query, label) {
  return change("feedback", {uid, query, label},
    !label ? "已撤销本次反馈" : label === "有用" ? "已确认问法，并重新检索" : "已记录评价，不增加检索权重");
}
function choose(query) {
  const [label, input] = field("uid", "正确来源", "", 0, "select");
  const choices = current.rows.filter(row => !row.hidden).map(row => [row.uid, row.session+" · "+row.pointer]);
  options(input, choices, choices[0]?.[0]);
  modal("指出正确来源", [make("p", query), label, input,
    make("p", "把这次问法绑定到所选来源。不撤销其他来源的独立评价。", "muted")],
    "确认教导", data => teach(data.uid, query, "有用"));
}
function renderResults() {
  const target = byId("results");
  target.replaceChildren();
  const available = current.rows.some(item => !item.hidden);
  if (!available) {
    target.append(blank("还没有可用来源", "点击「记一条」，录入会话标题、原件位置和最初问法。"));
    return;
  }
  if (!response) {
    target.append(blank("一个入口，多种问法", "点「有用」会把本次提问记为另一个入口。下次换个说法也能尝试找到同一份资料。"));
    return;
  }
  const result = response;
  const trace = result.trace;
  if (trace) {
    const box = make("div", undefined, "trace");
    for (const [name, value] of [["仅初始问法", trace.initial], ["加上教导", trace.updated], ["当前首选", trace.chosen]]) {
      const column = make("div");
      column.append(make("small", name), make("span", value));
      box.append(column);
    }
    target.append(box);
    if (trace.promoted) target.append(make("p", "新旧首选不同，本次仲裁保留了原有来源。", "muted"));
  }
  if (result.truncated) target.append(make("p", "已达到短问法上限：只比较前 32 个词元。", "muted"));
  const heading = make("div", undefined, "summary");
  heading.append(make("strong", result.rows.length+" 条候选 · 请核对原件"),
                 control("指出正确来源 →", () => choose(result.query)));
  target.append(heading);
  if (!result.rows.length) target.append(blank("未找到重合词项", "可更换排序模式，或直接指出正确来源。"));
  for (const row of result.rows) {
    const entry = current.rows.find(item => item.uid === row.uid);
    if (!entry) continue;
    const status = entry.feedback.find(item => item.query === result.query)?.label;
    const card = make("article", undefined, row.rank === 1 ? "card first" : "card");
    card.dataset.uid = row.uid;
    const ticket = make("div", undefined, "ticket");
    const text = make("div");
    text.append(make("h3", row.session), make("p", row.pointer, "pointer"));
    ticket.append(make("span", String(row.rank).padStart(2, "0"), "num"), text);
    if (row.keys) ticket.append(make("span", row.keys+" 个新问法", "pill"));
    card.append(ticket);
    if (row.note) card.append(make("p", row.note, "excerpt"));
    card.append(make("p", "原始问法 · "+row.anchor, "key"));
    if (row.teaching) card.append(make("p", "相近教导 · "+row.teaching, "key learned"));
    const feedback = make("div", undefined, "feedback");
    for (const label of ["有用", "不相关", "无用"]) {
      const action = control(label, () => run(() => teach(row.uid, result.query, label)), status === label ? "chosen" : "");
      action.setAttribute("aria-pressed", String(status === label));
      feedback.append(action);
    }
    if (status) feedback.append(control("撤销", () => run(() => teach(row.uid, result.query, null))));
    feedback.append(control("来源与教导 →", () => {
      byId("filter").value = "";
      view("list");
      const details = Array.from(byId("catalog").children).find(child => child.dataset.uid === row.uid);
      if (details) {
        details.open = true;
        details.scrollIntoView({block: "center"});
      }
    }, "source"));
    card.append(feedback);
    target.append(card);
  }
  target.append(make("p", "「有用」会补充问法；其他评价只记录，不做负向训练。相近教导用于核对，不代表模型的因果解释。", "muted"));
}
async function search(query) {
  query = query.trim();
  if (!query) return;
  byId("query").value = query;
  byId("find").textContent = "查找中…";
  response = null;
  byId("results").replaceChildren();
  try {
    response = await post("search", {query, mode: byId("mode").value});
    renderResults();
  } finally {
    byId("find").textContent = "找一找 ↵";
  }
}
function renderCatalog() {
  const catalog = byId("catalog");
  const filter = byId("filter").value.trim().toLowerCase();
  catalog.replaceChildren();
  for (const row of current.rows) {
    if (filter && ![row.session, row.anchor, row.pointer].some(text => text.toLowerCase().includes(filter))) continue;
    const details = make("details");
    details.dataset.uid = row.uid;
    const title = make("summary", row.session);
    title.append(make("span", row.hidden ? "已弃用" : row.feedback.length+" 次反馈", "pill"));
    details.append(title, make("p", row.pointer, "pointer"), make("p", "原始问法 · "+row.anchor, "key"));
    if (row.note) details.append(make("p", row.note, "excerpt"));
    for (const judgment of row.feedback) {
      const record = make("div", undefined, "record");
      record.append(make("span", judgment.query), make("small", judgment.label), control("撤销", () => run(async () => {
        await teach(row.uid, judgment.query, null);
        const refreshed = Array.from(catalog.children).find(item => item.dataset.uid === row.uid);
        if (refreshed) refreshed.open = true;
      })));
      details.append(record);
    }
    const flags = make("div", undefined, "flags");
    flags.append(control(row.hidden ? "恢复" : "弃用", () => run(() =>
      change("visibility", {uid: row.uid, hidden: !row.hidden}, row.hidden ? "已恢复" : "已从候选中移除"))));
    flags.append(control("永久删除", () => modal("永久删除来源？", [
      make("p", row.session), make("p", "删除原始问法、摘录和全部教导，无法撤销。若只想停止召回，请选择弃用。", "muted")
    ], "确认删除", () => change("forget", {uid: row.uid}, "来源与全部反馈已删除")), "danger"));
    details.append(flags);
    catalog.append(details);
  }
  if (!catalog.children.length) catalog.append(blank("暂无匹配来源", "清空筛选或点击「记一条」。"));
}

byId("query").onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    byId("searchForm").requestSubmit();
  }
};
byId("query").oninput = () => {
  if (response && byId("query").value.trim() !== response.query) {
    response = null;
    renderResults();
  }
};
byId("searchForm").onsubmit = event => {
  event.preventDefault();
  run(() => search(byId("query").value));
};
byId("mode").onchange = () => {
  byId("help").textContent = hints[byId("mode").value];
  if (byId("query").value.trim()) run(() => search(byId("query").value));
};
byId("language").onchange = () => run(() =>
  change("language", {language: byId("language").value}, "已切换此项目的编码语言"));
byId("project").onchange = () => run(() => switchProject(byId("project").value));
byId("personal").onclick = () => run(() => switchProject(personalName));
byId("filter").oninput = renderCatalog;
byId("listTab").onclick = () => view("list");
byId("reviewTab").onclick = () => view("review");
byId("assess").onclick = () => run(async () => {
  const area = byId("score");
  area.replaceChildren(make("p", "正在本机分组回放…", "muted"));
  let audit;
  try {
    audit = await post("assess");
  } finally {
    area.replaceChildren();
  }
  if (!audit.count) {
    area.append(blank("还没有可测试的问法", "至少需要两条可用来源，以及一个没有与原件重复、只确认给一个来源的新问法。"));
    return;
  }
  const heading = make("h3", audit.count+" 条待测问法 · "+audit.sources+" 个可用来源");
  const table = make("table");
  const titles = make("tr");
  for (const title of ["模式", "首位对", "前四有", "找回 / 退步"]) titles.append(make("th", title));
  table.append(titles);
  for (const [mode, row] of Object.entries(audit.outcomes)) {
    const line = make("tr");
    for (const cell of [current.modes[mode], row.first, row.four, row.gained+" / "+row.lost]) line.append(make("td", cell));
    table.append(line);
  }
  area.append(heading, table, make("p", "数字为命中条数。找回和退步以仅初始问法的首位为准。实际分为 "+
    audit.folds+" 组；另排除 "+audit.excluded+" 条与原件重复或归属冲突的问法。", "muted"));
  area.append(make("p", "只反映你已确认的例子，不代表将来所有提问。只有四个或更少入口时，前四覆盖没有区分力。", "muted"));
  if (audit.missed.length) area.append(make("h3", "语义＋词项首位未命中的例子", "missed"));
  for (const item of audit.missed) {
    const row = make("div", undefined, "card");
    row.append(make("strong", item.query), make("p", "确认给："+item.expected, "key learned"),
               make("p", "实际首选："+item.proposed, "key"));
    area.append(row);
  }
});
byId("searchTab").onclick = () => view("search");
byId("create").onclick = () => modal("新建项目", field("projectName", "名称", "例如：脚本实验", 72),
  "进入项目", data => switchProject(data.projectName.trim(), "project"));
byId("add").onclick = () => modal("记一条来源", [
  make("p", "保存到「"+current.project+"」"+(current.demo ? "。重置示例会清除此条。" : "。"), "muted"),
  ...field("session", "来源会话标题", "例如：周报格式定稿", 150),
  ...field("pointer", "原件位置", "文档路径、章节或会话位置，不会自动打开", 512),
  ...field("anchor", "原始问法", "用于检索。尽量简短，只使用前 32 个词元。", 1024),
  ...field("note", "经验或摘录（可选）", "只用于核对，不参与排序", 8192, "textarea", false)
], "保存", data => change("add", data, "已保存到「"+current.project+"」"));
byId("reset").onclick = () => modal("重置示例空间？", [
  make("p", "这会清空示例空间里的自建来源和所有反馈，不影响其他项目。")],
  "重置示例", () => change("reset", {}, "示例已重置"));
byId("stop").onclick = () => modal("关闭本地服务？", [make("p", "已保存内容不会丢失。下次请重新双击启动文件。")],
  "退出", async () => {
    await post("stop");
    sessionStorage.removeItem("recall-session");
    byId("workspace").replaceChildren(blank("已退出", "可以关闭此页面。"));
  });
run(() => switchProject(demoName));
