"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const os = require("node:os");
const readline = require("node:readline");
const {once} = require("node:events");
const {spawn} = require("node:child_process");
const {chromium} = require("playwright-core");
const output = process.argv[2] ? path.resolve(process.argv[2]) : fs.mkdtempSync(path.join(os.tmpdir(), "recall-ui-"));
fs.mkdirSync(output, {recursive:true});
const directory = fs.mkdtempSync(path.join(os.tmpdir(), "recall-qa-"));
const database = path.join(directory, "test.sqlite");
const failures = [];
let worker, browser, done;
const executablePath = process.env.RECALL_CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe";

async function start() {
  worker = spawn(process.env.RECALL_PYTHON || "python", ["-B", "-m", "studio.service", "--no-browser", "--db", database],
    {cwd: path.resolve(__dirname, ".."), stdio: ["ignore", "pipe", "pipe"], windowsHide: true});
  done = once(worker, "exit");
  worker.stderr.on("data", data => failures.push(data.toString().slice(0, 180)));
  const lines = readline.createInterface({input: worker.stdout});
  for await (const line of lines) if (line.startsWith("http://127.0.0.1:")) return line;
  throw Error("Local process did not open");
}

async function session(link, width, height) {
  const page = await browser.newPage({viewport:{width,height}, locale:"zh-CN"});
  page.setDefaultTimeout(7000);
  page.on("pageerror", error => failures.push(error.message));
  page.on("request", request => {
    if (!request.url().startsWith(new URL(link).origin) && !request.url().startsWith("data:"))
      failures.push("Unexpected external request");
  });
  await page.goto(link);
  await page.locator("#suggestions button").first().waitFor();
  assert.equal(new URL(page.url()).hash, "");
  return page;
}

async function shoot(page, name) {
  await page.mouse.move(1,1);
  await page.locator("#workspace:not([inert])").waitFor();
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
  assert.equal(overflow, 0, name+" overflow");
  await page.screenshot({path:path.join(output, name+".png"), animations:"disabled"});
}
async function api(page, action) {
  const answer = page.waitForResponse(reply => reply.url().endsWith("/api"));
  await action();
  const result = await answer;
  assert.equal(result.status(), 200);
  await page.locator("#workspace:not([inert])").waitFor();
  return result.json();
}
async function stop(page) {
  await page.locator("#stop").click();
  await page.locator("#save").click();
  assert.equal((await done)[0], 0);
  worker = undefined;
  await page.close();
}
async function main() {
  browser = await chromium.launch({executablePath, headless:true});
  let link = await start();
  const page = await session(link, 1400, 990);
  const first = page.locator("article").first();
  await shoot(page, "Home");
  await page.locator("#reviewTab").click();
  const evaluation = await api(page, () => page.locator("#assess").click());
  assert.equal(evaluation.count, 3);
  assert.equal(await page.locator("#score tr").count(), 6);
  await shoot(page, "Review");
  await page.locator("#searchTab").click();
  let evidence = await api(page, () => page.locator("#suggestions button").first().click());
  assert.equal(evidence.trace.conflict, true);
  assert.equal(evidence.trace.initial, "例会记录 · 团队同步");
  assert.equal(evidence.rows[0].uid, "weekly");
  const firstQuestion = evidence.query;
  await shoot(page, "Desktop");
  const options = await page.locator("#mode option").evaluateAll(entries => entries.map(option => option.value));
  for (const mode of [...options.slice(1), "equal"]) {
    const result = await api(page, () => page.locator("#mode").selectOption(mode));
    assert.equal(result.mode, mode);
    assert.equal(result.rows.length, 4);
  }
  await first.getByRole("button", {name:"有用",exact:true}).click();
  await first.getByRole("button",{name:"撤销"}).waitFor();
  await first.getByRole("button",{name:"不相关"}).click();
  await first.locator("button.chosen", {hasText:"不相关"}).waitFor();
  await first.getByRole("button",{name:"撤销"}).click();
  await first.locator("button.chosen").waitFor({state:"detached"});
  await page.getByRole("button",{name:"指出正确来源", exact:false}).click();
  await page.locator("#uid").selectOption("weekly");
  await page.locator("#save").click();
  await first.locator("button.chosen", {hasText:"有用"}).waitFor();
  await first.getByText("来源与教导", {exact:false}).click();
  const openRecord = page.locator("details[open]");
  assert.ok((await openRecord.innerText()).includes(firstQuestion));
  await shoot(page, "Teaching");
  const updated = await api(page, () => openRecord.locator(".record").filter({hasText:firstQuestion}).getByRole("button").click());
  assert.ok(!updated.rows.find(row => row.uid === "weekly").feedback.some(item => item.query === firstQuestion));
  await openRecord.locator(".record").filter({hasText:firstQuestion}).waitFor({state:"detached"});
  await openRecord.getByText("弃用", {exact:true}).click();
  await page.locator("#catalog summary span", {hasText:"已弃用"}).waitFor();
  await page.locator("#searchTab").click();
  evidence = await api(page, () => page.locator("#suggestions button").first().click());
  assert.ok(!evidence.rows.some(row => row.uid === "weekly"));
  await page.locator("#listTab").click();
  await page.locator("details[data-uid=weekly] summary").click();
  await api(page, () => openRecord.getByText("恢复", {exact:true}).click());
  await api(page, () => page.locator("#personal").click());
  assert.equal(await page.locator("#total").innerText(), "0");
  await page.locator("#add").click();
  await page.locator("#session").fill("本地复核 <测试标题>");
  await page.locator("#pointer").fill("归档/复核说明");
  await page.locator("#anchor").fill("记忆系统如何验证来源");
  await page.locator("#note").fill("只显示原文，不上传。");
  await shoot(page, "Entry");
  await api(page, () => page.locator("#save").click());
  await page.locator("#query").fill("怎么样检查之前的资料");
  evidence = await api(page, () => page.locator("#query").press("Enter"));
  assert.equal(evidence.rows.length, 1);
  await first.getByRole("button", {name:"有用"}).click();
  await first.locator("button.chosen").waitFor();
  await stop(page);

  link = await start();
  const small = await session(link, 390, 844);
  await api(small, () => small.locator("#personal").click());
  await small.locator("#listTab").click();
  await small.locator("summary").first().click();
  assert.ok((await small.locator("details").innerText()).includes("怎么样检查之前的资料"));
  await small.getByText("永久删除", {exact:true}).click();
  await api(small, () => small.locator("#save").click());
  assert.equal(await small.locator("details").count(), 0);
  await small.locator("#create").click();
  await small.locator("#projectName").fill("独立项目");
  await api(small, () => small.locator("#save").click());
  assert.equal(await small.locator("#total").innerText(), "0");
  await api(small, () => small.locator("#project").selectOption("示例空间"));
  await api(small, () => small.locator("#suggestions button").first().click());
  await api(small, () => small.locator("#mode").selectOption("adaptive"));
  await shoot(small, "Mobile");
  await small.locator("#listTab").click();
  await small.locator("#reset").click();
  await api(small, () => small.locator("#save").click());
  await stop(small);
  assert.deepEqual(failures, []);
  console.log(JSON.stringify({browser:browser.version(), modes:options, restarts:1,
    feedback:true, deprecation:true, deletion:true, project:true, demo:true, externalPageRequests:0,
    viewports:["1400x990","390x844"], jsErrors:0, review:true, screenshots:6}));
}
main().catch(error => {
  console.error(String(error.stack || error).replace(/http:\/\/127\.0\.0\.1:[^ ]+/g, "[loopback]").slice(0, 1400));
  if (failures.length) console.error(failures.slice(0, 3));
  process.exitCode = 1;
}).finally(async () => {
  if (browser) await browser.close();
  if (worker && worker.exitCode === null) {
    worker.kill();
    await done;
  }
  fs.rmSync(database, {force:true});
  if (!fs.readdirSync(directory).length) fs.rmdirSync(directory);
});
