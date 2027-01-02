// What was collected goes to Hugging Face by itself. uploads.py decides when, this tells it.

const FAILURES = {
  no_task: () => "這一輪沒有填任務，所以沒有上傳",
  login: () => "Hugging Face 的登入失效了",
  account: () => `這台電腦登入的不是 ${app.console.upload.account}`,
  forbidden: () => "Hugging Face 不讓這次登入寫入",
  network: () => "連不上 Hugging Face",
  refused: () => "Hugging Face 沒有接受",
  taken: () => "Hugging Face 上同名的資料集不是這裡傳的，沒有動它",
  public: () => "Hugging Face 上的這個資料集是公開的，沒有上傳",
  empty: () => "這個任務沒有可以用的試驗，Hugging Face 上的沒有改",
  running: () => "另一個上傳還在進行",
  crashed: () => "上傳程式沒有做完，請看它的輸出",
};
const WAITS = {
  arms: "手臂停住後開始上傳",
  videos: "影片從 Thor 複製過來後開始上傳",
  login: "登入 Hugging Face 後開始上傳",
};
const LOGINS = { login: "要重新登入", account: "要換帳號", forbidden: "要改用 Write 的 token 登入" };
const later = (s) => (s < 60 ? "一分鐘內" : `${Math.ceil(s / 60)} 分鐘後`);

// [text, level], as every program in the list has it.
function uploadNote() {
  const { account, automatic, login, due, why, again_s, doing, now, sent, failed } = app.console.upload;
  if (!account) return ["沒有設定帳號", "off"];
  if (doing) {
    if (now.state === "converting") return [`整理第 ${now.done + 1} / ${now.of} 筆`, "wait"];
    return [now.state === "sending" ? `上傳 ${now.trials} 筆，${num(now.mb, 0)} MB` : "準備中", "wait"];
  }
  if (due.length && why === "again") return [`${FAILURES[failed.code]()}，${later(again_s)}再試`, "bad"];
  if (!login) return [failed?.code === "login" ? FAILURES.login() : "還沒登入 Hugging Face", automatic ? "bad" : "off"];
  if (due.length) return [WAITS[why] ?? "等一下開始", "wait"];
  if (failed) return [FAILURES[failed.code](), "bad"];
  if (sent) return [`${sent.trials} 筆在 Hugging Face`, "good"];
  return [automatic ? "收完會自動上傳" : "自動上傳已關閉", "off"];
}

// Where the person looks when a session has ended.
function uploadLines() {
  const { account, automatic, login, due, doing, sent, failed } = app.console.upload;
  if (!account) return [];
  const [text] = uploadNote();
  const warned = (words, title = "") => `<span class="warn" title="${esc(title)}">${ICONS.warning}<span>${words}</span></span>`;
  if (LOGINS[failed?.code] && !doing) {
    const then = failed.code === "login" ? "" : "，再按「上傳」的啟動";
    return [warned(`${esc(text)}，${LOGINS[failed.code]}：在終端機執行 <code>uv run hf auth login --force</code>${then}`, failed.text)];
  }
  if (!login && (automatic || due.length))
    return [warned("還不能上傳：這台電腦沒有登入 Hugging Face。在終端機執行 <code>uv run hf auth login</code>，一次就好")];
  if (doing || (due.length && !failed)) return [`Hugging Face：${esc(text)}`];
  if (failed) return [warned(`${esc(text)}${due.length ? "" : "。修好後按「上傳」的啟動"}`, failed.text)];
  if (!sent) return [];
  const out = Object.entries(sent.left_out);
  const link = `<a href="${esc(sent.url)}" target="_blank" rel="noopener" title="${esc(sent.repo)}">Hugging Face</a>`;
  const lines = [`<span class="fine">${ICONS.done}<span>已上傳 ${sent.trials} 筆到 ${link}</span></span>`];
  if (out.length) lines.push(warned(`${out.length} 筆沒有採用`, out.map(([trial, why]) => `${trial}: ${why}`).join("\n")));
  return lines;
}

function setupUpload() {
  $("automatic").addEventListener("change", (e) => act({ action: "upload", what: "automatic", on: e.target.checked }));
}

function drawUpload() {
  const { account, automatic } = app.console.upload;
  $("automatic").parentElement.hidden = !account;
  $("automatic").checked = automatic;
  $("automatic").disabled = !mayAct();
}
