// What was collected goes to Hugging Face by itself. uploads.py decides when, this tells it.
// Who sees it there is chosen here, for every task on its own.

const SEEN = { public: "公開", private: "私人", off: "不上傳" };
const FAILURES = {
  no_task: () => "這一輪沒有填任務，所以沒有上傳",
  login: () => "Hugging Face 的登入失效了",
  account: () => `這台電腦登入的不是 ${app.console.upload.account}`,
  forbidden: () => "Hugging Face 不讓這次登入寫入",
  network: () => "連不上 Hugging Face",
  refused: () => "Hugging Face 沒有接受",
  taken: () => "Hugging Face 上同名的資料集不是這裡傳的，沒有動它",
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
const failure = ({ code, turn }) => `${turn ? `還沒改成${SEEN[turn]}：` : ""}${FAILURES[code]()}`;
const later = (s) => (s < 60 ? "一分鐘內" : `${Math.ceil(s / 60)} 分鐘後`);

// [text, level], as every program in the list has it.
function uploadNote() {
  const { account, visibility, login, due, why, again_s, doing, now, sent, failed } = app.console.upload;
  if (!account) return ["沒有設定帳號", "off"];
  if (doing) {
    if (now.state === "turning") return [`正在改成${SEEN[now.visibility]}`, "wait"];
    if (now.state === "converting") return [`整理第 ${now.done + 1} / ${now.of} 筆`, "wait"];
    return [now.state === "sending" ? `上傳 ${now.trials} 筆，${num(now.mb, 0)} MB` : "準備中", "wait"];
  }
  if (why === "again" && failed) return [`${failure(failed)}，${later(again_s)}再試`, "bad"];
  if (!login) return [failed?.code === "login" ? FAILURES.login() : "還沒登入 Hugging Face", visibility !== "off" ? "bad" : "off"];
  if (due.length) return [WAITS[why] ?? "等一下開始", "wait"];
  if (failed) return [failure(failed), "bad"];
  if (visibility === "off") return [sent ? `不再更新，已有 ${sent.trials} 筆${SEEN[sent.visibility]}` : "不上傳", "off"];
  return sent ? [`${sent.trials} 筆在 Hugging Face，${SEEN[sent.visibility]}`, "good"] : [`收完自動上傳，${SEEN[visibility]}`, "off"];
}

const WILL = { public: "收完公開上傳，任何人都看得到", private: "收完上傳成私人的資料集", off: "收完不上傳" };

// Where the person looks while a session goes on, and when it has ended.
function uploadLines() {
  const { account, visibility, there, login, due, why, doing, sent, failed } = app.console.upload;
  if (!account) return [];
  if (app.console.session.phase !== "idle") return [WILL[visibility]];
  const [text] = uploadNote();
  const warned = (words, title = "") => `<span class="warn" title="${esc(title)}">${ICONS.warning}<span>${words}</span></span>`;
  const again = failed?.turn ? `再選一次「${SEEN[failed.turn]}」` : "按「上傳」的啟動"; // what the person has to do
  if (LOGINS[failed?.code] && !doing) {
    const then = failed.code === "login" ? "" : `，然後${again}`;
    return [warned(`${esc(text)}，${LOGINS[failed.code]}：在終端機執行 <code>uv run hf auth login --force</code>${then}`, failed.text)];
  }
  if (!login && (visibility !== "off" || due.length)) {
    const what = there && there !== visibility ? `還沒改成${SEEN[visibility]}` : "還不能上傳";
    return [warned(`${what}：這台電腦沒有登入 Hugging Face。在終端機執行 <code>uv run hf auth login</code>，一次就好`)];
  }
  if (doing || (due.length && !failed)) return [`Hugging Face：${esc(text)}`];
  if (failed) return [warned(`${esc(text)}${due.length || why === "again" ? "" : `。修好後${again}`}`, failed.text)];
  if (!sent || visibility === "off") return [WILL[visibility]];
  const out = Object.entries(sent.left_out);
  const link = `<a href="${esc(sent.url)}" target="_blank" rel="noopener" title="${esc(sent.repo)}">Hugging Face</a>`;
  const lines = [`<span class="fine">${ICONS.done}<span>已上傳 ${sent.trials} 筆到 ${link}，${SEEN[sent.visibility]}</span></span>`];
  if (sent.stays) lines.push("這個資料集原本就是私人的，所以沒有公開");
  if (out.length) lines.push(warned(`${out.length} 筆沒有採用`, out.map(([trial, why]) => `${trial}: ${why}`).join("\n")));
  return lines;
}

// What the choice means for the task, and for what is there already.
function whoNote(asking) {
  const { account, visibility, there, sent } = app.console.upload;
  const has = sent ? `已上傳的 ${sent.trials} 筆` : "上次傳到一半的資料";
  const only = `只有 ${account} 看得到`;
  if (asking) return `${has}也會公開，任何人都看得到。確定就再按一次`;
  if (visibility === "off") return there ? `不再更新。${has}還在 Hugging Face，是${SEEN[there]}的` : "只留在這台電腦";
  if (!there) return `收完傳到 Hugging Face，${visibility === "public" ? "任何人都看得到相機影像" : only}`;
  if (there !== visibility) return `${has}還是${SEEN[there]}的，正要改成${SEEN[visibility]}`;
  if (there === "private") return `${has}${only}。改成公開時，這些也會一起公開`;
  return `${has}任何人都看得到。改成私人會馬上生效，但別人下載過的收不回來`;
}

function setupUpload() {
  for (const chip of $("who").querySelectorAll("[data-who]"))
    chip.addEventListener("click", () => {
      const who = chip.dataset.who;
      const exposes = who === "public" && app.console.upload.there === "private";
      if (exposes && !sure(chip)) return redraw();
      act({ action: "upload", what: "visibility", visibility: who });
    });
}

function drawUpload() {
  const { account, visibility } = app.console.upload;
  $("who").hidden = $("who-note").hidden = !account;
  for (const chip of $("who").querySelectorAll("[data-who]")) {
    chip.setAttribute("aria-pressed", chip.dataset.who === visibility);
    chip.disabled = !mayAct();
    if (!chip.classList.contains("asking")) chip.textContent = SEEN[chip.dataset.who];
  }
  $("who-note").textContent = account ? whoNote($("who").querySelector(".asking")) : "";
}
