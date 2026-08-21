const API = ""; // same-origin

// ---------------------------------------------------------------------
// Tabs
// ---------------------------------------------------------------------
document.querySelectorAll(".tab").forEach(tab => {
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(t => t.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    tab.classList.add("active");
    document.getElementById(`panel-${tab.dataset.tab}`).classList.add("active");
  });
});

async function checkHealth() {
  const el = document.getElementById("ollama-status");
  if (!el) return;
  try {
    const res = await fetch(`${API}/health`);
    if (res.ok) {
      const data = await res.json();
      if (data.ollama) {
        el.textContent = `● ${data.chat_model || "local model"} ready`;
        el.className = "status online";
      } else {
        el.textContent = "● ollama offline (start ollama)";
        el.className = "status warning";
      }
    } else {
      el.textContent = "● backend unreachable";
      el.className = "status offline";
    }
  } catch {
    el.textContent = "● backend offline";
    el.className = "status offline";
  }
}
checkHealth();
setInterval(checkHealth, 3500);

// ---------------------------------------------------------------------
// Part 1: Extraction
// ---------------------------------------------------------------------
document.getElementById("extract-btn").addEventListener("click", async () => {
  const text = document.getElementById("extract-input").value.trim();
  const tagBox = document.getElementById("extract-tags");
  const jsonBox = document.getElementById("extract-json");
  if (!text) return;
  tagBox.innerHTML = `<p class="empty-hint">Extracting…</p>`;

  try {
    const res = await fetch(`${API}/api/extract`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const data = await res.json();
    renderTags(tagBox, data);
    jsonBox.textContent = JSON.stringify(data, null, 2);
  } catch (e) {
    tagBox.innerHTML = `<p class="empty-hint">Error: ${e}</p>`;
  }
});

function renderTags(container, data) {
  const groups = [["skill", "skill"], ["technology", "technology"], ["language", "language"]];
  let html = "";
  for (const [key, cls] of groups) {
    (data[key] || []).forEach(v => { html += `<span class="tag ${cls}">${escapeHtml(v)}</span>`; });
  }
  container.innerHTML = html || `<p class="empty-hint">Nothing extracted.</p>`;
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function formatMarkdown(text) {
  if (!text) return "";
  let clean = escapeHtml(text);
  // Bold **text**
  clean = clean.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
  // Lists
  clean = clean.replace(/\n\s*-\s+(.*?)(?=\n|$)/g, "<li>$1</li>");
  clean = clean.replace(/(<li>.*<\/li>)/gs, "<ul>$1</ul>");
  // Paragraphs
  clean = clean.split("\n\n").map(p => {
    if (p.startsWith("<ul>") || p.startsWith("<strong>")) return `<p>${p}</p>`;
    return `<p>${p.replace(/\n/g, "<br/>")}</p>`;
  }).join("");
  return clean;
}

// ---------------------------------------------------------------------
// Part 2: Resume upload + matching
// ---------------------------------------------------------------------
let RESUMES_MAP = {};

function renderResumes() {
  const matchResumeSelect = document.getElementById("match-resume-select");
  const chatResumeSelect = document.getElementById("chat-resume-select");
  const currentMatchVal = matchResumeSelect.value;
  const currentChatVal = chatResumeSelect.value;

  const resumes = Object.values(RESUMES_MAP);

  matchResumeSelect.innerHTML = "";
  const matchPlaceholder = document.createElement("option");
  matchPlaceholder.value = "";
  matchPlaceholder.textContent = resumes.length === 0 ? "— upload a resume above —" : "— select a candidate —";
  matchResumeSelect.appendChild(matchPlaceholder);

  chatResumeSelect.innerHTML = "";
  const chatPlaceholder = document.createElement("option");
  chatPlaceholder.value = "";
  chatPlaceholder.textContent = "any";
  chatResumeSelect.appendChild(chatPlaceholder);

  resumes.forEach(r => {
    const opt1 = document.createElement("option");
    opt1.value = r.resume_id;
    opt1.textContent = r.filename;
    matchResumeSelect.appendChild(opt1);

    const opt2 = document.createElement("option");
    opt2.value = r.resume_id;
    opt2.textContent = r.filename;
    chatResumeSelect.appendChild(opt2);
  });

  if (resumes.some(r => r.resume_id === currentMatchVal)) {
    matchResumeSelect.value = currentMatchVal;
  } else if (resumes.length > 0) {
    matchResumeSelect.value = resumes[resumes.length - 1].resume_id;
  }

  if (resumes.some(r => r.resume_id === currentChatVal)) {
    chatResumeSelect.value = currentChatVal;
  }
}

async function loadExistingResumes() {
  try {
    const res = await fetch(`${API}/api/resumes`);
    const list = await res.json();
    RESUMES_MAP = {};
    const listEl = document.getElementById("resume-list");
    listEl.innerHTML = "";
    list.forEach(r => {
      RESUMES_MAP[r.resume_id] = r;
      const chip = document.createElement("span");
      chip.className = "chip";
      chip.textContent = `✓ ${r.filename}`;
      listEl.appendChild(chip);
    });
    renderResumes();
  } catch (err) {
    console.error("Error loading resumes:", err);
  }
}

document.getElementById("browse-btn").addEventListener("click", () => document.getElementById("resume-file").click());
document.getElementById("resume-file").addEventListener("change", e => { if (e.target.files[0]) uploadResume(e.target.files[0]); });

const dropzone = document.getElementById("dropzone");
["dragenter", "dragover"].forEach(evt => dropzone.addEventListener(evt, e => { e.preventDefault(); dropzone.classList.add("dragover"); }));
["dragleave", "drop"].forEach(evt => dropzone.addEventListener(evt, e => { e.preventDefault(); dropzone.classList.remove("dragover"); }));
dropzone.addEventListener("drop", e => { if (e.dataTransfer.files[0]) uploadResume(e.dataTransfer.files[0]); });

async function uploadResume(file) {
  const form = new FormData();
  form.append("file", file);
  const listEl = document.getElementById("resume-list");
  const chip = document.createElement("span");
  chip.className = "chip";
  chip.textContent = `⏳ ${file.name}`;
  listEl.appendChild(chip);

  try {
    const res = await fetch(`${API}/api/resume/upload`, { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "upload failed");
    chip.textContent = `✓ ${file.name}`;
    RESUMES_MAP[data.resume_id] = { resume_id: data.resume_id, filename: file.name, skills: data.extracted };
    renderResumes();
  } catch (e) {
    chip.textContent = `✗ ${file.name} — ${e.message}`;
  }
}

document.getElementById("match-btn").addEventListener("click", runMatch);

async function runMatch() {
  const resumeId = document.getElementById("match-resume-select").value;
  const jobId = document.getElementById("match-job-select").value;
  const resultEl = document.getElementById("match-result");
  if (!resumeId || !jobId) {
    resultEl.innerHTML = `<p class="empty-hint">Pick both a candidate and a job posting.</p>`;
    return;
  }
  resultEl.innerHTML = `<p class="empty-hint">Scoring and analyzing domain alignment…</p>`;

  const form = new FormData();
  form.append("resume_id", resumeId);
  form.append("job_id", jobId);

  try {
    const res = await fetch(`${API}/api/match/by-resume-id`, { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      if (res.status === 404) {
        await loadExistingResumes();
        await loadExistingJobs();
      }
      throw new Error(data.detail || "Match failed");
    }
    renderMatch(resultEl, data);
  } catch (e) {
    resultEl.innerHTML = `<p class="empty-hint" style="color: var(--accent);">⚠️ ${e.message}</p>`;
  }
}

function renderMatch(el, data) {
  const pct = Math.round(data.overall_score * 100);

  // Candidate Domain Skills Section
  let domainSkillsHtml = "";
  if (data.domain_skills && Object.keys(data.domain_skills).length > 0) {
    const domainIcons = {
      "AI / Machine Learning": "🧠",
      "Web & Backend": "🌐",
      "Frontend & Mobile": "🎨",
      "Cloud & DevOps": "☁️",
      "Data & Databases": "🗄️",
      "Programming Languages": "💻",
      "Tools & Methodologies": "🛠️",
    };
    let groups = "";
    for (const [dom, skills] of Object.entries(data.domain_skills)) {
      if (!skills || skills.length === 0) continue;
      const icon = domainIcons[dom] || "🏷️";
      groups += `
        <div class="domain-chip-group">
          <span class="domain-chip-label">${icon} ${escapeHtml(dom)}:</span>
          <div class="domain-chips-list">
            ${skills.map(s => `<span class="tag domain-tag sm">${escapeHtml(s)}</span>`).join("")}
          </div>
        </div>
      `;
    }
    if (groups) {
      domainSkillsHtml = `
        <div class="result-block">
          <h3>Candidate Skills by Domain</h3>
          <div class="domain-chips-container">${groups}</div>
        </div>
      `;
    }
  }

  const reasoningHtml = formatMarkdown(data.reasoning);

  el.innerHTML = `
    <div class="stamp-score"><span class="pct">${pct}%</span></div>
    <div class="result-block">
      <h3>Suggested Roles</h3>
      <div class="tag-output">${(data.suggested_roles || []).map(r => `<span class="tag skill">${escapeHtml(r)}</span>`).join("") || "<span class='empty-hint'>none</span>"}</div>
    </div>
    ${domainSkillsHtml}
    <div class="result-block">
      <h3>Matched Skills (${data.matched_skills.length})</h3>
      <div class="tag-output">${data.matched_skills.map(s => `<span class="tag technology matched-pill">✓ ${escapeHtml(s)}</span>`).join("") || "<span class='empty-hint'>none</span>"}</div>
    </div>
    <div class="result-block">
      <h3>Missing Skills (${data.missing_skills.length})</h3>
      <div class="tag-output">${data.missing_skills.map(s => `<span class="tag language missing-pill">✕ ${escapeHtml(s)}</span>`).join("") || "<span class='empty-hint'>none</span>"}</div>
    </div>
    <div class="result-block">
      <h3>Evaluation &amp; Reasoning</h3>
      <div class="reasoning-card">${reasoningHtml}</div>
    </div>
  `;
}

// ---------------------------------------------------------------------
// Job board
// ---------------------------------------------------------------------
let JOBS_MAP = {};
let editingJobId = null;

function renderJobs() {
  const listEl = document.getElementById("job-list");
  listEl.innerHTML = "";
  
  const jobs = Object.values(JOBS_MAP);
  
  if (jobs.length === 0) {
    listEl.innerHTML = `<p class="empty-hint">No postings yet.</p>`;
  } else {
    jobs.forEach(job => {
      const card = document.createElement("div");
      card.className = "job-card";
      card.dataset.id = job.id;
      card.innerHTML = `
        <div class="job-card-header">
          <h4>${escapeHtml(job.title)}</h4>
          <div class="job-card-actions">
            <button class="job-card-btn edit" title="Edit role">✏️</button>
            <button class="job-card-btn delete" title="Delete role">🗑️</button>
          </div>
        </div>
        <p class="job-card-skills"><strong>Skills:</strong> ${escapeHtml((job.required_skills || []).join(", ") || "none")}</p>
        <details class="job-card-details">
          <summary>View description</summary>
          <div class="job-card-desc">${escapeHtml(job.description || "")}</div>
        </details>
      `;
      
      // Attach event listeners to edit and delete buttons
      card.querySelector(".job-card-btn.edit").addEventListener("click", () => startEditJob(job.id));
      card.querySelector(".job-card-btn.delete").addEventListener("click", () => deleteJob(job.id));
      
      listEl.appendChild(card);
    });
  }
  
  // Rebuild the Job dropdown select fields across other panels
  const matchJobSelect = document.getElementById("match-job-select");
  const chatJobSelect = document.getElementById("chat-job-select");
  
  const currentMatchVal = matchJobSelect.value;
  const currentChatVal = chatJobSelect.value;
  
  // Rebuild Match select options
  matchJobSelect.innerHTML = "";
  const matchPlaceholder = document.createElement("option");
  matchPlaceholder.value = "";
  matchPlaceholder.textContent = jobs.length === 0 ? "— add a job on the Job Board tab —" : "— select a job —";
  matchJobSelect.appendChild(matchPlaceholder);
  
  // Rebuild Chat select options
  chatJobSelect.innerHTML = "";
  const chatPlaceholder = document.createElement("option");
  chatPlaceholder.value = "";
  chatPlaceholder.textContent = "any";
  chatJobSelect.appendChild(chatPlaceholder);
  
  jobs.forEach(job => {
    const opt1 = document.createElement("option");
    opt1.value = job.id;
    opt1.textContent = job.title;
    matchJobSelect.appendChild(opt1);
    
    const opt2 = document.createElement("option");
    opt2.value = job.id;
    opt2.textContent = job.title;
    chatJobSelect.appendChild(opt2);
  });
  
  // Restore selections if still valid, otherwise reset
  if (jobs.some(j => j.id === currentMatchVal)) {
    matchJobSelect.value = currentMatchVal;
  } else {
    matchJobSelect.value = "";
  }
  
  if (jobs.some(j => j.id === currentChatVal)) {
    chatJobSelect.value = currentChatVal;
  } else {
    chatJobSelect.value = "";
  }
}

document.getElementById("job-add-btn").addEventListener("click", async () => {
  const title = document.getElementById("job-title").value.trim();
  const description = document.getElementById("job-desc").value.trim();
  const skills = document.getElementById("job-skills").value.split(",").map(s => s.trim()).filter(Boolean);
  if (!title || !description) return;

  try {
    const res = await fetch(`${API}/api/jobs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, description, required_skills: skills }),
    });
    if (!res.ok) throw new Error("Failed to add job posting");
    const data = await res.json();
    JOBS_MAP[data.id] = data;
    renderJobs();
    
    document.getElementById("job-title").value = "";
    document.getElementById("job-desc").value = "";
    document.getElementById("job-skills").value = "";
  } catch (err) {
    alert("Error adding job posting: " + err.message);
  }
});

document.getElementById("job-save-btn").addEventListener("click", async () => {
  if (!editingJobId) return;
  
  const title = document.getElementById("job-title").value.trim();
  const description = document.getElementById("job-desc").value.trim();
  const skills = document.getElementById("job-skills").value.split(",").map(s => s.trim()).filter(Boolean);
  if (!title || !description) return;
  
  try {
    const res = await fetch(`${API}/api/jobs/${editingJobId}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title, description, required_skills: skills }),
    });
    if (!res.ok) throw new Error("Failed to save changes");
    const updatedJob = await res.json();
    
    JOBS_MAP[editingJobId] = updatedJob;
    renderJobs();
    cancelEditJob();
  } catch (err) {
    alert("Error updating job role: " + err.message);
  }
});

function startEditJob(jobId) {
  const job = JOBS_MAP[jobId];
  if (!job) return;
  
  editingJobId = jobId;
  
  // Populate form
  document.getElementById("job-title").value = job.title;
  document.getElementById("job-desc").value = job.description;
  document.getElementById("job-skills").value = (job.required_skills || []).join(", ");
  
  // Update buttons state
  document.getElementById("job-form-title-indicator").style.display = "block";
  document.getElementById("job-form-title-indicator").textContent = `✏️ EDITING JOB: ${job.title}`;
  document.getElementById("job-add-btn").style.display = "none";
  document.getElementById("job-save-btn").style.display = "block";
  document.getElementById("job-cancel-btn").style.display = "block";
  
  // Scroll to form
  document.getElementById("job-title").scrollIntoView({ behavior: "smooth", block: "center" });
}

function cancelEditJob() {
  editingJobId = null;
  
  document.getElementById("job-title").value = "";
  document.getElementById("job-desc").value = "";
  document.getElementById("job-skills").value = "";
  
  document.getElementById("job-form-title-indicator").style.display = "none";
  document.getElementById("job-add-btn").style.display = "block";
  document.getElementById("job-save-btn").style.display = "none";
  document.getElementById("job-cancel-btn").style.display = "none";
}

document.getElementById("job-cancel-btn").addEventListener("click", cancelEditJob);

async function deleteJob(jobId) {
  if (!confirm("Are you sure you want to delete this job posting? This will remove it from all matching screens and RAG memory.")) return;
  
  try {
    const res = await fetch(`${API}/api/jobs/${jobId}`, {
      method: "DELETE",
    });
    if (!res.ok) throw new Error("Failed to delete job posting");
    
    delete JOBS_MAP[jobId];
    renderJobs();
    
    if (editingJobId === jobId) {
      cancelEditJob();
    }
  } catch (err) {
    alert("Error deleting job role: " + err.message);
  }
}

async function loadExistingJobs() {
  try {
    const res = await fetch(`${API}/api/jobs`);
    const jobs = await res.json();
    JOBS_MAP = {};
    jobs.forEach(job => {
      JOBS_MAP[job.id] = job;
    });
    renderJobs();
  } catch (err) {
    console.error("Error loading existing jobs:", err);
  }
}
loadExistingJobs();
loadExistingResumes();

// ---------------------------------------------------------------------
// Part 3: RAG Chat (+ stretch goals: memory, voice in/out, multilingual)
// ---------------------------------------------------------------------
const sessionId = crypto.randomUUID();
const chatLog = document.getElementById("chat-log");
let speakEnabled = true;

document.getElementById("speak-toggle").addEventListener("click", e => {
  speakEnabled = !speakEnabled;
  e.target.classList.toggle("active", speakEnabled);
});

document.getElementById("chat-send-btn").addEventListener("click", sendChat);
document.getElementById("chat-input").addEventListener("keydown", e => { if (e.key === "Enter") sendChat(); });

document.getElementById("clear-memory-btn").addEventListener("click", async () => {
  const form = new FormData();
  form.append("session_id", sessionId);
  await fetch(`${API}/api/rag/clear-memory`, { method: "POST", body: form });
  chatLog.innerHTML = `<div class="chat-msg assistant"><span class="msg-role">recruiter//</span>Memory cleared. Ask away.</div>`;
});

async function sendChat() {
  const input = document.getElementById("chat-input");
  const message = input.value.trim();
  if (!message) return;
  appendMsg("user", message);
  input.value = "";

  const resumeId = document.getElementById("chat-resume-select").value;
  const jobId = document.getElementById("chat-job-select").value;

  const thinkingEl = appendMsg("assistant", "…thinking…");

  try {
    const res = await fetch(`${API}/api/rag/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, message, resume_id: resumeId || null, job_id: jobId || null }),
    });
    const data = await res.json();
    thinkingEl.querySelector(".msg-body").textContent = data.answer;
    if (data.sources && data.sources.length) {
      const src = document.createElement("div");
      src.className = "sources";
      src.textContent = `sources: ${data.sources.join(", ")}`;
      thinkingEl.appendChild(src);
    }
    if (speakEnabled) speak(data.answer);
  } catch (e) {
    thinkingEl.querySelector(".msg-body").textContent = `Error: ${e.message}`;
  }
  chatLog.scrollTop = chatLog.scrollHeight;
}

function appendMsg(role, text) {
  const div = document.createElement("div");
  div.className = `chat-msg ${role}`;
  div.innerHTML = `<span class="msg-role">${role === "user" ? "you//" : "recruiter//"}</span><span class="msg-body">${escapeHtml(text)}</span>`;
  chatLog.appendChild(div);
  chatLog.scrollTop = chatLog.scrollHeight;
  return div;
}

// --- voice input (Web Speech API) ---
const micBtn = document.getElementById("mic-btn");
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
if (SpeechRecognition) {
  const recognizer = new SpeechRecognition();
  recognizer.interimResults = false;
  recognizer.onresult = e => {
    document.getElementById("chat-input").value = e.results[0][0].transcript;
    micBtn.classList.remove("listening");
  };
  recognizer.onend = () => micBtn.classList.remove("listening");
  micBtn.addEventListener("click", () => {
    micBtn.classList.add("listening");
    recognizer.start();
  });
} else {
  micBtn.disabled = true;
  micBtn.title = "Speech recognition not supported in this browser";
}

// --- voice output ---
function speak(text) {
  if (!window.speechSynthesis) return;
  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(text);
  window.speechSynthesis.speak(utter);
}
