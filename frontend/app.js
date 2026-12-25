const API = window.location.origin;
const MODEL_KEY = "maruti_rag_model";

const modelPills = document.getElementById("modelPills");
const modelHint = document.getElementById("modelHint");
const quickChips = document.getElementById("quickChips");
const questionInput = document.getElementById("questionInput");
const askBtn = document.getElementById("askBtn");
const answerSection = document.getElementById("answerSection");
const answerText = document.getElementById("answerText");
const answerMeta = document.getElementById("answerMeta");
const sources = document.getElementById("sources");
const loader = document.getElementById("loader");
const error = document.getElementById("error");
const rateHint = document.getElementById("rateHint");

let selectedModel = "";

// ---------- quick question chips ----------
const quickQuestions = [
  "Which Brezza variants get a 360 camera?",
  "Which Brezza variants get an electric sunroof?",
  "What is the length of the Brezza?",
  "What is the mileage of the Brezza CNG manual?",
  "Compare 360 camera between ZXi and ZXi+.",
  "Does the Brezza LXi get a reverse parking camera?",
];

function init() {
  fetch(`${API}/models`)
    .then(r => r.ok ? r.json() : { models: [] })
    .then(data => {
      renderModelPills(data.models || []);
    })
    .catch(() => {});

  quickQuestions.forEach(q => {
    const b = document.createElement("button");
    b.className = "chip";
    b.textContent = q;
    b.addEventListener("click", () => {
      questionInput.value = q;
      ask();
    });
    quickChips.appendChild(b);
  });

  const saved = localStorage.getItem(MODEL_KEY);
  if (saved) selectModel(saved);

  askBtn.addEventListener("click", ask);
  questionInput.addEventListener("keypress", e => {
    if (e.key === "Enter") ask();
  });

  // EMI
  document.getElementById("emiBtn").addEventListener("click", calcEmi);
}

function renderModelPills(models) {
  modelPills.innerHTML = "";
  const all = document.createElement("button");
  all.className = "pill pill-active";
  all.textContent = "All models";
  all.dataset.model = "";
  all.addEventListener("click", () => selectModel(""));
  modelPills.appendChild(all);

  models.forEach(m => {
    const b = document.createElement("button");
    b.className = "pill";
    b.textContent = m;
    b.dataset.model = m;
    b.addEventListener("click", () => selectModel(m));
    modelPills.appendChild(b);
  });
}

function selectModel(m) {
  selectedModel = m;
  localStorage.setItem(MODEL_KEY, m);
  Array.from(modelPills.children).forEach(b => {
    b.classList.toggle("pill-active", b.dataset.model === m);
  });
  modelHint.textContent = m ? `Filtered to ${m}` : "Searching all indexed brochures";
}

// ---------- ask ----------
function setAskLoading(loading) {
  askBtn.disabled = loading;
  loader.style.display = loading ? "inline" : "none";
  error.style.display = "none";
  answerSection.style.display = "none";
}

function ask() {
  const q = questionInput.value.trim();
  if (!q) return;
  setAskLoading(true);
  const body = { question: q, top_k: 6 };
  if (selectedModel) body.model = selectedModel;

  fetch(`${API}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  })
    .then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        showError(r.status === 429 ? "Rate limit exceeded. Try again shortly." : (data.detail || "Request failed."));
        setAskLoading(false);
        return;
      }
      renderAnswer(data);
      setAskLoading(false);
    })
    .catch(() => {
      showError("Could not reach the server.");
      setAskLoading(false);
    });
}

function renderAnswer(data) {
  answerText.textContent = data.answer || "(no answer)";
  const parts = [];
  if (data.model_filter) parts.push(`Model: ${data.model_filter}`);
  if (data.used_llm) parts.push(data.refusal ? "Not found in brochures." : "Answered from brochure text.");
  else parts.push("LLM not reachable — showing retrieved passages.");
  answerMeta.textContent = parts.join("  •  ");
  answerSection.style.display = "block";

  sources.innerHTML = "";
  const seen = new Set();
  (data.hits || []).forEach(h => {
    if (!h.model && !h.page) return;
    const key = h.model + "|" + h.page;
    if (seen.has(key)) return;
    seen.add(key);
    const chip = document.createElement("div");
    chip.className = "source-chip";
    const label = h.model ? `${h.model}, page ${h.page}` : `page ${h.page}`;
    chip.innerHTML = label + (h.section ? ` · ${h.section}` : "");
    sources.appendChild(chip);
  });
}

function showError(msg) {
  error.textContent = msg;
  error.style.display = "block";
}

// ---------- EMI ----------
function calcEmi() {
  const g = id => parseFloat(document.getElementById(id).value) || 0;
  const tenure = parseInt(document.getElementById("emiTenure").value, 10) || 0;
  const resultBox = document.getElementById("emiResult");
  resultBox.textContent = "";

  fetch(`${API}/emi`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ex_showroom_price: g("emiPrice"),
      rto: g("emiRto"),
      insurance: g("emiIns"),
      other_charges: g("emiOther"),
      discount: g("emiDisc"),
      exchange_value: g("emiExch"),
      down_payment: g("emiDown"),
      rate: g("emiRate"),
      tenure,
    }),
  })
    .then(async r => {
      const data = await r.json().catch(() => ({}));
      if (!r.ok) {
        resultBox.style.color = "#f87171";
        resultBox.textContent = data.detail || "Invalid input.";
        return;
      }
      resultBox.style.color = "#e8eaed";
      resultBox.textContent = [
        `On-road price: ₹${data.on_road_price.toLocaleString()}`,
        `Loan amount: ₹${data.loan_amount.toLocaleString()}`,
        `EMI: ₹${data.emi.toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })} /month`,
        `Total interest: ₹${data.total_interest.toLocaleString()}`,
        `Total payable: ₹${data.total_amount_payable.toLocaleString()}`,
        `(${data.label})`,
      ].join("\n");
    })
    .catch(() => {
      resultBox.style.color = "#f87171";
      resultBox.textContent = "Could not reach the server.";
    });
}

init();
