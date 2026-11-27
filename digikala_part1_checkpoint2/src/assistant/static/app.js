"use strict";

const viewTitles = {
  overview: "نمای کلی سیستم",
  search: "جست‌وجوی محصول",
  qa: "پرسش از کامنت‌های کاربران",
  compare: "مقایسه محصول",
  analytics: "تحلیل دسته‌بندی",
};
const categoryLabels = {
  beauty: "لوازم آرایش و زیبایی",
  clothe: "پوشاک، کیف و اکسسوری",
  "book & stationary & art": "کتاب، لوازم تحریر و هنر",
  "toys and kids": "اسباب‌بازی و کودک",
  travel: "سفر و چمدان",
  "rural goods": "کالاهای روستایی",
};
const numberFormatter = new Intl.NumberFormat("fa-IR");
const decimalFormatter = new Intl.NumberFormat("fa-IR", { maximumFractionDigits: 2 });
const costFormatter = new Intl.NumberFormat("fa-IR", { maximumFractionDigits: 6 });
const selectedProducts = new Set();
let categoriesLoaded = false;
let toastTimer;

function byId(id) {
  return document.getElementById(id);
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function append(parent, ...children) {
  children.filter(Boolean).forEach((child) => parent.appendChild(child));
  return parent;
}

function formatNumber(value, decimal = false) {
  if (value === null || value === undefined || value === "" || Number.isNaN(Number(value))) return "—";
  return (decimal ? decimalFormatter : numberFormatter).format(Number(value));
}

function formatPercent(value) {
  if (value === null || value === undefined || value === "") return "—";
  return `${decimalFormatter.format(Number(value) * 100)}٪`;
}

function formatPrice(value) {
  if (value === null || value === undefined || value === "" || value === "nan") return "نامشخص";
  const numeric = Number(value);
  return Number.isFinite(numeric) ? formatNumber(numeric) : String(value);
}

function formatCost(value) {
  const numeric = Number(value || 0);
  return `$${costFormatter.format(numeric)}`;
}

function categoryLabel(value) {
  return categoryLabels[value] || value || "دسته نامشخص";
}

function setStatus(id, message, kind = "") {
  const status = byId(id);
  status.textContent = message || "";
  status.className = `inline-status${kind ? ` ${kind}` : ""}`;
}

function toast(message) {
  const node = byId("toast");
  node.textContent = message;
  node.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { node.hidden = true; }, 2800);
}

async function api(path, payload) {
  const options = payload === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  };
  const response = await fetch(path, options);
  let data;
  try {
    data = await response.json();
  } catch (error) {
    throw new Error("پاسخ سرور قابل خواندن نیست.");
  }
  if (!response.ok) throw new Error(data.error || `خطای سرور (${response.status})`);
  return data;
}

async function withLoading(form, statusId, work) {
  const button = form.querySelector('button[type="submit"]');
  const original = button.textContent;
  button.disabled = true;
  button.textContent = "در حال پردازش…";
  setStatus(statusId, "در حال خواندن داده‌ها و بررسی شواهد…");
  try {
    await work();
  } catch (error) {
    setStatus(statusId, error.message || "درخواست ناموفق بود.", "error");
  } finally {
    button.disabled = false;
    button.textContent = original;
  }
}

function switchView(name) {
  document.querySelectorAll(".view").forEach((view) => {
    const active = view.id === `view-${name}`;
    view.hidden = !active;
    view.classList.toggle("active", active);
  });
  document.querySelectorAll(".nav-item").forEach((button) => {
    const active = button.dataset.view === name;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", String(active));
    button.tabIndex = active ? 0 : -1;
  });
  byId("page-title").textContent = viewTitles[name];
  if (name === "overview") loadOverview();
  if (name === "analytics") loadCategories();
  history.replaceState(null, "", `#${name}`);
}

function badge(text, kind = "neutral") {
  return element("span", `badge ${kind}`, text);
}

function passBadge(value) {
  return badge(value ? "بررسی شد" : "نیازمند بررسی", value ? "success" : "warning");
}

function emptyState(title, description, warning = false) {
  const box = element("div", warning ? "abstain-card" : "empty-state");
  append(box, element("strong", "", title), element("p", "", description));
  return box;
}

function evidenceCard(item) {
  const card = element("article", "evidence-card");
  const top = element("div", "evidence-top");
  const polarity = item.polarity === "negative" ? "negative" : item.polarity === "positive" ? "positive" : "unknown";
  append(
    top,
    badge(polarity === "negative" ? "نقطه ضعف" : polarity === "positive" ? "نقطه قوت" : "شاهد", polarity === "negative" ? "warning" : polarity === "positive" ? "success" : "neutral"),
    element("span", "evidence-id", `comment_rowid: ${item.comment_rowid}`),
    element("span", "evidence-id", `product: ${item.product_id || "—"}`),
    item.source ? badge(`منبع: ${item.source}`, "info") : null,
  );
  append(card, top, element("p", "evidence-text", item.text || "—"));
  return card;
}

function productCard(item, index) {
  const card = element("article", "product-card");
  const rank = element("div", "product-rank", formatNumber(index + 1));
  const body = element("div");
  append(body, element("h3", "product-title", item.title_fa || "محصول بدون عنوان"));
  const meta = element("div", "product-meta");
  append(
    meta,
    element("span", "", `دسته: ${categoryLabel(item.sub_category)}`),
    element("span", "", `برند: ${item.Brand || "نامشخص"}`),
    element("span", "", `امتیاز: ${formatNumber(item.Rate, true)}`),
    element("span", "", `کامنت: ${formatNumber(item.n_comments)}`),
    element("span", "", `پیشنهاد: ${formatPercent(item.n_comments ? item.n_rec / item.n_comments : null)}`),
    element("span", "evidence-id", `ID: ${item.product_id}`),
  );
  append(body, meta);
  const actions = element("div", "product-actions");
  const price = element("div", "product-price");
  append(price, element("span", "", "قیمت ثبت‌شده"), element("strong", "", formatPrice(item.Price)));
  const ask = element("button", "button secondary compact", "پرسش درباره محصول");
  ask.type = "button";
  ask.dataset.action = "ask";
  ask.dataset.productId = item.product_id;
  const compare = element("button", "button secondary compact", selectedProducts.has(item.product_id) ? "حذف از مقایسه" : "افزودن به مقایسه");
  compare.type = "button";
  compare.dataset.action = "compare";
  compare.dataset.productId = item.product_id;
  append(actions, price, ask, compare);
  append(card, rank, body, actions);
  return card;
}

function renderSearch(data) {
  const container = byId("search-results");
  container.replaceChildren();
  if (!data.results.length) {
    append(container, emptyState("محصولی پیدا نشد", "عبارت را دقیق‌تر کن یا نام مدل و کد محصول را اضافه کن."));
    setStatus("search-status", "نتیجه‌ای برای این عبارت وجود نداشت.", "error");
    return;
  }
  data.results.forEach((item, index) => container.appendChild(productCard(item, index)));
  const note = element("p", "retrieval-note", `منبع: ${data.parsed.fts_error ? "fallback با خطای FTS" : "FTS5 + BM25 + Wilson"} • ${formatNumber(data.results.length)} نتیجه`);
  container.appendChild(note);
  setStatus("search-status", `${formatNumber(data.results.length)} محصول مرتبط پیدا شد.`, "success");
  if (data.parsed.fts_error) toast("FTS در دسترس نبود و جست‌وجوی جایگزین استفاده شد.");
}

function renderQA(data) {
  const container = byId("qa-results");
  container.replaceChildren();
  if (data.abstain) {
    append(container, emptyState("پاسخ grounded صادر نشد", data.reason || "شواهد کافی برای پاسخ به این پرسش وجود ندارد.", true));
    setStatus("qa-status", "سیستم برای جلوگیری از پاسخ بی‌پشتوانه خودداری کرد.", "error");
    return;
  }
  const card = element("article", "answer-card");
  const head = element("div", "answer-head");
  const heading = element("div");
  append(heading, element("h3", "", data.product || "پاسخ محصول"), element("p", "evidence-id", `product_id: ${data.product_id}`));
  append(head, heading, badge(`منبع: ${data.retrieval}`, "info"));
  append(card, head, element("p", "answer-text", data.answer));
  const stats = element("div", "answer-stats");
  const recRate = data.stats && data.stats.n_comments ? data.stats.n_rec / data.stats.n_comments : null;
  append(
    stats,
    element("span", "stat-pill", `کامنت canonical: ${formatNumber(data.stats?.n_comments)}`),
    element("span", "stat-pill", `نرخ پیشنهاد: ${formatPercent(recRate)}`),
    element("span", "stat-pill", `Wilson lower bound: ${formatNumber(data.stats?.wilson_lo, true)}`),
    element("span", "stat-pill", `کامنت‌های بررسی‌شده: ${formatNumber(data.n_comments_used)}`),
    element("span", "stat-pill", "LLM: خیر"),
  );
  append(card, stats);
  const verification = element("div", "verification-row");
  append(
    verification,
    badge(`شواهد: ${data.verification?.evidence ? "معتبر" : "نامعتبر"}`, data.verification?.evidence ? "success" : "warning"),
    badge(`آمار: ${data.verification?.stats ? "معتبر" : "نامعتبر"}`, data.verification?.stats ? "success" : "warning"),
    badge(`نشان‌دادن شاهد: ${data.verification?.answer ? "معتبر" : "نامعتبر"}`, data.verification?.answer ? "success" : "warning"),
  );
  append(card, verification);
  const evidenceSection = element("section", "evidence-section");
  append(evidenceSection, element("h4", "", `شواهد پاسخ (${formatNumber(data.evidence?.length || 0)})`));
  const evidenceList = element("div", "evidence-list");
  (data.evidence || []).forEach((item) => evidenceList.appendChild(evidenceCard(item)));
  append(evidenceSection, evidenceList);
  append(card, evidenceSection);
  container.appendChild(card);
  setStatus("qa-status", "پاسخ از شواهد canonical ساخته و توسط verifier بررسی شد.", "success");
}

function miniEvidenceList(items) {
  const list = element("ul");
  (items || []).slice(0, 3).forEach((item) => {
    const row = element("li", "", item.text);
    append(row, element("span", "evidence-id", ` [${item.comment_rowid}]`));
    list.appendChild(row);
  });
  if (!items || !items.length) append(list, element("li", "", "شاهد کافی وجود ندارد."));
  return list;
}

function comparisonCard(item) {
  const card = element("article", "compare-card");
  append(card, element("h3", "", item.product?.title_fa || item.product_id), element("p", "evidence-id", `product_id: ${item.product_id}`));
  const metrics = element("div", "compare-metrics");
  const recRate = item.stats?.n_comments ? item.stats.n_rec / item.stats.n_comments : null;
  const values = [
    ["قیمت ثبت‌شده", formatPrice(item.product?.Price)],
    ["کامنت canonical", formatNumber(item.stats?.n_comments)],
    ["نرخ پیشنهاد", formatPercent(recRate)],
    ["Wilson lower bound", formatNumber(item.stats?.wilson_lo, true)],
  ];
  values.forEach(([label, value]) => {
    const box = element("div");
    append(box, element("span", "", label), element("strong", "", value));
    metrics.appendChild(box);
  });
  append(card, metrics);
  const strengths = element("section", "compare-section");
  append(strengths, element("h4", "", "نقاط قوت"), miniEvidenceList(item.strengths));
  const weaknesses = element("section", "compare-section negative");
  append(weaknesses, element("h4", "", "نقاط ضعف"), miniEvidenceList(item.weaknesses));
  const checks = element("div", "verification-row");
  append(checks, passBadge(item.verification?.stats), passBadge(item.verification?.evidence));
  append(card, strengths, weaknesses, checks);
  return card;
}

function renderCompare(data) {
  const container = byId("compare-results");
  container.replaceChildren();
  if (data.abstain) {
    append(container, emptyState("مقایسه انجام نشد", data.reason || "دو محصول متفاوت لازم است.", true));
    setStatus("compare-status", "برای مقایسه، دو محصول معتبر و متفاوت وارد کن.", "error");
    return;
  }
  const verdict = element("article", "verdict-card");
  const verdictText = element("div");
  append(verdictText, element("h3", "", "برنده بر اساس معیار محافظه‌کارانه"), element("p", "", data.verdict_criterion || "بیشترین Wilson lower bound نرخ پیشنهاد"));
  const criterion = data.verdict_criterion === "highest Wilson lower bound of recommendation rate"
    ? "بیشترین حد پایین Wilson برای نرخ پیشنهاد"
    : data.verdict_criterion;
  append(verdict, verdictText, element("strong", "", data.verdict_by_wilson_lo || "نامشخص"));
  verdictText.querySelector("p").textContent = criterion || "معیار پاسخ موجود نیست.";
  container.appendChild(verdict);
  const grid = element("div", "comparison-grid");
  (data.items || []).forEach((item) => grid.appendChild(comparisonCard(item)));
  container.appendChild(grid);
  const details = element("details", "panel comparison-answer");
  append(details, element("summary", "", "پاسخ متنی مقایسه و شواهد"));
  const checks = element("div", "verification-row");
  append(checks, passBadge(data.verification?.answer), passBadge(data.verification?.all_stats));
  append(details, element("p", "answer-text", data.answer), checks);
  container.appendChild(details);
  setStatus("compare-status", `${formatNumber(data.items?.length || 0)} محصول با شواهد مستقل مقایسه شد.`, "success");
}

function aspectPanel(title, rows, negative) {
  const panel = element("article", `aspect-panel ${negative ? "negative" : "positive"}`);
  append(panel, element("h3", "", title));
  const max = Math.max(1, ...rows.map((row) => Number(row.n) || 0));
  rows.forEach((row) => {
    const line = element("div", "bar-row");
    const track = element("div", "bar-track");
    const fill = element("div", "bar-fill");
    fill.style.width = `${Math.max(2, (Number(row.n || 0) / max) * 100)}%`;
    track.appendChild(fill);
    append(line, element("span", "bar-label", row.aspect || "نامشخص"), track, element("span", "bar-value", formatNumber(row.n)));
    panel.appendChild(line);
  });
  if (!rows.length) append(panel, element("p", "muted", "داده‌ای برای این شاخص وجود ندارد."));
  return panel;
}

function brandTable(rows) {
  const wrap = element("div", "table-wrap");
  const table = element("table");
  const head = element("thead");
  const headRow = element("tr");
  ["برند", "محصول", "کامنت"].forEach((label) => headRow.appendChild(element("th", "", label)));
  head.appendChild(headRow);
  const body = element("tbody");
  rows.forEach((row) => {
    const line = element("tr");
    append(line, element("td", "", row.Brand || "نامشخص"), element("td", "", formatNumber(row.n_products)), element("td", "", formatNumber(row.n_comments)));
    body.appendChild(line);
  });
  append(table, head, body, wrap);
  return wrap;
}

function renderAnalytics(data) {
  const container = byId("analytics-results");
  container.replaceChildren();
  if (data.abstain) {
    append(container, emptyState("تحلیل انجام نشد", data.reason || "دسته معتبر پیدا نشد.", true));
    setStatus("analytics-status", "دسته‌بندی معتبر انتخاب کن.", "error");
    return;
  }
  const summary = element("div", "analytics-summary");
  [["دسته", categoryLabel(data.sub_category)], ["محصول canonical", formatNumber(data.n_products)], ["کامنت canonical", formatNumber(data.n_comments)]].forEach(([label, value]) => {
    const card = element("div", "summary-card");
    append(card, element("span", "", label), element("strong", "", value));
    summary.appendChild(card);
  });
  container.appendChild(summary);
  const aspects = element("div", "aspect-grid");
  append(aspects, aspectPanel("پرتکرارترین شکایت‌ها", data.top_complaints || [], true), aspectPanel("پرتکرارترین تعریف‌ها", data.top_praises || [], false));
  container.appendChild(aspects);
  const brands = element("article", "panel");
  append(brands, element("h3", "", "سهم برندها در دسته"), brandTable(data.brands || []));
  container.appendChild(brands);
  const evidence = element("article", "panel");
  append(evidence, element("h3", "", "شواهد قابل بررسی"));
  const list = element("div", "evidence-list");
  (data.evidence || []).forEach((item) => list.appendChild(evidenceCard(item)));
  append(evidence, list);
  container.appendChild(evidence);
  setStatus("analytics-status", "آمار canonical و شواهد دسته با موفقیت نمایش داده شد.", "success");
}

async function loadOverview() {
  const status = byId("overview-status");
  status.textContent = "در حال خواندن داده‌های پایگاه داده…";
  status.className = "inline-status";
  byId("overview-content").hidden = true;
  try {
    const data = await api("/api/overview");
    byId("overview-products").textContent = formatNumber(data.database.n_products);
    byId("overview-comments").textContent = formatNumber(data.database.n_comments);
    byId("overview-aspects").textContent = formatNumber(data.database.n_aspects);
    byId("overview-categories").textContent = formatNumber(data.database.n_categories);
    byId("fts-products").textContent = data.database.tables.fts_products ? "آماده" : "ناموجود";
    byId("fts-comments").textContent = data.database.tables.fts_comments ? "آماده" : "ناموجود";
    byId("canonical-comments").textContent = data.database.tables.canonical_comment_ids ? "آماده" : "ناموجود";
    byId("database-name").textContent = data.database.name;
    const quickBadge = byId("quick-check-badge");
    quickBadge.textContent = data.quick_check === "ok" ? "quick_check: ok" : "quick_check اجرا نشده";
    quickBadge.className = `badge ${data.quick_check === "ok" ? "success" : "neutral"}`;
    byId("report-match").textContent = data.full_data_report_matches_database
      ? "گزارش ارزیابی با تعداد رکوردهای همین پایگاه داده مطابقت دارد."
      : "گزارش ارزیابی متعلق به داده کامل است و لزوماً با این پایگاه فعال مطابقت ندارد.";
    byId("score-intent").textContent = formatNumber(data.evaluation.intent_macro_f1, true);
    byId("score-recall").textContent = formatNumber(data.evaluation.search_recall_at_5, true);
    byId("score-grounded").textContent = formatNumber(data.evaluation.grounded_answer_positive_f1, true);
    byId("score-cases").textContent = formatNumber(data.evaluation.test_cases);
    const evaluationNote = data.evaluation.note || "منبع: reports/metrics_assistant.json";
    byId("evaluation-note").textContent = evaluationNote.startsWith("Gold slots")
      ? "مقادیر طلایی فقط برای امتیازدهی استفاده شده‌اند."
      : evaluationNote;
    byId("budget-cost").textContent = formatCost(data.llm_budget.cost_usd);
    byId("budget-calls").textContent = formatNumber(data.llm_budget.paid_calls);
    byId("budget-tokens").textContent = formatNumber(data.llm_budget.total_tokens);
    const budgetBadge = byId("budget-badge");
    const within = data.llm_budget.within_budget !== false;
    budgetBadge.textContent = within ? "در حد مجاز" : "متوقف‌شده";
    budgetBadge.className = `badge ${within ? "success" : "warning"}`;
    status.textContent = "";
    byId("overview-content").hidden = false;
  } catch (error) {
    status.textContent = error.message || "دریافت نمای کلی ناموفق بود.";
    status.className = "inline-status error";
  }
}

async function loadCategories() {
  if (categoriesLoaded) return;
  const select = byId("analytics-category");
  try {
    const data = await api("/api/categories");
    select.replaceChildren(new Option("انتخاب دسته‌بندی", ""));
    data.categories.forEach((item) => select.add(new Option(`${item.label} (${formatNumber(item.n_products)} محصول)`, item.value)));
    categoriesLoaded = true;
  } catch (error) {
    select.replaceChildren(new Option("دریافت دسته‌ها ناموفق بود", ""));
    toast(error.message || "دریافت دسته‌ها ناموفق بود.");
  }
}

byId("search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const query = byId("search-query").value.trim();
  if (!query) return;
  byId("search-results").replaceChildren();
  withLoading(form, "search-status", async () => renderSearch(await api("/api/search", { query, limit: 6 })));
});

byId("qa-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const query = byId("qa-query").value.trim();
  if (!query) return;
  const productId = byId("qa-product").value.trim();
  byId("qa-results").replaceChildren();
  withLoading(form, "qa-status", async () => renderQA(await api("/api/qa", { query, product_id: productId || undefined })));
});

byId("compare-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const query = byId("compare-query").value.trim();
  const first = byId("compare-id-1").value.trim();
  const second = byId("compare-id-2").value.trim();
  if ((first && !second) || (!first && second)) {
    setStatus("compare-status", "برای ورود دستی، شناسه هر دو محصول را وارد کن.", "error");
    return;
  }
  if (!query && !first) {
    setStatus("compare-status", "عبارت مقایسه یا شناسه دو محصول را وارد کن.", "error");
    return;
  }
  byId("compare-results").replaceChildren();
  const payload = first ? { product_ids: [first, second] } : { query };
  withLoading(form, "compare-status", async () => renderCompare(await api("/api/compare", payload)));
});

byId("analytics-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const category = byId("analytics-category").value;
  const query = byId("analytics-query").value.trim();
  if (!category && !query) {
    setStatus("analytics-status", "یک دسته‌بندی انتخاب کن یا عبارت دسته وارد کن.", "error");
    return;
  }
  byId("analytics-results").replaceChildren();
  const payload = category ? { category } : { query };
  withLoading(form, "analytics-status", async () => renderAnalytics(await api("/api/analytics", payload)));
});

byId("search-results").addEventListener("click", (event) => {
  const button = event.target.closest("button[data-action]");
  if (!button) return;
  const productId = button.dataset.productId;
  if (button.dataset.action === "ask") {
    byId("qa-product").value = productId;
    byId("qa-query").value = "این محصول چه ایرادهایی دارد؟";
    switchView("qa");
    byId("qa-form").requestSubmit();
    return;
  }
  if (selectedProducts.has(productId)) {
    selectedProducts.delete(productId);
    toast("محصول از فهرست مقایسه حذف شد.");
  } else {
    if (selectedProducts.size >= 4) {
      toast("حداکثر ۴ محصول می‌توانی به مقایسه اضافه کنی.");
      return;
    }
    selectedProducts.add(productId);
    toast("محصول به فهرست مقایسه اضافه شد.");
  }
  const ids = [...selectedProducts];
  byId("compare-id-1").value = ids[0] || "";
  byId("compare-id-2").value = ids[1] || "";
  if (ids.length >= 2) {
    byId("compare-query").value = "";
    toast(`${formatNumber(ids.length)} محصول برای مقایسه آماده است.`);
  }
  byId("search-results").querySelectorAll("button[data-action='compare']").forEach((item) => {
    item.textContent = selectedProducts.has(item.dataset.productId) ? "حذف از مقایسه" : "افزودن به مقایسه";
  });
});

document.querySelectorAll(".nav-item").forEach((button) => {
  button.addEventListener("click", () => switchView(button.dataset.view));
  button.addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const items = [...document.querySelectorAll(".nav-item")];
    const current = items.indexOf(button);
    let next = current;
    if (event.key === "ArrowLeft") next = (current + 1) % items.length;
    if (event.key === "ArrowRight") next = (current - 1 + items.length) % items.length;
    if (event.key === "Home") next = 0;
    if (event.key === "End") next = items.length - 1;
    items[next].focus();
    switchView(items[next].dataset.view);
  });
});

document.querySelectorAll("[data-go]").forEach((button) => button.addEventListener("click", () => switchView(button.dataset.go)));
document.querySelectorAll("[data-example-query]").forEach((button) => {
  button.addEventListener("click", () => {
    byId("search-query").value = button.dataset.exampleQuery;
    byId("search-form").requestSubmit();
  });
});

window.addEventListener("hashchange", () => {
  const view = location.hash.slice(1);
  if (viewTitles[view]) switchView(view);
});

const initialView = location.hash.slice(1);
switchView(viewTitles[initialView] ? initialView : "overview");
