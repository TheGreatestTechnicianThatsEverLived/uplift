"use strict";

const byId = (id) => document.getElementById(id);
const forecastForm = byId("forecast-form");
const purchaseToggle = byId("use-purchases");
const purchaseFields = byId("purchase-fields");
const historyFilter = byId("history-filter");
const historyRows = byId("history-rows");
const historyStatus = byId("history-status");
const previous = byId("page-prev");
const next = byId("page-next");
const accountButton = byId("account");
const loginDialog = byId("login-dialog");
const loginForm = byId("login-form");

const percent = new Intl.NumberFormat("ru-RU", { style: "percent", minimumFractionDigits: 2, maximumFractionDigits: 2 });
const points = new Intl.NumberFormat("ru-RU", { signDisplay: "exceptZero", minimumFractionDigits: 2, maximumFractionDigits: 2 });
const dateTime = new Intl.DateTimeFormat("ru-RU", { dateStyle: "short", timeStyle: "short" });
const dateOnly = new Intl.DateTimeFormat("ru-RU", { dateStyle: "long", timeZone: "UTC" });

let historyQuery = { model: "", limit: 10, offset: 0 };
let historyRequest;
let auth;
let logoutTimer;

class ApiError extends Error {
  constructor(status, detail) {
    super(`Ошибка API (${status})`);
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson(path, options = {}) {
  const response = await fetch(path, { cache: "no-store", ...options });
  if (response.status === 204) return null;
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new ApiError(response.status, body.detail);
  }
  return response.json();
}

function sendJson(path, payload) {
  return requestJson(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

function showStatus(target, text = "", isError = false) {
  target.textContent = text;
  target.classList.toggle("error", isError);
  target.hidden = !text;
}

function errorText(error) {
  if (error.status === 422) {
    const fields = Array.isArray(error.detail)
      ? error.detail.map((item) => item.loc.slice(1)
        .filter((part) => part !== "ForwardRequest" && !String(part).startsWith("list["))
        .join(".")).filter(Boolean)
      : [];
    return fields.length ? `Проверьте поля ${fields.join(", ")}.` : "Проверьте введённые данные.";
  }
  return error instanceof ApiError ? error.message : "Сервис недоступен. Повторите попытку.";
}

async function loadInfo() {
  const info = await requestJson("/info");
  byId("active-model").textContent = info.model;
  byId("reference-date").textContent = dateOnly.format(new Date(`${info.reference_date}Z`));
  const modelOption = document.createElement("option");
  modelOption.value = info.model;
  byId("model-options").append(modelOption);
  byId("model-info").hidden = false;
}

function updatePurchaseFields() {
  purchaseFields.hidden = !purchaseToggle.checked;
  purchaseFields.disabled = !purchaseToggle.checked;
}

function renderPrediction(prediction) {
  byId("result-uplift").textContent = points.format(prediction.uplift * 100);
  byId("result-sms").textContent = percent.format(prediction.p_sms);
  byId("result-control").textContent = percent.format(prediction.p_control);
  byId("sms-meter").value = prediction.p_sms;
  byId("control-meter").value = prediction.p_control;
}

purchaseToggle.addEventListener("change", updatePurchaseFields);

byId("fill-example").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  const status = byId("forecast-status");
  button.disabled = true;
  try {
    const { purchases, ...profile } = await requestJson("/examples/forward.json");
    for (const [field, value] of Object.entries({ ...profile, ...purchases })) {
      forecastForm.elements.namedItem(field).value = value;
    }
    purchaseToggle.checked = Boolean(purchases);
    updatePurchaseFields();
    showStatus(status);
  } catch (error) {
    showStatus(status, errorText(error), true);
  } finally {
    button.disabled = false;
  }
});

forecastForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = forecastForm.querySelector('button[type="submit"]');
  const status = byId("forecast-status");
  const form = Object.fromEntries(new FormData(forecastForm));
  const payload = {
    age: form.age ? Number(form.age) : null,
    gender: form.gender,
    first_issue_date: form.first_issue_date || null,
    first_redeem_date: form.first_redeem_date || null,
  };
  if (purchaseToggle.checked) {
    payload.purchases = {
      first_purchase: form.first_purchase,
      last_purchase: form.last_purchase,
      receipt_count: Number(form.receipt_count),
      total_spend: Number(form.total_spend),
    };
  }
  button.disabled = true;
  showStatus(status, "Вычисляем прогноз…");
  try {
    const prediction = await sendJson("/forward", payload);
    renderPrediction(prediction);
    showStatus(status, `Прогноз №${prediction.id} сохранён в истории.`);
    void loadHistory(historyQuery);
  } catch (error) {
    showStatus(status, errorText(error), true);
  } finally {
    button.disabled = false;
  }
});

function renderHistory(predictions, emptyText = "Прогнозов нет.") {
  historyRows.replaceChildren();
  if (predictions.length === 0) {
    const cell = historyRows.insertRow().insertCell();
    cell.colSpan = 7;
    cell.className = "empty-row";
    cell.textContent = emptyText;
    return;
  }
  for (const prediction of predictions) {
    const row = historyRows.insertRow();
    const cells = [prediction.id, dateTime.format(new Date(prediction.created_at)), prediction.model,
      percent.format(prediction.p_sms), percent.format(prediction.p_control), points.format(prediction.uplift * 100)];
    for (const value of cells) row.insertCell().textContent = value;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "button secondary row-action";
    button.textContent = "Удалить";
    button.setAttribute("aria-label", `Удалить прогноз №${prediction.id}`);
    button.addEventListener("click", () => removePrediction(prediction.id, button));
    row.insertCell().append(button);
  }
}

async function loadHistory(query) {
  historyQuery = query;
  historyRequest?.abort();
  const request = new AbortController();
  historyRequest = request;
  const params = new URLSearchParams({ limit: query.limit + 1, offset: query.offset });
  if (query.model) params.set("model", query.model);
  previous.disabled = true;
  next.disabled = true;
  showStatus(historyStatus, "Загружаем историю…");
  try {
    const rows = await requestJson(`/history?${params}`, { signal: request.signal });
    if (historyRequest !== request) return false;
    if (rows.length === 0 && query.offset > 0) {
      return loadHistory({ ...query, offset: Math.max(0, query.offset - query.limit) });
    }
    renderHistory(rows.slice(0, query.limit));
    byId("page-label").textContent = `Страница ${query.offset / query.limit + 1}`;
    previous.disabled = query.offset === 0;
    next.disabled = rows.length <= query.limit;
    showStatus(historyStatus);
    return true;
  } catch (error) {
    if (historyRequest === request) {
      renderHistory([], "История недоступна.");
      showStatus(historyStatus, errorText(error), true);
    }
    return false;
  }
}

historyFilter.addEventListener("submit", (event) => {
  event.preventDefault();
  const filter = new FormData(historyFilter);
  void loadHistory({ model: filter.get("model").trim(), limit: Number(filter.get("page_size")), offset: 0 });
});
previous.addEventListener("click", () => loadHistory({ ...historyQuery, offset: historyQuery.offset - historyQuery.limit }));
next.addEventListener("click", () => loadHistory({ ...historyQuery, offset: historyQuery.offset + historyQuery.limit }));

function setAuth(token, expiresIn = 0) {
  clearTimeout(logoutTimer);
  const lifetime = expiresIn * 1000;
  auth = token ? { token, expiresAt: Date.now() + lifetime } : null;
  accountButton.textContent = auth ? "Выйти" : "Войти";
  if (auth && lifetime <= 2_147_483_647) logoutTimer = setTimeout(() => setAuth(null), lifetime);
}

function openLogin(message = "") {
  showStatus(byId("login-status"), message);
  if (!loginDialog.open) loginDialog.showModal();
}

accountButton.addEventListener("click", () => {
  if (auth) {
    setAuth(null);
  } else {
    openLogin();
  }
});
byId("login-cancel").addEventListener("click", () => loginDialog.close());
loginDialog.addEventListener("close", () => loginForm.reset());

loginForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const button = loginForm.querySelector('button[type="submit"]');
  const status = byId("login-status");
  const credentials = Object.fromEntries(new FormData(loginForm));
  button.disabled = true;
  showStatus(status, "Выполняем вход…");
  try {
    const token = await sendJson("/token", credentials);
    setAuth(token.access_token, token.expires_in);
    loginDialog.close();
  } catch (error) {
    showStatus(status, error.status === 401 ? "Неверное имя пользователя или пароль." : errorText(error), true);
  } finally {
    loginForm.elements.namedItem("password").value = "";
    button.disabled = false;
  }
});

async function removePrediction(id, button) {
  if (!auth || auth.expiresAt <= Date.now()) {
    setAuth(null);
    openLogin("Войдите, чтобы удалить прогноз.");
    return;
  }
  if (!window.confirm(`Удалить прогноз №${id}?`)) return;
  button.disabled = true;
  try {
    await requestJson(`/history/${id}`, { method: "DELETE", headers: { Authorization: `Bearer ${auth.token}` } });
    if (await loadHistory(historyQuery)) showStatus(historyStatus, `Прогноз №${id} удалён.`);
  } catch (error) {
    if (error.status === 401) {
      setAuth(null);
      openLogin("Сеанс истёк. Войдите снова.");
    } else if (error.status === 404) {
      if (await loadHistory(historyQuery)) showStatus(historyStatus, "Прогноз уже удалён.");
    } else {
      showStatus(historyStatus, errorText(error), true);
    }
  } finally {
    button.disabled = false;
  }
}

updatePurchaseFields();
void loadInfo().catch(() => {
  byId("active-model").textContent = "Недоступна";
  byId("reference-date").textContent = "—";
  byId("model-info").hidden = false;
});
void loadHistory(historyQuery);
