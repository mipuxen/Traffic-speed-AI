"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  let token = sessionStorage.getItem("ts-token") || "";
  let timer = null;

  const api = async (path, options = {}) => {
    const response = await fetch(path, {
      ...options,
      headers: { Authorization: `Bearer ${token}` },
      cache: "no-store",
    });
    if (!response.ok) throw new Error(String(response.status));
    return response.json();
  };

  const setConnected = (ok, text) => {
    $("conn").textContent = text;
    $("conn").className = `badge ${ok ? "ok" : "bad"}`;
  };

  const bars = (id, data, unit = "") => {
    const list = $(id);
    list.replaceChildren();
    const entries = Object.entries(data);
    if (!entries.length) {
      const li = document.createElement("li");
      li.textContent = "No data yet";
      list.append(li);
      return;
    }
    const max = Math.max(...entries.map(([, v]) => v));
    for (const [name, value] of entries) {
      const li = document.createElement("li");
      const label = document.createElement("span");
      label.textContent = name.replaceAll("_", " ");
      const bar = document.createElement("span");
      bar.className = "bar";
      bar.style.width = `${(100 * value) / max}%`;
      bar.setAttribute("aria-hidden", "true");
      const num = document.createElement("span");
      num.className = "num";
      num.textContent = `${value}${unit}`;
      li.append(label, bar, num);
      list.append(li);
    }
  };

  const fmt = (v, unit) => (v === null || v === undefined ? "N/A" : `${v}${unit}`);

  const refresh = async () => {
    try {
      const s = await api("/api/summary");
      setConnected(true, "Connected");
      $("valid").textContent = s.valid_speeds;
      $("mean").textContent = fmt(s.mean_kmh, " km/h");
      $("std").textContent = fmt(s.std_kmh, " km/h");
      $("coverage").textContent = s.valid_coverage === null ? "N/A" : `${Math.round(s.valid_coverage * 100)} %`;
      bars("by_direction", s.by_direction);
      bars("by_class", s.by_class);
      bars("by_color", s.by_color);
      bars("failures", s.failures);
      bars("hourly", Object.fromEntries(s.hourly.map((h) => [h.hour.slice(5).replace("T", " "), h.mean_kmh])), " km/h");
    } catch (err) {
      setConnected(false, err.message === "401" ? "Invalid token" : "Disconnected");
      if (err.message === "401") logout();
    }
  };

  const show = () => {
    const section = location.hash === "#privacy" ? "privacy" : "analytics";
    for (const id of ["analytics", "privacy"]) $(id).classList.toggle("hidden", !token || id !== section);
    $("login").classList.toggle("hidden", Boolean(token));
    for (const a of document.querySelectorAll("nav a")) {
      a.toggleAttribute("aria-current", a.getAttribute("href") === `#${section}`);
      if (a.hasAttribute("aria-current")) a.setAttribute("aria-current", "page");
    }
  };

  const logout = () => {
    token = "";
    sessionStorage.removeItem("ts-token");
    clearInterval(timer);
    show();
  };

  $("login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    token = $("token").value.trim();
    $("token").value = "";
    try {
      await api("/api/health");
      sessionStorage.setItem("ts-token", token);
      $("login-error").textContent = "";
      start();
    } catch {
      $("login-error").textContent = "That token was not accepted.";
      token = "";
    }
  });

  $("clear").addEventListener("click", () => $("clear-confirm").classList.remove("hidden"));
  $("clear-confirm").addEventListener("click", async () => {
    await api("/api/clear", { method: "POST" });
    $("clear-confirm").classList.add("hidden");
    $("clear-status").textContent = "All statistics deleted.";
    refresh();
  });

  const start = () => {
    show();
    refresh();
    clearInterval(timer);
    timer = setInterval(refresh, 2000);
  };

  window.addEventListener("hashchange", show);
  if (token) start(); else show();
})();
