/* llm.asm CSR shell — minimal client-side app.
 *
 * Renders the CSR UI in the browser from static data only. No backend is
 * required; inference happens client-side or via an explicitly paired local
 * service (see P7.15 pairing). All DOM writes go through textContent or
 * createElement — never innerHTML with untrusted data.
 */
(function () {
  "use strict";

  const root = document.getElementById("root");

  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (key === "class") node.className = value;
      else if (key === "text") node.textContent = value;
      else node.setAttribute(key, value);
    }
    for (const child of children || []) node.appendChild(child);
    return node;
  }

  function renderShell() {
    root.textContent = "";
    const header = el("header", {}, [
      el("h1", { text: "llm.asm" }),
      el("p", { text: "Client-side inference shell — no backend required" }),
      el("nav", {}, [
        el("a", { href: "../", text: "Home" }),
        el("a", { href: "../benchmarks/", text: "Benchmarks" }),
        el("a", { href: "../docs/", text: "Docs" }),
      ]),
    ]);

    const status = el("p", { id: "csr-status", class: "status", text: "Shell loaded. No inference backend attached." });

    const actions = el("div", { class: "actions" }, [
      el("button", { id: "check-support", text: "Check browser capabilities" }),
      el("button", { id: "pair-service", text: "Pair a local service" }),
    ]);

    const results = el("pre", { id: "csr-results", class: "results" });

    root.appendChild(header);
    root.appendChild(status);
    root.appendChild(actions);
    root.appendChild(results);

    document.getElementById("check-support").addEventListener("click", checkSupport);
    document.getElementById("pair-service").addEventListener("click", () => {
      results.textContent =
        "Pairing requires an explicitly started local service.\n" +
        "See docs/planning/2026-12-09-p7-15-local-service-pairing.md for the pairing protocol.";
    });
  }

  function checkSupport() {
    const results = document.getElementById("csr-results");
    const lines = [];
    lines.push("WebAssembly: " + (typeof WebAssembly === "object" ? "available" : "missing"));
    lines.push("WebGPU: " + (typeof navigator !== "undefined" && "gpu" in navigator ? "available" : "missing"));
    lines.push("Workers: " + (typeof Worker === "function" ? "available" : "missing"));
    lines.push("Caches: " + (typeof caches === "object" ? "available" : "missing"));
    results.textContent = lines.join("\n");
  }

  function registerServiceWorker() {
    if ("serviceWorker" in navigator) {
      navigator.serviceWorker.register("service-worker.js").catch(() => {
        /* Offline support is best-effort; the shell works without it. */
      });
    }
  }

  renderShell();
  registerServiceWorker();
})();
