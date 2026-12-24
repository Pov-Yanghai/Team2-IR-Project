// Small UI helpers: Boolean syntax help, empty-search guard, busy state.
(function () {
  "use strict";
  var form = document.getElementById("search-form");
  if (!form) { return; }
  var modes = Array.prototype.slice.call(form.querySelectorAll('input[name="mode"]'));
  var modeDescription = document.getElementById("mode-description");
  var methodWrap = document.getElementById("manual-method-wrap");
  var method = document.getElementById("method");
  var help = document.getElementById("boolean-help");
  var button = document.getElementById("search-btn");
  var buttonLabel = button.querySelector(".search-button-label");
  var spinner = button.querySelector(".spinner-border");
  var textInputs = ["q", "title", "skills", "location"].map(function (id) { return document.getElementById(id); });

  function selectedMode() {
    return modes.find(function (radio) { return radio.checked; }).value;
  }

  function toggleHelp() {
    var automatic = selectedMode() === "auto";
    methodWrap.hidden = automatic;
    method.disabled = automatic;
    help.hidden = automatic ? !/["'].*["']|\b(?:AND|OR|NOT)\b/i.test(textInputs[0].value) : method.value !== "boolean";
    modeDescription.textContent = automatic
      ? "We’ll use Boolean for operators or quoted phrases, TF-IDF for comma-separated keywords, and BM25 for other job searches."
      : "Choose a technique: BM25 for broad job searches, TF-IDF for ranked similarity, or Boolean for precise operators and phrases.";
    var methodDescriptions = {
      bm25: "Ranked keyword search designed for finding relevant documents.",
      tfidf: "Ranks postings by the similarity of their terms to your keyword query.",
      boolean: "Boolean Strict evaluates explicit AND, OR, NOT, and phrase operators; adjacent terms are ANDed.",
      boolean_relaxed: "Boolean Relaxed matches any query term and sorts matching postings newest first."
    };
    document.getElementById("method-description").textContent = methodDescriptions[method.value] || "";
  }

  method.addEventListener("change", toggleHelp);
  modes.forEach(function (radio) { radio.addEventListener("change", toggleHelp); });
  textInputs[0].addEventListener("input", toggleHelp);
  toggleHelp();

  form.addEventListener("submit", function (event) {
    var hasText = textInputs.some(function (el) { return el && el.value.trim() !== ""; });
    if (!hasText) {
      event.preventDefault();
      textInputs[0].focus();
      textInputs[0].classList.add("is-invalid");
      return;
    }
    // Do not send empty parameters to keep result URLs short.
    Array.prototype.forEach.call(form.elements, function (el) {
      if (el.name && el.value === "" && el.tagName !== "BUTTON") { el.disabled = true; }
    });
    button.disabled = true;
    buttonLabel.textContent = "Searching";
    spinner.hidden = false;
  });
  window.addEventListener("pageshow", function () {
    button.disabled = false;
    buttonLabel.textContent = "Search jobs";
    spinner.hidden = true;
    Array.prototype.forEach.call(form.elements, function (el) { el.disabled = false; });
    toggleHelp();
  });
  textInputs[0].addEventListener("input", function () { this.classList.remove("is-invalid"); });
})();
