/*
 * Small progressive enhancements shared by every page. The Content Security
 * Policy forbids inline scripts and event handlers, so pages opt in with data
 * attributes instead:
 *
 *   <form data-confirm="Really delete?">       ask before submitting
 *   <form data-loading-text="Uploading…"       disable the submit button and
 *         data-loading-message="…">            announce progress while the
 *                                              server works
 *
 * Everything works without JavaScript; this only adds confirmations and
 * loading feedback.
 */
(function () {
  "use strict";

  function onSubmit(event) {
    var form = event.target;
    if (!(form instanceof HTMLFormElement)) return;

    var question = form.getAttribute("data-confirm");
    if (question && !window.confirm(question)) {
      event.preventDefault();
      return;
    }

    var loadingText = form.getAttribute("data-loading-text");
    if (!loadingText) return;
    var button = form.querySelector('button[type="submit"]');
    if (button) {
      // Disable on the next tick so the button's own value is still submitted.
      window.setTimeout(function () {
        button.disabled = true;
        button.textContent = loadingText;
      }, 0);
    }
    form.setAttribute("aria-busy", "true");
    var status = form.querySelector("[data-loading-status]");
    var message = form.getAttribute("data-loading-message");
    if (status && message) status.textContent = message;
  }

  document.addEventListener("submit", onSubmit);

  // Restore buttons if the browser brings the page back from its cache
  // (e.g. after pressing Back while a request was running).
  window.addEventListener("pageshow", function (event) {
    if (!event.persisted) return;
    document.querySelectorAll("form[aria-busy]").forEach(function (form) {
      form.removeAttribute("aria-busy");
      var button = form.querySelector('button[type="submit"]');
      if (button) button.disabled = false;
    });
  });
})();
