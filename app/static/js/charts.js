/*
 * Renders DataPilot chart specs with Chart.js.
 *
 * Each chart is a <figure class="chart"> containing a <canvas> and a
 * <script type="application/json" class="chart-data"> block produced by the
 * server's chart builder. The JSON is parsed as data only (never evaluated),
 * checked against the expected shape, and mapped onto a fixed Chart.js
 * configuration. Every value is also in the results table next to the chart.
 */
(function () {
  "use strict";

  if (typeof window.Chart === "undefined") return; // table remains the fallback

  // Categorical slots in fixed order (validated for colour-vision deficiency
  // on the white surface); never cycled - charts have at most 6 parts.
  var PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"];
  var TEXT = "#1c2430";
  var MUTED = "#667085";
  var GRID = "#eef0f3";
  var SURFACE = "#ffffff";
  var TYPES = { bar: true, line: true, pie: true };

  var reducedMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  Chart.defaults.font.family = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
  Chart.defaults.font.size = 12;
  Chart.defaults.color = MUTED;

  function formatNumber(value) {
    if (value === null || value === undefined) return "no value";
    return Number(value).toLocaleString(undefined, { maximumFractionDigits: 2 });
  }

  function isValidSpec(spec) {
    if (!spec || spec.version !== 1 || !TYPES[spec.type]) return false;
    if (!Array.isArray(spec.labels) || !Array.isArray(spec.datasets) || spec.datasets.length < 1) return false;
    return spec.datasets.every(function (d) {
      return typeof d.label === "string" && Array.isArray(d.data) && d.data.length === spec.labels.length &&
        d.data.every(function (v) { return v === null || typeof v === "number"; });
    });
  }

  function axisTitle(text) {
    return { display: Boolean(text), text: text || "", color: MUTED, font: { weight: "500" } };
  }

  function tooltip() {
    return {
      backgroundColor: TEXT,
      titleColor: SURFACE,
      bodyColor: SURFACE,
      padding: 8,
      callbacks: {
        label: function (ctx) {
          var raw = ctx.chart.config.type === "pie" ? ctx.parsed : (ctx.chart.options.indexAxis === "y" ? ctx.parsed.x : ctx.parsed.y);
          return " " + ctx.dataset.label + ": " + formatNumber(raw);
        },
      },
    };
  }

  function barConfig(spec, box) {
    // Long or many category names read better as horizontal bars.
    var longest = spec.labels.reduce(function (m, l) { return Math.max(m, l.length); }, 0);
    var horizontal = spec.labels.length > 12 || longest > 16;
    if (horizontal) box.style.height = Math.max(240, spec.labels.length * 26 + 70) + "px";
    var valueAxis = {
      beginAtZero: true,
      grid: { color: GRID },
      border: { display: false },
      ticks: { callback: function (v) { return formatNumber(v); } },
      title: axisTitle(spec.y_title),
    };
    var categoryAxis = { grid: { display: false }, ticks: { color: TEXT }, title: axisTitle(spec.x_title) };
    return {
      type: "bar",
      data: {
        labels: spec.labels,
        datasets: spec.datasets.map(function (d, i) {
          return {
            label: d.label,
            data: d.data,
            backgroundColor: PALETTE[i],
            borderRadius: 4,
            borderSkipped: "start",
            maxBarThickness: 48,
          };
        }),
      },
      options: {
        indexAxis: horizontal ? "y" : "x",
        scales: horizontal ? { x: valueAxis, y: categoryAxis } : { x: categoryAxis, y: valueAxis },
        interaction: { mode: "nearest", intersect: true },
        plugins: { legend: { display: spec.datasets.length > 1 }, tooltip: tooltip() },
      },
    };
  }

  function lineConfig(spec) {
    var showPoints = spec.labels.length <= 30;
    return {
      type: "line",
      data: {
        labels: spec.labels,
        datasets: spec.datasets.map(function (d, i) {
          return {
            label: d.label,
            data: d.data,
            borderColor: PALETTE[i],
            backgroundColor: PALETTE[i],
            borderWidth: 2,
            pointRadius: showPoints ? 4 : 0,
            pointHoverRadius: 5,
            pointBorderColor: SURFACE,
            pointBorderWidth: 2,
            tension: 0,
            spanGaps: false,
          };
        }),
      },
      options: {
        scales: {
          x: { grid: { display: false }, ticks: { color: TEXT, maxRotation: 45, autoSkip: true }, title: axisTitle(spec.x_title) },
          y: {
            grid: { color: GRID },
            border: { display: false },
            ticks: { callback: function (v) { return formatNumber(v); } },
            title: axisTitle(spec.y_title),
          },
        },
        // Hovering anywhere along x shows every series at that point.
        interaction: { mode: "index", intersect: false },
        plugins: { legend: { display: spec.datasets.length > 1 }, tooltip: tooltip() },
      },
    };
  }

  function pieConfig(spec) {
    var d = spec.datasets[0];
    return {
      type: "pie",
      data: {
        labels: spec.labels,
        datasets: [{
          label: d.label,
          data: d.data,
          backgroundColor: PALETTE.slice(0, spec.labels.length),
          borderColor: SURFACE,
          borderWidth: 2,
        }],
      },
      options: {
        plugins: {
          legend: { display: true, position: "bottom", labels: { color: TEXT, boxWidth: 12, padding: 12 } },
          tooltip: tooltip(),
        },
      },
    };
  }

  function render(figure) {
    var dataEl = figure.querySelector("script.chart-data");
    var canvas = figure.querySelector("canvas");
    var box = figure.querySelector(".chart-box");
    if (!dataEl || !canvas || !box) return;

    var spec;
    try {
      spec = JSON.parse(dataEl.textContent);
    } catch (e) {
      return;
    }
    if (!isValidSpec(spec)) return;

    var config = spec.type === "bar" ? barConfig(spec, box) : spec.type === "line" ? lineConfig(spec) : pieConfig(spec);
    config.options.responsive = true;
    config.options.maintainAspectRatio = false;
    config.options.animation = reducedMotion ? false : { duration: 250 };

    new Chart(canvas, config);
    figure.classList.add("chart-ready");
  }

  document.querySelectorAll("figure.chart").forEach(render);
})();
