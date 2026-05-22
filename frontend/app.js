const moneyFormatter = new Intl.NumberFormat("es-EC", {
  style: "currency",
  currency: "USD",
  maximumFractionDigits: 0,
});

const numberFormatter = new Intl.NumberFormat("es-EC");
const percentFormatter = new Intl.NumberFormat("es-EC", {
  style: "percent",
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});

let clientes = [];

function formatMoney(value) {
  return moneyFormatter.format(Number(value || 0));
}

function riskClass(label) {
  return {
    Crítico: "risk-critical",
    Alto: "risk-high",
    Medio: "risk-medium",
    Bajo: "risk-low",
  }[label] || "risk-low";
}

function recommendedAction(row) {
  if (row.clasificacion === "Crítico") return "Contacto preventivo inmediato";
  if (row.clasificacion === "Alto") return "Seguimiento en 48 horas";
  if (row.clasificacion === "Medio") return "Monitoreo semanal";
  return "Mantener observación";
}

function setText(id, value) {
  document.getElementById(id).textContent = value;
}

function renderSummary(summary) {
  setText("totalClientes", numberFormatter.format(summary.total_clientes));
  setText("clientesTop", numberFormatter.format(summary.clientes_top_10));
  setText("montoRiesgo", formatMoney(summary.monto_estimado_top_10));
  setText("montoAlerta", formatMoney(summary.monto_alerta_top_10));
  setText("heroProbability", percentFormatter.format(summary.probabilidad_promedio));

  const maxValue = Math.max(...Object.values(summary.distribucion));
  const order = ["Crítico", "Alto", "Medio", "Bajo"];
  const bars = order
    .map((label) => {
      const value = summary.distribucion[label] || 0;
      const width = maxValue ? (value / maxValue) * 100 : 0;
      return `
        <div class="risk-row">
          <strong>${label}</strong>
          <div class="bar"><span class="${riskClass(label)}" style="width:${width}%"></span></div>
          <span>${numberFormatter.format(value)}</span>
        </div>
      `;
    })
    .join("");
  document.getElementById("riskBars").innerHTML = bars;

  const thresholds = summary.umbrales || {};
  const probThresholds = thresholds.probabilidad || {};
  const amountThresholds = thresholds.monto || {};
  const thresholdRows = order
    .map((label) => {
      const probValue = probThresholds[label];
      const amountValue = amountThresholds[label];
      const probText = probValue !== undefined ? `≥ ${percentFormatter.format(probValue)}` : "-";
      const amountText = amountValue !== undefined ? `≥ ${formatMoney(amountValue)}` : "-";
      return `
        <tr>
          <td><span class="pill ${riskClass(label)}">${label}</span></td>
          <td>${probText}</td>
          <td>${amountText}</td>
        </tr>
      `;
    })
    .join("");
  document.getElementById("thresholdTable").innerHTML = `
    <table class="thresholds">
      <thead>
        <tr><th>Banda</th><th>Probabilidad</th><th>Monto estimado</th></tr>
      </thead>
      <tbody>${thresholdRows}</tbody>
    </table>
    <p class="threshold-note">
      La banda final se asigna al criterio más débil. Ejemplo: 90% de probabilidad con $200
      de exposición se clasifica como Bajo porque el monto es Bajo.
    </p>
  `;
}

function renderTable() {
  const query = document.getElementById("searchInput").value.trim().toLowerCase();
  const filter = document.getElementById("riskFilter").value;
  const filtered = clientes
    .filter((row) => filter === "Todos" || row.clasificacion === filter)
    .filter((row) => {
      if (!query) return true;
      return [
        row.cliente_id,
        row.nombres_socio,
        row.nro_oficina,
        row.estado_op,
        row.tipo_cartera,
        row.calificacion,
      ]
        .join(" ")
        .toLowerCase()
        .includes(query);
    });
  const rows = filtered.slice(0, 120);

  const tableBody = document.getElementById("clientesTable");
  if (rows.length === 0) {
    tableBody.innerHTML = `
      <tr>
        <td colspan="8">No hay socios en esta categoría con el filtro actual.</td>
      </tr>
    `;
    return;
  }

  document.getElementById("clientesTable").innerHTML = rows
    .map(
      (row) => `
        <tr>
          <td>
            <strong>${row.nombres_socio || `SOCIO ${row.cliente_id}`}</strong><br />
            <small>ID ${row.cliente_id}</small>
          </td>
          <td><span class="pill ${riskClass(row.clasificacion)}">${row.clasificacion}</span></td>
          <td>
            <strong>${percentFormatter.format(row.probabilidad_mora || 0)}</strong>
            <br />
            <small>${row.banda_probabilidad || "-"} · ${row.banda_monto || "-"}</small>
          </td>
          <td><strong>${formatMoney(row.monto_estimado_en_riesgo)}</strong></td>
          <td>${formatMoney(row.saldo_vencido)}</td>
          <td>${numberFormatter.format(row.dias_mora || 0)}</td>
          <td>${row.nro_oficina ?? "-"}</td>
          <td>${recommendedAction(row)}</td>
        </tr>
      `
    )
    .join("");
}

const BAND_COLORS = {
  Crítico: "#d84a3a",
  Alto: "#f0a23a",
  Medio: "#f0c945",
  Bajo: "#18a85a",
};

const ACTION_COLORS = {
  "Contacto preventivo inmediato": "#d84a3a",
  "Seguimiento en 48 horas": "#f0a23a",
  "Monitoreo semanal": "#f0c945",
  "Mantener observación": "#18a85a",
};

function renderInsights(insights) {
  const container = document.getElementById("insightsGrid");
  if (!container) return;
  if (!insights || !insights.length) {
    container.innerHTML = "";
    return;
  }
  container.innerHTML = insights
    .map(
      (item) => `
        <article class="insight-card">
          <span class="insight-metric">${item.metric}</span>
          <h3>${item.titulo}</h3>
          <p>${item.detalle}</p>
        </article>
      `
    )
    .join("");
}

function buildPie(elementId, entries, colorFor, formatValue) {
  const node = document.getElementById(elementId);
  if (!node) return;
  const filtered = entries.filter(([, value]) => value > 0);
  const total = filtered.reduce((sum, [, value]) => sum + value, 0);
  if (!total) {
    node.innerHTML = "<p class=\"chart-empty\">Sin datos disponibles.</p>";
    return;
  }

  const radius = 70;
  const inner = 42;
  const center = 90;
  let cursor = -Math.PI / 2;
  const slices = filtered.map(([label, value]) => {
    const fraction = value / total;
    const start = cursor;
    const end = cursor + fraction * Math.PI * 2;
    cursor = end;
    const largeArc = fraction > 0.5 ? 1 : 0;
    const x1 = center + Math.cos(start) * radius;
    const y1 = center + Math.sin(start) * radius;
    const x2 = center + Math.cos(end) * radius;
    const y2 = center + Math.sin(end) * radius;
    const x3 = center + Math.cos(end) * inner;
    const y3 = center + Math.sin(end) * inner;
    const x4 = center + Math.cos(start) * inner;
    const y4 = center + Math.sin(start) * inner;
    const path = `M ${x1} ${y1} A ${radius} ${radius} 0 ${largeArc} 1 ${x2} ${y2} L ${x3} ${y3} A ${inner} ${inner} 0 ${largeArc} 0 ${x4} ${y4} Z`;
    return { label, value, fraction, color: colorFor(label), path };
  });

  const svg = `
    <svg viewBox="0 0 180 180" role="img" aria-label="Gráfico circular">
      ${slices
        .map(
          (slice) => `<path d="${slice.path}" fill="${slice.color}" stroke="white" stroke-width="2" />`
        )
        .join("")}
    </svg>
  `;

  const legend = `
    <ul class="chart-legend">
      ${slices
        .map(
          (slice) => `
            <li>
              <span class="legend-dot" style="background:${slice.color}"></span>
              <span class="legend-label">${slice.label}</span>
              <span class="legend-value">${formatValue(slice.value)} · ${percentFormatter.format(slice.fraction)}</span>
            </li>
          `
        )
        .join("")}
    </ul>
  `;

  node.innerHTML = `<div class="chart-pie-svg">${svg}</div>${legend}`;
}

function renderPies(summary) {
  const bandOrder = ["Crítico", "Alto", "Medio", "Bajo"];
  const distribution = summary.distribucion || {};
  const montoBanda = summary.monto_por_banda || {};
  const acciones = summary.acciones_recomendadas || {};

  buildPie(
    "pieClientes",
    bandOrder.map((label) => [label, distribution[label] || 0]),
    (label) => BAND_COLORS[label] || "#666",
    (value) => numberFormatter.format(value)
  );

  buildPie(
    "pieMonto",
    bandOrder.map((label) => [label, montoBanda[label] || 0]),
    (label) => BAND_COLORS[label] || "#666",
    (value) => formatMoney(value)
  );

  const accionEntries = Object.entries(acciones).sort((a, b) => b[1] - a[1]);
  buildPie(
    "pieAcciones",
    accionEntries,
    (label) => ACTION_COLORS[label] || "#0b7c3b",
    (value) => numberFormatter.format(value)
  );
}

let allOfficeRows = [];
let officeSortField = "monto_riesgo";
let officeSortDirection = "desc";
let officeLimit = 10;

function compareOffices(a, b) {
  const field = officeSortField;
  const direction = officeSortDirection === "asc" ? 1 : -1;
  const aVal = a[field];
  const bVal = b[field];
  if (aVal === bVal) return 0;
  if (aVal === null || aVal === undefined) return 1;
  if (bVal === null || bVal === undefined) return -1;
  return aVal > bVal ? direction : -direction;
}

function updateSortIndicators() {
  document.querySelectorAll(".sort-header").forEach((button) => {
    const field = button.dataset.sort;
    button.classList.remove("is-asc", "is-desc");
    if (field === officeSortField) {
      button.classList.add(officeSortDirection === "asc" ? "is-asc" : "is-desc");
    }
  });
}

function renderOfficesTable(officeRows) {
  if (officeRows) {
    allOfficeRows = officeRows;
  }
  const body = document.getElementById("oficinasTable");
  if (!body) return;
  if (!allOfficeRows.length) {
    body.innerHTML = `<tr><td colspan="7">Sin información de oficinas.</td></tr>`;
    return;
  }
  const sorted = [...allOfficeRows].sort(compareOffices);
  const limited = officeLimit ? sorted.slice(0, officeLimit) : sorted;
  body.innerHTML = limited
    .map(
      (row) => `
        <tr>
          <td><strong>Oficina ${row.oficina ?? "-"}</strong></td>
          <td>${numberFormatter.format(row.clientes)}</td>
          <td>${numberFormatter.format(row.criticos)}</td>
          <td>${numberFormatter.format(row.altos)}</td>
          <td>${percentFormatter.format(row.probabilidad_promedio)}</td>
          <td>${formatMoney(row.saldo_vencido)}</td>
          <td><strong>${formatMoney(row.monto_riesgo)}</strong></td>
        </tr>
      `
    )
    .join("");
  updateSortIndicators();
}

function setOfficeSort(field, direction) {
  officeSortField = field;
  officeSortDirection = direction;
  const selector = document.getElementById("oficinaSort");
  if (selector) selector.value = `${field}|${direction}`;
  renderOfficesTable();
}

function renderCartera(carteraData) {
  const container = document.getElementById("carteraBars");
  if (!container) return;
  if (!carteraData || !Object.keys(carteraData).length) {
    container.innerHTML = `<p class="chart-empty">Sin información de cartera.</p>`;
    return;
  }
  const order = ["Crítico", "Alto", "Medio", "Bajo"];
  const totals = Object.entries(carteraData).map(([producto, bandas]) => {
    const totalProducto = order.reduce((sum, banda) => sum + (bandas[banda] || 0), 0);
    return { producto, bandas, total: totalProducto };
  });
  const maxTotal = Math.max(...totals.map((row) => row.total), 0);
  if (!maxTotal) {
    container.innerHTML = `<p class="chart-empty">Sin montos en riesgo aún.</p>`;
    return;
  }
  totals.sort((a, b) => b.total - a.total);

  container.innerHTML = totals
    .map((row) => {
      const segments = order
        .filter((banda) => (row.bandas[banda] || 0) > 0)
        .map((banda) => {
          const value = row.bandas[banda] || 0;
          const width = (value / row.total) * 100;
          return `<span style="width:${width}%;background:${BAND_COLORS[banda]}" title="${banda}: ${formatMoney(value)}"></span>`;
        })
        .join("");
      const widthOfTotal = (row.total / maxTotal) * 100;
      return `
        <article class="cartera-row">
          <header>
            <strong>${row.producto}</strong>
            <span>${formatMoney(row.total)}</span>
          </header>
          <div class="cartera-track" style="--bar-width:${widthOfTotal}%">
            <div class="cartera-fill">${segments}</div>
          </div>
        </article>
      `;
    })
    .join("");
}

async function loadDashboard() {
  let payload;
  if (window.DASHBOARD_DATA) {
    payload = window.DASHBOARD_DATA;
  } else {
    const response = await fetch("data/dashboard.json");
    if (!response.ok) {
      throw new Error("No se pudo cargar data/dashboard.json");
    }
    payload = await response.json();
  }

  clientes = payload.clientes || [];
  renderSummary(payload.summary);
  renderInsights(payload.summary.insights);
  renderPies(payload.summary);
  renderOfficesTable(payload.summary.oficinas_top_riesgo);
  renderCartera(payload.summary.cartera_por_riesgo);
  renderTable();
}

document.getElementById("searchInput").addEventListener("input", renderTable);
document.getElementById("riskFilter").addEventListener("change", renderTable);

const oficinaSortSelect = document.getElementById("oficinaSort");
if (oficinaSortSelect) {
  oficinaSortSelect.addEventListener("change", (event) => {
    const [field, direction] = event.target.value.split("|");
    setOfficeSort(field, direction);
  });
}

const oficinaLimitSelect = document.getElementById("oficinaLimit");
if (oficinaLimitSelect) {
  oficinaLimitSelect.addEventListener("change", (event) => {
    const value = Number(event.target.value) || 0;
    officeLimit = value;
    renderOfficesTable();
  });
}

document.querySelectorAll(".sort-header").forEach((button) => {
  button.addEventListener("click", () => {
    const field = button.dataset.sort;
    let direction = "desc";
    if (officeSortField === field) {
      direction = officeSortDirection === "desc" ? "asc" : "desc";
    } else if (field === "oficina") {
      direction = "asc";
    }
    setOfficeSort(field, direction);
  });
});

loadDashboard().catch((error) => {
  console.error(error);
  document.getElementById("clientesTable").innerHTML = `
    <tr>
      <td colspan="8">No se pudo cargar la información del dashboard.</td>
    </tr>
  `;
});
