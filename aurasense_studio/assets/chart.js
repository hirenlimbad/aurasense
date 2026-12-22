/**
 * AuraSense | Scent Evolution Visualization & Telemetry Renderers
 */

const CHART_CONFIG = {
  svgWidth: 1200,
  svgHeight: 460,
  padLeft: 88,
  padRight: 36,
  padTop: 38,
  padBottom: 40
};

function getAdaptiveChartConfig(svg) {
  if (!svg) return { ...CHART_CONFIG };
  const container = svg.closest(".evolution-svg-container") || svg.parentElement;
  const cRect = container ? container.getBoundingClientRect() : null;
  const measuredW = cRect ? Math.round(cRect.width) : 0;
  if (measuredW < 120) return { ...CHART_CONFIG };

  const svgWidth = Math.max(460, Math.min(1260, measuredW));
  const bodyEl = svg.closest(".wb-group-body");
  const cardEl = svg.closest(".card");
  let availH = Math.round(svgWidth * 0.39);

  if (bodyEl && bodyEl.clientHeight > 120) {
    let chromeH = 26;
    if (cardEl && container) {
      const cardStyle = getComputedStyle(cardEl);
      chromeH += (parseFloat(cardStyle.paddingTop) || 0) + (parseFloat(cardStyle.paddingBottom) || 0);
      Array.from(cardEl.children).forEach(ch => {
        if (ch === container || ch.id === "rawTimelinePanel" || ch.style.display === "none") return;
        chromeH += ch.offsetHeight + 8;
      });
    }
    const candidateH = bodyEl.clientHeight - chromeH;
    if (candidateH > 120) availH = candidateH;
  }

  // Balanced aspect-ratio clamps prevent overly tall/narrow OR paper-thin stretched graphs
  const minH = Math.max(195, Math.round(svgWidth * 0.25));
  const maxH = Math.min(520, Math.max(250, Math.round(svgWidth * 0.56)));
  const svgHeight = Math.round(Math.max(minH, Math.min(maxH, availH)));

  const compact = svgWidth < 680;
  const cfg = {
    svgWidth,
    svgHeight,
    padLeft: compact ? 78 : 88,
    padRight: compact ? 22 : 34,
    padTop: 38,
    padBottom: svgHeight < 250 ? 30 : 38
  };
  svg.setAttribute("viewBox", `0 0 ${cfg.svgWidth} ${cfg.svgHeight}`);
  svg.__chartCfg = cfg;
  return cfg;
}

const CHART_PALETTE = [
  "#4f46e5",
  "#06b6d4",
  "#10b981",
  "#f59e0b",
  "#ec4899",
  "#8b5cf6",
  "#f97316",
  "#64748b"
];

function getTrajectorySnapshot(tHr) {
  if (!state.cachedTrajectory) return null;
  const num = parseFloat(tHr);
  if (state.cachedTrajectory[tHr] !== undefined) return state.cachedTrajectory[tHr];
  if (state.cachedTrajectory[num] !== undefined) return state.cachedTrajectory[num];
  if (state.cachedTrajectory[num.toFixed(1)] !== undefined) return state.cachedTrajectory[num.toFixed(1)];
  if (state.cachedTrajectory[num.toFixed(2)] !== undefined) return state.cachedTrajectory[num.toFixed(2)];
  if (state.cachedTrajectory[String(Math.round(num))] !== undefined) return state.cachedTrajectory[String(Math.round(num))];

  for (const k of Object.keys(state.cachedTrajectory)) {
    if (Math.abs(parseFloat(k) - num) < 0.005) {
      return state.cachedTrajectory[k];
    }
  }
  return null;
}

function formatPhaseTime(tHr) {
  if (tHr <= 0.001) return "0";
  if (tHr < 1.0 - 1e-6) return `${Math.round(tHr * 60)}m`;
  if (Math.abs(tHr - Math.round(tHr)) < 0.05) return `${Math.round(tHr)}h`;
  return `${tHr.toFixed(1)}h`;
}

function formatZoomTime(tHr) {
  if (Math.abs(tHr) < 1e-6) return "0h";
  if (tHr < 1.0) {
    const mins = tHr * 60.0;
    const rounded = Math.round(mins * 10) / 10;
    return Number.isInteger(rounded) ? `${rounded}m` : `${rounded.toFixed(1)}m`;
  }
  const h = Math.floor(tHr + 1e-6);
  const m = Math.round((tHr - h) * 60);
  return m === 0 ? `${h}h` : `${h}h${m}m`;
}

function timeToX(t, padLeft, w, maxT = null) {
  const axisMax = Math.max(0.01, Number(maxT || state.chartAxisMaxT || 24.0));
  const clamped = Math.max(0, Math.min(axisMax, Number(t || 0)));
  return padLeft + w * Math.pow(clamped / axisMax, 0.45);
}

function valToY(val, padTop, h) {
  const clamped = Math.max(0, Math.min(100, val));
  return padTop + h - (clamped / 100.0) * h;
}

function generateSmoothSegments(pts) {
  const segs = [];
  if (!pts || pts.length < 2) return segs;
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = i > 0 ? pts[i - 1] : pts[i];
    const p1 = pts[i];
    const p2 = pts[i + 1];
    const p3 = i < pts.length - 2 ? pts[i + 2] : p2;

    const minY = Math.min(p1[1], p2[1]);
    const maxY = Math.max(p1[1], p2[1]);

    const dy1Prev = p1[1] - p0[1];
    const dy1Next = p2[1] - p1[1];
    const tangent1Y = (i === 0 || dy1Prev * dy1Next <= 0) ? 0 : (p2[1] - p0[1]) / 6;

    const dy2Prev = p2[1] - p1[1];
    const dy2Next = p3[1] - p2[1];
    const tangent2Y = (i === pts.length - 2 || dy2Prev * dy2Next <= 0) ? 0 : (p3[1] - p1[1]) / 6;

    const cp1x = p1[0] + (p2[0] - p0[0]) / 6;
    const cp1y = Math.max(minY, Math.min(maxY, p1[1] + tangent1Y));
    const cp2x = p2[0] - (p3[0] - p1[0]) / 6;
    const cp2y = Math.max(minY, Math.min(maxY, p2[1] - tangent2Y));

    segs.push({
      index: i,
      d: `M ${p1[0].toFixed(1)},${p1[1].toFixed(1)} C ${cp1x.toFixed(1)},${cp1y.toFixed(1)} ${cp2x.toFixed(1)},${cp2y.toFixed(1)} ${p2[0].toFixed(1)},${p2[1].toFixed(1)}`
    });
  }
  return segs;
}

function generateSmoothPath(pts) {
  if (!pts || pts.length === 0) return "";
  if (pts.length === 1) return `M ${pts[0][0].toFixed(1)},${pts[0][1].toFixed(1)}`;
  return generateSmoothSegments(pts)
    .map((s, idx) => (idx === 0 ? s.d : s.d.replace(/^M [^C]+/, "")))
    .join(" ");
}

function _baseFamilyColor(text) {
  const t = text.toLowerCase();
  if (t.includes("lemon")) return "#eab308";
  if (t.includes("bergamot")) return "#fbbf24";
  if (t.includes("citrus") || t.includes("orange") || t.includes("grapefruit") || t.includes("lime")) return "#f97316";
  if (t.includes("rose") || t.includes("peony")) return "#ec4899";
  if (t.includes("jasmine") || t.includes("muguet") || t.includes("floral") || t.includes("lavender")) return "#d946ef";
  if (t.includes("melon") || t.includes("pear") || t.includes("apple")) return "#fb7185";
  if (t.includes("fruity") || t.includes("berry") || t.includes("peach")) return "#f43f5e";
  if (t.includes("herbal") || t.includes("mint") || t.includes("tea")) return "#14b8a6";
  if (t.includes("green") || t.includes("leaf") || t.includes("galbanum")) return "#10b981";
  if (t.includes("spicy") || t.includes("clove") || t.includes("cinnamon") || t.includes("pepper")) return "#ef4444";
  if (t.includes("sandal") || t.includes("cedar")) return "#8b5cf6";
  if (t.includes("wood") || t.includes("earthy") || t.includes("patchouli") || t.includes("vetiver")) return "#7c3aed";
  if (t.includes("vanilla") || t.includes("tonka") || t.includes("coumarin")) return "#d97706";
  if (t.includes("balsamic") || t.includes("amber") || t.includes("sweet")) return "#b45309";
  if (t.includes("musk") || t.includes("animal") || t.includes("cashmere")) return "#6366f1";
  if (t.includes("aquatic") || t.includes("ozone")) return "#0ea5e9";
  if (t.includes("aldehyd") || t.includes("marine")) return "#06b6d4";
  if (t.includes("leather") || t.includes("smok")) return "#78716c";
  if (t.includes("sulfur") || t.includes("thiol") || t.includes("gas")) return "#ca8a04";
  if (t.includes("nutty") || t.includes("pyrazine") || t.includes("coffee")) return "#a16207";
  return "#4f46e5";
}

function _mixHexColors(hex1, hex2, weight = 0.5) {
  const parse = (h) => {
    const clean = h.replace("#", "");
    return [
      parseInt(clean.slice(0, 2), 16),
      parseInt(clean.slice(2, 4), 16),
      parseInt(clean.slice(4, 6), 16)
    ];
  };
  const [r1, g1, b1] = parse(hex1);
  const [r2, g2, b2] = parse(hex2);
  const r = Math.round(r1 * (1 - weight) + r2 * weight);
  const g = Math.round(g1 * (1 - weight) + g2 * weight);
  const b = Math.round(b1 * (1 - weight) + b2 * weight);
  return `#${[r, g, b].map(v => Math.max(0, Math.min(255, v)).toString(16).padStart(2, "0")).join("")}`;
}

function getScentFamilyColor(scentObj) {
  if (!scentObj || !scentObj.smell_name || scentObj.intensity_pct <= 0) return "#94a3b8";
  const smellName = scentObj.smell_name;
  if (smellName.includes(" + ") || smellName.includes("•")) {
    const parts = smellName.split(/\s*\+\s*|•/).map(s => s.trim()).filter(Boolean);
    if (parts.length >= 2) {
      const c1 = _baseFamilyColor(parts[0]);
      const c2 = _baseFamilyColor(parts[1]);
      return c1 !== c2 ? _mixHexColors(c1, c2, 0.5) : _mixHexColors(c1, "#ffffff", 0.2);
    }
  }
  const primary = _baseFamilyColor(smellName);
  if (primary !== "#4f46e5") return primary;
  const parentsText = (scentObj.coarse_parents || []).join(" ");
  return parentsText.trim() ? _baseFamilyColor(parentsText) : "#4f46e5";
}

function getDynamicPhasesForJourney(journeyPoints) {
  const isFaded = (smell, intensity) => !smell || smell.toLowerCase().includes("faded") || Number(intensity || 0) <= 0;
  if (Array.isArray(state.cachedPhaseSegments) && state.cachedPhaseSegments.length > 0) {
    return state.cachedPhaseSegments.map(seg => {
      const matchPt = (journeyPoints || []).find(p => p.t >= seg.t_start - 1e-4 && p.t <= seg.t_end + 1e-4 && !isFaded(p.smell, p.intensity));
      return {
        ...seg,
        color: seg.is_faded ? "#94a3b8" : (matchPt ? matchPt.color : getScentFamilyColor({ smell_name: seg.smell_name, coarse_parents: seg.coarse_parents || [] }))
      };
    });
  }
  if (!journeyPoints || journeyPoints.length === 0) return [];

  const fmtRange = (t0, t1) => Math.abs(t1 - t0) < 1e-4 ? `at ${formatPhaseTime(t0)}` : `${formatPhaseTime(t0)}–${formatPhaseTime(t1)}`;
  const runs = [];
  journeyPoints.forEach((p, idx) => {
    const faded = isFaded(p.smell, p.intensity);
    const label = faded ? "Faded (Sub-threshold)" : p.smell;
    const key = faded ? "__FADED__" : label;
    if (!runs.length || runs[runs.length - 1].key !== key) {
      runs.push({ key, label, is_faded: faded, points: [p], startIdx: idx });
    } else {
      runs[runs.length - 1].points.push(p);
    }
  });

  runs.forEach((r, rIdx) => {
    const t0 = r.points[0].t;
    const t1 = (rIdx + 1 < runs.length) ? runs[rIdx + 1].points[0].t : r.points[r.points.length - 1].t;
    r.t_start = t0;
    r.t_end = t1;
    r.time_label = fmtRange(t0, t1);
    const peakPt = r.points.reduce((best, cur) => (cur.intensity > best.intensity ? cur : best), r.points[0]);
    const isTail = (rIdx === runs.length - 1) || (rIdx + 1 === runs.length - 1 && runs[runs.length - 1].is_faded);
    const rep = (isTail && runs.length > 1) ? r.points[r.points.length - 1] : peakPt;
    r.smell_name = r.label;
    r.intensity_pct = Math.round(rep.intensity);
    r.qualitative_strength = rep.strength;
    r.driver_molecules = rep.drivers || [];
    r.coarse_parents = rep.parents || [];
    r.color = r.is_faded ? "#94a3b8" : rep.color;
  });

  const active = runs.filter(r => !r.is_faded);
  const faded = runs.filter(r => r.is_faded);
  const out = [];
  if (active.length === 0) {
    return [{ role: "faded", title: "Sub-threshold", time_label: fmtRange(journeyPoints[0].t, journeyPoints[journeyPoints.length - 1].t), t_start: journeyPoints[0].t, t_end: journeyPoints[journeyPoints.length - 1].t, smell_name: "Faded (Sub-threshold)", qualitative_strength: "Faded", intensity_pct: 0, driver_molecules: [], is_faded: true, color: "#94a3b8" }];
  }
  if (active.length === 1) {
    out.push({ ...active[0], role: faded.length ? "top" : "monolith", title: faded.length ? "Top Notes" : "Steady Accord" });
  } else if (active.length === 2) {
    out.push({ ...active[0], role: "top", title: "Top Notes" });
    const isHeartOnly = faded.length > 0 && active[1].t_end < 12.0;
    out.push({ ...active[1], role: isHeartOnly ? "heart" : "base", title: isHeartOnly ? "Heart Notes" : "Heart & Base Notes" });
  } else {
    const mid = active.slice(1, -1);
    const midBest = mid.reduce((b, c) => (c.points.length > b.points.length ? c : b), mid[0]);
    const midLabel = Array.from(new Set(mid.map(m => m.label))).join(" -> ");
    out.push({ ...active[0], role: "top", title: "Top Notes" });
    out.push({ ...midBest, role: "heart", title: "Heart Notes", smell_name: midLabel, t_start: mid[0].t_start, t_end: mid[mid.length - 1].t_end, time_label: fmtRange(mid[0].t_start, mid[mid.length - 1].t_end) });
    out.push({ ...active[active.length - 1], role: "base", title: "Base Notes" });
  }
  if (faded.length) {
    out.push({ role: "faded", title: "Faded", time_label: fmtRange(faded[0].t_start, faded[faded.length - 1].t_end), t_start: faded[0].t_start, t_end: faded[faded.length - 1].t_end, smell_name: "Faded (Sub-threshold)", qualitative_strength: "Sub-threshold", intensity_pct: 0, driver_molecules: [], is_faded: true, color: "#94a3b8" });
  }
  return out;
}

function computeDynamicAxisMaxT(phases, trajectorySnapshots) {
  const maxSnapT = (trajectorySnapshots && trajectorySnapshots.length)
    ? Math.max(...trajectorySnapshots.map(s => Number(s?.time_hours ?? s?.t ?? 0)), 0)
    : 0;
  const stepMax = (Array.isArray(TIME_STEPS) && TIME_STEPS.length > 0) ? Number(TIME_STEPS[TIME_STEPS.length - 1]) : 24.0;
  const dataMaxT = maxSnapT > 0 ? Math.min(stepMax, maxSnapT) : stepMax;

  const faded = (phases || []).find(p => p.is_faded);
  const active = (phases || []).filter(p => !p.is_faded);
  let lastActiveT = 0.0;
  if (trajectorySnapshots && trajectorySnapshots.length) {
    trajectorySnapshots.forEach(s => {
      const inten = Number(s?.dominant_single_scent?.intensity_pct ?? s?.intensity ?? 0);
      const tVal = Number(s?.time_hours ?? s?.t ?? 0);
      if (inten > 0 && tVal > lastActiveT) lastActiveT = tVal;
    });
  } else if (active.length) {
    lastActiveT = Math.max(...active.map(p => Number(p.t_end || p.t_start || 0)));
  }
  if (faded && lastActiveT < dataMaxT * 0.65) {
    const fadeStart = Number(faded.t_start || lastActiveT);
    const horizon = TIME_STEPS.find(ts => ts > fadeStart + 1e-6);
    if (horizon && horizon <= dataMaxT) return Math.max(0.01, horizon);
  }
  return Math.max(0.01, dataMaxT);
}

function updateScrubberDynamicTicks(phases, axisMaxT = 24.0) {
  const wrap = document.getElementById("scrubberTimeTicks");
  if (!wrap) return;
  const segs = (phases || []).filter(p => !p.is_faded);
  const faded = (phases || []).find(p => p.is_faded);
  if (!segs.length) {
    wrap.innerHTML = `<span>0h</span><span>Sub-threshold</span><span>${formatPhaseTime(axisMaxT)}</span>`;
    return;
  }
  const labels = segs.map(s => `${s.time_label} (${s.title.replace(" Notes", "")})`);
  if (faded) labels.push(`${formatPhaseTime(faded.t_start)}+ (Faded)`);
  wrap.innerHTML = labels.map(lbl => `<span>${lbl}</span>`).join("");
}

function extractNoteSummaryFromPhases(phases) {
  const active = (phases || []).filter(p => !p.is_faded);
  const faded = (phases || []).find(p => p.is_faded);
  const topSeg = active.find(p => p.role === "top") || (active.length === 1 ? active[0] : null);
  const heartSeg = active.find(p => p.role === "heart") || null;
  const baseSeg = active.find(p => p.role === "base" || p.role === "monolith") || null;

  let summaryText = "";
  if (active.length === 0) {
    summaryText = "No audible scent detected across the evaluation window.";
  } else if (active.length === 1) {
    const p0 = active[0];
    summaryText = faded
      ? `Steady ${p0.smell_name} (${p0.time_label}) before fading at ${formatPhaseTime(faded.t_start)}.`
      : `Steady ${p0.smell_name} across ${p0.time_label} (${p0.intensity_pct}% at ${formatPhaseTime(p0.t_end)}).`;
  } else {
    const first = active[0];
    const middles = active.slice(1, -1);
    const last = active[active.length - 1];
    const midTxt = middles.length ? `, transitions through ${middles.map(m => `${m.smell_name} (${m.time_label})`).join(" -> ")},` : "";
    const endTxt = faded
      ? ` and finishes with ${last.smell_name} (${last.time_label}) before fading at ${formatPhaseTime(faded.t_start)}.`
      : ` and settles into ${last.smell_name} (${last.time_label}, ${last.intensity_range_label || (last.intensity_pct + "%")}).`;
    summaryText = `Opens ${(first.qualitative_strength || "strongly").toLowerCase()} with ${first.smell_name} (${first.time_label})${midTxt}${endTxt}`;
  }

  const longevity = faded
    ? Number(faded.t_start || 0)
    : (active.length ? Number(active[active.length - 1].t_end || 24.0) : 0.0);

  return {
    top: topSeg ? topSeg.smell_name : (faded ? "Sub-threshold" : "—"),
    heart: heartSeg ? heartSeg.smell_name : "—",
    base: baseSeg ? baseSeg.smell_name : "—",
    summaryText,
    longevity
  };
}

function renderJourneySummaryStrip(journeyPoints) {
  const strip = document.getElementById("journeySummaryStrip");
  if (!strip) return;
  strip.style.display = "grid";

  const phases = getDynamicPhasesForJourney(journeyPoints);
  const activePhases = phases.filter(p => !p.is_faded);
  const fadedPhase = phases.find(p => p.is_faded);

  const slots = [
    { id: "journeyTopCard", fallbackTitle: "Top Notes", seg: activePhases.find(p => p.role === "top") || (activePhases.length === 1 ? activePhases[0] : null) },
    { id: "journeyHeartCard", fallbackTitle: "Heart Notes", seg: activePhases.find(p => p.role === "heart") || null },
    { id: "journeyBaseCard", fallbackTitle: "Base Notes", seg: activePhases.find(p => p.role === "base" || p.role === "monolith") || null }
  ];

  slots.forEach(({ id, fallbackTitle, seg }) => {
    const card = document.getElementById(id);
    if (!card) return;
    const phaseEl = card.querySelector(".journey-card-phase");
    const scentEl = card.querySelector(".journey-card-scent");
    const metaEl = card.querySelector(".journey-card-meta");

    if (!seg) {
      card.style.borderLeftColor = "#94a3b8";
      if (phaseEl) phaseEl.textContent = fadedPhase ? `${fallbackTitle} (Faded)` : fallbackTitle;
      if (scentEl) scentEl.textContent = fadedPhase ? "Faded (Sub-threshold)" : "—";
      if (metaEl) metaEl.textContent = fadedPhase ? `Below threshold (${fadedPhase.time_label})` : "No distinct transition";
      return;
    }

    card.style.borderLeftColor = seg.color || "#4f46e5";
    if (phaseEl) phaseEl.textContent = `${seg.title} (${seg.time_label})`;
    if (scentEl) scentEl.textContent = seg.smell_name;
    if (metaEl) {
      const drv = (seg.driver_molecules && seg.driver_molecules.length) ? ` • ${seg.driver_molecules.slice(0, 2).join(", ")}` : "";
      const intenDisp = seg.intensity_range_label || `${seg.intensity_pct}%`;
      metaEl.textContent = seg.intensity_pct > 0 ? `${seg.qualitative_strength} (${intenDisp})${drv}` : "Below detection threshold";
    }
  });

  const computed = extractNoteSummaryFromPhases(phases);
  state.lastComputedSummary = computed;

  const inShortEl = document.querySelector("#journeyInShortCard .journey-card-summary");
  if (inShortEl) {
    inShortEl.textContent = computed.summaryText;
  }

  renderRawTimelineTable();
}

function renderRawTimelineTable() {
  const tbody = document.getElementById("rawTimelineBody");
  const toggleBtn = document.getElementById("rawTimelineToggleBtn");
  const panel = document.getElementById("rawTimelinePanel");
  if (toggleBtn && !toggleBtn.dataset.boundRawToggle) {
    toggleBtn.dataset.boundRawToggle = "1";
    toggleBtn.addEventListener("click", () => {
      if (!panel) return;
      const show = panel.style.display === "none";
      panel.style.display = show ? "block" : "none";
      toggleBtn.classList.toggle("active", show);
    });
  }
  if (!tbody || !Array.isArray(TIME_STEPS)) return;

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[c]));
  const rows = TIME_STEPS.slice().sort((a, b) => a - b).map(t => {
    const snap = getTrajectorySnapshot(t);
    if (!snap) return "";
    const ds = snap.dominant_single_scent || {};
    const rawName = ds.raw_smell_name || ds.smell_name || "—";
    const grpName = ds.smell_name || "—";
    const changed = rawName !== grpName;
    const inten = Math.round(Number(ds.intensity_pct || 0));
    const occ = snap.occupancy_weights || {};
    const topDrv = Object.entries(occ)
      .filter(([, w]) => Number(w) >= 0.03)
      .sort((a, b) => Number(b[1]) - Number(a[1]))
      .slice(0, 3)
      .map(([m, w]) => `${m} (${Math.round(Number(w) * 100)}%)`)
      .join(", ");
    const fines = Array.from(new Set((ds.fine_notes || []).map(String))).slice(0, 5).join(", ");
    return `<tr>
      <td class="raw-tl-time">${esc(formatZoomTime(t))}</td>
      <td class="raw-tl-int">${inten}%</td>
      <td class="raw-tl-raw${changed ? " is-diff" : ""}">${esc(rawName)}</td>
      <td class="raw-tl-grp">${esc(grpName)}</td>
      <td class="raw-tl-drv">${esc(topDrv || (ds.driver_molecules || []).join(", ") || "—")}</td>
      <td class="raw-tl-fines">${esc(fines || "—")}</td>
    </tr>`;
  }).join("");
  tbody.innerHTML = rows || `<tr><td colspan="6" style="text-align:center;opacity:0.65;">Run a simulation to inspect raw timestamps.</td></tr>`;
}

function renderSingleScentJourney(svg, legend, tooltip, padLeft, padTop, w, h) {
  const yGridGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
  [
    { val: 85, label: "Very Strong" },
    { val: 65, label: "Strong" },
    { val: 45, label: "Moderate" },
    { val: 20, label: "Light" },
    { val: 5, label: "Barely There" }
  ].forEach(lvl => {
    const y = valToY(lvl.val, padTop, h);
    const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
    line.setAttribute("x1", padLeft);
    line.setAttribute("y1", y);
    line.setAttribute("x2", padLeft + w);
    line.setAttribute("y2", y);
    line.setAttribute("stroke", "var(--border)");
    line.setAttribute("stroke-width", "0.7");
    line.setAttribute("stroke-dasharray", "3 3");
    line.setAttribute("opacity", "0.45");
    yGridGroup.appendChild(line);

    const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
    text.setAttribute("x", padLeft - 10);
    text.setAttribute("y", y + 4);
    text.setAttribute("text-anchor", "end");
    text.setAttribute("fill", "var(--muted-foreground)");
    text.setAttribute("font-size", "12");
    text.textContent = lvl.label;
    yGridGroup.appendChild(text);
  });

  const y0 = valToY(0, padTop, h);
  const baseLine = document.createElementNS("http://www.w3.org/2000/svg", "line");
  baseLine.setAttribute("x1", padLeft);
  baseLine.setAttribute("y1", y0);
  baseLine.setAttribute("x2", padLeft + w);
  baseLine.setAttribute("y2", y0);
  baseLine.setAttribute("stroke", "var(--border)");
  baseLine.setAttribute("stroke-width", "0.9");
  yGridGroup.appendChild(baseLine);
  svg.appendChild(yGridGroup);

  const preTimeline = TIME_STEPS.map((t, baseIdx) => ({ t, snap: getTrajectorySnapshot(t), baseIdx })).sort((a, b) => a.t - b.t);
  const prePoints = preTimeline.map((item, idx) => {
    const snap = item.snap;
    const dss = (snap && snap.dominant_single_scent) ? snap.dominant_single_scent : {
      smell_name: (snap && snap.active_tags && snap.active_tags[0]) ? snap.active_tags[0].tag_name : "Faded",
      coarse_parents: [],
      fine_notes: [],
      intensity_pct: (snap && snap.active_tags && snap.active_tags[0]) ? (snap.active_tags[0].perceived_intensity_pct || 0) : 0,
      qualitative_strength: "Moderate",
      confidence_pct: 90.0,
      driver_molecules: []
    };
    return {
      idx,
      baseIdx: item.baseIdx,
      snap,
      t: item.t,
      intensity: Number(dss.intensity_pct || 0),
      autoxPct: snap && snap.autoxidation_level !== undefined ? Number(snap.autoxidation_level) * 100.0 : 0.0,
      smell: dss.smell_name || "Faded",
      parents: dss.coarse_parents || [],
      fineNotes: dss.fine_notes || [],
      strength: dss.qualitative_strength || "Faded",
      confidence: Number(dss.confidence_pct || 0),
      drivers: dss.driver_molecules || [],
      color: getScentFamilyColor(dss)
    };
  });

  const dynamicPhases = getDynamicPhasesForJourney(prePoints);
  state.activeDynamicPhases = dynamicPhases;
  const axisMaxT = computeDynamicAxisMaxT(dynamicPhases, prePoints);
  state.chartAxisMaxT = axisMaxT;
  updateScrubberDynamicTicks(dynamicPhases, axisMaxT);

  const journeyPoints = prePoints
    .filter(pt => pt.t <= axisMaxT + 1e-6)
    .map((pt, idx) => ({
      ...pt,
      idx,
      x: timeToX(pt.t, padLeft, w, axisMaxT),
      y: valToY(pt.intensity, padTop, h)
    }));

  // X-axis ticks
  const xGridGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
  const transitionTimes = new Set([0, axisMaxT]);
  dynamicPhases.forEach(p => {
    if (p.t_start <= axisMaxT + 1e-6) transitionTimes.add(Number(p.t_start));
    if (p.t_end <= axisMaxT + 1e-6) transitionTimes.add(Number(p.t_end));
  });
  const candidateTicks = Array.from(new Set([...Array.from(transitionTimes), ...TIME_STEPS.filter(t => t <= axisMaxT + 1e-6)])).sort((a, b) => a - b);

  let lastLabelX = -1e9;
  candidateTicks.forEach(t => {
    const x = timeToX(t, padLeft, w, axisMaxT);
    const isTransition = transitionTimes.has(t) && t > 0 && t < axisMaxT;
    const baseIdx = TIME_STEPS.findIndex(ts => Math.abs(ts - t) < 1e-5);
    const tick = document.createElementNS("http://www.w3.org/2000/svg", "line");
    tick.setAttribute("x1", x);
    tick.setAttribute("y1", padTop + h);
    tick.setAttribute("x2", x);
    tick.setAttribute("y2", padTop + h + (isTransition ? 6 : 4));
    tick.setAttribute("stroke", isTransition ? "var(--foreground)" : "var(--border)");
    tick.setAttribute("stroke-width", isTransition ? "1.3" : "1");
    xGridGroup.appendChild(tick);

    const isEndpoint = Math.abs(t) < 1e-5 || Math.abs(t - axisMaxT) < 1e-5;
    if (isEndpoint || isTransition || (x - lastLabelX >= 28 && timeToX(axisMaxT, padLeft, w, axisMaxT) - x >= 24)) {
      const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
      text.setAttribute("x", x);
      text.setAttribute("y", padTop + h + 22);
      text.setAttribute("text-anchor", "middle");
      text.setAttribute("fill", isTransition ? "var(--foreground)" : "var(--muted-foreground)");
      text.setAttribute("font-size", "12.5");
      text.setAttribute("font-weight", isTransition ? "600" : "500");
      text.style.cursor = baseIdx >= 0 ? "pointer" : "default";
      text.textContent = t === 0 ? "0h" : formatPhaseTime(t);
      if (baseIdx >= 0) {
        text.addEventListener("click", () => setTimeIndex(baseIdx));
      }
      xGridGroup.appendChild(text);
      lastLabelX = x;
    }
  });
  svg.appendChild(xGridGroup);

  // Phase badges positioned relative to each phase's plotted [t_start, t_end] slice inside [0, axisMaxT]
  const badgeGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
  const isCompactBadges = w < 520;
  const placedBadges = dynamicPhases
    .filter(ph => Number(ph.t_start || 0) <= axisMaxT + 1e-6)
    .map(ph => {
      const t0 = Math.max(0, Math.min(axisMaxT, Number(ph.t_start || 0)));
      const t1 = Math.max(t0, Math.min(axisMaxT, Number(ph.t_end || t0)));
      const clippedRange = Math.abs(t1 - t0) < 1e-4
        ? `at ${formatPhaseTime(t0)}`
        : `${formatPhaseTime(t0)}–${formatPhaseTime(t1)}`;
      const timeLabel = Number(ph.t_end || 0) > axisMaxT + 1e-4 ? clippedRange : (ph.time_label || clippedRange);
      const shortTitle = isCompactBadges ? String(ph.title || "").replace(/\s*Notes$/i, "") : ph.title;
      const label = `${timeLabel} ${shortTitle}`;
      const x1 = timeToX(t0, padLeft, w, axisMaxT);
      const x2 = timeToX(t1, padLeft, w, axisMaxT);
      const charW = isCompactBadges ? 5.6 : 6.8;
      const bw = Math.max(isCompactBadges ? 62 : 96, Math.min(isCompactBadges ? 128 : 205, label.length * charW + (isCompactBadges ? 14 : 22)));
      const xm = Math.max(padLeft + bw / 2, Math.min(padLeft + w - bw / 2, (x1 + x2) / 2));
      return { label, bw, xm, isFaded: !!ph.is_faded };
    });
  for (let i = 1; i < placedBadges.length; i++) {
    const prev = placedBadges[i - 1];
    const curr = placedBadges[i];
    const minXm = prev.xm + (prev.bw + curr.bw) / 2 + 6;
    if (curr.xm < minXm) curr.xm = minXm;
  }
  if (placedBadges.length > 0) {
    const lastB = placedBadges[placedBadges.length - 1];
    const maxLastXm = padLeft + w - lastB.bw / 2;
    if (lastB.xm > maxLastXm) {
      lastB.xm = maxLastXm;
      for (let i = placedBadges.length - 2; i >= 0; i--) {
        const nextB = placedBadges[i + 1];
        const currB = placedBadges[i];
        const maxCurrXm = nextB.xm - (nextB.bw + currB.bw) / 2 - 6;
        if (currB.xm > maxCurrXm) {
          currB.xm = Math.max(padLeft + currB.bw / 2, maxCurrXm);
        }
      }
    }
    // If narrow pane still forces tight crowding, drop labels gracefully only if zero overlap impossible
    const totalW = placedBadges.reduce((s, b) => s + b.bw, 0) + Math.max(0, placedBadges.length - 1) * 6;
    if (totalW > w) {
      const scale = Math.max(0.75, (w - Math.max(0, placedBadges.length - 1) * 4) / Math.max(1, placedBadges.reduce((s, b) => s + b.bw, 0)));
      let cursor = padLeft;
      placedBadges.forEach(b => {
        b.bw *= scale;
        b.xm = cursor + b.bw / 2;
        cursor += b.bw + 4;
      });
    }
  }
  placedBadges.forEach(b => {
    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("x", b.xm - b.bw / 2);
    rect.setAttribute("y", padTop - 32);
    rect.setAttribute("width", b.bw);
    rect.setAttribute("height", isCompactBadges ? 21 : 24);
    rect.setAttribute("rx", isCompactBadges ? "10.5" : "12");
    rect.setAttribute("fill", "var(--muted-soft)");
    rect.setAttribute("stroke", "var(--border)");
    rect.setAttribute("stroke-width", "0.8");
    badgeGroup.appendChild(rect);

    const txt = document.createElementNS("http://www.w3.org/2000/svg", "text");
    txt.setAttribute("x", b.xm);
    txt.setAttribute("y", isCompactBadges ? padTop - 18 : padTop - 16);
    txt.setAttribute("text-anchor", "middle");
    txt.setAttribute("fill", b.isFaded ? "var(--muted-foreground)" : "var(--foreground)");
    txt.setAttribute("font-size", isCompactBadges ? "9.8" : "11.5");
    txt.setAttribute("font-weight", "600");
    txt.textContent = b.label;
    badgeGroup.appendChild(txt);
  });
  svg.appendChild(badgeGroup);

  // Area gradients
  const defs = document.createElementNS("http://www.w3.org/2000/svg", "defs");
  svg.appendChild(defs);
  const areaGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
  const curveGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");

  const gradMap = new Map();
  const getAreaGrad = (hex) => {
    if (gradMap.has(hex)) return gradMap.get(hex);
    const gid = `scentAreaGrad_${gradMap.size}`;
    const lg = document.createElementNS("http://www.w3.org/2000/svg", "linearGradient");
    lg.setAttribute("id", gid);
    lg.setAttribute("x1", "0%");
    lg.setAttribute("y1", "0%");
    lg.setAttribute("x2", "0%");
    lg.setAttribute("y2", "100%");
    [["0%", "0.34"], ["65%", "0.12"], ["100%", "0.02"]].forEach(([off, op]) => {
      const stop = document.createElementNS("http://www.w3.org/2000/svg", "stop");
      stop.setAttribute("offset", off);
      stop.setAttribute("stop-color", hex);
      stop.setAttribute("stop-opacity", op);
      lg.appendChild(stop);
    });
    defs.appendChild(lg);
    gradMap.set(hex, gid);
    return gid;
  };

  // Group contiguous identical scent profiles BEFORE drawing so each run is a single
  // continuous area polygon and curve stroke with zero internal vertical seams.
  const areaRuns = [];
  for (let i = 0; i < journeyPoints.length - 1; i++) {
    const p1 = journeyPoints[i];
    const lastRun = areaRuns[areaRuns.length - 1];
    if (lastRun && lastRun.smell === p1.smell) lastRun.endIdx = i;
    else areaRuns.push({ smell: p1.smell, color: p1.color, startIdx: i, endIdx: i });
  }

  areaRuns.forEach((run, runIdx) => {
    const firstPt = journeyPoints[run.startIdx];
    const lastPt = journeyPoints[run.endIdx + 1];
    let dCurve = `M ${firstPt.x.toFixed(1)} ${firstPt.y.toFixed(1)}`;
    for (let i = run.startIdx; i <= run.endIdx; i++) {
      const p1 = journeyPoints[i];
      const p2 = journeyPoints[i + 1];
      const cx = (p1.x + p2.x) / 2;
      dCurve += ` C ${cx.toFixed(1)} ${p1.y.toFixed(1)}, ${cx.toFixed(1)} ${p2.y.toFixed(1)}, ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
    }
    const dArea = `${dCurve} L ${lastPt.x.toFixed(1)} ${y0.toFixed(1)} L ${firstPt.x.toFixed(1)} ${y0.toFixed(1)} Z`;

    const area = document.createElementNS("http://www.w3.org/2000/svg", "path");
    area.setAttribute("d", dArea);
    area.setAttribute("fill", `url(#${getAreaGrad(run.color)})`);
    areaGroup.appendChild(area);

    const seg = document.createElementNS("http://www.w3.org/2000/svg", "path");
    seg.setAttribute("d", dCurve);
    seg.setAttribute("fill", "none");
    seg.setAttribute("stroke", run.color);
    seg.setAttribute("stroke-width", "3.4");
    seg.setAttribute("stroke-linecap", "round");
    seg.setAttribute("stroke-linejoin", "round");
    curveGroup.appendChild(seg);
  });
  svg.appendChild(areaGroup);
  svg.appendChild(curveGroup);

  // Bounded area labels: always write the scent name cleanly inside its colored zone (using local height so tapering tails don't hide base notes)
  const areaLabelsGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
  areaLabelsGroup.setAttribute("pointer-events", "none");
  svg.appendChild(areaLabelsGroup);
  areaRuns.forEach(run => {
    if (!run.smell || run.smell.toLowerCase().includes("faded")) return;
    const xStart = journeyPoints[run.startIdx].x;
    const xEnd = journeyPoints[run.endIdx + 1].x;
    const segW = xEnd - xStart;
    if (segW <= 18) return;

    const topYAt = (x) => {
      for (let k = run.startIdx; k <= run.endIdx; k++) {
        const p1 = journeyPoints[k];
        const p2 = journeyPoints[k + 1];
        if (x >= p1.x && x <= p2.x) {
          const span = Math.max(1e-6, p2.x - p1.x);
          const frac = (x - p1.x) / span;
          return p1.y + (p2.y - p1.y) * frac;
        }
      }
      return journeyPoints[run.startIdx].y;
    };

    const getLocalBounds = (cx, halfSpanW) => {
      const lx = Math.max(xStart + 6, cx - halfSpanW);
      const rx = Math.min(xEnd - 6, cx + halfSpanW);
      let maxTopY = -Infinity;
      let sumY = 0;
      const samples = 5;
      for (let s = 0; s < samples; s++) {
        const sx = lx + ((rx - lx) * s) / (samples - 1);
        const sy = topYAt(sx);
        maxTopY = Math.max(maxTopY, sy);
        sumY += sy;
      }
      const avgTopY = sumY / samples;
      const localH = y0 - maxTopY;
      const cy = Math.min(y0 - 10, (avgTopY + y0) / 2);
      const maxBoxW = Math.max(12, Math.min(cx - xStart, xEnd - cx) * 2 - 12);
      const maxBoxH = Math.max(10, localH - 8);
      return { cy, maxBoxW, maxBoxH, localH };
    };

    const makeTextEl = (cx, cy, fontSize, angleDeg) => {
      const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
      t.setAttribute("x", cx.toFixed(1));
      t.setAttribute("y", cy.toFixed(1));
      t.setAttribute("text-anchor", "middle");
      t.setAttribute("dominant-baseline", "central");
      t.setAttribute("fill", run.color);
      t.setAttribute("opacity", "0.86");
      t.setAttribute("paint-order", "stroke");
      t.setAttribute("stroke", "var(--background)");
      t.setAttribute("stroke-width", "2.5");
      t.setAttribute("stroke-opacity", "0.5");
      t.setAttribute("font-size", String(fontSize));
      t.setAttribute("font-weight", "650");
      if (angleDeg !== 0) {
        t.setAttribute("transform", `rotate(${angleDeg} ${cx.toFixed(1)} ${cy.toFixed(1)})`);
      }
      return t;
    };

    const fitsBox = (boxW, boxH, angleDeg, maxBoxW, maxBoxH) => {
      const rad = Math.abs(angleDeg) * (Math.PI / 180);
      const projW = boxW * Math.cos(rad) + boxH * Math.sin(rad);
      const projH = boxW * Math.sin(rad) + boxH * Math.cos(rad);
      return projW <= maxBoxW && projH <= maxBoxH;
    };

    const measureW = (el, textStr, fontSize) => {
      const m = typeof el.getComputedTextLength === "function" ? el.getComputedTextLength() : 0;
      return m > 0 ? m : textStr.length * fontSize * 0.58;
    };

    // Try centered first; for tapering base-note tails, shift left into the taller portion of the shaded area
    const anchorFracs = [0.50, 0.36, 0.28, 0.64];
    let placed = false;

    // 1. Try single-line across moderate angles & horizontal
    const singleCands = [
      { angle: -25, size: 13.5 },
      { angle: -25, size: 11.5 },
      { angle: -38, size: 11.5 },
      { angle: 0, size: 11.5 },
      { angle: 0, size: 10.0 }
    ];
    for (const frac of anchorFracs) {
      if (placed) break;
      const cx = xStart + segW * frac;
      const { cy, maxBoxW, maxBoxH, localH } = getLocalBounds(cx, Math.min(segW * 0.30, 72));
      if (localH <= 14) continue;
      for (const c of singleCands) {
        const t = makeTextEl(cx, cy, c.size, c.angle);
        t.textContent = run.smell;
        areaLabelsGroup.appendChild(t);
        if (fitsBox(measureW(t, run.smell, c.size), c.size * 1.15, c.angle, maxBoxW, maxBoxH)) {
          placed = true;
          break;
        }
        t.remove();
      }
    }

    // 2. Try 2-line split on separators (" + ", " / ", " • ")
    if (!placed && (run.smell.includes(" + ") || run.smell.includes(" / ") || run.smell.includes(" • "))) {
      const sep = run.smell.includes(" + ") ? " + " : (run.smell.includes(" / ") ? " / " : " • ");
      const parts = run.smell.split(sep).map(s => s.trim()).filter(Boolean);
      if (parts.length >= 2) {
        const l1 = parts[0];
        const l2 = parts.slice(1).join(sep);
        for (const frac of anchorFracs) {
          if (placed) break;
          const cx = xStart + segW * frac;
          const { cy, maxBoxW, maxBoxH, localH } = getLocalBounds(cx, Math.min(segW * 0.28, 64));
          if (localH <= 22) continue;
          for (const c of [{ angle: 0, size: 11 }, { angle: -18, size: 10.5 }, { angle: 0, size: 9.5 }]) {
            const t = makeTextEl(cx, cy, c.size, c.angle);
            const s1 = document.createElementNS("http://www.w3.org/2000/svg", "tspan");
            s1.setAttribute("x", cx.toFixed(1));
            s1.setAttribute("dy", `-${(c.size * 0.55).toFixed(1)}`);
            s1.textContent = l1;
            const s2 = document.createElementNS("http://www.w3.org/2000/svg", "tspan");
            s2.setAttribute("x", cx.toFixed(1));
            s2.setAttribute("dy", `${(c.size * 1.15).toFixed(1)}`);
            s2.textContent = l2;
            t.appendChild(s1);
            t.appendChild(s2);
            areaLabelsGroup.appendChild(t);
            const w1 = measureW(s1, l1, c.size);
            const w2 = measureW(s2, l2, c.size);
            if (fitsBox(Math.max(w1, w2), c.size * 2.3, c.angle, maxBoxW, maxBoxH)) {
              placed = true;
              break;
            }
            t.remove();
          }
        }
      }
    }

    // 3. Fallback: pick the tallest anchor and write stripped/truncated horizontal label
    if (!placed) {
      let best = null;
      for (const frac of anchorFracs) {
        const cx = xStart + segW * frac;
        const bounds = getLocalBounds(cx, Math.min(segW * 0.24, 52));
        if (!best || bounds.localH > best.localH) {
          best = { cx, ...bounds };
        }
      }
      if (best && best.localH > 14) {
        const cleanBase = run.smell.replace(/\s*\([^)]*\)/g, "").trim() || run.smell;
        const fontSize = best.maxBoxH < 18 ? 9.0 : 10.5;
        const t = makeTextEl(best.cx, best.cy, fontSize, 0);
        areaLabelsGroup.appendChild(t);
        let candidate = cleanBase;
        t.textContent = candidate;
        while (candidate.length > 4 && !fitsBox(measureW(t, candidate, fontSize), fontSize * 1.15, 0, best.maxBoxW, best.maxBoxH)) {
          candidate = candidate.slice(0, -1).trimEnd();
          t.textContent = candidate + "…";
        }
        if (!fitsBox(measureW(t, t.textContent, fontSize), fontSize * 1.15, 0, best.maxBoxW, best.maxBoxH)) {
          t.remove();
        }
      }
    }
  });

  // Nodes
  const activeSelectedT = TIME_STEPS[state.currentTimeIndex];
  const nodesGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
  journeyPoints.forEach(pt => {
    const isCurrent = Math.abs(pt.t - activeSelectedT) < 1e-5;
    if (isCurrent) {
      const halo = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      halo.setAttribute("cx", pt.x);
      halo.setAttribute("cy", pt.y);
      halo.setAttribute("r", "11");
      halo.setAttribute("fill", pt.color);
      halo.setAttribute("opacity", "0.22");
      nodesGroup.appendChild(halo);
    }
    const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    circle.setAttribute("cx", pt.x);
    circle.setAttribute("cy", pt.y);
    circle.setAttribute("r", isCurrent ? "5.8" : "4.2");
    circle.setAttribute("fill", pt.color);
    circle.setAttribute("stroke", "var(--background)");
    circle.setAttribute("stroke-width", "1.8");
    circle.style.cursor = "pointer";
    circle.addEventListener("click", () => setTimeIndex(pt.baseIdx));
    circle.addEventListener("mouseenter", () => {
      if (!tooltip) return;
      const tLabel = pt.t === 0 ? "0h" : (pt.t < 1 ? `${Math.round(pt.t * 60)}m` : `${pt.t}h`);
      tooltip.innerHTML = `
        <div class="chart-tooltip-header"><span>t = ${tLabel}</span><span>${pt.strength} (${pt.intensity.toFixed(1)}%)</span></div>
        <div style="font-weight:700;color:${pt.color};margin:3px 0;">${pt.smell}</div>
        <div style="font-size:0.72rem;color:var(--muted-foreground);">Drivers: ${pt.drivers.length ? pt.drivers.join(", ") : "—"}</div>
        <div style="font-size:0.72rem;color:var(--muted-foreground);">Confidence: ${pt.confidence.toFixed(1)}%</div>
      `;
      const rect = svg.getBoundingClientRect();
      const cfg = svg.__chartCfg || CHART_CONFIG;
      tooltip.style.display = "block";
      tooltip.style.left = `${Math.min(rect.width - 210, Math.max(8, (pt.x / cfg.svgWidth) * rect.width - 90))}px`;
      tooltip.style.top = `${Math.max(8, (pt.y / cfg.svgHeight) * rect.height - 88)}px`;
    });
    circle.addEventListener("mouseleave", () => {
      if (tooltip) tooltip.style.display = "none";
    });
    nodesGroup.appendChild(circle);
  });
  svg.appendChild(nodesGroup);

  if (legend) {
    const seen = new Map();
    journeyPoints.forEach(pt => { if (!seen.has(pt.smell)) seen.set(pt.smell, pt.color); });
    legend.innerHTML = Array.from(seen.entries()).map(([name, color]) => `
      <span class="evolution-legend-item">
        <span class="evolution-legend-line" style="background:${color};"></span>
        <span>${name}</span>
      </span>
    `).join("");
  }
  renderJourneySummaryStrip(journeyPoints);
}

function pointMatchesSensoryFilters(pt) {
  if (!state.highlightConformal && !state.highlightExperienced) return true;
  const okConf = !state.highlightConformal || Boolean(pt.isActive);
  const okExp = !state.highlightExperienced || (!pt.isFaded && pt.pct > 0 && (pt.hasMaxOav ? pt.maxOav >= 1.0 : true));
  return okConf && okExp;
}

function renderMultiSeriesSvg({ svg, legend, seriesData, visibleSteps, padLeft, padTop, w, h, telemetryAxisMax, applyPointFilter, onLegendToggle }) {
  svg.innerHTML = "";
  const yGridGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
  [0, 25, 50, 75, 100].forEach(val => {
    const y = valToY(val, padTop, h);
    const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
    line.setAttribute("x1", padLeft);
    line.setAttribute("y1", y);
    line.setAttribute("x2", padLeft + w);
    line.setAttribute("y2", y);
    line.setAttribute("stroke", "var(--border)");
    line.setAttribute("stroke-width", "0.7");
    line.setAttribute("stroke-dasharray", val === 0 ? "none" : "3 3");
    yGridGroup.appendChild(line);

    const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
    text.setAttribute("x", padLeft - 10);
    text.setAttribute("y", y + 4);
    text.setAttribute("text-anchor", "end");
    text.setAttribute("fill", "var(--muted-foreground)");
    text.setAttribute("font-size", "12");
    text.textContent = `${val}%`;
    yGridGroup.appendChild(text);
  });
  svg.appendChild(yGridGroup);

  const xGridGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
  visibleSteps.forEach((t, idx) => {
    const x = timeToX(t, padLeft, w, telemetryAxisMax);
    const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
    text.setAttribute("x", x);
    text.setAttribute("y", padTop + h + 22);
    text.setAttribute("text-anchor", "middle");
    text.setAttribute("fill", "var(--muted-foreground)");
    text.setAttribute("font-size", "12.5");
    text.style.cursor = "pointer";
    text.textContent = t === 0 ? "0h" : (t < 1 ? `${Math.round(t * 60)}m` : `${t}h`);
    text.addEventListener("click", () => setTimeIndex(idx));
    xGridGroup.appendChild(text);
  });
  svg.appendChild(xGridGroup);

  seriesData.forEach(series => {
    const isDimmed = state.dimmedChartSeries.has(series.id);
    const pts = series.points.map(pt => [timeToX(pt.time, padLeft, w, telemetryAxisMax), valToY(pt.pct, padTop, h)]);
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", generateSmoothPath(pts));
    path.setAttribute("stroke", series.color);
    path.setAttribute("stroke-width", "2.4");
    path.setAttribute("fill", "none");
    if (series.isDashed) path.setAttribute("stroke-dasharray", "5 3");
    path.setAttribute("opacity", isDimmed ? "0.15" : "0.92");
    svg.appendChild(path);

    series.points.forEach((pt, idx) => {
      if (applyPointFilter && !pointMatchesSensoryFilters(pt)) return;
      const c = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      c.setAttribute("cx", pts[idx][0]);
      c.setAttribute("cy", pts[idx][1]);
      c.setAttribute("r", "3.8");
      c.setAttribute("fill", "var(--card-bg)");
      c.setAttribute("stroke", series.color);
      c.setAttribute("stroke-width", "2");
      c.style.cursor = "pointer";
      c.addEventListener("click", () => setTimeIndex(idx));
      svg.appendChild(c);
    });
  });

  if (legend) {
    legend.innerHTML = "";
    seriesData.forEach(series => {
      const item = document.createElement("div");
      item.className = "evolution-legend-item" + (state.dimmedChartSeries.has(series.id) ? " dimmed" : "");
      item.innerHTML = `<span class="evolution-legend-line ${series.isDashed ? 'dashed' : ''}" style="background:${series.isDashed ? 'transparent' : series.color};"></span><span>${series.name}</span>`;
      item.addEventListener("click", () => {
        if (state.dimmedChartSeries.has(series.id)) state.dimmedChartSeries.delete(series.id);
        else state.dimmedChartSeries.add(series.id);
        onLegendToggle();
      });
      legend.appendChild(item);
    });
  }
}

function renderScentEvolutionGraph() {
  const svg = document.getElementById("evolutionSvg");
  const legend = document.getElementById("evolutionLegend");
  const tooltip = document.getElementById("chartTooltip");
  if (!svg || !state.cachedTrajectory) return;

  const { svgWidth, svgHeight, padLeft, padRight, padTop, padBottom } = getAdaptiveChartConfig(svg);
  const w = svgWidth - padLeft - padRight;
  const h = svgHeight - padTop - padBottom;
  svg.innerHTML = "";
  renderSingleScentJourney(svg, legend, tooltip, padLeft, padTop, w, h);
}

function renderVaporOccupancyGraph() {
  const svg = document.getElementById("occupancySvg");
  const legend = document.getElementById("occupancyLegend");
  if (!svg || !state.cachedTrajectory) return;

  const { svgWidth, svgHeight, padLeft, padRight, padTop, padBottom } = getAdaptiveChartConfig(svg);
  const w = svgWidth - padLeft - padRight;
  const h = svgHeight - padTop - padBottom;
  const telemetryAxisMax = state.chartAxisMaxT || 24.0;
  const visibleSteps = TIME_STEPS.filter(t => t <= telemetryAxisMax + 1e-6);

  const seriesData = [];
  const firstSnap = getTrajectorySnapshot(0.0) || getTrajectorySnapshot(0.25);
  const ingNames = firstSnap && firstSnap.occupancy_weights ? Object.keys(firstSnap.occupancy_weights) : [];
  ingNames.forEach((ing, sIdx) => {
    seriesData.push({
      id: `occ:${ing}`,
      name: ing,
      color: CHART_PALETTE[sIdx % CHART_PALETTE.length],
      isDashed: false,
      points: visibleSteps.map(t => {
        const snap = getTrajectorySnapshot(t);
        return { time: t, pct: (snap && snap.occupancy_weights && snap.occupancy_weights[ing] !== undefined) ? Math.round(snap.occupancy_weights[ing] * 100) : 0 };
      })
    });
  });
  seriesData.push({
    id: "occ:autox",
    name: "Autoxidation (%)",
    color: "#f59e0b",
    isDashed: true,
    points: visibleSteps.map(t => {
      const snap = getTrajectorySnapshot(t);
      return { time: t, pct: snap && snap.autoxidation_level !== undefined ? Math.round(snap.autoxidation_level * 1000) / 10 : 0 };
    })
  });

  renderMultiSeriesSvg({
    svg,
    legend,
    seriesData,
    visibleSteps,
    padLeft,
    padTop,
    w,
    h,
    telemetryAxisMax,
    applyPointFilter: false,
    onLegendToggle: renderVaporOccupancyGraph
  });
}

function renderMultiDescriptorGraph() {
  const svg = document.getElementById("telemetrySvg");
  const legend = document.getElementById("telemetryLegend");
  if (!svg || !state.cachedTrajectory) return;

  const { svgWidth, svgHeight, padLeft, padRight, padTop, padBottom } = getAdaptiveChartConfig(svg);
  const w = svgWidth - padLeft - padRight;
  const h = svgHeight - padTop - padBottom;
  const telemetryAxisMax = state.chartAxisMaxT || 24.0;
  const visibleSteps = TIME_STEPS.filter(t => t <= telemetryAxisMax + 1e-6);

  const tagMap = new Map();
  visibleSteps.forEach(t => {
    const snap = getTrajectorySnapshot(t);
    if (!snap) return;
    (snap.all_evaluated_tags || []).forEach(tag => {
      if (!tagMap.has(tag.tag_name)) {
        tagMap.set(tag.tag_name, { name: tag.tag_name, maxPct: 0, everActive: false, points: [] });
      }
      const item = tagMap.get(tag.tag_name);
      const pct = tag.perceived_intensity_pct || 0;
      if (pct > item.maxPct) item.maxPct = pct;
      if (tag.is_active && !tag.is_faded) item.everActive = true;
    });
  });

  tagMap.forEach(item => {
    visibleSteps.forEach(t => {
      const snap = getTrajectorySnapshot(t);
      const tag = snap ? (snap.all_evaluated_tags || []).find(x => x.tag_name === item.name) : null;
      item.points.push({
        time: t,
        pct: tag ? (tag.perceived_intensity_pct || 0) : 0,
        sim: tag ? tag.similarity : 0,
        isActive: tag ? (tag.is_active && !tag.is_faded) : false,
        isFaded: tag ? Boolean(tag.is_faded) : false,
        hasMaxOav: tag && tag.max_oav !== undefined,
        maxOav: tag ? (tag.max_oav || 0) : 0
      });
    });
  });

  const sorted = Array.from(tagMap.values()).filter(x => x.everActive || x.maxPct >= 35).sort((a, b) => b.maxPct - a.maxPct).slice(0, 8);
  if (state.curveLensMode === "dominance" && sorted.length > 0) {
    const tau = 0.12;
    visibleSteps.forEach((_, tIdx) => {
      const logits = sorted.map(item => {
        const pt = item.points[tIdx];
        if (!pt || pt.isFaded || pt.pct <= 0) return -1e6;
        return (pt.sim !== undefined ? pt.sim : pt.pct / 100.0) / tau;
      });
      const maxL = Math.max(...logits);
      const exps = logits.map(l => (l <= -1e5 ? 0 : Math.exp(l - maxL)));
      const sumE = exps.reduce((a, b) => a + b, 0);
      sorted.forEach((item, sIdx) => {
        if (item.points[tIdx]) item.points[tIdx].pct = sumE > 0 ? (exps[sIdx] / sumE) * 100.0 : 0;
      });
    });
  }

  const seriesData = sorted.map((item, sIdx) => ({
    id: `tel:${item.name}`,
    name: item.name,
    color: CHART_PALETTE[sIdx % CHART_PALETTE.length],
    isDashed: false,
    points: item.points
  }));

  renderMultiSeriesSvg({
    svg,
    legend,
    seriesData,
    visibleSteps,
    padLeft,
    padTop,
    w,
    h,
    telemetryAxisMax,
    applyPointFilter: true,
    onLegendToggle: renderMultiDescriptorGraph
  });
}

function renderHeadspaceBars(occupancies, physicalStates = {}) {
  const wrap = document.getElementById("headspaceBars");
  if (!wrap) return;
  wrap.innerHTML = "";
  state.ingredients.forEach((ing, idx) => {
    const occ = occupancies[ing.name] || 0.0;
    const pct = Math.round(occ * 100);
    const phys = physicalStates ? physicalStates[ing.name] : null;
    let physBadge = "";
    if (phys) {
      const rem = phys.mass_remaining_mg !== undefined ? `${phys.mass_remaining_mg.toFixed(2)}mg` : "";
      const em = phys.emission_rate_ug_s !== undefined ? (phys.emission_rate_ug_s >= 0.001 ? `${phys.emission_rate_ug_s.toFixed(3)} ug/s` : `${(phys.emission_rate_ug_s * 1000).toFixed(1)} ng/s`) : "";
      physBadge = `<span style="font-size:0.72rem;color:var(--muted-foreground);font-weight:normal;">(${rem} • ${em})</span>`;
    }
    const item = document.createElement("div");
    item.innerHTML = `
      <div class="hs-bar-meta"><span>${ing.name} ${physBadge}</span><span>${pct}%</span></div>
      <div class="hs-bar-track"><div class="hs-bar-fill" style="width:${pct}%;background:${ing.color || CHART_PALETTE[idx % CHART_PALETTE.length]};"></div></div>
    `;
    wrap.appendChild(item);
  });
}

function renderConformalTags(tHr, data) {
  const container = document.getElementById("tagsContainer");
  if (!container) return;
  container.innerHTML = "";

  const allTags = data.all_evaluated_tags || [];
  const sortedTags = [...allTags].sort((a, b) => {
    const aTier = (a.is_active && !a.is_faded) ? 0 : (a.is_faded ? 2 : 1);
    const bTier = (b.is_active && !b.is_faded) ? 0 : (b.is_faded ? 2 : 1);
    if (aTier !== bTier) return aTier - bTier;
    return (b.perceived_intensity_pct || 0) - (a.perceived_intensity_pct || 0);
  });

  const activeCount = sortedTags.filter(t => t.is_active && !t.is_faded).length;
  const badge = document.getElementById("allTagsCountBadge");
  if (badge) badge.textContent = `${activeCount} Active / ${sortedTags.length} Evaluated`;

  const showAll = document.getElementById("showAllTagsToggle")?.checked ?? true;
  const displayTags = showAll ? sortedTags : sortedTags.filter(t => t.is_active && !t.is_faded);

  displayTags.forEach(tag => {
    const isFaded = Boolean(tag.is_faded);
    const isActive = Boolean(tag.is_active && !isFaded);
    const pct = Math.min(100, Math.max(0, tag.perceived_intensity_pct || 0));
    const card = document.createElement("div");
    card.className = `tag-card ${isActive ? "active-tag" : ""}`;
    card.innerHTML = `
      <div class="tag-card-top">
        <span class="tag-name">${tag.tag_name}</span>
        <span class="tag-status-badge ${isActive ? "badge-active" : "badge-inactive"}">${isFaded ? "FADED" : (isActive ? "ACTIVE" : "INACTIVE")}</span>
      </div>
      <div class="tag-intensity-row"><span>Intensity</span><b>${isFaded ? "0%" : pct + "%"}</b></div>
      <div class="intensity-bar-track"><div class="intensity-bar-fill" style="width:${pct}%;background:${isActive ? "var(--accent)" : "var(--muted-foreground)"};"></div></div>
      <div class="tag-constituent-line">Max OAV: ${tag.max_oav !== undefined ? tag.max_oav.toFixed(1) + "×" : "—"}</div>
    `;
    container.appendChild(card);
  });
}

function renderDrydownTimelineTable() {
  const tbody = document.getElementById("drydownTimelineTbody");
  if (!tbody || !state.cachedTrajectory) return;
  tbody.innerHTML = "";
  let count = 0;
  TIME_STEPS.forEach((t, idx) => {
    const snap = getTrajectorySnapshot(t);
    if (!snap) return;
    count++;
    const tr = document.createElement("tr");
    if (idx === state.currentTimeIndex) tr.className = "current-timeline-row";
    const activeTags = (snap.active_tags || []).filter(tag => !tag.is_faded);
    const maxOav = activeTags.length ? Math.max(...activeTags.map(x => x.max_oav || 0)) : 0;
    tr.innerHTML = `
      <td><b>${t.toFixed(2)}h</b></td>
      <td>${snap.dominant_component || "—"}</td>
      <td><div class="timeline-tag-chips-wrap">${activeTags.length ? activeTags.map(x => `<span class="timeline-tag-chip">${x.tag_name} (${x.perceived_intensity_pct || 0}%)</span>`).join("") : '<span class="no-tags-chip">Sub-threshold</span>'}</div></td>
      <td style="text-align:right;">${maxOav > 0 ? maxOav.toFixed(1) + "×" : "—"}</td>
    `;
    tr.addEventListener("click", () => setTimeIndex(idx));
    tbody.appendChild(tr);
  });
  const countBadge = document.getElementById("timelineCountBadge");
  if (countBadge) countBadge.textContent = `${count} Snapshots`;
}

function drawManifoldCanvas() {
  const canvas = document.getElementById("manifoldCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const isDark = document.documentElement.getAttribute("data-theme") === "dark";
  const barW = canvas.width / 64;
  const [r, g, b] = isDark ? [238, 120, 30] : [79, 70, 229];
  for (let i = 0; i < 64; i++) {
    const val = state.zManifoldVector[i] || 0;
    const norm = Math.max(0, Math.min(1, (val + 0.2) / 0.4));
    ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${0.15 + 0.85 * norm})`;
    const bh = canvas.height * (0.2 + 0.8 * norm);
    ctx.fillRect(i * barW, canvas.height - bh, barW - 1, bh);
  }
}

function buildTileEvolutionBgSvg(preview, uid) {
  if (!preview || !Array.isArray(preview.points) || preview.points.length < 2) return "";
  const W = 360;
  const H = 160;
  const padTop = 28;
  const plotH = 124;
  const axisMax = Math.max(0.01, Number(preview.axis_max_hours || 24.0));

  const pts = preview.points.map(p => ({
    x: timeToX(p.t, 0, W, axisMax),
    y: valToY(p.intensity_pct, padTop, plotH),
    color: getScentFamilyColor(p)
  }));

  const d = generateSmoothPath(pts.map(p => [p.x, p.y]));
  if (!d) return "";

  const firstX = pts[0].x;
  const lastX = pts[pts.length - 1].x;
  const areaD = `${d} L ${lastX.toFixed(1)},${H} L ${firstX.toFixed(1)},${H} Z`;
  const safeId = String(uid || "").replace(/[^a-zA-Z0-9_-]/g, "");

  const stops = pts.map((p, idx) => {
    const pct = pts.length === 1 ? (idx === 0 ? 0 : 100) : Math.max(0, Math.min(100, (p.x / W) * 100));
    return `<stop offset="${pct.toFixed(1)}%" stop-color="${p.color}"/>`;
  }).join("");

  return `<div class="tile-bg-graph" aria-hidden="true"><svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"><defs><linearGradient id="tileStroke_${safeId}" x1="0%" y1="0%" x2="100%" y2="0%">${stops}</linearGradient><linearGradient id="tileFade_${safeId}" x1="0%" y1="0%" x2="0%" y2="100%"><stop offset="0%" stop-color="white" stop-opacity="0.24"/><stop offset="100%" stop-color="white" stop-opacity="0.0"/></linearGradient><mask id="tileMask_${safeId}"><rect x="0" y="0" width="${W}" height="${H}" fill="url(#tileFade_${safeId})"/></mask></defs><line x1="0" y1="58" x2="${W}" y2="58" stroke="currentColor" stroke-width="0.6" stroke-dasharray="3 4" opacity="0.08"/><line x1="0" y1="104" x2="${W}" y2="104" stroke="currentColor" stroke-width="0.6" stroke-dasharray="3 4" opacity="0.08"/><path d="${areaD}" fill="url(#tileStroke_${safeId})" mask="url(#tileMask_${safeId})" class="tile-bg-area"/><path d="${d}" fill="none" stroke="url(#tileStroke_${safeId})" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" class="tile-bg-line"/></svg></div>`;
}
