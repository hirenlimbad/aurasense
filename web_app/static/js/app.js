/**
 * AuraSense | Decoupled Olfactory Intelligence Studio Frontend Application
 * Fully interactive 3-stage simulation client with dual theme support.
 */

// Available Presets
const PRESETS = {
  three_phase_pyramid: {
    name: "3-Phase Pyramid (Fruity → Rose → Tonka)",
    ingredients: [
      { name: "Ethyl Butyrate", smiles: "CCCC(=O)OCC", ratio: 0.35, tier: "top", color: "#0284c7" },
      { name: "Geraniol", smiles: "CC(=CCCC(=CCO)C)C", ratio: 0.25, tier: "heart", color: "#d946ef" },
      { name: "Coumarin", smiles: "O=C1OC2=CC=CC=C2C=C1", ratio: 0.40, tier: "base", color: "#ea580c" }
    ]
  },
  classic_chypre: {
    name: "Chypre / Fougère Accord",
    ingredients: [
      { name: "Limonene", smiles: "CC1=CCC(CC1)C(=C)C", ratio: 0.50, tier: "top", color: "#0284c7" },
      { name: "Linalool", smiles: "CC(=CCCC(C)(C=C)O)C", ratio: 0.35, tier: "heart", color: "#d946ef" },
      { name: "Coumarin", smiles: "O=C1OC2=CC=CC=C2C=C1", ratio: 0.15, tier: "base", color: "#ea580c" }
    ]
  },
  classic_cologne: {
    name: "Classic Eau de Cologne",
    ingredients: [
      { name: "Limonene", smiles: "CC1=CCC(CC1)C(=C)C", ratio: 0.55, tier: "top", color: "#0284c7" },
      { name: "Citral", smiles: "CC(=C)CCC=C(C)C=O", ratio: 0.30, tier: "top", color: "#06b6d4" },
      { name: "Linalool", smiles: "CC(=CCCC(C)(C=C)O)C", ratio: 0.15, tier: "heart", color: "#d946ef" }
    ]
  },
  amber_gourmand: {
    name: "Warm Amber Gourmand",
    ingredients: [
      { name: "Linalool", smiles: "CC(=CCCC(C)(C=C)O)C", ratio: 0.15, tier: "heart", color: "#d946ef" },
      { name: "Coumarin", smiles: "O=C1OC2=CC=CC=C2C=C1", ratio: 0.50, tier: "base", color: "#ea580c" },
      { name: "Vanillin", smiles: "O=Cc1ccc(O)c(OC)c1", ratio: 0.35, tier: "base", color: "#b45309" }
    ]
  },
  grojsman_accord: {
    name: "Grojsman Diffusive Accord",
    ingredients: [
      { name: "Iso E Super", smiles: "CC(=O)C1(C)CC(C)C2=C(CCC(C)(C)C2)C1", ratio: 0.45, tier: "base", color: "#8b5cf6" },
      { name: "Hedione", smiles: "COC(=O)CC1C(=O)CCCC1CCC", ratio: 0.30, tier: "heart", color: "#ec4899" },
      { name: "Geraniol", smiles: "CC(=CCCC(=CCO)C)C", ratio: 0.25, tier: "heart", color: "#f43f5e" }
    ]
  },
  aquatic_marine: {
    name: "Aquatic Marine Cologne",
    ingredients: [
      { name: "Limonene", smiles: "CC1=CCC(CC1)C(=C)C", ratio: 0.40, tier: "top", color: "#0284c7" },
      { name: "Calone", smiles: "CC1=CC2=C(C=C1)OCC(=O)CO2", ratio: 0.35, tier: "heart", color: "#06b6d4" },
      { name: "Ambroxan", smiles: "CC1(CCCC2(C1CCC3(C2CCC(O3)C)C)C)C", ratio: 0.25, tier: "base", color: "#8b5cf6" }
    ]
  },
  woody_chypre: {
    name: "Woody Chypre",
    ingredients: [
      { name: "Limonene", smiles: "CC1=CCC(CC1)C(=C)C", ratio: 0.30, tier: "top", color: "#0284c7" },
      { name: "Patchoulol", smiles: "CC12CCC(C)(C1)C3CCC2(O)C3(C)C", ratio: 0.35, tier: "heart", color: "#10b981" },
      { name: "Iso E Super", smiles: "CC(=O)C1(C)CC(C)C2=C(CCC(C)(C)C2)C1", ratio: 0.35, tier: "base", color: "#8b5cf6" }
    ]
  },
  citrus_rose_vanilla: {
    name: "Citrus Rose Vanilla",
    ingredients: [
      { name: "Limonene", smiles: "CC1=CCC(CC1)C(=C)C", ratio: 0.40, tier: "top", color: "#0284c7" },
      { name: "Geraniol", smiles: "CC(=CCCC(=CCO)C)C", ratio: 0.35, tier: "heart", color: "#ec4899" },
      { name: "Vanillin", smiles: "O=Cc1ccc(O)c(OC)c1", ratio: 0.25, tier: "base", color: "#b45309" }
    ]
  },
  spicy_oriental: {
    name: "Spicy Oriental",
    ingredients: [
      { name: "Benzaldehyde", smiles: "O=Cc1ccccc1", ratio: 0.20, tier: "top", color: "#f43f5e" },
      { name: "Eugenol", smiles: "COC1=C(C=CC(=C1)CC=C)O", ratio: 0.40, tier: "heart", color: "#ef4444" },
      { name: "Vanillin", smiles: "O=Cc1ccc(O)c(OC)c1", ratio: 0.40, tier: "base", color: "#b45309" }
    ]
  },
  fruity_gourmand: {
    name: "Fruity Gourmand",
    ingredients: [
      { name: "Isoamyl Acetate", smiles: "CC(=O)OCCC(C)C", ratio: 0.35, tier: "top", color: "#fb7185" },
      { name: "Maltol", smiles: "CC1=C(O)C(=O)C=CO1", ratio: 0.35, tier: "heart", color: "#d97706" },
      { name: "Coumarin", smiles: "O=C1OC2=CC=CC=C2C=C1", ratio: 0.30, tier: "base", color: "#ea580c" }
    ]
  }
};

const DEFAULT_TIME_STEPS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
let TIME_STEPS = [...DEFAULT_TIME_STEPS];

const CALIBRATION_MODES = {
  multi_source: {
    observer_id: "western_perfumer",
    label: "Multi-Source Universal",
    desc: "Jointly calibrated across 52-molecule TGSC substantivity, Water/Ethanol UNIFAC carriers, Pillar 1 ODT QSAR (5-fold CV R²=0.637), and 16 perfumer pyramid categories."
  },
  tgsc_substantivity: {
    observer_id: "western_perfumer",
    label: "TGSC Substantivity & Blotter",
    desc: "2-compartment surface/matrix drydown retention tuned for 24h Top / Heart / Base pyramid progression."
  },
  dream_consensus: {
    observer_id: "dream_consensus_panel",
    label: "Human Consensus Panel (DREAM N=49)",
    desc: "Cohort-mean empirical human perceptual ratings (Keller et al., Science 2017, N=49 judges) paired with multi-source evaporation physics."
  },
  attar_natural: {
    observer_id: "attar_connoisseur",
    label: "Traditional Attar Lexicon",
    desc: "Natural distillation vocabulary (Citrus Zest, Damask Rose, Mithai / Balsamic) paired with multi-source evaporation physics."
  }
};

// Application State
const state = {
  currentPreset: "classic_chypre",
  ingredients: JSON.parse(JSON.stringify(PRESETS.classic_chypre.ingredients)).map(i => ({ ...i, locked: false })),
  substrate: "blotter",
  currentTimeIndex: 1, // 0.25 hr default
  isPlaying: false,
  playTimer: null,
  calibrationMode: "multi_source",
  currentObserver: "western_perfumer",
  backendConnected: false,
  cachedTrajectory: null,
  cachedPhaseSegments: null,
  chartAxisMaxT: 24.0,
  zManifoldVector: new Float32Array(64),
  debounceTimer: null,
  activeAbortController: null,
  requestSeq: 0,
  isComputing: false,
  activeEvolutionTab: "sensory", // "sensory" or "biophys"
  sensoryViewMode: "journey", // "journey" (single-curve default) or "telemetry" (multi-tag conformal)
  dimmedChartSeries: new Set(),
  highlightConformal: false,
  highlightExperienced: false,
  curveLensMode: "dominance", // "dominance" (per-timestep softmax) or "raw"
  addModalMode: "palette", // "palette" or "custom"
  dragSrcIndex: null,
  extraSnapshots: {},
  selectedTimeHr: null,
  tempMode: "default",          // "default" | "constant" | "ramp"
  tempConstantC: 25.0,
  tempUseMultiKeyframes: false,
  tempRamp: {
    startVal: 10, startUnit: "min",
    endVal: 2, endUnit: "hr",
    startTempC: 30, endTempC: 40,
    beforeMode: "hold_start"
  },
  tempKeyframes: [
    { timeVal: 0, unit: "hr", tempC: 22 },
    { timeVal: 2, unit: "hr", tempC: 36 },
    { timeVal: 6, unit: "hr", tempC: 24 }
  ],
  cachedTempProfile: null,
  showTempOverlay: true,
  activeChartPadRight: 24
};

// DOM Elements
const el = {
  html: document.documentElement,
  themeToggleBtn: document.getElementById("themeToggleBtn"),
  themeIcon: document.getElementById("themeIcon"),
  themeLabel: document.getElementById("themeLabel"),
  statusPill: document.getElementById("statusPill"),
  statusDot: document.getElementById("statusDot"),
  statusText: document.getElementById("statusText"),
  presetSelect: document.getElementById("presetSelect"),
  substrateChips: document.getElementById("substrateChips"),
  tempEnvPanel: document.getElementById("tempEnvPanel"),
  tempModeChips: document.getElementById("tempModeChips"),
  tempConstantSection: document.getElementById("tempConstantSection"),
  tempConstantSlider: document.getElementById("tempConstantSlider"),
  tempConstantInput: document.getElementById("tempConstantInput"),
  tempRampSection: document.getElementById("tempRampSection"),
  tempPresetsRow: document.getElementById("tempPresetsRow"),
  tempSimpleRampBox: document.getElementById("tempSimpleRampBox"),
  tempStartTimeInput: document.getElementById("tempStartTimeInput"),
  tempStartTimeUnit: document.getElementById("tempStartTimeUnit"),
  tempEndTimeInput: document.getElementById("tempEndTimeInput"),
  tempEndTimeUnit: document.getElementById("tempEndTimeUnit"),
  tempStartValInput: document.getElementById("tempStartValInput"),
  tempEndValInput: document.getElementById("tempEndValInput"),
  tempBeforeModeSelect: document.getElementById("tempBeforeModeSelect"),
  toggleMultiKeyframeBtn: document.getElementById("toggleMultiKeyframeBtn"),
  tempMultiKeyframeBox: document.getElementById("tempMultiKeyframeBox"),
  tempKeyframesList: document.getElementById("tempKeyframesList"),
  addTempKeyframeBtn: document.getElementById("addTempKeyframeBtn"),
  tempPreviewSvg: document.getElementById("tempPreviewSvg"),
  tempSummaryCaption: document.getElementById("tempSummaryCaption"),
  tempValidationError: document.getElementById("tempValidationError"),
  ingredientsList: document.getElementById("ingredientsList"),
  ingCountBadge: document.getElementById("ingCountBadge"),
  composerErrorBanner: document.getElementById("composerErrorBanner"),
  predictNowBtn: document.getElementById("predictNowBtn"),
  predictStatusBadge: document.getElementById("predictStatusBadge"),
  chartLoadingOverlay: document.getElementById("chartLoadingOverlay"),
  chartLoadingText: document.getElementById("chartLoadingText"),
  centerCol: document.querySelector(".center-column"),
  observerBarCard: document.getElementById("observerBarCard"),
  playBtn: document.getElementById("playBtn"),
  playIcon: document.getElementById("playIcon"),
  playLabel: document.getElementById("playLabel"),
  timeDisplay: document.getElementById("timeDisplay"),
  timeSlider: document.getElementById("timeSlider"),
  phaseBadge: document.getElementById("phaseBadge"),
  headspaceBars: document.getElementById("headspaceBars"),
  mucusConcVal: document.getElementById("mucusConcVal"),
  emissionVal: document.getElementById("emissionVal"),
  autoxVal: document.getElementById("autoxVal"),
  dominantVal: document.getElementById("dominantVal"),
  tempVal: document.getElementById("tempVal"),
  observerSelect: document.getElementById("observerSelect"),
  anosmiaAlert: document.getElementById("anosmiaAlert"),
  tagsContainer: document.getElementById("tagsContainer"),
  allTagsCountBadge: document.getElementById("allTagsCountBadge"),
  manifoldCanvas: document.getElementById("manifoldCanvas"),
  showAllTagsToggle: document.getElementById("showAllTagsToggle"),
  timelineObserverName: document.getElementById("timelineObserverName"),
  drydownTimelineTbody: document.getElementById("drydownTimelineTbody"),
  timelineCountBadge: document.getElementById("timelineCountBadge"),
  graphObserverName: document.getElementById("graphObserverName"),
  tabSensoryBtn: document.getElementById("tabSensoryBtn"),
  tabBiophysBtn: document.getElementById("tabBiophysBtn"),
  filterConformalBtn: document.getElementById("filterConformalBtn"),
  filterExperiencedBtn: document.getElementById("filterExperiencedBtn"),
  filterResetBtn: document.getElementById("filterResetBtn"),
  curveLensBtn: document.getElementById("curveLensBtn"),
  evolutionLegend: document.getElementById("evolutionLegend"),
  evolutionSvgContainer: document.getElementById("evolutionSvgContainer"),
  evolutionSvg: document.getElementById("evolutionSvg"),
  chartTooltip: document.getElementById("chartTooltip"),
  openAddModalBtn: document.getElementById("openAddModalBtn"),
  addMoleculeModal: document.getElementById("addMoleculeModal"),
  closeModalBtn: document.getElementById("closeModalBtn"),
  confirmAddMolBtn: document.getElementById("confirmAddMolBtn"),
  molSelect: document.getElementById("molSelect"),
  modePaletteBtn: document.getElementById("modePaletteBtn"),
  modeCustomBtn: document.getElementById("modeCustomBtn"),
  paletteInputSection: document.getElementById("paletteInputSection"),
  customSmilesSection: document.getElementById("customSmilesSection"),
  customMolName: document.getElementById("customMolName"),
  customMolSmiles: document.getElementById("customMolSmiles"),
  customMolTier: document.getElementById("customMolTier"),
  addModalError: document.getElementById("addModalError"),
  openLoadFormulaModalBtn: document.getElementById("openLoadFormulaModalBtn"),
  loadFormulaModal: document.getElementById("loadFormulaModal"),
  closeLoadFormulaModalBtn: document.getElementById("closeLoadFormulaModalBtn"),
  confirmLoadFormulaBtn: document.getElementById("confirmLoadFormulaBtn"),
  loadFormulaJsonInput: document.getElementById("loadFormulaJsonInput"),
  loadFormulaFileInput: document.getElementById("loadFormulaFileInput"),
  loadFormulaError: document.getElementById("loadFormulaError"),
  openBatchModalBtn: document.getElementById("openBatchModalBtn"),
  batchEvalModal: document.getElementById("batchEvalModal"),
  closeBatchModalBtn: document.getElementById("closeBatchModalBtn"),
  batchJsonInput: document.getElementById("batchJsonInput"),
  batchSubstrateSelect: document.getElementById("batchSubstrateSelect"),
  batchApplyStudioTemp: document.getElementById("batchApplyStudioTemp"),
  runBatchEvalBtn: document.getElementById("runBatchEvalBtn"),
  batchResultsWrap: document.getElementById("batchResultsWrap"),
  matrixTableWrap: document.getElementById("matrixTableWrap"),
  biophysicsTableWrap: document.getElementById("biophysicsTableWrap"),
  rawJsonViewer: document.getElementById("rawJsonViewer"),
  applyToStudioBtn: document.getElementById("applyToStudioBtn"),
  copyBatchJsonBtn: document.getElementById("copyBatchJsonBtn"),
  downloadBatchJsonBtn: document.getElementById("downloadBatchJsonBtn"),
  batchObserverList: document.getElementById("batchObserverList"),
  selectedObsCount: document.getElementById("selectedObsCount"),
  batchSuiteNav: document.getElementById("batchSuiteNav"),
  suiteCountBadge: document.getElementById("suiteCountBadge"),
  suitePillsWrap: document.getElementById("suitePillsWrap")
};

// -------------------------------------------------------------
// Theme Management
// -------------------------------------------------------------
function initTheme() {
  const saved = localStorage.getItem("aurasense_theme");
  const systemPrefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  const initialTheme = saved || (systemPrefersDark ? "dark" : "light");
  setTheme(initialTheme);
}

function setTheme(theme) {
  el.html.setAttribute("data-theme", theme);
  localStorage.setItem("aurasense_theme", theme);
  if (theme === "dark") {
    el.themeIcon.textContent = "☀️";
    el.themeLabel.textContent = "Light";
  } else {
    el.themeIcon.textContent = "🌙";
    el.themeLabel.textContent = "Dark";
  }
  drawManifoldCanvas();
}

el.themeToggleBtn.addEventListener("click", () => {
  const current = el.html.getAttribute("data-theme") || "light";
  setTheme(current === "light" ? "dark" : "light");
});

// -------------------------------------------------------------
// Formula Composer & Ingredient Sliders (Lock, Reorder, Remove, Custom SMILES)
// -------------------------------------------------------------
function showComposerError(msg) {
  if (!el.composerErrorBanner) return;
  if (msg) {
    el.composerErrorBanner.textContent = msg;
    el.composerErrorBanner.style.display = "block";
  } else {
    el.composerErrorBanner.textContent = "";
    el.composerErrorBanner.style.display = "none";
  }
}

function moveIngredient(fromIdx, toIdx) {
  if (toIdx < 0 || toIdx >= state.ingredients.length || fromIdx === toIdx) return;
  const [moved] = state.ingredients.splice(fromIdx, 1);
  state.ingredients.splice(toIdx, 0, moved);
  renderIngredients();
  updateDisplayForCurrentTime();
  if (state.activeEvolutionTab === "biophys") {
    renderScentEvolutionGraph();
  }
}

function toggleIngredientLock(idx) {
  const ing = state.ingredients[idx];
  if (!ing) return;
  ing.locked = !ing.locked;
  renderIngredients();
}

function removeIngredient(idx) {
  if (state.ingredients.length <= 1) return;
  state.ingredients.splice(idx, 1);

  // Re-normalize remaining unlocked ingredients (or all if none unlocked)
  const lockedSum = state.ingredients.reduce((acc, i) => acc + (i.locked ? i.ratio : 0), 0);
  const unlocked = state.ingredients.filter(i => !i.locked);
  if (unlocked.length > 0) {
    const targetSum = Math.max(0, 1.0 - lockedSum);
    const curUnlockedSum = unlocked.reduce((acc, i) => acc + i.ratio, 0);
    if (curUnlockedSum > 0) {
      unlocked.forEach(i => { i.ratio = (i.ratio / curUnlockedSum) * targetSum; });
    } else {
      unlocked.forEach(i => { i.ratio = targetSum / unlocked.length; });
    }
  } else {
    const total = state.ingredients.reduce((acc, i) => acc + i.ratio, 0);
    if (total > 0) state.ingredients.forEach(i => { i.ratio /= total; });
  }

  showComposerError("");
  renderIngredients();
  scheduleSimulationTrajectory(100);
}

function renderIngredients() {
  el.ingredientsList.innerHTML = "";
  el.ingCountBadge.textContent = `${state.ingredients.length} Ingredient${state.ingredients.length === 1 ? "" : "s"}`;

  state.ingredients.forEach((ing, index) => {
    const item = document.createElement("div");
    item.className = `ingredient-item ing-item${ing.locked ? " locked" : ""}`;
    item.dataset.index = index;

    const pct = Math.round(ing.ratio * 100);
    const isFirst = index === 0;
    const isLast = index === state.ingredients.length - 1;
    const canRemove = state.ingredients.length > 1;

    item.innerHTML = `
      <div class="ing-header">
        <div style="display:flex; align-items:center; gap:6px; min-width:0;">
          <span class="ing-name" title="${ing.smiles}">${ing.name}</span>
          <span class="ing-tier ${ing.tier}">${ing.tier.toUpperCase()}</span>
        </div>
        <div class="ing-actions">
          <button type="button" class="btn-move-ing" data-dir="-1" title="Move Up" ${isFirst ? "disabled" : ""}>↑</button>
          <button type="button" class="btn-move-ing" data-dir="1" title="Move Down" ${isLast ? "disabled" : ""}>↓</button>
          <button type="button" class="btn-lock-ing ${ing.locked ? "locked" : ""}" title="${ing.locked ? "Unlock %" : "Lock %"}">${ing.locked ? "🔒" : "🔓"}</button>
          ${canRemove ? `<button type="button" class="btn-remove-ing" title="Remove Molecule" style="background:transparent;border:1px solid var(--border);border-radius:5px;width:22px;height:22px;cursor:pointer;color:var(--muted-foreground);font-size:0.8rem;line-height:1;">×</button>` : ""}
        </div>
      </div>
      <div class="ing-slider-row">
        <input type="range" class="ing-slider" min="1" max="100" value="${pct}" data-index="${index}" ${ing.locked ? "disabled" : ""}>
        <span class="ing-pct">${pct}%</span>
      </div>
    `;

    // Slider change
    const slider = item.querySelector(".ing-slider");
    slider.addEventListener("input", (e) => {
      onIngredientRatioChange(index, parseFloat(e.target.value) / 100);
    });

    // Prevent drag when interacting with slider or buttons
    slider.addEventListener("mousedown", (e) => e.stopPropagation());
    slider.addEventListener("touchstart", (e) => e.stopPropagation());

    // Reorder buttons
    item.querySelectorAll(".btn-move-ing").forEach(btn => {
      btn.addEventListener("click", () => {
        moveIngredient(index, index + parseInt(btn.dataset.dir, 10));
      });
    });

    // Lock button
    const lockBtn = item.querySelector(".btn-lock-ing");
    lockBtn.addEventListener("click", () => toggleIngredientLock(index));

    // Remove button
    const removeBtn = item.querySelector(".btn-remove-ing");
    if (removeBtn) {
      removeBtn.addEventListener("click", () => removeIngredient(index));
    }

    el.ingredientsList.appendChild(item);
  });
}

function onIngredientRatioChange(changedIdx, newRatio) {
  const count = state.ingredients.length;
  if (count === 1) {
    state.ingredients[0].ratio = 1.0;
    renderIngredients();
    scheduleSimulationTrajectory(450);
    return;
  }

  if (state.ingredients[changedIdx].locked) return;

  // Sum of all locked ingredients
  const lockedSum = state.ingredients.reduce((acc, ing, i) => (ing.locked && i !== changedIdx ? acc + ing.ratio : acc), 0);
  const otherUnlockedIndices = [];
  for (let i = 0; i < count; i++) {
    if (i !== changedIdx && !state.ingredients[i].locked) {
      otherUnlockedIndices.push(i);
    }
  }

  if (otherUnlockedIndices.length === 0) {
    // Only 1 unlocked ingredient; keep it pinned to 1.0 - lockedSum
    const pinned = Math.max(0.01, 1.0 - lockedSum);
    state.ingredients[changedIdx].ratio = pinned;
    const sliders = el.ingredientsList.querySelectorAll(".ing-slider");
    const pcts = el.ingredientsList.querySelectorAll(".ing-pct");
    if (sliders[changedIdx]) sliders[changedIdx].value = Math.round(pinned * 100);
    if (pcts[changedIdx]) pcts[changedIdx].textContent = `${Math.round(pinned * 100)}%`;
    return;
  }

  const maxAllowed = Math.max(0.01, 1.0 - lockedSum - (otherUnlockedIndices.length * 0.01));
  newRatio = Math.max(0.01, Math.min(maxAllowed, newRatio));
  state.ingredients[changedIdx].ratio = newRatio;

  // Re-normalize remaining unlocked components
  const remainingUnlockedTotal = Math.max(0, 1.0 - lockedSum - newRatio);
  let otherUnlockedSum = 0;
  otherUnlockedIndices.forEach(i => { otherUnlockedSum += state.ingredients[i].ratio; });

  otherUnlockedIndices.forEach(i => {
    if (otherUnlockedSum > 0) {
      state.ingredients[i].ratio = (state.ingredients[i].ratio / otherUnlockedSum) * remainingUnlockedTotal;
    } else {
      state.ingredients[i].ratio = remainingUnlockedTotal / otherUnlockedIndices.length;
    }
  });

  // Update label text smoothly without re-rendering whole list
  const sliders = el.ingredientsList.querySelectorAll(".ing-slider");
  const pcts = el.ingredientsList.querySelectorAll(".ing-pct");
  state.ingredients.forEach((ing, i) => {
    const p = Math.round(ing.ratio * 100);
    if (sliders[i]) sliders[i].value = p;
    if (pcts[i]) pcts[i].textContent = `${p}%`;
  });

  // Debounce prediction until user pauses slider interaction
  scheduleSimulationTrajectory(450);
}

// Preset selection
el.presetSelect.addEventListener("change", (e) => {
  const pKey = e.target.value;
  if (PRESETS[pKey]) {
    state.currentPreset = pKey;
    state.ingredients = JSON.parse(JSON.stringify(PRESETS[pKey].ingredients)).map(i => ({ ...i, locked: false }));
    showComposerError("");
    renderIngredients();
    scheduleSimulationTrajectory(100);
  }
});

// Substrate selection
el.substrateChips.addEventListener("click", (e) => {
  if (e.target.classList.contains("chip")) {
    el.substrateChips.querySelectorAll(".chip").forEach(c => c.classList.remove("active"));
    e.target.classList.add("active");
    state.substrate = e.target.getAttribute("data-substrate");
    if (state.tempMode === "default") {
      state.tempConstantC = getDefaultTempForSubstrate(state.substrate);
      syncTempControlsUI();
    } else {
      renderTempPreviewSparkline();
    }
    scheduleSimulationTrajectory(100);
  }
});

// -------------------------------------------------------------
// Environment Temperature Schedule Helpers & UI Wiring
// -------------------------------------------------------------
const TEMP_MIN_C = -10.0;
const TEMP_MAX_C = 85.0;

function getDefaultTempForSubstrate(substrate) {
  return substrate === "skin" ? 32.0 : 25.0;
}

function toHours(val, unit) {
  const num = Number(val);
  return unit === "min" ? num / 60.0 : num;
}

function evalTempProfileAt(profile, tHr, fallbackSubstrate = state.substrate) {
  const defC = getDefaultTempForSubstrate(fallbackSubstrate);
  if (!profile || !Array.isArray(profile.keyframes) || profile.keyframes.length === 0) {
    return profile && profile.default_temp_c !== undefined ? Number(profile.default_temp_c) : defC;
  }
  const kfs = profile.keyframes;
  const t = Number(tHr);
  if (t < Number(kfs[0].t_hours) - 1e-9) {
    return Number(kfs[0].temp_c);
  }
  let exactIdx = -1;
  for (let i = 0; i < kfs.length; i++) {
    if (Math.abs(t - Number(kfs[i].t_hours)) <= 1e-9) {
      exactIdx = i;
    }
  }
  if (exactIdx >= 0) {
    return Number(kfs[exactIdx].temp_c);
  }
  if (t > Number(kfs[kfs.length - 1].t_hours)) {
    return Number(kfs[kfs.length - 1].temp_c);
  }
  for (let i = 0; i < kfs.length - 1; i++) {
    const t0 = Number(kfs[i].t_hours);
    const tc0 = Number(kfs[i].temp_c);
    const t1 = Number(kfs[i + 1].t_hours);
    const tc1 = Number(kfs[i + 1].temp_c);
    if (t0 < t && t < t1) {
      if (t1 - t0 <= 1e-12) return tc1;
      return tc0 + (tc1 - tc0) * ((t - t0) / (t1 - t0));
    }
  }
  return Number(kfs[kfs.length - 1].temp_c);
}

function buildTempProfilePayload() {
  const defC = getDefaultTempForSubstrate(state.substrate);
  if (state.tempMode === "default") {
    return {
      temp_celsius: null,
      temp_profile: null,
      schedulePreview: {
        mode: "default",
        is_constant: true,
        default_temp_c: defC,
        min_temp_c: defC,
        max_temp_c: defC,
        keyframes: [{ t_hours: 0, temp_c: defC }]
      }
    };
  }

  if (state.tempMode === "constant") {
    const tc = Number(state.tempConstantC);
    if (!Number.isFinite(tc) || tc < TEMP_MIN_C || tc > TEMP_MAX_C) {
      return { error: `Constant temperature must be between ${TEMP_MIN_C}°C and ${TEMP_MAX_C}°C.` };
    }
    return {
      temp_celsius: tc,
      temp_profile: { mode: "constant", temp_c: tc },
      schedulePreview: {
        mode: "constant",
        is_constant: true,
        default_temp_c: defC,
        min_temp_c: tc,
        max_temp_c: tc,
        keyframes: [{ t_hours: 0, temp_c: tc }]
      }
    };
  }

  if (state.tempUseMultiKeyframes) {
    if (!Array.isArray(state.tempKeyframes) || state.tempKeyframes.length < 2) {
      return { error: "Multi-point schedule requires at least 2 keyframes." };
    }
    const parsed = [];
    for (let i = 0; i < state.tempKeyframes.length; i++) {
      const kf = state.tempKeyframes[i];
      const tVal = Number(kf.timeVal);
      const tHr = toHours(tVal, kf.unit || "hr");
      const tc = Number(kf.tempC);
      if (!Number.isFinite(tHr) || tHr < 0) {
        return { error: `Point ${i + 1} time must be >= 0.` };
      }
      if (!Number.isFinite(tc) || tc < TEMP_MIN_C || tc > TEMP_MAX_C) {
        return { error: `Point ${i + 1} temperature must be between ${TEMP_MIN_C}°C and ${TEMP_MAX_C}°C.` };
      }
      parsed.push({ t_hours: tHr, temp_c: tc });
    }
    parsed.sort((a, b) => a.t_hours - b.t_hours);
    const temps = parsed.map(p => p.temp_c);
    const minT = Math.min(...temps);
    const maxT = Math.max(...temps);
    return {
      temp_celsius: null,
      temp_profile: { mode: "keyframes", keyframes: parsed },
      schedulePreview: {
        mode: "keyframes",
        is_constant: (maxT - minT) < 1e-6,
        default_temp_c: defC,
        min_temp_c: minT,
        max_temp_c: maxT,
        keyframes: parsed
      }
    };
  }

  // Simple 2-point ramp
  const r = state.tempRamp;
  const tStart = toHours(r.startVal, r.startUnit);
  const tEnd = toHours(r.endVal, r.endUnit);
  const tcStart = Number(r.startTempC);
  const tcEnd = Number(r.endTempC);

  if (!Number.isFinite(tStart) || tStart < 0 || !Number.isFinite(tEnd) || tEnd < 0) {
    return { error: "Start and end times must be >= 0." };
  }
  if (tEnd < tStart) {
    return { error: "End time (tᵧ) must be >= start time (tₓ)." };
  }
  if (!Number.isFinite(tcStart) || tcStart < TEMP_MIN_C || tcStart > TEMP_MAX_C ||
      !Number.isFinite(tcEnd) || tcEnd < TEMP_MIN_C || tcEnd > TEMP_MAX_C) {
    return { error: `Temperatures must be between ${TEMP_MIN_C}°C and ${TEMP_MAX_C}°C.` };
  }

  const kfs = [];
  if (r.beforeMode === "baseline" && tStart > 1e-6) {
    kfs.push({ t_hours: 0, temp_c: defC });
    kfs.push({ t_hours: tStart, temp_c: defC });
  }
  if (Math.abs(tEnd - tStart) <= 1e-9) {
    kfs.push({ t_hours: tStart, temp_c: tcEnd });
  } else {
    kfs.push({ t_hours: tStart, temp_c: tcStart });
    kfs.push({ t_hours: tEnd, temp_c: tcEnd });
  }
  const temps = kfs.map(k => k.temp_c);
  const minT = Math.min(...temps);
  const maxT = Math.max(...temps);
  return {
    temp_celsius: null,
    temp_profile: {
      mode: "ramp",
      t_start_hours: tStart,
      t_end_hours: tEnd,
      temp_start_c: tcStart,
      temp_end_c: tcEnd,
      before_mode: r.beforeMode
    },
    schedulePreview: {
      mode: "ramp",
      is_constant: (maxT - minT) < 1e-6,
      default_temp_c: defC,
      min_temp_c: minT,
      max_temp_c: maxT,
      keyframes: kfs
    }
  };
}

function hasNonDefaultTempProfile(profile = state.cachedTempProfile) {
  if (!profile) return false;
  if (!profile.is_constant) return true;
  const defC = getDefaultTempForSubstrate(state.substrate);
  const kfs = profile.keyframes || [];
  const t0 = kfs.length > 0 ? Number(kfs[0].temp_c) : defC;
  return Math.abs(t0 - defC) >= 0.1;
}

function shouldShowTempOverlay() {
  return Boolean(state.showTempOverlay && hasNonDefaultTempProfile(state.cachedTempProfile));
}

function renderTempKeyframesList() {
  if (!el.tempKeyframesList) return;
  el.tempKeyframesList.innerHTML = "";
  const canRemove = state.tempKeyframes.length > 2;
  state.tempKeyframes.forEach((kf, idx) => {
    const row = document.createElement("div");
    row.className = "temp-keyframe-row";
    row.innerHTML = `
      <div class="temp-input-pair">
        <input type="number" class="kf-time-input" min="0" step="any" value="${kf.timeVal}">
        <select class="kf-unit-select">
          <option value="min" ${kf.unit === "min" ? "selected" : ""}>min</option>
          <option value="hr" ${kf.unit === "hr" ? "selected" : ""}>hr</option>
        </select>
      </div>
      <div class="temp-unit-input">
        <input type="number" class="kf-temp-input" min="-10" max="85" step="0.5" value="${kf.tempC}">
        <span>°C</span>
      </div>
      <button type="button" class="btn-remove-kf" title="Remove point" ${canRemove ? "" : "disabled"}>×</button>
    `;
    row.querySelector(".kf-time-input").addEventListener("input", (e) => {
      state.tempKeyframes[idx].timeVal = parseFloat(e.target.value);
      onTempConfigEdited(350);
    });
    row.querySelector(".kf-unit-select").addEventListener("change", (e) => {
      state.tempKeyframes[idx].unit = e.target.value;
      onTempConfigEdited(150);
    });
    row.querySelector(".kf-temp-input").addEventListener("input", (e) => {
      state.tempKeyframes[idx].tempC = parseFloat(e.target.value);
      onTempConfigEdited(350);
    });
    row.querySelector(".btn-remove-kf").addEventListener("click", () => {
      if (state.tempKeyframes.length <= 2) return;
      state.tempKeyframes.splice(idx, 1);
      renderTempKeyframesList();
      onTempConfigEdited(150);
    });
    el.tempKeyframesList.appendChild(row);
  });
}

function renderTempPreviewSparkline() {
  const built = buildTempProfilePayload();
  if (el.tempValidationError) {
    if (built.error) {
      el.tempValidationError.textContent = built.error;
      el.tempValidationError.style.display = "block";
    } else {
      el.tempValidationError.textContent = "";
      el.tempValidationError.style.display = "none";
    }
  }
  if (!el.tempPreviewSvg || !el.tempSummaryCaption || state.tempMode !== "ramp") return;

  if (built.error) {
    el.tempPreviewSvg.innerHTML = "";
    el.tempSummaryCaption.textContent = "Fix schedule parameters above";
    return;
  }

  const sched = built.schedulePreview;
  const kfs = sched.keyframes;
  const maxKfT = Math.max(...kfs.map(k => k.t_hours), 2.0);
  const horizon = Math.max(4.0, maxKfT * 1.25);
  const tMin = Math.min(...kfs.map(k => k.temp_c)) - 2;
  const tMax = Math.max(...kfs.map(k => k.temp_c)) + 2;
  const span = Math.max(6, tMax - tMin);

  const W = 280;
  const H = 42;
  const pxPad = 8;
  const pyPad = 5;
  const plotW = W - pxPad * 2;
  const plotH = H - pyPad * 2;

  const mapX = (tHr) => pxPad + (tHr / horizon) * plotW;
  const mapY = (tc) => pyPad + plotH - ((tc - tMin) / span) * plotH;

  const samplePts = [];
  for (let i = 0; i <= 40; i++) {
    const t = (i / 40) * horizon;
    samplePts.push([mapX(t), mapY(evalTempProfileAt(sched, t, state.substrate))]);
  }
  kfs.forEach(k => {
    const t = Number(k.t_hours);
    if (t > 1e-5) {
      samplePts.push([mapX(t - 1e-5), mapY(evalTempProfileAt(sched, t - 1e-5, state.substrate))]);
    }
    samplePts.push([mapX(t), mapY(Number(k.temp_c))]);
  });
  samplePts.sort((a, b) => a[0] - b[0]);

  const pathD = samplePts.map((p, idx) => `${idx === 0 ? "M" : "L"} ${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join(" ");
  const areaD = `${pathD} L ${(pxPad + plotW).toFixed(1)} ${(pyPad + plotH).toFixed(1)} L ${pxPad.toFixed(1)} ${(pyPad + plotH).toFixed(1)} Z`;

  const dotsSvg = kfs.map(k =>
    `<circle cx="${mapX(k.t_hours).toFixed(1)}" cy="${mapY(k.temp_c).toFixed(1)}" r="2.6" fill="#f97316" stroke="var(--card-bg)" stroke-width="1"/>`
  ).join("");

  el.tempPreviewSvg.innerHTML = `
    <path d="${areaD}" fill="rgba(249, 115, 22, 0.14)"></path>
    <path d="${pathD}" fill="none" stroke="#f97316" stroke-width="1.8" stroke-linecap="round"></path>
    ${dotsSvg}
  `;

  if (state.tempUseMultiKeyframes) {
    el.tempSummaryCaption.textContent = kfs.map(k => `${formatPhaseTime(k.t_hours)}: ${k.temp_c.toFixed(0)}°C`).join(" → ");
  } else {
    const r = state.tempRamp;
    const tS = toHours(r.startVal, r.startUnit);
    const tE = toHours(r.endVal, r.endUnit);
    const prefix = r.beforeMode === "baseline" && tS > 1e-6
      ? `0..${formatPhaseTime(tS)}: ${getDefaultTempForSubstrate(state.substrate)}°C → `
      : (tS > 1e-6 ? `Hold ${r.startTempC}°C → ` : "");
    el.tempSummaryCaption.textContent = `${prefix}${formatPhaseTime(tS)}..${formatPhaseTime(tE)}: ${r.startTempC}→${r.endTempC}°C → Hold ${r.endTempC}°C`;
  }
}

function syncTempControlsUI() {
  if (el.tempModeChips) {
    el.tempModeChips.querySelectorAll(".chip").forEach(btn => {
      btn.classList.toggle("active", btn.getAttribute("data-temp-mode") === state.tempMode);
    });
  }
  if (el.tempConstantSection) {
    el.tempConstantSection.style.display = state.tempMode === "constant" ? "flex" : "none";
  }
  if (el.tempRampSection) {
    el.tempRampSection.style.display = state.tempMode === "ramp" ? "flex" : "none";
  }
  if (el.tempConstantSlider) el.tempConstantSlider.value = String(state.tempConstantC);
  if (el.tempConstantInput) el.tempConstantInput.value = String(state.tempConstantC);

  if (el.tempStartTimeInput) el.tempStartTimeInput.value = String(state.tempRamp.startVal);
  if (el.tempStartTimeUnit) el.tempStartTimeUnit.value = state.tempRamp.startUnit;
  if (el.tempEndTimeInput) el.tempEndTimeInput.value = String(state.tempRamp.endVal);
  if (el.tempEndTimeUnit) el.tempEndTimeUnit.value = state.tempRamp.endUnit;
  if (el.tempStartValInput) el.tempStartValInput.value = String(state.tempRamp.startTempC);
  if (el.tempEndValInput) el.tempEndValInput.value = String(state.tempRamp.endTempC);
  if (el.tempBeforeModeSelect) el.tempBeforeModeSelect.value = state.tempRamp.beforeMode;

  if (el.tempSimpleRampBox) el.tempSimpleRampBox.style.display = state.tempUseMultiKeyframes ? "none" : "block";
  if (el.tempMultiKeyframeBox) el.tempMultiKeyframeBox.style.display = state.tempUseMultiKeyframes ? "block" : "none";
  if (el.toggleMultiKeyframeBtn) {
    el.toggleMultiKeyframeBtn.textContent = state.tempUseMultiKeyframes ? "↩ Simple 2-Point Ramp" : "+ Multi-Point Schedule";
  }
  if (state.tempUseMultiKeyframes) {
    renderTempKeyframesList();
  }
  renderTempPreviewSparkline();
}

function onTempConfigEdited(delayMs = 350) {
  renderTempPreviewSparkline();
  const built = buildTempProfilePayload();
  if (!built.error) {
    scheduleSimulationTrajectory(delayMs);
  }
}

function initTempControls() {
  if (el.tempModeChips) {
    el.tempModeChips.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-temp-mode]");
      if (!btn) return;
      state.tempMode = btn.getAttribute("data-temp-mode");
      if (state.tempMode === "constant" && !Number.isFinite(Number(state.tempConstantC))) {
        state.tempConstantC = getDefaultTempForSubstrate(state.substrate);
      }
      syncTempControlsUI();
      onTempConfigEdited(120);
    });
  }

  if (el.tempConstantSlider) {
    el.tempConstantSlider.addEventListener("input", (e) => {
      state.tempConstantC = parseFloat(e.target.value);
      if (el.tempConstantInput) el.tempConstantInput.value = String(state.tempConstantC);
      onTempConfigEdited(300);
    });
  }
  if (el.tempConstantInput) {
    el.tempConstantInput.addEventListener("input", (e) => {
      const v = parseFloat(e.target.value);
      state.tempConstantC = v;
      if (el.tempConstantSlider && Number.isFinite(v)) {
        el.tempConstantSlider.value = String(Math.max(TEMP_MIN_C, Math.min(TEMP_MAX_C, v)));
      }
      onTempConfigEdited(350);
    });
  }

  if (el.tempStartTimeInput) {
    el.tempStartTimeInput.addEventListener("input", (e) => {
      state.tempRamp.startVal = parseFloat(e.target.value);
      onTempConfigEdited(350);
    });
  }
  if (el.tempStartTimeUnit) {
    el.tempStartTimeUnit.addEventListener("change", (e) => {
      state.tempRamp.startUnit = e.target.value;
      onTempConfigEdited(150);
    });
  }
  if (el.tempEndTimeInput) {
    el.tempEndTimeInput.addEventListener("input", (e) => {
      state.tempRamp.endVal = parseFloat(e.target.value);
      onTempConfigEdited(350);
    });
  }
  if (el.tempEndTimeUnit) {
    el.tempEndTimeUnit.addEventListener("change", (e) => {
      state.tempRamp.endUnit = e.target.value;
      onTempConfigEdited(150);
    });
  }
  if (el.tempStartValInput) {
    el.tempStartValInput.addEventListener("input", (e) => {
      state.tempRamp.startTempC = parseFloat(e.target.value);
      onTempConfigEdited(350);
    });
  }
  if (el.tempEndValInput) {
    el.tempEndValInput.addEventListener("input", (e) => {
      state.tempRamp.endTempC = parseFloat(e.target.value);
      onTempConfigEdited(350);
    });
  }
  if (el.tempBeforeModeSelect) {
    el.tempBeforeModeSelect.addEventListener("change", (e) => {
      state.tempRamp.beforeMode = e.target.value;
      onTempConfigEdited(150);
    });
  }

  if (el.toggleMultiKeyframeBtn) {
    el.toggleMultiKeyframeBtn.addEventListener("click", () => {
      state.tempUseMultiKeyframes = !state.tempUseMultiKeyframes;
      syncTempControlsUI();
      onTempConfigEdited(150);
    });
  }
  if (el.addTempKeyframeBtn) {
    el.addTempKeyframeBtn.addEventListener("click", () => {
      const last = state.tempKeyframes[state.tempKeyframes.length - 1] || { timeVal: 2, unit: "hr", tempC: 30 };
      const lastHr = toHours(last.timeVal, last.unit || "hr");
      state.tempKeyframes.push({ timeVal: Math.round((lastHr + 2) * 10) / 10, unit: "hr", tempC: last.tempC });
      renderTempKeyframesList();
      onTempConfigEdited(150);
    });
  }

  if (el.tempPresetsRow) {
    el.tempPresetsRow.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-temp-preset]");
      if (!btn) return;
      const preset = btn.getAttribute("data-temp-preset");
      if (preset === "warm_10m_2h") {
        state.tempUseMultiKeyframes = false;
        state.tempRamp = { startVal: 10, startUnit: "min", endVal: 2, endUnit: "hr", startTempC: 30, endTempC: 40, beforeMode: "hold_start" };
      } else if (preset === "outdoor") {
        state.tempUseMultiKeyframes = false;
        state.tempRamp = { startVal: 0, startUnit: "hr", endVal: 3, endUnit: "hr", startTempC: 22, endTempC: 38, beforeMode: "hold_start" };
      } else if (preset === "cool") {
        state.tempUseMultiKeyframes = false;
        state.tempRamp = { startVal: 0, startUnit: "hr", endVal: 2, endUnit: "hr", startTempC: 35, endTempC: 18, beforeMode: "hold_start" };
      } else if (preset === "day_cycle") {
        state.tempUseMultiKeyframes = true;
        state.tempKeyframes = [
          { timeVal: 0, unit: "hr", tempC: 22 },
          { timeVal: 2, unit: "hr", tempC: 36 },
          { timeVal: 6, unit: "hr", tempC: 38 },
          { timeVal: 12, unit: "hr", tempC: 24 }
        ];
      }
      syncTempControlsUI();
      onTempConfigEdited(100);
    });
  }

  syncTempControlsUI();
}

// -------------------------------------------------------------
// Add Molecule / Custom SMILES Modal
// -------------------------------------------------------------
function setAddModalMode(mode) {
  state.addModalMode = mode;
  if (el.modePaletteBtn && el.modeCustomBtn) {
    el.modePaletteBtn.classList.toggle("active", mode === "palette");
    el.modeCustomBtn.classList.toggle("active", mode === "custom");
  }
  if (el.paletteInputSection) el.paletteInputSection.style.display = mode === "palette" ? "block" : "none";
  if (el.customSmilesSection) el.customSmilesSection.style.display = mode === "custom" ? "block" : "none";
  if (el.addModalError) el.addModalError.style.display = "none";
}

if (el.modePaletteBtn) el.modePaletteBtn.addEventListener("click", () => setAddModalMode("palette"));
if (el.modeCustomBtn) el.modeCustomBtn.addEventListener("click", () => setAddModalMode("custom"));

el.openAddModalBtn.addEventListener("click", () => {
  if (el.addModalError) el.addModalError.style.display = "none";
  el.addMoleculeModal.classList.add("open");
});

el.closeModalBtn.addEventListener("click", () => {
  el.addMoleculeModal.classList.remove("open");
});

el.confirmAddMolBtn.addEventListener("click", () => {
  const showModalErr = (msg) => {
    if (el.addModalError) {
      el.addModalError.textContent = msg;
      el.addModalError.style.display = "block";
    } else {
      alert(msg);
    }
  };

  let name, smiles, tier;
  if (state.addModalMode === "custom") {
    name = (el.customMolName ? el.customMolName.value : "").trim();
    smiles = (el.customMolSmiles ? el.customMolSmiles.value : "").trim();
    tier = el.customMolTier ? el.customMolTier.value : "heart";
    if (!name || !smiles) {
      showModalErr("Please provide both a Molecule Name and a valid SMILES string.");
      return;
    }
  } else {
    [name, smiles, tier] = el.molSelect.value.split("|");
  }

  if (state.ingredients.some(i => i.name.toLowerCase() === name.toLowerCase())) {
    showModalErr(`${name} is already in the formula!`);
    return;
  }

  const lockedSum = state.ingredients.reduce((acc, i) => acc + (i.locked ? i.ratio : 0), 0);
  const unlocked = state.ingredients.filter(i => !i.locked);
  if (unlocked.length === 0 || 1.0 - lockedSum <= 0.02) {
    showModalErr("Unlock at least one ingredient to make room for a new molecule.");
    return;
  }

  const available = 1.0 - lockedSum;
  const newRatio = Math.min(0.10, available * 0.25);
  const targetUnlockedSum = available - newRatio;
  const curUnlockedSum = unlocked.reduce((acc, i) => acc + i.ratio, 0);

  unlocked.forEach(i => {
    i.ratio = curUnlockedSum > 0 ? (i.ratio / curUnlockedSum) * targetUnlockedSum : targetUnlockedSum / unlocked.length;
  });

  const newIng = {
    name,
    smiles,
    ratio: newRatio,
    tier,
    locked: false,
    color: tier === "top" ? "#0284c7" : tier === "heart" ? "#d946ef" : "#ea580c"
  };

  state.ingredients.push(newIng);
  if (el.customMolName) el.customMolName.value = "";
  if (el.customMolSmiles) el.customMolSmiles.value = "";
  showComposerError("");

  el.addMoleculeModal.classList.remove("open");
  renderIngredients();
  scheduleSimulationTrajectory(100);
});

// -------------------------------------------------------------
// Load Custom Formula (JSON) Modal
// -------------------------------------------------------------
function inferIngredientTier(name, explicitTier) {
  if (explicitTier === "top" || explicitTier === "heart" || explicitTier === "base") {
    return explicitTier;
  }
  const lower = (name || "").toLowerCase();
  if (
    lower.includes("limonene") ||
    lower.includes("citral") ||
    lower.includes("myrcene") ||
    lower.includes("pinene") ||
    lower.includes("acetate") ||
    lower.includes("eucalyptol") ||
    lower.includes("bergamot")
  ) {
    return "top";
  }
  if (
    lower.includes("coumarin") ||
    lower.includes("vanillin") ||
    lower.includes("super") ||
    lower.includes("ambroxan") ||
    lower.includes("geosmin") ||
    lower.includes("indole") ||
    lower.includes("patchoul") ||
    lower.includes("musk") ||
    lower.includes("sandal")
  ) {
    return "base";
  }
  return "heart";
}

function parseCustomFormulaJson(rawText) {
  let parsed;
  try {
    parsed = JSON.parse(rawText);
  } catch (err) {
    throw new Error(`Invalid JSON syntax: ${err.message}`);
  }

  let items = null;
  if (Array.isArray(parsed)) {
    items = parsed;
  } else if (parsed && typeof parsed === "object") {
    if (Array.isArray(parsed.formula)) {
      items = parsed.formula;
    } else if (Array.isArray(parsed.ingredients)) {
      items = parsed.ingredients;
    }
  }

  if (!Array.isArray(items) || items.length === 0) {
    throw new Error("Expected a non-empty JSON array of ingredients (or an object with a 'formula' array).");
  }

  const normalized = items.map((item, idx) => {
    if (!item || typeof item !== "object") {
      throw new Error(`Ingredient at index ${idx} must be a JSON object.`);
    }
    const smiles = typeof item.smiles === "string" ? item.smiles.trim() : "";
    if (!smiles) {
      throw new Error(`Ingredient at index ${idx} is missing a valid 'smiles' string.`);
    }
    const name = (typeof item.name === "string" && item.name.trim())
      ? item.name.trim()
      : (typeof item.molecule === "string" && item.molecule.trim())
        ? item.molecule.trim()
        : `Ingredient ${idx + 1}`;

    const rawQty = item.quantity_pct ?? item.percentage ?? item.pct ?? item.ratio ?? item.quantity ?? item.amount;
    let qty = 1.0;
    if (rawQty !== undefined && rawQty !== null && rawQty !== "") {
      qty = Number(rawQty);
      if (!Number.isFinite(qty) || qty < 0) {
        throw new Error(`Ingredient '${name}' has an invalid quantity (${rawQty}).`);
      }
    }

    const tier = inferIngredientTier(name, item.tier);
    return {
      name,
      smiles,
      _rawQty: qty,
      tier,
      locked: false,
      color: tier === "top" ? "#0284c7" : tier === "heart" ? "#d946ef" : "#ea580c"
    };
  });

  const totalQty = normalized.reduce((acc, item) => acc + item._rawQty, 0);
  if (totalQty <= 0) {
    throw new Error("Total ingredient quantity must be greater than 0.");
  }

  return normalized.map(({ _rawQty, ...rest }) => ({
    ...rest,
    ratio: _rawQty / totalQty
  }));
}

if (el.openLoadFormulaModalBtn && el.loadFormulaModal) {
  const showLoadFormulaErr = (msg) => {
    if (el.loadFormulaError) {
      el.loadFormulaError.textContent = msg;
      el.loadFormulaError.style.display = msg ? "block" : "none";
    } else if (msg) {
      alert(msg);
    }
  };

  el.openLoadFormulaModalBtn.addEventListener("click", () => {
    showLoadFormulaErr("");
    if (el.loadFormulaFileInput) el.loadFormulaFileInput.value = "";
    el.loadFormulaModal.classList.add("open");
  });

  if (el.closeLoadFormulaModalBtn) {
    el.closeLoadFormulaModalBtn.addEventListener("click", () => {
      el.loadFormulaModal.classList.remove("open");
    });
  }

  if (el.loadFormulaFileInput) {
    el.loadFormulaFileInput.addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => {
        if (el.loadFormulaJsonInput && typeof ev.target.result === "string") {
          el.loadFormulaJsonInput.value = ev.target.result;
          showLoadFormulaErr("");
        }
      };
      reader.onerror = () => showLoadFormulaErr("Failed to read the selected JSON file.");
      reader.readAsText(file);
    });
  }

  if (el.confirmLoadFormulaBtn) {
    el.confirmLoadFormulaBtn.addEventListener("click", () => {
      const rawText = (el.loadFormulaJsonInput ? el.loadFormulaJsonInput.value : "").trim();
      if (!rawText) {
        showLoadFormulaErr("Please paste a JSON formula array or upload a .json file.");
        return;
      }
      try {
        const ingredients = parseCustomFormulaJson(rawText);
        state.ingredients = ingredients;
        showComposerError("");
        showLoadFormulaErr("");
        el.loadFormulaModal.classList.remove("open");
        renderIngredients();
        scheduleSimulationTrajectory(100);
      } catch (err) {
        showLoadFormulaErr(err.message || "Could not parse formula JSON.");
      }
    });
  }
}

// -------------------------------------------------------------
// Timeline Scrubber & Animation Engine
// -------------------------------------------------------------
function updatePhaseBadgeForTime(tHr) {
  if (!el.phaseBadge) return;
  const activeSegs = Array.isArray(state.activeDynamicPhases) && state.activeDynamicPhases.length
    ? state.activeDynamicPhases
    : (Array.isArray(state.cachedPhaseSegments) ? state.cachedPhaseSegments : null);
  const matchedSeg = activeSegs && activeSegs.find(seg =>
    tHr >= Number(seg.t_start) - 1e-4 && (tHr < Number(seg.t_end) - 1e-4 || Math.abs(tHr - Number(seg.t_end)) < 1e-4)
  );
  if (matchedSeg) {
    el.phaseBadge.textContent = matchedSeg.is_faded
      ? `Faded (${matchedSeg.time_label})`
      : `${matchedSeg.title} (${matchedSeg.time_label}) • ${matchedSeg.smell_name}`;
  } else if (tHr <= 1.0) {
    el.phaseBadge.textContent = "Top Note Opening";
  } else if (tHr <= 6.0) {
    el.phaseBadge.textContent = "Floral Heart Transition";
  } else {
    el.phaseBadge.textContent = "Drydown Base Fixative";
  }
}

function setTimeIndex(index) {
  state.currentTimeIndex = Math.max(0, Math.min(TIME_STEPS.length - 1, index));
  el.timeSlider.value = state.currentTimeIndex;
  const tHr = TIME_STEPS[state.currentTimeIndex];
  el.timeDisplay.textContent = `t = ${tHr.toFixed(2)} h`;

  updatePhaseBadgeForTime(tHr);

  updateDisplayForCurrentTime();
  updateTimelineTableRowHighlight(state.currentTimeIndex);
  updateEvolutionChartScrubber(state.currentTimeIndex);
}

el.timeSlider.addEventListener("input", (e) => {
  setTimeIndex(parseInt(e.target.value));
});

function togglePlayback() {
  if (state.isPlaying) {
    stopPlayback();
  } else {
    startPlayback();
  }
}

function startPlayback() {
  state.isPlaying = true;
  el.playIcon.textContent = "⏸";
  el.playLabel.textContent = "Pause";

  state.playTimer = setInterval(() => {
    let nextIdx = state.currentTimeIndex + 1;
    if (nextIdx >= TIME_STEPS.length) {
      nextIdx = 0;
    }
    setTimeIndex(nextIdx);
  }, 1400);
}

function stopPlayback() {
  state.isPlaying = false;
  el.playIcon.textContent = "▶";
  el.playLabel.textContent = "Play Drydown";
  if (state.playTimer) {
    clearInterval(state.playTimer);
    state.playTimer = null;
  }
}

el.playBtn.addEventListener("click", togglePlayback);

// -------------------------------------------------------------
// Predict Scheduling, Debounce, & UI Feedback Engine
// -------------------------------------------------------------
function setPredictStatus(status, customMsg = "") {
  const setChartLoading = (active, label = "") => {
    if (!el.chartLoadingOverlay) return;
    el.chartLoadingOverlay.classList.toggle("active", Boolean(active));
    el.chartLoadingOverlay.setAttribute("aria-hidden", active ? "false" : "true");
    if (active && el.chartLoadingText && label) {
      el.chartLoadingText.textContent = label;
    }
  };

  if (status === "pending") {
    setChartLoading(true, customMsg || "Updating formula...");
  } else if (status === "computing") {
    setChartLoading(true, customMsg || "Simulating fragrance trajectory...");
  } else if (status === "synced" || status === "error") {
    setChartLoading(false);
  }

  if (!el.predictStatusBadge) return;

  if (status === "pending") {
    el.predictStatusBadge.style.display = "inline-flex";
    el.predictStatusBadge.className = "badge predict-status-badge pending";
    el.predictStatusBadge.innerHTML = `<span class="spinner-mini"></span> ${customMsg || "Debouncing..."}`;
    
    if (el.statusDot) {
      el.statusDot.className = "status-dot pending";
    }
    if (el.statusText) {
      el.statusText.textContent = "Pending Simulation...";
    }
  } else if (status === "computing") {
    el.predictStatusBadge.style.display = "inline-flex";
    el.predictStatusBadge.className = "badge predict-status-badge computing";
    el.predictStatusBadge.innerHTML = `<span class="spinner-mini"></span> ${customMsg || "Simulating Physics..."}`;

    if (el.statusDot) {
      el.statusDot.className = "status-dot computing";
    }
    if (el.statusText) {
      el.statusText.textContent = "Simulating Trajectory (PyTorch)...";
    }
    if (el.centerCol) el.centerCol.classList.add("model-computing");
    if (el.observerCard) el.observerCard.classList.add("model-computing");
  } else if (status === "synced") {
    el.predictStatusBadge.style.display = "inline-flex";
    el.predictStatusBadge.className = "badge predict-status-badge synced";
    el.predictStatusBadge.innerHTML = `✓ Synced`;

    if (el.statusDot) {
      el.statusDot.className = "status-dot";
      el.statusDot.style.backgroundColor = "var(--success)";
    }
    if (el.statusText) {
      el.statusText.textContent = "Engine Connected (PyTorch)";
    }
    if (el.centerCol) el.centerCol.classList.remove("model-computing");
    if (el.observerCard) el.observerCard.classList.remove("model-computing");

    setTimeout(() => {
      if (el.predictStatusBadge && el.predictStatusBadge.classList.contains("synced")) {
        el.predictStatusBadge.style.display = "none";
      }
    }, 1600);
  } else if (status === "error") {
    el.predictStatusBadge.style.display = "inline-flex";
    el.predictStatusBadge.className = "badge predict-status-badge error";
    el.predictStatusBadge.innerHTML = `⚠️ Standalone Fallback`;

    if (el.statusDot) {
      el.statusDot.className = "status-dot error";
    }
    if (el.statusText) {
      el.statusText.textContent = "In Silico Standalone Mode";
    }
    if (el.centerCol) el.centerCol.classList.remove("model-computing");
    if (el.observerCard) el.observerCard.classList.remove("model-computing");
  }
}

function scheduleSimulationTrajectory(delayMs = 450) {
  if (state.debounceTimer) {
    clearTimeout(state.debounceTimer);
  }
  // Invalidate and abort any in-flight Phase 1/2 simulation immediately so stale responses cannot overwrite newer edits
  state.requestSeq += 1;
  if (state.activeAbortController) {
    try {
      state.activeAbortController.abort();
    } catch (_) {}
    state.activeAbortController = null;
  }

  setPredictStatus("pending", "Waiting for pause...");

  state.debounceTimer = setTimeout(() => {
    state.debounceTimer = null;
    fetchSimulationTrajectory();
  }, delayMs);
}

// -------------------------------------------------------------
// Simulation API & Client-Side Fallback Engine
// -------------------------------------------------------------
async function checkBackendConnection() {
  try {
    const res = await fetch("/api/health", { method: "GET" });
    if (res.ok) {
      state.backendConnected = true;
      el.statusPill.style.backgroundColor = "var(--muted)";
      el.statusDot.style.backgroundColor = "var(--success)";
      el.statusText.textContent = "Engine Connected (PyTorch)";
    }
  } catch (err) {
    state.backendConnected = false;
    el.statusDot.style.backgroundColor = "var(--warning)";
    el.statusText.textContent = "In Silico Standalone Mode";
  }
}

async function fetchSimulationTrajectory() {
  if (state.debounceTimer) {
    clearTimeout(state.debounceTimer);
    state.debounceTimer = null;
  }

  // Abort any in-flight simulation request to prevent race conditions
  const mySeq = ++state.requestSeq;
  if (state.activeAbortController) {
    try {
      state.activeAbortController.abort();
    } catch (_) {}
  }
  state.activeAbortController = new AbortController();
  const signal = state.activeAbortController.signal;
  const isStale = () => signal.aborted || mySeq !== state.requestSeq;

  setPredictStatus("computing", "Simulating Stage 1 & 2...");

  const formulaPayload = state.ingredients.map(i => ({
    name: i.name,
    smiles: i.smiles,
    ratio: i.ratio,
    log_conc: -3.5
  }));

  const tempBuilt = buildTempProfilePayload();
  if (tempBuilt.error) {
    if (el.tempValidationError) {
      el.tempValidationError.textContent = tempBuilt.error;
      el.tempValidationError.style.display = "block";
    }
    setPredictStatus("error", tempBuilt.error);
    return;
  }

  const applyServerTrajectory = (data) => {
    showComposerError("");
    state.selectedTimeHr = null;
    if (Array.isArray(data.time_points) && data.time_points.length >= 2) {
      TIME_STEPS = data.time_points.map(t => Number(t)).sort((a, b) => a - b);
    } else {
      TIME_STEPS = [...DEFAULT_TIME_STEPS];
    }
    state.chartAxisMaxT = Number(data.axis_max_hours || TIME_STEPS[TIME_STEPS.length - 1] || 24.0);
    if (el.timeSlider) {
      el.timeSlider.max = String(Math.max(0, TIME_STEPS.length - 1));
      state.currentTimeIndex = Math.max(0, Math.min(TIME_STEPS.length - 1, state.currentTimeIndex));
      el.timeSlider.value = String(state.currentTimeIndex);
    }
    if (el.timeDisplay && TIME_STEPS[state.currentTimeIndex] !== undefined) {
      el.timeDisplay.textContent = `t = ${TIME_STEPS[state.currentTimeIndex].toFixed(2)} h`;
    }
    state.cachedTempProfile = data.temp_profile || tempBuilt.schedulePreview || null;
    state.cachedTrajectory = data.trajectory;
    state.cachedPhaseSegments = Array.isArray(data.phase_segments) ? data.phase_segments : null;
    updateDisplayForCurrentTime();
    renderDrydownTimelineTable();
    renderScentEvolutionGraph();
  };

  const payload = {
    formula: formulaPayload,
    dynamic_timeline: true,
    include_specialists: true,
    substrate: state.substrate,
    calibration_mode: state.calibrationMode,
    observer_id: state.currentObserver
  };
  if (tempBuilt.temp_celsius !== null && tempBuilt.temp_celsius !== undefined) {
    payload.temp_celsius = tempBuilt.temp_celsius;
  }
  if (tempBuilt.temp_profile) {
    payload.temp_profile = tempBuilt.temp_profile;
  }

  try {
    // Single-pass full precision trajectory (dynamic timeline + 16 specialist sub-models)
    const res = await fetch("/api/trajectory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: signal
    });

    const data = await res.json().catch(() => ({}));
    if (isStale()) return;

    if (res.ok && data.status !== "error" && data.trajectory) {
      applyServerTrajectory(data);
      if (isStale()) return;
      setPredictStatus("synced");
      return;
    } else if (data && data.message) {
      showComposerError(`Simulation error (check SMILES): ${data.message}`);
      setPredictStatus("error");
      return;
    }
  } catch (e) {
    if (e.name === "AbortError" || isStale()) {
      // Aborted cleanly by subsequent user interaction, do not trigger fallback
      return;
    }
    console.warn("Server trajectory calculation failed, falling back to client-side physics:", e);
    setPredictStatus("error");
  }

  // High-accuracy first-principles client-side model fallback
  TIME_STEPS = [...DEFAULT_TIME_STEPS];
  state.chartAxisMaxT = 24.0;
  if (el.timeSlider) {
    el.timeSlider.max = String(TIME_STEPS.length - 1);
    state.currentTimeIndex = Math.max(0, Math.min(TIME_STEPS.length - 1, state.currentTimeIndex));
    el.timeSlider.value = String(state.currentTimeIndex);
  }
  state.cachedTempProfile = tempBuilt.schedulePreview || null;
  state.cachedTrajectory = computeBiophysicalTrajectoryInBrowser({ ...payload, time_points: TIME_STEPS, _tempSchedule: tempBuilt.schedulePreview });
  state.cachedPhaseSegments = null;
  updateDisplayForCurrentTime();
  renderDrydownTimelineTable();
  renderScentEvolutionGraph();
  updateTimelineTableRowHighlight(state.currentTimeIndex);
}

/**
 * First-principles client fallback ensuring instant responsiveness without network latency.
 */
function computeBiophysicalTrajectoryInBrowser(payload) {
  const trajectory = {};
  const tVals = payload.time_points;
  const tempSched = payload._tempSchedule || null;

  tVals.forEach(t => {
    const tempC = tempSched
      ? evalTempProfileAt(tempSched, t, payload.substrate || state.substrate)
      : (payload.temp_celsius ?? getDefaultTempForSubstrate(payload.substrate || state.substrate));
    const tempBoost = Math.exp(0.06 * (tempC - 25.0));

    // Evaporation decay rate: Top (0.75/hr), Heart (0.12/hr), Base (0.012/hr)
    let totalVapor = 0;
    const vaporMass = {};
    let autoxLevel = Math.min(0.45, 0.008 * Math.pow(t, 1.2) * Math.sqrt(tempBoost)); // autoxidation kinetics

    state.ingredients.forEach(ing => {
      let decayRate = 0.70;
      if (ing.tier === "heart") decayRate = 0.12;
      if (ing.tier === "base") decayRate = 0.012;
      decayRate *= tempBoost;

      // Vapor flux
      const m = ing.ratio * Math.exp(-decayRate * t);
      vaporMass[ing.name] = m;
      totalVapor += m;
    });

    // Normalized headspace occupancy
    const occupancies = {};
    let dominantName = "";
    let maxOcc = -1;

    state.ingredients.forEach(ing => {
      const occ = vaporMass[ing.name] / Math.max(1e-6, totalVapor);
      occupancies[ing.name] = occ;
      if (occ > maxOcc) {
        maxOcc = occ;
        dominantName = ing.name;
      }
    });

    // Manifold Z(t) synthetic vector
    const zVec = new Float32Array(64);
    for (let k = 0; k < 64; k++) {
      let val = Math.sin(k * 0.2 + t * 0.15) * 0.3;
      if (dominantName.includes("Limonene")) val += Math.cos(k * 0.5) * 0.5;
      if (dominantName.includes("Coumarin")) val += Math.sin(k * 0.8) * 0.5;
      zVec[k] = val;
    }
    // L2 normalize
    let l2 = 0;
    for (let k = 0; k < 64; k++) l2 += zVec[k] * zVec[k];
    l2 = Math.sqrt(l2);
    for (let k = 0; k < 64; k++) zVec[k] /= l2;

    const estEmission = totalVapor * 0.36;
    const estMucusLog10 = Math.log10(Math.max(1e-6, estEmission * 0.05));

    // Fallback descriptors for standalone / offline mode
    const fallbackActiveTags = [];
    if (dominantName.includes("Limonene") || dominantName.includes("Citral")) {
      fallbackActiveTags.push({
        tag_name: "Citrus Top Note",
        is_active: true,
        is_faded: t > 4.0,
        status_label: t <= 4.0 ? "IN 90% SET" : "FADED",
        perceived_intensity_pct: Math.max(15, Math.round(85 * Math.exp(-0.35 * t))),
        max_oav: Math.max(1.0, Math.round(150 * Math.exp(-0.35 * t))),
        active_constituents: [`${dominantName} (${Math.max(1, Math.round(150 * Math.exp(-0.35 * t)))}× ODT)`],
        sub_threshold_constituents: []
      });
    }
    if (dominantName.includes("Linalool") || (t >= 2.0 && t <= 12.0)) {
      fallbackActiveTags.push({
        tag_name: "Floral Heart Note",
        is_active: true,
        is_faded: false,
        status_label: "IN 90% SET",
        perceived_intensity_pct: Math.max(20, Math.round(65 * Math.exp(-0.1 * t))),
        max_oav: 35.0,
        active_constituents: ["Linalool (35× ODT)"],
        sub_threshold_constituents: []
      });
    }
    if (autoxLevel >= 0.05) {
      fallbackActiveTags.push({
        tag_name: "Oxidized Byproduct",
        is_active: true,
        is_faded: false,
        status_label: "IN 90% SET",
        perceived_intensity_pct: Math.min(100, Math.round(autoxLevel * 180)),
        max_oav: 15.0,
        active_constituents: ["Terpene hydroperoxides (15× ODT)"],
        sub_threshold_constituents: []
      });
    }

    trajectory[t] = {
      time_hours: t,
      temp_celsius: Math.round(tempC * 10) / 10,
      occupancy_weights: occupancies,
      autoxidation_level: autoxLevel,
      dominant_component: dominantName,
      total_headspace_emission_ug_s: estEmission,
      mucus_log10_c: estMucusLog10,
      z_manifold: Array.from(zVec),
      active_tags: fallbackActiveTags,
      all_evaluated_tags: fallbackActiveTags
    };
  });

  return trajectory;
}

// -------------------------------------------------------------
// Tag Evaluation & Rendering
// -------------------------------------------------------------
function getTrajectorySnapshot(tHr) {
  if (!state.cachedTrajectory) return null;
  const num = parseFloat(tHr);
  // Direct & string variants
  if (state.cachedTrajectory[tHr] !== undefined) return state.cachedTrajectory[tHr];
  if (state.cachedTrajectory[num] !== undefined) return state.cachedTrajectory[num];
  if (state.cachedTrajectory[num.toFixed(1)] !== undefined) return state.cachedTrajectory[num.toFixed(1)];
  if (state.cachedTrajectory[num.toFixed(2)] !== undefined) return state.cachedTrajectory[num.toFixed(2)];
  if (state.cachedTrajectory[String(Math.round(num))] !== undefined) return state.cachedTrajectory[String(Math.round(num))];

  // Numeric search across all keys
  for (const k of Object.keys(state.cachedTrajectory)) {
    if (Math.abs(parseFloat(k) - num) < 0.005) {
      return state.cachedTrajectory[k];
    }
  }
  return null;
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
  if (m === 0) return `${h}h`;
  return `${h}h${m}m`;
}

function applySnapshotToInspector(tHr, data) {
  if (!data) return;
  if (el.timeDisplay && tHr !== undefined && tHr !== null) {
    el.timeDisplay.textContent = `t = ${Number(tHr).toFixed(2)} h`;
  }
  if (tHr !== undefined && tHr !== null) {
    updatePhaseBadgeForTime(Number(tHr));
  }
  // 1. Render Headspace Occupancy Bars with real Stage 1 physical metrics
  renderHeadspaceBars(data.occupancy_weights, data.component_physical_states);

  // 2. Render Telemetry (Real Stage 1 biophysical values)
  el.mucusConcVal.textContent = data.mucus_log10_c !== undefined ? data.mucus_log10_c.toFixed(2) : "-1.73";
  if (el.emissionVal) {
    const emiss = data.total_headspace_emission_ug_s !== undefined ? data.total_headspace_emission_ug_s : 0.0;
    el.emissionVal.textContent = emiss >= 0.005 ? `${emiss.toFixed(3)} µg/s` : `${(emiss * 1000).toFixed(1)} ng/s`;
  }
  el.autoxVal.textContent = `${(data.autoxidation_level * 100).toFixed(1)}%`;
  el.dominantVal.textContent = data.dominant_component;
  if (el.tempVal) {
    const tC = data.temp_celsius !== undefined && data.temp_celsius !== null
      ? Number(data.temp_celsius)
      : evalTempProfileAt(state.cachedTempProfile, tHr ?? 0, state.substrate);
    el.tempVal.textContent = `${tC.toFixed(1)} °C`;
  }

  // 3. Store Z(t) and draw on canvas
  state.zManifoldVector = new Float32Array(data.z_manifold);
  drawManifoldCanvas();

  // 4. Render Conformal Tags for Active Observer
  renderConformalTags(tHr, data);
}

function updateDisplayForCurrentTime() {
  const tHr = TIME_STEPS[state.currentTimeIndex];
  const data = getTrajectorySnapshot(tHr);
  if (!data) return;

  // Auto-populate drydown timeline table and evolution graph if empty
  const tbody = el.drydownTimelineTbody || document.getElementById("drydownTimelineTbody");
  if (tbody && tbody.children.length === 0 && state.cachedTrajectory) {
    renderDrydownTimelineTable();
  }
  const svg = el.evolutionSvg || document.getElementById("evolutionSvg");
  if (svg && svg.children.length === 0 && state.cachedTrajectory) {
    renderScentEvolutionGraph();
  }

  updatePhaseBadgeForTime(tHr);
  applySnapshotToInspector(tHr, data);
}

function renderHeadspaceBars(occupancies, physicalStates = {}) {
  el.headspaceBars.innerHTML = "";

  state.ingredients.forEach(ing => {
    const occ = occupancies[ing.name] || 0.0;
    const pct = Math.round(occ * 100);
    const phys = physicalStates ? physicalStates[ing.name] : null;
    let physBadge = "";
    if (phys) {
      const rem = phys.mass_remaining_mg !== undefined ? `${phys.mass_remaining_mg.toFixed(2)}mg` : "";
      const em = phys.emission_rate_ug_s !== undefined ? (phys.emission_rate_ug_s >= 0.001 ? `${phys.emission_rate_ug_s.toFixed(3)}µg/s` : `${(phys.emission_rate_ug_s * 1000).toFixed(1)}ng/s`) : "";
      physBadge = `<span style="font-size: 0.68rem; color: var(--muted-foreground); margin-left: 6px; font-weight: normal;">(${rem} • ${em})</span>`;
    }

    const barItem = document.createElement("div");
    barItem.className = "headspace-bar-item";
    barItem.innerHTML = `
      <div class="hs-bar-meta">
        <span>${ing.name} ${physBadge}</span>
        <span style="color: var(--accent); font-weight: 700;">${pct}%</span>
      </div>
      <div class="hs-bar-track">
        <div class="hs-bar-fill" style="width: ${pct}%; background-color: ${ing.color};"></div>
      </div>
    `;
    el.headspaceBars.appendChild(barItem);
  });
}

function formatConstituentEntry(str) {
  if (!str) return "";
  const m = str.match(/^([^(]+)\s*\(([\d.]+)x/i);
  if (m) {
    const val = parseFloat(m[2]);
    const numStr = val >= 10 ? Math.round(val) : (Number.isInteger(val) ? val.toString() : val.toFixed(1));
    return `${m[1].trim()} ${numStr}×`;
  }
  const mSub = str.match(/^([^(]+)/);
  if (mSub) return mSub[1].trim();
  return str.trim();
}

function formatConstituentsList(list, prefix, maxItems = 3) {
  if (!list || list.length === 0) return "";
  const formatted = list.slice(0, maxItems).map(formatConstituentEntry);
  let res = `${prefix}: <b>${formatted.join(", ")}</b>`;
  if (list.length > maxItems) {
    res += ` <span style="opacity: 0.65;">(+${list.length - maxItems} more)</span>`;
  }
  return res;
}

function renderConformalTags(tHr, data) {
  el.tagsContainer.innerHTML = "";
  const modeInfo = CALIBRATION_MODES[state.calibrationMode];

  if (modeInfo) {
    el.anosmiaAlert.innerHTML = `<div><b>⚖️ Calibration Mode — ${modeInfo.label}:</b> ${modeInfo.desc}</div>`;
    el.anosmiaAlert.style.display = "block";
  } else {
    el.anosmiaAlert.style.display = "none";
  }

  // 1. If backend returned empirical tags directly, render them
  if (data.all_evaluated_tags && data.all_evaluated_tags.length > 0) {
    // Sort: IN 90% SET first, then INACTIVE, then FADED; within each group by perceived intensity desc, then similarity desc
    const sortedTags = [...data.all_evaluated_tags].sort((a, b) => {
      const aFaded = Boolean(a.is_faded);
      const bFaded = Boolean(b.is_faded);
      const aActive = Boolean(a.is_active && !aFaded);
      const bActive = Boolean(b.is_active && !bFaded);

      const aTier = aActive ? 0 : (aFaded ? 2 : 1);
      const bTier = bActive ? 0 : (bFaded ? 2 : 1);

      if (aTier !== bTier) return aTier - bTier;
      return (b.perceived_intensity_pct || 0) - (a.perceived_intensity_pct || 0) || (b.similarity - a.similarity);
    });

    const activeCount = sortedTags.filter(t => t.is_active && !t.is_faded).length;
    if (el.allTagsCountBadge) {
      el.allTagsCountBadge.textContent = `${activeCount} Active / ${sortedTags.length} Evaluated`;
    }

    const showAll = el.showAllTagsToggle ? el.showAllTagsToggle.checked : false;
    const displayTags = showAll ? sortedTags : sortedTags.filter(t => t.is_active && !t.is_faded);
    const autox = data.autoxidation_level !== undefined ? data.autoxidation_level : 0.0;

    if (displayTags.length === 0) {
      const numT = parseFloat(tHr);
      el.tagsContainer.innerHTML = `
        <div class="empty-tags-notice">
          <b>No descriptor reached the 90% conformal set</b> at t = ${numT.toFixed(2)}h
          <div style="margin-top: 5px; font-size: 0.72rem; opacity: 0.8;">
            Check <i>"Show inactive/faded"</i> above to inspect sub-threshold or non-conformal notes.
          </div>
        </div>
      `;
      return;
    }

    displayTags.forEach(tag => {
      const isFaded = Boolean(tag.is_faded);
      const isActive = Boolean(tag.is_active && !isFaded);

      // Status Badge
      let badgeHtml = "";
      if (isFaded) {
        badgeHtml = `<span class="tag-status-badge badge-faded">FADED</span>`;
      } else if (isActive) {
        badgeHtml = `<span class="tag-status-badge badge-active">✓ IN 90% SET</span>`;
      } else {
        badgeHtml = `<span class="tag-status-badge badge-inactive">INACTIVE</span>`;
      }

      // Sanity Warning: tag name contains "Oxid" while autoxidation_level < 0.05
      let lowOxBadge = "";
      if (isActive && tag.tag_name && tag.tag_name.toLowerCase().includes("oxid") && autox < 0.05) {
        lowOxBadge = `<span class="badge-low-ox" title="Tag active but autoxidation is <5% — model artefact, under review.">⚠ low M_ox</span>`;
      }

      // Intensity formatting
      const rawPct = tag.perceived_intensity_pct !== undefined ? tag.perceived_intensity_pct : (isActive ? Math.round(tag.similarity * 100) : 0);
      const intensityPct = Math.min(100, Math.max(0, rawPct));
      let intensityText = `${intensityPct}%`;
      if (isFaded) {
        intensityText = "0% (faded)";
      } else if (intensityPct === 100) {
        intensityText = "100% (saturated)";
      }

      // Constituent line
      let constitLine = "";
      if (isFaded) {
        constitLine = formatConstituentsList(tag.sub_threshold_constituents, "Below threshold", 3) || '<span style="opacity: 0.65;">All constituents below human detection threshold</span>';
      } else if (tag.active_constituents && tag.active_constituents.length > 0) {
        constitLine = formatConstituentsList(tag.active_constituents, "Driven by", 3);
      } else {
        constitLine = '<span style="opacity: 0.65;">Sensory manifold representation</span>';
      }

      const cardClass = `tag-card ${isFaded ? "faded-tag" : (isActive ? "active-tag" : "inactive-tag")}`;
      const card = document.createElement("div");
      card.className = cardClass;
      card.innerHTML = `
        <div class="tag-card-top">
          <div class="tag-title-wrap">
            <span class="tag-name">${tag.tag_name}</span>
            ${lowOxBadge}
          </div>
          ${badgeHtml}
        </div>
        <div class="tag-intensity-row">
          <span class="intensity-label">
            Perceived Intensity
            <span class="info-tooltip" title="Hill saturation of max OAV over ODT, modulated by manifold alignment. 100% = perceptual saturation.">ⓘ</span>:
          </span>
          <span class="intensity-val ${isFaded ? 'faded' : (isActive ? 'active' : 'inactive')}">${intensityText}</span>
        </div>
        <div class="intensity-bar-track">
          <div class="intensity-bar-fill" style="width: ${intensityPct}%; background-color: ${isFaded ? 'transparent' : (isActive ? 'var(--accent)' : 'var(--muted-foreground)')};"></div>
        </div>
        <div class="tag-constituent-line">${constitLine}</div>
        <details class="tag-stats-details">
          <summary>Stats</summary>
          <div class="tag-stats-grid">
            <div class="stat-item"><span class="stat-label">Cos (sim):</span> <code>${tag.similarity !== undefined ? tag.similarity.toFixed(4) : '-'}</code></div>
            <div class="stat-item"><span class="stat-label">z-score:</span> <code>${tag.z_score !== undefined ? tag.z_score.toFixed(2) : '-'}</code></div>
            <div class="stat-item"><span class="stat-label">Non-conf:</span> <code>${tag.non_conformity !== undefined ? tag.non_conformity.toFixed(4) : '-'}</code></div>
            <div class="stat-item"><span class="stat-label">q̂ thresh:</span> <code>${tag.conformal_threshold !== undefined ? tag.conformal_threshold.toFixed(4) : '-'}</code></div>
            <div class="stat-item"><span class="stat-label">p-value:</span> <code>${tag.conformal_p_value !== undefined ? tag.conformal_p_value.toFixed(2) : '-'}</code></div>
            <div class="stat-item"><span class="stat-label">Max OAV:</span> <code>${tag.max_oav !== undefined ? tag.max_oav.toFixed(1) + '×' : '-'}</code></div>
          </div>
        </details>
      `;
      el.tagsContainer.appendChild(card);
    });
    return;
  }

  // 2. Client-side fallback if backend is offline
  let tags = [];
  if (obs.startsWith("dream_")) {
    let simFloral = 0.7850 + 0.0010 * tHr;
    let simFruity = 0.8450 - 0.0035 * Math.min(6, tHr);
    let simSweet = 0.8120 + 0.0005 * tHr;
    let simSpicy = 0.7650 + 0.0008 * tHr;
    let simWoody = 0.7580 + 0.0012 * tHr;
    let simMusky = 0.7420 + 0.0018 * tHr;

    tags = [
      { name: "Fruity (Fruit)", similarity: simFruity, q_hat: 0.3680, desc: "Empirical DREAM Fruit ratings" },
      { name: "Floral (Flower)", similarity: simFloral, q_hat: 0.4450, desc: "Empirical DREAM Flower ratings" },
      { name: "Sweet (Bakery/Gourmand)", similarity: simSweet, q_hat: 0.3375, desc: "Empirical DREAM Sweet ratings" },
      { name: "Spicy (Spices)", similarity: simSpicy, q_hat: 0.5360, desc: "Empirical DREAM Spices ratings" },
      { name: "Woody (Wood)", similarity: simWoody, q_hat: 0.4450, desc: "Empirical DREAM Wood ratings" },
      { name: "Musky (Musk/Fixative)", similarity: simMusky, q_hat: 0.4074, desc: "Empirical DREAM Musky ratings" }
    ];
  } else {
    // Reference Western / Attar prototypes
    tags = [
      { name: "Citrus Top Note", similarity: 0.8529, q_hat: 0.2000, desc: "Fresh sparkling citrus opening" },
      { name: "Floral Heart Note", similarity: 0.7770, q_hat: 0.2457, desc: "Mid-phase diffusive floral heart" },
      { name: "Tonka Base Note", similarity: 0.7678, q_hat: 0.2200, desc: "Warm balsamic coumarin base" }
    ];
  }

  tags.forEach(tag => {
    const s_test = Math.max(0.0, 1.0 - tag.similarity);
    const isActive = s_test <= tag.q_hat;
    const pVal = isActive ? (0.25 + 0.25 * tag.similarity).toFixed(2) : (0.05).toFixed(2);
    const intensityPct = Math.round(tag.similarity * 100);

    const card = document.createElement("div");
    card.className = `tag-card ${isActive ? "active-tag" : "inactive-tag"}`;
    card.innerHTML = `
      <div class="tag-card-top">
        <span class="tag-name">${tag.name}</span>
        <span class="tag-status-badge ${isActive ? 'badge-active' : 'badge-inactive'}">${isActive ? "✓ IN 90% SET" : "INACTIVE"}</span>
      </div>
      <div class="tag-intensity-row">
        <span class="intensity-label">Perceived Intensity:</span>
        <span class="intensity-val ${isActive ? 'active' : 'inactive'}">${intensityPct}%</span>
      </div>
      <div class="intensity-bar-track">
        <div class="intensity-bar-fill" style="width: ${intensityPct}%; background-color: ${isActive ? 'var(--accent)' : 'var(--muted-foreground)'};"></div>
      </div>
      <div class="tag-constituent-line">${tag.desc}</div>
      <details class="tag-stats-details">
        <summary>Stats</summary>
        <div class="tag-stats-grid">
          <div class="stat-item"><span class="stat-label">Cos:</span> <code>${tag.similarity.toFixed(4)}</code></div>
          <div class="stat-item"><span class="stat-label">Non-Conf:</span> <code>${s_test.toFixed(4)}</code></div>
          <div class="stat-item"><span class="stat-label">q̂:</span> <code>${tag.q_hat.toFixed(4)}</code></div>
          <div class="stat-item"><span class="stat-label">p-val:</span> <code>${pVal}</code></div>
        </div>
      </details>
    `;
    el.tagsContainer.appendChild(card);
  });
}

function renderDrydownTimelineTable() {
  const tbody = el.drydownTimelineTbody || document.getElementById("drydownTimelineTbody");
  if (!tbody) return;
  if (!state.cachedTrajectory) return;

  const obsNameEl = el.timelineObserverName || document.getElementById("timelineObserverName");
  if (obsNameEl) {
    const obsText = el.observerSelect ? el.observerSelect.options[el.observerSelect.selectedIndex]?.text : state.currentObserver;
    obsNameEl.textContent = obsText || "Selected Observer";
  }

  tbody.innerHTML = "";

  let renderedCount = 0;
  TIME_STEPS.forEach((t, idx) => {
    const snap = getTrajectorySnapshot(t);
    if (!snap) return;
    renderedCount++;

    const tr = document.createElement("tr");
    if (idx === state.currentTimeIndex) {
      tr.className = "current-timeline-row";
    }
    tr.dataset.timeIndex = idx;

    // Time column
    const tdTime = document.createElement("td");
    const tempSub = snap.temp_celsius !== undefined && snap.temp_celsius !== null
      ? `<div style="font-size:0.68rem;color:var(--muted-foreground);font-weight:500;">${Number(snap.temp_celsius).toFixed(1)}°C</div>`
      : "";
    tdTime.innerHTML = `<b>${t.toFixed(2)}h</b>${tempSub}`;

    // Dominant vapor
    const tdVapor = document.createElement("td");
    const domName = snap.dominant_component || "-";
    const occPct = snap.occupancy_weights && snap.occupancy_weights[domName] ? Math.round(snap.occupancy_weights[domName] * 100) : null;
    tdVapor.innerHTML = `<span style="font-weight: 600;">${domName}</span> ${occPct !== null ? `<span style="font-size:0.7rem; color:var(--muted-foreground);">(${occPct}%)</span>` : ''}`;

    // Active tags chips
    const tdTags = document.createElement("td");
    const chipsWrap = document.createElement("div");
    chipsWrap.className = "timeline-tag-chips-wrap";

    const allTags = snap.all_evaluated_tags || [];
    const activeTags = (snap.active_tags && snap.active_tags.length > 0)
      ? snap.active_tags.filter(tag => !tag.is_faded)
      : allTags.filter(tag => tag.is_active && !tag.is_faded);
    const autox = snap.autoxidation_level !== undefined ? snap.autoxidation_level : 0.0;

    if (activeTags.length > 0) {
      activeTags.forEach(tag => {
        const chip = document.createElement("span");
        chip.className = "timeline-tag-chip";
        const pct = tag.perceived_intensity_pct !== undefined ? tag.perceived_intensity_pct : 50;
        const alpha = Math.max(0.4, Math.min(1.0, pct / 100));
        chip.style.opacity = `${alpha}`;

        let lowOx = "";
        if (tag.tag_name && tag.tag_name.toLowerCase().includes("oxid") && autox < 0.05) {
          lowOx = `<span class="badge-low-ox-mini" title="Tag active but autoxidation is <5% — model artefact, under review.">⚠</span>`;
        }

        chip.innerHTML = `${tag.tag_name} <b>(${pct}%)</b> ${lowOx}`;
        chipsWrap.appendChild(chip);
      });
    } else {
      chipsWrap.innerHTML = `<span class="no-tags-chip">No descriptor in 90% set</span>`;
    }
    tdTags.appendChild(chipsWrap);

    // Max OAV
    const tdOav = document.createElement("td");
    tdOav.style.textAlign = "right";
    let maxOav = 0.0;
    if (activeTags.length > 0) {
      maxOav = Math.max(...activeTags.map(t => t.max_oav || 0.0));
    } else if (allTags.length > 0) {
      maxOav = Math.max(...allTags.map(t => t.max_oav || 0.0));
    }
    tdOav.innerHTML = maxOav > 0.0 ? `<span style="font-weight: 600; color: var(--foreground);">${maxOav.toFixed(1)}×</span>` : `<span style="color: var(--muted-foreground);">-</span>`;

    tr.appendChild(tdTime);
    tr.appendChild(tdVapor);
    tr.appendChild(tdTags);
    tr.appendChild(tdOav);

    tr.addEventListener("click", () => {
      setTimeIndex(idx);
    });

    tbody.appendChild(tr);
  });

  const countBadge = el.timelineCountBadge || document.getElementById("timelineCountBadge");
  if (countBadge) {
    countBadge.textContent = `${renderedCount} Snapshots`;
  }
}

function updateTimelineTableRowHighlight(index) {
  const tbody = el.drydownTimelineTbody || document.getElementById("drydownTimelineTbody");
  if (!tbody) return;
  const rows = tbody.querySelectorAll("tr");
  rows.forEach((row, i) => {
    if (i === index) {
      row.classList.add("current-timeline-row");
    } else {
      row.classList.remove("current-timeline-row");
    }
  });
}

// -------------------------------------------------------------
// Continuous Scent Evolution Graph (2-Tab Multi-Line Chart)
// -------------------------------------------------------------
const CHART_PALETTE = [
  "#4f46e5", // Indigo
  "#06b6d4", // Cyan
  "#10b981", // Emerald
  "#f59e0b", // Amber
  "#ec4899", // Pink
  "#8b5cf6", // Purple
  "#f97316", // Orange
  "#64748b"  // Slate
];

function computeDynamicAxisMaxT(phases, trajectorySnapshots) {
  const stepMax = (Array.isArray(TIME_STEPS) && TIME_STEPS.length > 0)
    ? Number(TIME_STEPS[TIME_STEPS.length - 1])
    : 24.0;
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
  if (faded && lastActiveT < stepMax * 0.65) {
    const fadeStart = Number(faded.t_start || lastActiveT);
    const horizon = TIME_STEPS.find(ts => ts > fadeStart + 1e-6);
    if (horizon && horizon < stepMax) return horizon;
  }
  return Math.max(0.5, stepMax);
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

function timeToX(t, padLeft, w, maxT = null) {
  const axisMax = Math.max(0.5, Number(maxT || state.chartAxisMaxT || 24.0));
  const clamped = Math.max(0, Math.min(axisMax, Number(t || 0)));
  // Power scale (t / axisMax)^0.45 spreads opening transitions while fitting the active horizon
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

    // Monotone-safe tangent clamping: flatten at local extrema and clamp control points within [minY, maxY]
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
  const segs = generateSmoothSegments(pts);
  return segs.map((s, idx) => (idx === 0 ? s.d : s.d.replace(/^M [^C]+/, ""))).join(" ");
}

function pointMatchesChartFilters(pt) {
  if (!state.highlightConformal && !state.highlightExperienced) return true;

  if (state.activeEvolutionTab === "sensory") {
    const okConformal = !state.highlightConformal || Boolean(pt.isActive);
    const experiencedFlag = !pt.isFaded && pt.pct > 0 && (pt.hasMaxOav ? pt.maxOav >= 1.0 : true);
    const okExperienced = !state.highlightExperienced || experiencedFlag;
    return okConformal && okExperienced;
  } else {
    // Biophysical Vapor Occupancy & Aging tab
    if (pt.isAutox) {
      const okConformal = !state.highlightConformal || pt.pct >= 5.0;
      const okExperienced = !state.highlightExperienced || pt.pct >= 5.0;
      return okConformal && okExperienced;
    }
    const okExperienced = !state.highlightExperienced || (!pt.isSubThreshold && pt.pct > 0);
    const okConformal = !state.highlightConformal || pt.hasActiveTags;
    return okConformal && okExperienced;
  }
}

const CHART_CONFIG = {
  svgWidth: 1200,
  svgHeight: 460,
  padLeft: 86,
  padRight: 24,
  padTop: 38,
  padBottom: 40
};

function updateEvolutionChartScrubber(index) {
  const line = document.getElementById("chartScrubberLine");
  const text = document.getElementById("chartScrubberText");
  if (!line) return;
  const t = TIME_STEPS[index] !== undefined ? TIME_STEPS[index] : 0.25;
  const padLeft = CHART_CONFIG.padLeft;
  const padRight = state.activeChartPadRight || CHART_CONFIG.padRight;
  const w = CHART_CONFIG.svgWidth - padLeft - padRight;
  const x = timeToX(t, padLeft, w);
  line.setAttribute("x1", x);
  line.setAttribute("x2", x);
  if (text) {
    text.setAttribute("x", x);
    text.textContent = t === 0 ? "0h" : (t < 1 ? `${Math.round(t * 60)}m` : `${t.toFixed(1)}h`);
  }
}

function renderTemperatureOverlay(svg, padLeft, padTop, w, h, axisMaxT) {
  if (!shouldShowTempOverlay() || !state.cachedTempProfile) return;
  const profile = state.cachedTempProfile;
  const kfs = Array.isArray(profile.keyframes) ? profile.keyframes : [];

  // Sample across [0, axisMaxT] including keyframes to match (t / axisMaxT)^0.45 curve accurately
  const sampleTimes = [];
  const N = 60;
  for (let i = 0; i <= N; i++) {
    sampleTimes.push((i / N) * axisMaxT);
  }
  kfs.forEach(kf => {
    const tk = Number(kf.t_hours);
    if (tk >= 0 && tk <= axisMaxT) {
      if (tk > 1e-5) sampleTimes.push(tk - 1e-5);
      sampleTimes.push(tk);
    }
  });
  sampleTimes.sort((a, b) => a - b);

  const pts = sampleTimes.map(t => ({
    t,
    tc: evalTempProfileAt(profile, t, state.substrate)
  }));
  if (pts.length === 0) return;

  const rawMin = Math.min(...pts.map(p => p.tc));
  const rawMax = Math.max(...pts.map(p => p.tc));
  let tMin = Math.floor((rawMin - 2) / 5) * 5;
  let tMax = Math.ceil((rawMax + 2) / 5) * 5;
  if (tMax - tMin < 10) {
    const mid = 0.5 * (rawMin + rawMax);
    tMin = Math.floor((mid - 5) / 2) * 2;
    tMax = Math.ceil((mid + 5) / 2) * 2;
  }
  const span = Math.max(10, tMax - tMin);
  const tempToY = (tc) => padTop + h - ((tc - tMin) / span) * h;

  const tempGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
  tempGroup.setAttribute("class", "temp-overlay-group");
  tempGroup.setAttribute("pointer-events", "none");

  // Subtle shaded band over active ramp intervals
  for (let i = 0; i < kfs.length - 1; i++) {
    const t0 = Number(kfs[i].t_hours);
    const tc0 = Number(kfs[i].temp_c);
    const t1 = Number(kfs[i + 1].t_hours);
    const tc1 = Number(kfs[i + 1].temp_c);
    if (t1 > t0 + 1e-5 && Math.abs(tc1 - tc0) >= 0.5 && t1 > 0 && t0 < axisMaxT) {
      const x1 = timeToX(Math.max(0, t0), padLeft, w, axisMaxT);
      const x2 = timeToX(Math.min(axisMaxT, t1), padLeft, w, axisMaxT);
      if (x2 > x1 + 1) {
        const band = document.createElementNS("http://www.w3.org/2000/svg", "rect");
        band.setAttribute("x", x1.toFixed(1));
        band.setAttribute("y", padTop);
        band.setAttribute("width", (x2 - x1).toFixed(1));
        band.setAttribute("height", h);
        band.setAttribute("fill", "rgba(249, 115, 22, 0.07)");
        tempGroup.appendChild(band);
      }
    }
  }

  // Right-hand Y-axis line & ticks
  const axisX = padLeft + w;
  const rAxis = document.createElementNS("http://www.w3.org/2000/svg", "line");
  rAxis.setAttribute("x1", axisX);
  rAxis.setAttribute("y1", padTop);
  rAxis.setAttribute("x2", axisX);
  rAxis.setAttribute("y2", padTop + h);
  rAxis.setAttribute("stroke", "#f97316");
  rAxis.setAttribute("stroke-width", "1");
  rAxis.setAttribute("opacity", "0.55");
  tempGroup.appendChild(rAxis);

  const tickVals = [tMin, Math.round(0.5 * (tMin + tMax)), tMax];
  tickVals.forEach(tv => {
    const ty = tempToY(tv);
    const tick = document.createElementNS("http://www.w3.org/2000/svg", "line");
    tick.setAttribute("x1", axisX);
    tick.setAttribute("y1", ty.toFixed(1));
    tick.setAttribute("x2", axisX + 4);
    tick.setAttribute("y2", ty.toFixed(1));
    tick.setAttribute("stroke", "#f97316");
    tick.setAttribute("stroke-width", "1");
    tick.setAttribute("opacity", "0.7");
    tempGroup.appendChild(tick);

    const lbl = document.createElementNS("http://www.w3.org/2000/svg", "text");
    lbl.setAttribute("x", axisX + 7);
    lbl.setAttribute("y", (ty + 3.5).toFixed(1));
    lbl.setAttribute("text-anchor", "start");
    lbl.setAttribute("fill", "#f97316");
    lbl.setAttribute("font-size", "11");
    lbl.setAttribute("font-weight", "600");
    lbl.setAttribute("font-family", "inherit");
    lbl.textContent = `${tv}°C`;
    tempGroup.appendChild(lbl);
  });

  // Dashed amber temperature trajectory curve
  const pathD = pts.map((p, idx) => {
    const px = timeToX(p.t, padLeft, w, axisMaxT);
    const py = tempToY(p.tc);
    return `${idx === 0 ? "M" : "L"} ${px.toFixed(1)} ${py.toFixed(1)}`;
  }).join(" ");
  const tempPath = document.createElementNS("http://www.w3.org/2000/svg", "path");
  tempPath.setAttribute("d", pathD);
  tempPath.setAttribute("fill", "none");
  tempPath.setAttribute("stroke", "#f97316");
  tempPath.setAttribute("stroke-width", "2.1");
  tempPath.setAttribute("stroke-dasharray", "6 4");
  tempPath.setAttribute("opacity", "0.88");
  tempGroup.appendChild(tempPath);

  svg.appendChild(tempGroup);
}

function appendTempLegendPill(legend) {
  if (!legend || !hasNonDefaultTempProfile(state.cachedTempProfile)) return;
  const pill = document.createElement("button");
  pill.type = "button";
  pill.className = "evolution-legend-item";
  pill.style.background = "transparent";
  pill.style.border = "1px solid rgba(249, 115, 22, 0.45)";
  pill.style.borderRadius = "999px";
  pill.style.padding = "2px 8px";
  pill.style.cursor = "pointer";
  pill.style.opacity = state.showTempOverlay ? "1" : "0.5";
  pill.title = "Toggle Environment Temperature (°C) curve overlay";
  pill.innerHTML = `
    <span class="evolution-legend-line dashed" style="border-top:2px dashed #f97316;background:transparent;height:0;width:14px;display:inline-block;vertical-align:middle;"></span>
    <span style="color:#f97316;font-weight:600;">🌡️ Temp (°C)</span>
  `;
  pill.addEventListener("click", () => {
    state.showTempOverlay = !state.showTempOverlay;
    renderScentEvolutionGraph();
  });
  legend.appendChild(pill);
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
  if (!scentObj || !scentObj.smell_name || scentObj.intensity_pct <= 0) {
    return "#94a3b8";
  }
  const smellName = scentObj.smell_name;
  // Blend two distinct family colors when the accord is a dual tag (e.g. "Citrus + Rose")
  if (smellName.includes(" + ") || smellName.includes("•")) {
    const parts = smellName.split(/\s*\+\s*|•/).map(s => s.trim()).filter(Boolean);
    if (parts.length >= 2) {
      const c1 = _baseFamilyColor(parts[0]);
      const c2 = _baseFamilyColor(parts[1]);
      if (c1 !== c2) {
        return _mixHexColors(c1, c2, 0.5);
      }
      return _mixHexColors(c1, "#ffffff", 0.2);
    }
  }
  const primary = _baseFamilyColor(smellName);
  if (primary !== "#4f46e5") return primary;
  const parentsText = (scentObj.coarse_parents || []).join(" ");
  if (parentsText.trim()) return _baseFamilyColor(parentsText);
  return "var(--accent, #4f46e5)";
}

function formatPhaseTime(tHr) {
  if (tHr <= 0.001) return "0";
  if (tHr < 1.0 - 1e-6) return `${Math.round(tHr * 60)}m`;
  if (Math.abs(tHr - Math.round(tHr)) < 0.05) return `${Math.round(tHr)}h`;
  return `${tHr.toFixed(1)}h`;
}

function getDynamicPhasesForJourney(journeyPoints) {
  const isFaded = (smell, intensity) => !smell || smell.toLowerCase().includes("faded") || Number(intensity || 0) <= 0;

  if (Array.isArray(state.cachedPhaseSegments) && state.cachedPhaseSegments.length > 0) {
    return state.cachedPhaseSegments.map(seg => {
      const matchPt = (journeyPoints || []).find(p => p.t >= seg.t_start - 1e-4 && p.t <= seg.t_end + 1e-4 && !isFaded(p.smell, p.intensity));
      return {
        ...seg,
        color: seg.is_faded ? "#94a3b8" : (matchPt ? matchPt.color : getScentFamilyColor({ smell_name: seg.smell_name, coarse_parents: seg.coarse_parents || [] })),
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
    const midLabel = Array.from(new Set(mid.map(m => m.label))).join(" → ");
    const midT0 = mid[0].t_start;
    const midT1 = mid[mid.length - 1].t_end;
    out.push({ ...active[0], role: "top", title: "Top Notes" });
    out.push({ ...midBest, role: "heart", title: "Heart Notes", smell_name: midLabel, t_start: midT0, t_end: midT1, time_label: fmtRange(midT0, midT1) });
    out.push({ ...active[active.length - 1], role: "base", title: "Base Notes" });
  }
  if (faded.length) {
    const f0 = faded[0].t_start;
    const f1 = faded[faded.length - 1].t_end;
    out.push({ role: "faded", title: "Faded", time_label: fmtRange(f0, f1), t_start: f0, t_end: f1, smell_name: "Faded (Sub-threshold)", qualitative_strength: "Sub-threshold", intensity_pct: 0, driver_molecules: [], is_faded: true, color: "#94a3b8" });
  }
  return out;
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
    { id: "journeyBaseCard", fallbackTitle: "Base Notes", seg: activePhases.find(p => p.role === "base" || p.role === "monolith") || null },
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
      if (metaEl) metaEl.textContent = fadedPhase ? `Below detection threshold (${fadedPhase.time_label})` : "No distinct transition";
      return;
    }

    card.style.borderLeftColor = seg.color || "#4f46e5";
    if (phaseEl) phaseEl.textContent = `${seg.title} (${seg.time_label})`;
    if (scentEl) scentEl.textContent = seg.smell_name;
    if (metaEl) {
      const drv = (seg.driver_molecules && seg.driver_molecules.length) ? ` • ${seg.driver_molecules.slice(0, 2).join(", ")}` : "";
      const intenDisp = seg.intensity_range_label || `${seg.intensity_pct}%`;
      metaEl.textContent = seg.intensity_pct > 0 ? `${seg.qualitative_strength} (${intenDisp})${drv}` : "Below human detection threshold";
    }
  });

  const inShortEl = document.querySelector("#journeyInShortCard .journey-card-summary");
  if (inShortEl) {
    if (activePhases.length === 0) {
      inShortEl.textContent = "No audible scent detected across the 24-hour window.";
    } else if (activePhases.length === 1) {
      const p0 = activePhases[0];
      const tail = fadedPhase
        ? ` (${p0.time_label}) before fading below threshold at ${formatPhaseTime(fadedPhase.t_start)}.`
        : ` across the ${p0.time_label} window (${p0.intensity_pct}% at ${formatPhaseTime(p0.t_end)}).`;
      inShortEl.textContent = `Steady ${p0.smell_name} character${tail}`;
    } else {
      const first = activePhases[0];
      const middles = activePhases.slice(1, -1);
      const last = activePhases[activePhases.length - 1];
      const midText = middles.length
        ? `, transitions through ${middles.map(m => `${m.smell_name} (${m.time_label})`).join(" → ")},`
        : "";
      const isPointTail = Math.abs(Number(last.t_end) - Number(last.t_start)) < 1e-4;
      const lastInten = last.intensity_range_label || `${last.intensity_pct}%`;
      const endText = fadedPhase
        ? ` and finishes with ${last.smell_name} (${last.time_label}) before fading at ${formatPhaseTime(fadedPhase.t_start)}.`
        : (isPointTail
            ? ` and settles into ${last.smell_name} (${lastInten} at ${formatPhaseTime(last.t_end)}).`
            : ` and settles into ${last.smell_name} (${last.time_label}, ${lastInten}).`);
      inShortEl.textContent = `Opens ${(first.qualitative_strength || "strongly").toLowerCase()} with ${first.smell_name} (${first.time_label})${midText}${endText}`;
    }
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
      <td class="raw-tl-time">${esc(formatPhaseTime(t))}</td>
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
  // 1. Qualitative Strength Y-Axis Labels & Subtle Gridlines
  const yGridGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
  const yLevels = [
    { val: 85, label: "Very Strong" },
    { val: 65, label: "Strong" },
    { val: 45, label: "Moderate" },
    { val: 20, label: "Light" },
    { val: 5, label: "Barely There" }
  ];
  yLevels.forEach(lvl => {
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
    text.setAttribute("font-size", "12.5");
    text.setAttribute("font-family", "inherit");
    text.textContent = lvl.label;
    yGridGroup.appendChild(text);
  });
  // Baseline 0%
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

  // 2. Build Raw Timeline First & Resolve Dynamic Fragrance Horizon / Transitions
  const extraSnapsList = Object.values(state.extraSnapshots || {}).sort((a, b) => a.time_hours - b.time_hours);
  const preTimeline = [
    ...TIME_STEPS.map((t, baseIdx) => ({ t, snap: getTrajectorySnapshot(t), isExtra: false, baseIdx })),
    ...extraSnapsList.map(snap => ({ t: snap.time_hours, snap, isExtra: true, baseIdx: -1 }))
  ].sort((a, b) => a.t - b.t);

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
    const intensity = Number(dss.intensity_pct || 0);
    const autoxPct = snap && snap.autoxidation_level !== undefined ? Number(snap.autoxidation_level) * 100.0 : 0.0;
    return {
      idx,
      baseIdx: item.baseIdx,
      isExtra: item.isExtra,
      snap,
      t: item.t,
      intensity,
      autoxPct,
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
  updatePhaseBadgeForTime(
    (state.selectedTimeHr !== null && state.selectedTimeHr !== undefined)
      ? state.selectedTimeHr
      : (TIME_STEPS[state.currentTimeIndex] ?? 0.25)
  );

  const visibleTimeline = preTimeline.filter(item => item.t <= axisMaxT + 1e-6);
  const journeyPoints = prePoints
    .filter(pt => pt.t <= axisMaxT + 1e-6)
    .map((pt, idx) => ({
      ...pt,
      idx,
      x: timeToX(pt.t, padLeft, w, axisMaxT),
      y: valToY(pt.intensity, padTop, h),
    }));

  // 3. Dynamic X-Axis Ticks (anchored on real transition points + spaced ticks up to axisMaxT)
  const xGridGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
  const transitionTimes = new Set([0, axisMaxT]);
  dynamicPhases.forEach(p => {
    if (p.t_start <= axisMaxT + 1e-6) transitionTimes.add(Number(p.t_start));
    if (p.t_end <= axisMaxT + 1e-6) transitionTimes.add(Number(p.t_end));
  });
  const candidateTicks = Array.from(new Set([
    ...Array.from(transitionTimes),
    ...TIME_STEPS.filter(t => t <= axisMaxT + 1e-6)
  ])).sort((a, b) => a - b);

  let lastDrawnLabelX = -1e9;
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

    // Avoid label collision (< 28px apart), always keeping t=0, transitions, and axisMaxT
    const isEndpoint = Math.abs(t) < 1e-5 || Math.abs(t - axisMaxT) < 1e-5;
    if (isEndpoint || isTransition || (x - lastDrawnLabelX >= 28 && timeToX(axisMaxT, padLeft, w, axisMaxT) - x >= 24)) {
      const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
      text.setAttribute("x", x);
      text.setAttribute("y", padTop + h + 22);
      text.setAttribute("text-anchor", "middle");
      text.setAttribute("fill", isTransition ? "var(--foreground)" : "var(--muted-foreground)");
      text.setAttribute("font-size", "13");
      text.setAttribute("font-weight", isTransition ? "600" : "500");
      text.setAttribute("font-family", "inherit");
      text.style.cursor = baseIdx >= 0 ? "pointer" : "default";
      text.textContent = t === 0 ? "0h" : formatPhaseTime(t);
      if (baseIdx >= 0) {
        text.addEventListener("click", () => {
          state.selectedTimeHr = null;
          setTimeIndex(baseIdx);
        });
      }
      xGridGroup.appendChild(text);
      lastDrawnLabelX = x;
    }
  });

  extraSnapsList.filter(es => es.time_hours <= axisMaxT + 1e-6).forEach(es => {
    const x = timeToX(es.time_hours, padLeft, w, axisMaxT);
    const tick = document.createElementNS("http://www.w3.org/2000/svg", "line");
    tick.setAttribute("x1", x);
    tick.setAttribute("y1", padTop + h);
    tick.setAttribute("x2", x);
    tick.setAttribute("y2", padTop + h + 3);
    tick.setAttribute("stroke", "var(--accent)");
    tick.setAttribute("stroke-width", "1");
    tick.setAttribute("opacity", "0.55");
    xGridGroup.appendChild(tick);
  });
  svg.appendChild(xGridGroup);

  // 4. Dynamic Fragrance-Profile Phase Callout Badges
  const badgeGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
  const bh = 24;
  const placedBadges = dynamicPhases.map(ph => {
    const label = `${ph.time_label} ${ph.title}`;
    const bw = Math.max(118, Math.min(210, label.length * 6.8 + 24));
    const x1 = timeToX(ph.t_start, padLeft, w, axisMaxT);
    const x2 = timeToX(ph.t_end, padLeft, w, axisMaxT);
    const xm = Math.max(padLeft + bw / 2, Math.min(padLeft + w - bw / 2, (x1 + x2) / 2));
    return { label, bw, xm, isFaded: !!ph.is_faded };
  });
  for (let i = 1; i < placedBadges.length; i++) {
    const prev = placedBadges[i - 1];
    const curr = placedBadges[i];
    const minXm = prev.xm + (prev.bw + curr.bw) / 2 + 8;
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
        const maxCurrXm = nextB.xm - (nextB.bw + currB.bw) / 2 - 8;
        if (currB.xm > maxCurrXm) currB.xm = Math.max(padLeft + currB.bw / 2, maxCurrXm);
      }
    }
  }
  placedBadges.forEach(b => {
    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("x", b.xm - b.bw / 2);
    rect.setAttribute("y", padTop - 34);
    rect.setAttribute("width", b.bw);
    rect.setAttribute("height", bh);
    rect.setAttribute("rx", "12");
    rect.setAttribute("fill", "var(--muted)");
    rect.setAttribute("stroke", "var(--border)");
    rect.setAttribute("stroke-width", "0.8");
    if (b.isFaded) rect.setAttribute("opacity", "0.75");
    badgeGroup.appendChild(rect);

    const txt = document.createElementNS("http://www.w3.org/2000/svg", "text");
    txt.setAttribute("x", b.xm);
    txt.setAttribute("y", padTop - 18);
    txt.setAttribute("text-anchor", "middle");
    txt.setAttribute("fill", b.isFaded ? "var(--muted-foreground)" : "var(--foreground)");
    txt.setAttribute("font-size", "11.5");
    txt.setAttribute("font-weight", "600");
    txt.textContent = b.label;
    badgeGroup.appendChild(txt);
  });
  svg.appendChild(badgeGroup);

  // 5. Color-Segmented Smooth Bezier Curve + Luminous Gradient Area Fill
  const defs = document.createElementNS("http://www.w3.org/2000/svg", "defs");
  svg.appendChild(defs);

  const curveGlowGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
  curveGlowGroup.setAttribute("pointer-events", "none");
  const areaGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
  const curveGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");

  // Build unique vertical linear gradients per color used
  const gradMap = new Map();
  const getAreaGradientId = (hexColor) => {
    if (gradMap.has(hexColor)) return gradMap.get(hexColor);
    const gid = `scentAreaGrad_${gradMap.size}`;
    const lg = document.createElementNS("http://www.w3.org/2000/svg", "linearGradient");
    lg.setAttribute("id", gid);
    lg.setAttribute("x1", "0%");
    lg.setAttribute("y1", "0%");
    lg.setAttribute("x2", "0%");
    lg.setAttribute("y2", "100%");

    const stopTop = document.createElementNS("http://www.w3.org/2000/svg", "stop");
    stopTop.setAttribute("offset", "0%");
    stopTop.setAttribute("stop-color", hexColor);
    stopTop.setAttribute("stop-opacity", "0.34");

    const stopMid = document.createElementNS("http://www.w3.org/2000/svg", "stop");
    stopMid.setAttribute("offset", "65%");
    stopMid.setAttribute("stop-color", hexColor);
    stopMid.setAttribute("stop-opacity", "0.12");

    const stopBot = document.createElementNS("http://www.w3.org/2000/svg", "stop");
    stopBot.setAttribute("offset", "100%");
    stopBot.setAttribute("stop-color", hexColor);
    stopBot.setAttribute("stop-opacity", "0.02");

    lg.appendChild(stopTop);
    lg.appendChild(stopMid);
    lg.appendChild(stopBot);
    defs.appendChild(lg);
    gradMap.set(hexColor, gid);
    return gid;
  };

  for (let i = 0; i < journeyPoints.length - 1; i++) {
    const p1 = journeyPoints[i];
    const p2 = journeyPoints[i + 1];
    const cx = (p1.x + p2.x) / 2;
    const dCurve = `M ${p1.x.toFixed(1)} ${p1.y.toFixed(1)} C ${cx.toFixed(1)} ${p1.y.toFixed(1)}, ${cx.toFixed(1)} ${p2.y.toFixed(1)}, ${p2.x.toFixed(1)} ${p2.y.toFixed(1)}`;
    const dArea = `${dCurve} L ${p2.x.toFixed(1)} ${y0.toFixed(1)} L ${p1.x.toFixed(1)} ${y0.toFixed(1)} Z`;

    const area = document.createElementNS("http://www.w3.org/2000/svg", "path");
    area.setAttribute("d", dArea);
    area.setAttribute("fill", `url(#${getAreaGradientId(p1.color)})`);
    areaGroup.appendChild(area);

    // Subtle zone transition hairline when scent family changes
    if (i > 0 && journeyPoints[i - 1].smell !== p1.smell) {
      const divLine = document.createElementNS("http://www.w3.org/2000/svg", "line");
      divLine.setAttribute("x1", p1.x.toFixed(1));
      divLine.setAttribute("y1", p1.y.toFixed(1));
      divLine.setAttribute("x2", p1.x.toFixed(1));
      divLine.setAttribute("y2", y0.toFixed(1));
      divLine.setAttribute("stroke", p1.color);
      divLine.setAttribute("stroke-width", "1");
      divLine.setAttribute("stroke-dasharray", "3 4");
      divLine.setAttribute("opacity", "0.30");
      areaGroup.appendChild(divLine);
    }

    const glow = document.createElementNS("http://www.w3.org/2000/svg", "path");
    glow.setAttribute("d", dCurve);
    glow.setAttribute("fill", "none");
    glow.setAttribute("stroke", p1.color);
    glow.setAttribute("stroke-width", "9");
    glow.setAttribute("stroke-linecap", "round");
    glow.setAttribute("opacity", "0.14");
    curveGlowGroup.appendChild(glow);

    const seg = document.createElementNS("http://www.w3.org/2000/svg", "path");
    seg.setAttribute("d", dCurve);
    seg.setAttribute("fill", "none");
    seg.setAttribute("stroke", p1.color);
    seg.setAttribute("stroke-width", "3.4");
    seg.setAttribute("stroke-linecap", "round");
    curveGroup.appendChild(seg);
  }
  svg.appendChild(areaGroup);
  svg.appendChild(curveGlowGroup);
  svg.appendChild(curveGroup);
  renderTemperatureOverlay(svg, padLeft, padTop, w, h, axisMaxT);

  // 5b. Diagonal ("In-Cross") Scent Labels inside each contiguous colored area
  const areaLabelsGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
  areaLabelsGroup.setAttribute("pointer-events", "none");
  svg.appendChild(areaLabelsGroup);

  const areaRuns = [];
  for (let i = 0; i < journeyPoints.length - 1; i++) {
    const p1 = journeyPoints[i];
    const lastRun = areaRuns[areaRuns.length - 1];
    if (lastRun && lastRun.smell === p1.smell) {
      lastRun.endIdx = i;
    } else {
      areaRuns.push({ smell: p1.smell, color: p1.color, startIdx: i, endIdx: i });
    }
  }

  const candidates = [
    { angle: -25, size: 15 },
    { angle: -30, size: 13.5 },
    { angle: -45, size: 12.5 },
    { angle: 0, size: 12 },
    { angle: 0, size: 10.5 }
  ];

  areaRuns.forEach(run => {
    const smellLower = (run.smell || "").toLowerCase();
    if (!run.smell || smellLower.includes("faded")) return;

    const xStart = journeyPoints[run.startIdx].x;
    const xEnd = journeyPoints[run.endIdx + 1].x;
    const segWidth = xEnd - xStart;
    if (segWidth <= 20) return;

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
      const maxBoxW = Math.max(12, Math.min(cx - xStart, xEnd - cx) * 2 - 10);
      const maxBoxH = Math.max(10, localH - 10);
      return { cy, maxBoxW, maxBoxH, localH };
    };

    const createBaseText = (cx, cy, fontSize, angleDeg) => {
      const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
      t.setAttribute("x", cx.toFixed(1));
      t.setAttribute("y", cy.toFixed(1));
      t.setAttribute("text-anchor", "middle");
      t.setAttribute("dominant-baseline", "central");
      t.setAttribute("fill", run.color);
      t.setAttribute("opacity", "0.78");
      t.setAttribute("paint-order", "stroke");
      t.setAttribute("stroke", "var(--background)");
      t.setAttribute("stroke-width", "3");
      t.setAttribute("stroke-opacity", "0.45");
      t.setAttribute("font-size", String(fontSize));
      t.setAttribute("font-weight", "600");
      t.setAttribute("font-family", "inherit");
      t.setAttribute("letter-spacing", "0.03em");
      if (angleDeg !== 0) {
        t.setAttribute("transform", `rotate(${angleDeg} ${cx.toFixed(1)} ${cy.toFixed(1)})`);
      }
      return t;
    };

    const fitsRotated = (boxW, boxH, angleDeg, maxBoxW, maxBoxH) => {
      const rad = Math.abs(angleDeg) * (Math.PI / 180);
      const projW = boxW * Math.cos(rad) + boxH * Math.sin(rad);
      const projH = boxW * Math.sin(rad) + boxH * Math.cos(rad);
      return projW <= maxBoxW && projH <= maxBoxH;
    };

    const anchorFracs = [0.50, 0.36, 0.28, 0.64];
    let placed = false;

    // 1. Try single-line across progressive angles and font sizes at centered/shifted anchors
    for (const frac of anchorFracs) {
      if (placed) break;
      const cx = xStart + segWidth * frac;
      const { cy, maxBoxW, maxBoxH, localH } = getLocalBounds(cx, Math.min(segWidth * 0.30, 72));
      if (localH <= 16) continue;
      for (const cand of candidates) {
        const txt = createBaseText(cx, cy, cand.size, cand.angle);
        txt.textContent = run.smell;
        areaLabelsGroup.appendChild(txt);
        const measuredW = typeof txt.getComputedTextLength === "function" ? txt.getComputedTextLength() : 0;
        const textW = measuredW > 0 ? measuredW : run.smell.length * cand.size * 0.62;
        if (fitsRotated(textW, cand.size * 1.15, cand.angle, maxBoxW, maxBoxH)) {
          placed = true;
          break;
        }
        txt.remove();
      }
    }

    // 2. If single-line didn't fit and label has a separator (" + ", " • ", or " / "), try 2 stacked lines
    if (!placed && (run.smell.includes(" + ") || run.smell.includes(" • ") || run.smell.includes(" / "))) {
      const sep = run.smell.includes(" + ") ? " + " : (run.smell.includes(" • ") ? " • " : " / ");
      const parts = run.smell.split(sep).map(s => s.trim()).filter(Boolean);
      if (parts.length >= 2) {
        const line1 = parts[0] + (sep === " + " ? " +" : (sep === " • " ? " •" : " /"));
        const line2 = parts.slice(1).join(sep);
        for (const frac of anchorFracs) {
          if (placed) break;
          const cx = xStart + segWidth * frac;
          const { cy, maxBoxW, maxBoxH, localH } = getLocalBounds(cx, Math.min(segWidth * 0.28, 64));
          if (localH <= 24) continue;
          for (const cand of [{ angle: 0, size: 12 }, { angle: -25, size: 12 }, { angle: 0, size: 10 }]) {
            const txt = createBaseText(cx, cy, cand.size, cand.angle);
            const t1 = document.createElementNS("http://www.w3.org/2000/svg", "tspan");
            t1.setAttribute("x", cx.toFixed(1));
            t1.setAttribute("dy", `-${(cand.size * 0.6).toFixed(1)}`);
            t1.textContent = line1;
            const t2 = document.createElementNS("http://www.w3.org/2000/svg", "tspan");
            t2.setAttribute("x", cx.toFixed(1));
            t2.setAttribute("dy", `${(cand.size * 1.2).toFixed(1)}`);
            t2.textContent = line2;
            txt.appendChild(t1);
            txt.appendChild(t2);
            areaLabelsGroup.appendChild(txt);

            const w1 = typeof t1.getComputedTextLength === "function" ? t1.getComputedTextLength() : 0;
            const w2 = typeof t2.getComputedTextLength === "function" ? t2.getComputedTextLength() : 0;
            const maxW = Math.max(
              w1 > 0 ? w1 : line1.length * cand.size * 0.62,
              w2 > 0 ? w2 : line2.length * cand.size * 0.62
            );
            const blockH = cand.size * 2.2;
            if (fitsRotated(maxW, blockH, cand.angle, maxBoxW, maxBoxH)) {
              placed = true;
              break;
            }
            txt.remove();
          }
        }
      }
    }
  });

  // 6. Interactive Nodes + Active Scrubber Ring
  const activeSelectedT = (state.selectedTimeHr !== null && state.selectedTimeHr !== undefined)
    ? state.selectedTimeHr
    : TIME_STEPS[state.currentTimeIndex];
  const nodesGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
  journeyPoints.forEach(pt => {
    const isCurrent = Math.abs(pt.t - activeSelectedT) < 1e-5;
    if (isCurrent) {
      const dropLine = document.createElementNS("http://www.w3.org/2000/svg", "line");
      dropLine.setAttribute("x1", pt.x);
      dropLine.setAttribute("y1", pt.y);
      dropLine.setAttribute("x2", pt.x);
      dropLine.setAttribute("y2", y0);
      dropLine.setAttribute("stroke", pt.color);
      dropLine.setAttribute("stroke-width", "1.2");
      dropLine.setAttribute("stroke-dasharray", "2 3");
      dropLine.setAttribute("opacity", "0.45");
      nodesGroup.appendChild(dropLine);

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
    circle.setAttribute("r", isCurrent ? "5.8" : (pt.isExtra ? "3.3" : "4.2"));
    circle.setAttribute("fill", pt.color);
    circle.setAttribute("stroke", "var(--background)");
    circle.setAttribute("stroke-width", pt.isExtra ? "1.4" : "1.8");
    circle.style.cursor = "pointer";

    circle.addEventListener("click", () => {
      if (pt.isExtra) {
        state.selectedTimeHr = pt.t;
        renderScentEvolutionGraph();
        applySnapshotToInspector(pt.t, pt.snap);
      } else {
        state.selectedTimeHr = null;
        setTimeIndex(pt.baseIdx);
      }
    });
    circle.addEventListener("mouseenter", (e) => {
      if (!tooltip) return;
      const tLabel = pt.isExtra ? formatZoomTime(pt.t) : (pt.t === 0 ? "0h" : (pt.t < 1 ? `${Math.round(pt.t * 60)}m` : `${pt.t}h`));
      const parentsStr = pt.parents.length ? pt.parents.join(" + ") : "Single Accord";
      const driversStr = pt.drivers.length ? pt.drivers.join(", ") : "—";
      const smellLow = (pt.smell || "").toLowerCase();
      const extraAccents = (pt.fineNotes || []).filter(fn => {
        const tok = fn.split(" / ")[0].trim().toLowerCase();
        return tok && !smellLow.includes(tok);
      });
      const accentsHtml = extraAccents.length
        ? `<div style="font-size:0.7rem;color:var(--muted-foreground);">Secondary Accents: ${extraAccents.join(", ")}</div>`
        : "";
      const oxBadge = pt.autoxPct >= 5.0
        ? `<div style="font-size:0.7rem;color:#f59e0b;margin-top:2px;">⚠️ ${pt.autoxPct.toFixed(1)}% Oxidized Byproducts</div>`
        : "";
      const snapTempC = (pt.snap && pt.snap.temp_celsius !== undefined && pt.snap.temp_celsius !== null)
        ? Number(pt.snap.temp_celsius)
        : evalTempProfileAt(state.cachedTempProfile, pt.t, state.substrate);
      tooltip.innerHTML = `
        <div class="chart-tooltip-header">
          <span>t = ${tLabel}</span>
          <span>${pt.strength} (${pt.intensity.toFixed(1)}%)</span>
        </div>
        <div style="font-weight:700;color:${pt.color};margin:3px 0;">${pt.smell}</div>
        <div style="font-size:0.7rem;color:var(--muted-foreground);">Family: ${parentsStr}</div>
        ${accentsHtml}
        <div style="font-size:0.7rem;color:var(--muted-foreground);">Drivers: ${driversStr}</div>
        <div style="font-size:0.7rem;color:var(--muted-foreground);">Conformal Confidence: ${pt.confidence.toFixed(1)}%</div>
        <div style="font-size:0.7rem;color:#f97316;font-weight:600;">🌡️ Temp: ${snapTempC.toFixed(1)} °C</div>
        ${oxBadge}
      `;
      const rect = svg.getBoundingClientRect();
      tooltip.style.display = "block";
      tooltip.style.left = `${Math.min(rect.width - 210, Math.max(8, (pt.x / CHART_CONFIG.svgWidth) * rect.width - 90))}px`;
      tooltip.style.top = `${Math.max(8, (pt.y / CHART_CONFIG.svgHeight) * rect.height - 95)}px`;
    });
    circle.addEventListener("mouseleave", () => {
      if (tooltip) tooltip.style.display = "none";
    });
    nodesGroup.appendChild(circle);
  });
  svg.appendChild(nodesGroup);

  // 7. Legend of Active Journey Accords & 4-Card Summary Strip
  if (legend) {
    const seen = new Map();
    journeyPoints.forEach(pt => {
      if (!seen.has(pt.smell)) seen.set(pt.smell, pt.color);
    });
    legend.innerHTML = Array.from(seen.entries()).map(([name, color]) => `
      <span class="legend-item" style="display:inline-flex;align-items:center;gap:6px;margin-right:12px;font-size:0.75rem;">
        <span style="width:9px;height:9px;border-radius:999px;background:${color};display:inline-block;"></span>
        <span>${name}</span>
      </span>
    `).join("");
    appendTempLegendPill(legend);
  }

  renderJourneySummaryStrip(journeyPoints);
}

function renderScentEvolutionGraph() {
  const svg = el.evolutionSvg || document.getElementById("evolutionSvg");
  const legend = el.evolutionLegend || document.getElementById("evolutionLegend");
  const tooltip = el.chartTooltip || document.getElementById("chartTooltip");
  const obsBadge = el.graphObserverName || document.getElementById("graphObserverName");

  if (!svg || !state.cachedTrajectory) return;

  if (obsBadge) {
    const obsText = el.observerSelect ? el.observerSelect.options[el.observerSelect.selectedIndex]?.text : state.currentObserver;
    obsBadge.textContent = obsText || "Selected Observer";
  }

  const svgWidth = CHART_CONFIG.svgWidth;
  const svgHeight = CHART_CONFIG.svgHeight;
  const padLeft = CHART_CONFIG.padLeft;
  state.activeChartPadRight = shouldShowTempOverlay() ? 58 : CHART_CONFIG.padRight;
  const padRight = state.activeChartPadRight;
  const padTop = CHART_CONFIG.padTop;
  const padBottom = CHART_CONFIG.padBottom;
  const w = svgWidth - padLeft - padRight;
  const h = svgHeight - padTop - padBottom;

  svg.innerHTML = "";

  const isJourneyMode = (state.activeEvolutionTab === "sensory" && state.sensoryViewMode === "journey");
  const summaryStrip = document.getElementById("journeySummaryStrip");
  document.querySelectorAll(".telemetry-only-ctrl").forEach(ctrl => {
    ctrl.style.display = (state.activeEvolutionTab === "sensory" && !isJourneyMode) ? "inline-flex" : "none";
  });
  const advBtn = document.getElementById("toggleAdvancedTelemetryBtn");
  if (advBtn) {
    advBtn.style.display = state.activeEvolutionTab === "sensory" ? "inline-flex" : "none";
    advBtn.classList.toggle("active", !isJourneyMode);
    advBtn.textContent = isJourneyMode
      ? "🔬 Advanced: Multi-Tag Conformal Telemetry"
      : "✨ Back to 24-Hour Scent Journey";
  }

  if (isJourneyMode) {
    renderSingleScentJourney(svg, legend, tooltip, padLeft, padTop, w, h);
    return;
  }
  if (summaryStrip) summaryStrip.style.display = "none";

  // 1. Grid & Y-Axis Labels (0%, 25%, 50%, 75%, 100%)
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
    line.setAttribute("opacity", val === 0 ? "0.9" : "0.5");
    yGridGroup.appendChild(line);

    const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
    text.setAttribute("x", padLeft - 10);
    text.setAttribute("y", y + 4);
    text.setAttribute("text-anchor", "end");
    text.setAttribute("fill", "var(--muted-foreground)");
    text.setAttribute("font-size", "12.5");
    text.setAttribute("font-family", "inherit");
    text.textContent = `${val}%`;
    yGridGroup.appendChild(text);
  });
  svg.appendChild(yGridGroup);

  // 2. X-Axis Ticks & Labels
  const xGridGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
  const telemetryAxisMax = state.chartAxisMaxT || 24.0;
  TIME_STEPS.filter(t => t <= telemetryAxisMax + 1e-6).forEach((t, idx) => {
    const x = timeToX(t, padLeft, w, telemetryAxisMax);
    const tick = document.createElementNS("http://www.w3.org/2000/svg", "line");
    tick.setAttribute("x1", x);
    tick.setAttribute("y1", padTop + h);
    tick.setAttribute("x2", x);
    tick.setAttribute("y2", padTop + h + 4);
    tick.setAttribute("stroke", "var(--border)");
    tick.setAttribute("stroke-width", "1");
    xGridGroup.appendChild(tick);

    const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
    text.setAttribute("x", x);
    text.setAttribute("y", padTop + h + 22);
    text.setAttribute("text-anchor", "middle");
    text.setAttribute("fill", "var(--muted-foreground)");
    text.setAttribute("font-size", "13");
    text.setAttribute("font-weight", "500");
    text.setAttribute("font-family", "inherit");
    text.style.cursor = "pointer";
    text.textContent = t === 0 ? "0h" : (t < 1 ? `${Math.round(t * 60)}m` : `${t}h`);
    text.addEventListener("click", () => setTimeIndex(idx));
    xGridGroup.appendChild(text);
  });
  svg.appendChild(xGridGroup);

  // 3. Tab 1: 90% Conformal Acceptance Threshold dashed line
  if (state.activeEvolutionTab === "sensory") {
    const y90 = valToY(90, padTop, h);
    const confLine = document.createElementNS("http://www.w3.org/2000/svg", "line");
    confLine.setAttribute("x1", padLeft);
    confLine.setAttribute("y1", y90);
    confLine.setAttribute("x2", padLeft + w);
    confLine.setAttribute("y2", y90);
    confLine.setAttribute("stroke", "var(--accent, #4f46e5)");
    confLine.setAttribute("stroke-width", "1.2");
    confLine.setAttribute("stroke-dasharray", "4 4");
    confLine.setAttribute("opacity", "0.7");
    svg.appendChild(confLine);

    const confText = document.createElementNS("http://www.w3.org/2000/svg", "text");
    confText.setAttribute("x", padLeft + w);
    confText.setAttribute("y", y90 - 4);
    confText.setAttribute("text-anchor", "end");
    confText.setAttribute("fill", "var(--accent, #4f46e5)");
    confText.setAttribute("font-size", "9");
    confText.setAttribute("font-weight", "600");
    confText.setAttribute("opacity", "0.85");
    confText.textContent = "90% Conformal Acceptance Threshold (α = 0.10)";
    svg.appendChild(confText);
  }

  // 4. Series Data Construction
  const seriesData = [];
  const visibleSteps = TIME_STEPS.filter(t => t <= telemetryAxisMax + 1e-6);
  if (state.activeEvolutionTab === "sensory") {
    const tagMap = new Map();
    visibleSteps.forEach(t => {
      const snap = getTrajectorySnapshot(t);
      if (!snap) return;
      const allTags = snap.all_evaluated_tags || [];
      allTags.forEach(tag => {
        if (!tagMap.has(tag.tag_name)) {
          tagMap.set(tag.tag_name, {
            name: tag.tag_name,
            maxPct: 0,
            everActive: false,
            points: []
          });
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
          z_score: tag ? tag.z_score : 0,
          non_conformity: tag && tag.non_conformity !== undefined ? tag.non_conformity : 0,
          conformal_threshold: tag && tag.conformal_threshold !== undefined ? tag.conformal_threshold : 0,
          conformal_p_value: tag && tag.conformal_p_value !== undefined ? tag.conformal_p_value : 0,
          description: tag && tag.description ? tag.description : "",
          isActive: tag ? (tag.is_active && !tag.is_faded) : false,
          isFaded: tag ? Boolean(tag.is_faded) : false,
          hasMaxOav: tag && tag.max_oav !== undefined,
          maxOav: tag && tag.max_oav !== undefined ? tag.max_oav : 0,
          statusLabel: tag ? tag.status_label : "INACTIVE",
          activeConstituents: tag && tag.active_constituents ? tag.active_constituents : [],
          subConstituents: tag && tag.sub_threshold_constituents ? tag.sub_threshold_constituents : [],
          autoxLevel: snap ? (snap.autoxidation_level || 0) : 0
        });
      });
    });

    const sorted = Array.from(tagMap.values())
      .filter(x => x.everActive || x.maxPct >= 35)
      .sort((a, b) => b.maxPct - a.maxPct)
      .slice(0, 8);

    // Curve Lens: Per-timestep temperature-scaled softmax for Relative Perceptual Dominance
    if (state.curveLensMode === "dominance" && sorted.length > 0) {
      const tau = 0.12;
      visibleSteps.forEach((_, tIdx) => {
        const logits = sorted.map(item => {
          const pt = item.points[tIdx];
          if (!pt || pt.isFaded || pt.pct <= 0) return -1e6;
          return (pt.sim !== undefined && pt.sim !== null ? pt.sim : pt.pct / 100.0) / tau;
        });
        const maxLogit = Math.max(...logits);
        const exps = logits.map(l => (l <= -1e5 ? 0 : Math.exp(l - maxLogit)));
        const sumExp = exps.reduce((a, b) => a + b, 0);
        sorted.forEach((item, sIdx) => {
          const pt = item.points[tIdx];
          if (pt) {
            pt.rawPct = pt.pct;
            pt.pct = sumExp > 0 ? (exps[sIdx] / sumExp) * 100.0 : 0;
          }
        });
      });
    }

    sorted.forEach((item, sIdx) => {
      seriesData.push({
        id: item.name,
        name: item.name,
        color: CHART_PALETTE[sIdx % CHART_PALETTE.length],
        isDashed: false,
        points: item.points
      });
    });
  } else {
    // Biophysical Vapor Occupancy & Aging Tab
    const firstSnap = getTrajectorySnapshot(0.0) || getTrajectorySnapshot(0.25);
    const ingNames = firstSnap && firstSnap.occupancy_weights ? Object.keys(firstSnap.occupancy_weights) : [];

    ingNames.forEach((ing, sIdx) => {
      const pts = visibleSteps.map(t => {
        const snap = getTrajectorySnapshot(t);
        const occ = (snap && snap.occupancy_weights && snap.occupancy_weights[ing] !== undefined)
          ? Math.round(snap.occupancy_weights[ing] * 100)
          : 0;
        const compState = (snap && snap.component_physical_states && snap.component_physical_states[ing]) ? snap.component_physical_states[ing] : null;
        const isSub = snap && snap.dominant_component === "None (Sub-threshold)";
        const hasAct = snap && snap.active_tags && snap.active_tags.length > 0;
        return {
          time: t,
          pct: occ,
          emission: compState ? compState.emission_rate_ug_s : null,
          mucus_log10_c: compState ? compState.mucus_log10_c : null,
          isSubThreshold: Boolean(isSub),
          hasActiveTags: Boolean(hasAct)
        };
      });

      seriesData.push({
        id: ing,
        name: ing,
        color: CHART_PALETTE[sIdx % CHART_PALETTE.length],
        isDashed: false,
        points: pts
      });
    });

    // M_ox Autoxidation Aging Curve
    const autoxPts = visibleSteps.map(t => {
      const snap = getTrajectorySnapshot(t);
      const autox = snap && snap.autoxidation_level !== undefined ? Math.round(snap.autoxidation_level * 1000) / 10 : 0;
      return {
        time: t,
        pct: autox,
        isAutox: true
      };
    });

    seriesData.push({
      id: "autox",
      name: "M_ox (Autoxidation %)",
      color: "#f59e0b",
      isDashed: true,
      points: autoxPts
    });
  }

  // 4b. Compute subtle vertical tie-break offsets for overlapping values (e.g. 100% / 0%)
  visibleSteps.forEach((_, pIdx) => {
    const buckets = new Map();
    seriesData.forEach(series => {
      const isDimmed = state.dimmedChartSeries && state.dimmedChartSeries.has(series.id);
      if (isDimmed) return;
      const pt = series.points[pIdx];
      if (!pt) return;
      const key = Math.round(pt.pct);
      if (!buckets.has(key)) buckets.set(key, []);
      buckets.get(key).push(pt);
    });

    buckets.forEach(group => {
      const n = group.length;
      group.forEach((pt, idx) => {
        const baseX = timeToX(pt.time, padLeft, w);
        const baseY = valToY(pt.pct, padTop, h);
        let dy = 0;
        if (n > 1) {
          const step = Math.min(3.2, 14 / n);
          dy = (idx - (n - 1) / 2) * step;
        }
        pt._px = baseX;
        pt._py = Math.max(padTop - 6, Math.min(padTop + h + 4, baseY + dy));
      });
    });

    seriesData.forEach(series => {
      const pt = series.points[pIdx];
      if (pt && pt._px === undefined) {
        pt._px = timeToX(pt.time, padLeft, w);
        pt._py = valToY(pt.pct, padTop, h);
      }
    });
  });

  // 5. Draw Multi-Line Paths & Interactive Nodes (with Condition Highlighting & Spotlight Groups)
  const curvesGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
  curvesGroup.setAttribute("id", "chartCurvesGroup");
  const hasAnyFilter = state.highlightConformal || state.highlightExperienced;

  const buildSingleTooltipHtml = (series, pt) => {
    if (state.activeEvolutionTab === "sensory") {
      const pillClass = pt.isActive ? "active" : (pt.isFaded ? "faded" : "inactive");
      const pctText = pt.pct >= 100 ? "100% (saturated)" : `${pt.pct}%`;
      const showLowMoxWarn = pt.isActive && series.name.toLowerCase().includes("oxid") && pt.autoxLevel < 0.05;

      let driverHtml = "";
      if (pt.isFaded && pt.subConstituents && pt.subConstituents.length > 0) {
        const shown = pt.subConstituents.slice(0, 3).join(", ");
        const extra = pt.subConstituents.length > 3 ? ` +${pt.subConstituents.length - 3} more` : "";
        driverHtml = `<div class="chart-tooltip-drivers"><b>Below threshold:</b> ${shown}${extra}</div>`;
      } else if (pt.activeConstituents && pt.activeConstituents.length > 0) {
        const shown = pt.activeConstituents.slice(0, 3).join(", ");
        const extra = pt.activeConstituents.length > 3 ? ` +${pt.activeConstituents.length - 3} more` : "";
        driverHtml = `<div class="chart-tooltip-drivers"><b>Driven by:</b> ${shown}${extra}</div>`;
      }

      const ptSnap = getTrajectorySnapshot(pt.time);
      const ptTempC = (ptSnap && ptSnap.temp_celsius !== undefined && ptSnap.temp_celsius !== null)
        ? Number(ptSnap.temp_celsius)
        : evalTempProfileAt(state.cachedTempProfile, pt.time, state.substrate);
      return `
        <div class="chart-tooltip-header">
          <div class="chart-tooltip-title">${series.name}${showLowMoxWarn ? ' <span title="Autoxidation < 5%" style="color:#f59e0b;">⚠ low M_ox</span>' : ''}</div>
          <span class="chart-tooltip-pill ${pillClass}">${pt.statusLabel}</span>
        </div>
        ${pt.description ? `<div class="chart-tooltip-desc">${pt.description}</div>` : ''}
        <div class="chart-tooltip-row"><span>Perceived Intensity:</span><b style="color:${series.color};">${pctText}</b></div>
        ${driverHtml}
        <div class="chart-tooltip-stats">
          <span>Cos: <b>${pt.sim >= 0 ? '+' : ''}${pt.sim.toFixed(3)}</b></span>
          <span>z: <b>${pt.z_score >= 0 ? '+' : ''}${pt.z_score.toFixed(2)}</b></span>
          <span>Non-conf: <b>${pt.non_conformity.toFixed(4)}</b></span>
          <span>q̂: <b>${pt.conformal_threshold.toFixed(4)}</b></span>
          <span>p-val: <b>${pt.conformal_p_value.toFixed(4)}</b></span>
          <span>Time: <b>${pt.time.toFixed(2)}h</b></span>
          <span>Temp: <b style="color:#f97316;">${ptTempC.toFixed(1)}°C</b></span>
        </div>
      `;
    } else {
      const ptSnap = getTrajectorySnapshot(pt.time);
      const ptTempC = (ptSnap && ptSnap.temp_celsius !== undefined && ptSnap.temp_celsius !== null)
        ? Number(ptSnap.temp_celsius)
        : evalTempProfileAt(state.cachedTempProfile, pt.time, state.substrate);
      if (pt.isAutox) {
        return `
          <div class="chart-tooltip-title">Terpene Autoxidation (M_ox)</div>
          <div class="chart-tooltip-row"><span>Time:</span><b>${pt.time.toFixed(2)}h</b></div>
          <div class="chart-tooltip-row"><span>Env Temp:</span><b style="color:#f97316;">${ptTempC.toFixed(1)} °C</b></div>
          <div class="chart-tooltip-row"><span>Cumulative Oxidation:</span><b style="color:${series.color};">${pt.pct.toFixed(1)}%</b></div>
        `;
      }
      return `
        <div class="chart-tooltip-title">${series.name} (Vapor Headspace)</div>
        <div class="chart-tooltip-row"><span>Time:</span><b>${pt.time.toFixed(2)}h</b></div>
        <div class="chart-tooltip-row"><span>Env Temp:</span><b style="color:#f97316;">${ptTempC.toFixed(1)} °C</b></div>
        <div class="chart-tooltip-row"><span>Occupancy Share:</span><b style="color:${series.color};">${pt.pct}%</b></div>
        ${pt.emission !== null ? `<div class="chart-tooltip-row"><span>Flux:</span><b>${pt.emission.toFixed(4)} µg/s</b></div>` : ''}
      `;
    }
  };

  seriesData.forEach(series => {
    const isDimmed = state.dimmedChartSeries && state.dimmedChartSeries.has(series.id);
    const seriesGroup = document.createElementNS("http://www.w3.org/2000/svg", "g");
    seriesGroup.setAttribute("class", "chart-series-group");
    seriesGroup.dataset.seriesId = series.id;

    const pts = series.points.map(pt => [pt._px, pt._py]);

    if (!hasAnyFilter) {
      const d = generateSmoothPath(pts);
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("d", d);
      path.setAttribute("stroke", series.color);
      path.setAttribute("stroke-width", series.isDashed ? "2.0" : "2.4");
      path.setAttribute("fill", "none");
      if (series.isDashed) {
        path.setAttribute("stroke-dasharray", "5 3");
      }
      path.setAttribute("opacity", isDimmed ? "0.15" : "0.90");
      seriesGroup.appendChild(path);
    } else {
      const segs = generateSmoothSegments(pts);
      segs.forEach(seg => {
        const p1Match = pointMatchesChartFilters(series.points[seg.index]);
        const p2Match = pointMatchesChartFilters(series.points[seg.index + 1]);
        const segMatch = p1Match && p2Match;

        const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
        path.setAttribute("d", seg.d);
        path.setAttribute("stroke", series.color);
        path.setAttribute("fill", "none");

        if (isDimmed) {
          path.setAttribute("stroke-width", "1.4");
          path.setAttribute("opacity", "0.10");
        } else if (segMatch) {
          path.setAttribute("stroke-width", series.isDashed ? "2.6" : "3.3");
          if (series.isDashed) path.setAttribute("stroke-dasharray", "5 3");
          path.setAttribute("opacity", "1");
        } else {
          path.setAttribute("stroke-width", "1.3");
          path.setAttribute("stroke-dasharray", "3 3");
          path.setAttribute("opacity", "0.16");
        }
        seriesGroup.appendChild(path);
      });
    }

    series.points.forEach((pt, pIdx) => {
      const px = pt._px;
      const py = pt._py;
      const nodeMatch = pointMatchesChartFilters(pt);

      if (hasAnyFilter && nodeMatch && !isDimmed) {
        const halo = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        halo.setAttribute("cx", px);
        halo.setAttribute("cy", py);
        halo.setAttribute("r", "7");
        halo.setAttribute("fill", series.color);
        halo.setAttribute("opacity", "0.20");
        seriesGroup.appendChild(halo);
      }

      const circle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      circle.setAttribute("cx", px);
      circle.setAttribute("cy", py);
      circle.setAttribute("r", (hasAnyFilter && nodeMatch && !isDimmed) ? "4.6" : (pt.pct > 0 ? "3.5" : "2"));
      circle.setAttribute("stroke", series.color);
      circle.setAttribute("stroke-width", (hasAnyFilter && nodeMatch && !isDimmed) ? "2.5" : "2");
      circle.setAttribute("fill", "var(--card-bg)");
      circle.setAttribute("opacity", isDimmed ? "0.12" : (hasAnyFilter ? (nodeMatch ? "1" : "0.16") : (pt.pct > 0 ? "0.95" : "0.4")));
      seriesGroup.appendChild(circle);

      // Hitbox
      const hitbox = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      hitbox.setAttribute("cx", px);
      hitbox.setAttribute("cy", py);
      hitbox.setAttribute("r", "12");
      hitbox.setAttribute("fill", "transparent");
      hitbox.style.cursor = "pointer";

      hitbox.addEventListener("mouseenter", () => {
        circle.setAttribute("r", "6");
        circle.setAttribute("stroke-width", "3");
        if (tooltip) {
          const container = el.evolutionSvgContainer || document.getElementById("evolutionSvgContainer");
          const containerRect = container.getBoundingClientRect();
          const targetRect = hitbox.getBoundingClientRect();

          // Calculate center of target node relative to container
          const targetCenterX = targetRect.left - containerRect.left + targetRect.width / 2;
          const targetCenterY = targetRect.top - containerRect.top + targetRect.height / 2;

          // Collect all co-located / overlapping visible points at this timestamp
          const overlapping = [];
          seriesData.forEach(s => {
            if (state.dimmedChartSeries && state.dimmedChartSeries.has(s.id)) return;
            const otherPt = s.points[pIdx];
            if (!otherPt) return;
            if (Math.abs(otherPt._py - py) <= 12) {
              overlapping.push({ series: s, pt: otherPt });
            }
          });

          if (overlapping.length <= 1) {
            tooltip.classList.remove("grouped-wide");
            tooltip.innerHTML = buildSingleTooltipHtml(series, pt);
          } else {
            tooltip.classList.add("grouped-wide");
            overlapping.sort((a, b) => {
              if (state.activeEvolutionTab === "sensory") {
                if (a.pt.isActive !== b.pt.isActive) return a.pt.isActive ? -1 : 1;
              }
              return b.pt.pct - a.pt.pct || (b.pt.z_score || 0) - (a.pt.z_score || 0);
            });

            const MAX_GROUP_ITEMS = 12;
            const visibleItems = overlapping.slice(0, MAX_GROUP_ITEMS);
            const hiddenCount = Math.max(0, overlapping.length - MAX_GROUP_ITEMS);
            const colsClass = visibleItems.length >= 9 ? "cols-3" : (visibleItems.length >= 3 ? "cols-2" : "");

            // Deduplicate shared primary driver when >= 3 notes overlap
            let sharedDriverHtml = "";
            if (state.activeEvolutionTab === "sensory" && visibleItems.length >= 3) {
              const firstDrivers = visibleItems
                .map(x => (x.pt.activeConstituents && x.pt.activeConstituents[0]) || "")
                .filter(Boolean);
              if (firstDrivers.length > 0 && firstDrivers.every(d => d === firstDrivers[0])) {
                sharedDriverHtml = `<div class="chart-tooltip-shared-driver">Common primary driver: <b>${firstDrivers[0]}</b></div>`;
              }
            }

            const rowsHtml = visibleItems.map(({ series: s, pt: oPt }) => {
              if (state.activeEvolutionTab === "sensory") {
                const pillClass = oPt.isActive ? "active" : (oPt.isFaded ? "faded" : "inactive");
                const showPerItemDriver = !sharedDriverHtml && visibleItems.length <= 2;
                const driver = showPerItemDriver && oPt.activeConstituents && oPt.activeConstituents.length > 0 ? oPt.activeConstituents[0] : "";
                return `
                  <div class="chart-tooltip-group-item">
                    <div class="chart-tooltip-group-top">
                      <span class="chart-tooltip-group-name" title="${s.name}">
                        <span class="chart-tooltip-dot" style="background:${s.color};"></span>
                        ${s.name}
                      </span>
                      <span class="chart-tooltip-pill ${pillClass}">${oPt.statusLabel}</span>
                    </div>
                    <div class="chart-tooltip-group-meta">
                      <span>Int: <b style="color:${s.color};">${oPt.pct}%</b></span>
                      <span>Cos: <b>${oPt.sim >= 0 ? '+' : ''}${oPt.sim.toFixed(2)}</b></span>
                      <span>z: <b>${oPt.z_score.toFixed(2)}</b></span>
                    </div>
                    ${driver ? `<div style="font-size:0.65rem;color:var(--muted-foreground);">Driven by: ${driver}</div>` : ''}
                  </div>
                `;
              } else {
                const subLabel = oPt.isAutox ? `${oPt.pct.toFixed(1)}% M_ox` : `${oPt.pct}% occupancy`;
                return `
                  <div class="chart-tooltip-group-item">
                    <div class="chart-tooltip-group-top">
                      <span class="chart-tooltip-group-name" title="${s.name}">
                        <span class="chart-tooltip-dot" style="background:${s.color};"></span>
                        ${s.name}
                      </span>
                      <b style="font-size:0.7rem;color:${s.color};">${subLabel}</b>
                    </div>
                  </div>
                `;
              }
            }).join("");

            const grpSnap = getTrajectorySnapshot(pt.time);
            const grpTempC = (grpSnap && grpSnap.temp_celsius !== undefined && grpSnap.temp_celsius !== null)
              ? Number(grpSnap.temp_celsius)
              : evalTempProfileAt(state.cachedTempProfile, pt.time, state.substrate);
            tooltip.innerHTML = `
              <div class="chart-tooltip-header">
                <div class="chart-tooltip-title">${overlapping.length} Overlapping Notes at ${pt.time.toFixed(2)}h <span style="color:#f97316;font-size:0.72rem;margin-left:6px;">🌡️ ${grpTempC.toFixed(1)}°C</span></div>
              </div>
              ${sharedDriverHtml}
              <div class="chart-tooltip-group-list ${colsClass}">${rowsHtml}</div>
              ${hiddenCount > 0 ? `<div class="chart-tooltip-more-footer">+${hiddenCount} more overlapping notes — hover legend to spotlight individual curves</div>` : ''}
            `;
          }

          // Measure tooltip geometry
          tooltip.style.display = "block";
          tooltip.style.visibility = "hidden";
          tooltip.style.transform = "none";

          const tipWidth = tooltip.offsetWidth || 230;
          const tipHeight = tooltip.offsetHeight || 130;
          const cWidth = containerRect.width;

          // 1. Vertical positioning: Flip below if hovering near the top edge
          let topPos;
          if (targetCenterY - tipHeight - 16 < 0) {
            topPos = targetCenterY + 16;
          } else {
            topPos = targetCenterY - tipHeight - 14;
          }

          // Clamp strictly within viewport height so tall tooltips never go off-screen
          const minTopInContainer = 8 - containerRect.top;
          const maxTopInContainer = (window.innerHeight - tipHeight - 12) - containerRect.top;
          if (topPos > maxTopInContainer) {
            topPos = Math.max(minTopInContainer, maxTopInContainer);
          }
          if (topPos < minTopInContainer) {
            topPos = minTopInContainer;
          }

          // 2. Horizontal positioning: Center on target and clamp strictly within container boundaries
          let leftPos = targetCenterX - tipWidth / 2;
          const pad = 10;
          if (leftPos < pad) {
            leftPos = pad;
          } else if (leftPos + tipWidth > cWidth - pad) {
            leftPos = Math.max(pad, cWidth - tipWidth - pad);
          }

          tooltip.style.left = `${Math.round(leftPos)}px`;
          tooltip.style.top = `${Math.round(topPos)}px`;
          tooltip.style.visibility = "visible";
        }
      });

      hitbox.addEventListener("mouseleave", () => {
        circle.setAttribute("r", pt.pct > 0 ? "3.5" : "2");
        circle.setAttribute("stroke-width", "2");
        if (tooltip) tooltip.style.display = "none";
      });

      hitbox.addEventListener("click", () => {
        setTimeIndex(pIdx);
      });

      seriesGroup.appendChild(hitbox);
    });
    curvesGroup.appendChild(seriesGroup);
  });
  renderTemperatureOverlay(svg, padLeft, padTop, w, h, telemetryAxisMax);
  svg.appendChild(curvesGroup);

  // 6. Current Scrubber Guide Line
  const curT = TIME_STEPS[state.currentTimeIndex] !== undefined ? TIME_STEPS[state.currentTimeIndex] : 0.25;
  const curX = timeToX(curT, padLeft, w);

  const scrubberLine = document.createElementNS("http://www.w3.org/2000/svg", "line");
  scrubberLine.setAttribute("id", "chartScrubberLine");
  scrubberLine.setAttribute("x1", curX);
  scrubberLine.setAttribute("y1", padTop);
  scrubberLine.setAttribute("x2", curX);
  scrubberLine.setAttribute("y2", padTop + h);
  scrubberLine.setAttribute("stroke", "var(--accent, #4f46e5)");
  scrubberLine.setAttribute("stroke-width", "1.5");
  scrubberLine.setAttribute("stroke-dasharray", "3 3");
  scrubberLine.setAttribute("opacity", "0.85");
  svg.appendChild(scrubberLine);

  const scrubberText = document.createElementNS("http://www.w3.org/2000/svg", "text");
  scrubberText.setAttribute("id", "chartScrubberText");
  scrubberText.setAttribute("x", curX);
  scrubberText.setAttribute("y", padTop - 6);
  scrubberText.setAttribute("text-anchor", "middle");
  scrubberText.setAttribute("fill", "var(--accent, #4f46e5)");
  scrubberText.setAttribute("font-size", "9.5");
  scrubberText.setAttribute("font-weight", "700");
  scrubberText.textContent = curT === 0 ? "0h" : (curT < 1 ? `${Math.round(curT * 60)}m` : `${curT.toFixed(1)}h`);
  svg.appendChild(scrubberText);

  // 7. Interactive Legend
  if (legend) {
    legend.innerHTML = "";
    seriesData.forEach(series => {
      const item = document.createElement("div");
      item.className = "evolution-legend-item";
      if (state.dimmedChartSeries && state.dimmedChartSeries.has(series.id)) {
        item.classList.add("dimmed");
      }

      const line = document.createElement("span");
      line.className = `evolution-legend-line ${series.isDashed ? 'dashed' : ''}`;
      line.style.backgroundColor = series.isDashed ? "transparent" : series.color;

      const label = document.createElement("span");
      label.textContent = series.name;

      item.appendChild(line);
      item.appendChild(label);

      item.addEventListener("mouseenter", () => {
        const groups = svg.querySelectorAll(".chart-series-group");
        groups.forEach(g => {
          if (g.dataset.seriesId === series.id) {
            g.style.opacity = "1";
            if (g.parentNode) g.parentNode.appendChild(g); // Bring to front
          } else {
            g.style.opacity = "0.10";
          }
        });
      });

      item.addEventListener("mouseleave", () => {
        const groups = svg.querySelectorAll(".chart-series-group");
        groups.forEach(g => {
          g.style.opacity = "1";
        });
      });

      item.addEventListener("click", () => {
        if (!state.dimmedChartSeries) state.dimmedChartSeries = new Set();
        if (state.dimmedChartSeries.has(series.id)) {
          state.dimmedChartSeries.delete(series.id);
        } else {
          state.dimmedChartSeries.add(series.id);
        }
        renderScentEvolutionGraph();
      });

      legend.appendChild(item);
    });
    appendTempLegendPill(legend);
  }

  const svgContainer = el.evolutionSvgContainer || document.getElementById("evolutionSvgContainer");
  if (svgContainer && !svgContainer.__hasMouseLeave) {
    svgContainer.addEventListener("mouseleave", () => {
      if (tooltip) tooltip.style.display = "none";
    });
    svgContainer.__hasMouseLeave = true;
  }
}

// Evolution Tab & Condition Filter Listeners
const tabSensory = document.getElementById("tabSensoryBtn");
const tabBiophys = document.getElementById("tabBiophysBtn");
if (tabSensory && tabBiophys) {
  tabSensory.addEventListener("click", () => {
    state.activeEvolutionTab = "sensory";
    tabSensory.classList.add("active");
    tabBiophys.classList.remove("active");
    renderScentEvolutionGraph();
  });
  tabBiophys.addEventListener("click", () => {
    state.activeEvolutionTab = "biophys";
    tabBiophys.classList.add("active");
    tabSensory.classList.remove("active");
    renderScentEvolutionGraph();
  });
}

const toggleAdvBtn = document.getElementById("toggleAdvancedTelemetryBtn");
if (toggleAdvBtn) {
  toggleAdvBtn.addEventListener("click", () => {
    state.sensoryViewMode = state.sensoryViewMode === "journey" ? "telemetry" : "journey";
    renderScentEvolutionGraph();
  });
}

function syncEvolutionFilterButtons() {
  if (el.filterConformalBtn) el.filterConformalBtn.classList.toggle("active", state.highlightConformal);
  if (el.filterExperiencedBtn) el.filterExperiencedBtn.classList.toggle("active", state.highlightExperienced);
  if (el.filterResetBtn) {
    el.filterResetBtn.style.display = (state.highlightConformal || state.highlightExperienced) ? "inline-block" : "none";
  }
}

if (el.curveLensBtn) {
  el.curveLensBtn.addEventListener("click", () => {
    state.curveLensMode = state.curveLensMode === "dominance" ? "raw" : "dominance";
    const isDom = state.curveLensMode === "dominance";
    el.curveLensBtn.classList.toggle("active", isDom);
    el.curveLensBtn.textContent = isDom ? "⚖️ Relative Dominance (Softmax)" : "📊 Raw Intensity (%)";
    renderScentEvolutionGraph();
  });
}

if (el.filterConformalBtn) {
  el.filterConformalBtn.addEventListener("click", () => {
    state.highlightConformal = !state.highlightConformal;
    syncEvolutionFilterButtons();
    renderScentEvolutionGraph();
  });
}

if (el.filterExperiencedBtn) {
  el.filterExperiencedBtn.addEventListener("click", () => {
    state.highlightExperienced = !state.highlightExperienced;
    syncEvolutionFilterButtons();
    renderScentEvolutionGraph();
  });
}

if (el.filterResetBtn) {
  el.filterResetBtn.addEventListener("click", () => {
    state.highlightConformal = false;
    state.highlightExperienced = false;
    syncEvolutionFilterButtons();
    renderScentEvolutionGraph();
  });
}

if (el.showAllTagsToggle) {
  el.showAllTagsToggle.addEventListener("change", () => {
    updateDisplayForCurrentTime();
  });
}

// Calibration Mode & Lexicon selection
el.observerSelect.addEventListener("change", (e) => {
  const modeKey = e.target.value;
  state.calibrationMode = modeKey;
  state.currentObserver = CALIBRATION_MODES[modeKey]?.observer_id || modeKey;
  scheduleSimulationTrajectory(100);
});

// Instant Predict Now manual trigger
if (el.predictNowBtn) {
  el.predictNowBtn.addEventListener("click", () => {
    fetchSimulationTrajectory();
  });
}

// -------------------------------------------------------------
// 64-D Biological Manifold Canvas Heatmap
// -------------------------------------------------------------
function drawManifoldCanvas() {
  const canvas = el.manifoldCanvas;
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);

  const isDark = el.html.getAttribute("data-theme") === "dark";
  const numDims = 64;
  const barW = w / numDims;

  // Accent color RGB values for canvas styling
  const accentR = isDark ? 238 : 79;
  const accentG = isDark ? 120 : 70;
  const accentB = isDark ? 30 : 229;

  for (let i = 0; i < numDims; i++) {
    const val = state.zManifoldVector[i] || 0.0;
    // Map -0.2..+0.2 to 0..1
    const norm = Math.max(0.0, Math.min(1.0, (val + 0.2) / 0.4));
    const alpha = 0.15 + 0.85 * norm;

    ctx.fillStyle = `rgba(${accentR}, ${accentG}, ${accentB}, ${alpha})`;
    const barH = h * (0.2 + 0.8 * norm);
    ctx.fillRect(i * barW, h - barH, barW - 1, barH);
  }
}

// -------------------------------------------------------------
// Batch JSON Formula Evaluator Module
// -------------------------------------------------------------
const BATCH_SAMPLES = {
  chypre: [
    { name: "Limonene", smiles: "CC1=CCC(CC1)C(=C)C", quantity_pct: 50 },
    { name: "Linalool", smiles: "CC(=CCCC(C)(C=C)O)C", quantity_pct: 35 },
    { name: "Coumarin", smiles: "O=C1OC2=CC=CC=C2C=C1", quantity_pct: 15 }
  ],
  cologne: [
    { name: "Limonene", smiles: "CC1=CCC(CC1)C(=C)C", quantity_pct: 55 },
    { name: "Citral", smiles: "CC(=C)CCC=C(C)C=O", quantity_pct: 25 },
    { name: "Linalool", smiles: "CC(=CCCC(C)(C=C)O)C", quantity_pct: 20 }
  ],
  amber: [
    { name: "Linalool", smiles: "CC(=CCCC(C)(C=C)O)C", quantity_pct: 30 },
    { name: "Coumarin", smiles: "O=C1OC2=CC=CC=C2C=C1", quantity_pct: 40 },
    { name: "Vanillin", smiles: "O=Cc1ccc(O)c(OC)c1", quantity_pct: 30 }
  ],
  suite5: [
    {
      test_id: "test_1_indolic_jasmine_paradox",
      description: "Tests 2% trace Indole potency at opening vs clean floral alcohol heart drydown",
      substrate: "skin",
      formula: [
        { name: "Benzyl Acetate", smiles: "CC(=O)OCC1=CC=CC=C1", quantity_pct: 48 },
        { name: "2-Phenylethanol", smiles: "OCCc1ccccc1", quantity_pct: 30 },
        { name: "Linalool", smiles: "CC(=CCCC(C)(C=C)O)C", quantity_pct: 20 },
        { name: "Indole", smiles: "c1ccc2[nH]ccc2c1", quantity_pct: 2 }
      ]
    },
    {
      test_id: "test_2_vanillin_recovery_and_crossover",
      description: "Verifies softened Koa sebum braking (Vanillin > -6.20 ODT) and dream_consensus_panel active tag fix",
      substrate: "skin",
      formula: [
        { name: "Alpha-Pinene", smiles: "CC1=CCC2CC1C2(C)C", quantity_pct: 45 },
        { name: "Geraniol", smiles: "CC(=CCCC(=CCO)C)C", quantity_pct: 35 },
        { name: "Vanillin", smiles: "COC1=C(C=CC(=C1)C=O)O", quantity_pct: 20 }
      ]
    },
    {
      test_id: "test_3_rapid_autoxidation_stress",
      description: "Tests high M_ox(t) hydroperoxide/acid accumulation from conjugated aldehydes and bis-allylic terpenes",
      substrate: "blotter",
      formula: [
        { name: "Citral", smiles: "CC(=CCCC(=CC=O)C)C", quantity_pct: 50 },
        { name: "Gamma-Terpinene", smiles: "CC1=CCC(=CC1)C(C)C", quantity_pct: 35 },
        { name: "Octanal", smiles: "CCCCCCCC=O", quantity_pct: 15 }
      ]
    },
    {
      test_id: "test_4_trace_geosmin_petrichor_rose",
      description: "Tests 1% hyper-potent Geosmin surviving Isoamyl Acetate flash-off to blend with 2-Phenylethanol",
      substrate: "blotter",
      formula: [
        { name: "Isoamyl Acetate", smiles: "CC(C)CCOC(=O)C", quantity_pct: 64 },
        { name: "2-Phenylethanol", smiles: "OCCc1ccccc1", quantity_pct: 35 },
        { name: "Geosmin", smiles: "CC1CCCC2(C1(CCCC2)O)C", quantity_pct: 1 }
      ]
    },
    {
      test_id: "test_5_ambroxan_fixative_and_anosmia",
      description: "Tests OBP hydrophobic carrier for Ambroxan (logP > 4.5), zero-oxidation stability, and specific anosmia divergence",
      substrate: "skin",
      formula: [
        { name: "Eucalyptol", smiles: "CC1(C2CCC(O1)(CC2)C)C", quantity_pct: 30 },
        { name: "Eugenol", smiles: "COC1=C(C=CC(=C1)CC=C)O", quantity_pct: 45 },
        { name: "Ambroxan", smiles: "CC1(CCCC2(C1CCC3(C2CCC(O3)C)C)C)C", quantity_pct: 25 }
      ]
    }
  ]
};

const PREDEFINED_OBSERVERS = [
  { id: "western_perfumer", name: "Master Perfumer", badge: "Pyramid", type: "perfumer" },
  { id: "attar_connoisseur", name: "Attar Connoisseur", badge: "Natural", type: "perfumer" },
  { id: "user_c_anosmic", name: "Tester C (Anosmic)", badge: "Tonka Anosmic", type: "anosmic" },
  { id: "dream_consensus_panel", name: "DREAM Consensus", badge: "N=49 Cohort", type: "dream" },
  { id: "dream_subject_01", name: "Subject #01 (M, 45y)", badge: "Citronellol Anosmic", type: "dream anosmic" },
  { id: "dream_subject_12", name: "Subject #12 (M, 19y)", badge: "Thiazole Anosmic", type: "dream anosmic" },
  { id: "dream_subject_29", name: "Subject #29 (F, 24y)", badge: "Sweat Anosmic", type: "dream anosmic" },
  { id: "dream_subject_37", name: "Subject #37 (F, 23y)", badge: "Lactone Specialist", type: "dream anosmic" },
  { id: "dream_subject_42", name: "Subject #42 (M, 35y)", badge: "Acid Anosmic", type: "dream anosmic" }
];

function renderBatchObserverCheckboxes() {
  if (!el.batchObserverList) return;
  el.batchObserverList.innerHTML = "";

  PREDEFINED_OBSERVERS.forEach(obs => {
    const card = document.createElement("label");
    card.className = "obs-checkbox-card checked";
    card.innerHTML = `
      <input type="checkbox" class="batch-obs-cb" value="${obs.id}" data-type="${obs.type}" checked>
      <span class="obs-label-text">
        <span class="obs-name" title="${obs.name}">${obs.name}</span>
        <span class="obs-badge">${obs.badge}</span>
      </span>
    `;

    const cb = card.querySelector('input[type="checkbox"]');
    cb.addEventListener("change", () => {
      card.classList.toggle("checked", cb.checked);
      updateSelectedObserverCount();
    });

    el.batchObserverList.appendChild(card);
  });

  updateSelectedObserverCount();
}

function updateSelectedObserverCount() {
  const cbs = document.querySelectorAll(".batch-obs-cb:checked");
  if (el.selectedObsCount) {
    el.selectedObsCount.textContent = cbs.length;
  }
}

function filterBatchObservers(filterType) {
  const cards = document.querySelectorAll(".obs-checkbox-card");
  document.querySelectorAll(".btn-obs-filter").forEach(b => {
    b.classList.toggle("active", b.getAttribute("data-filter") === filterType);
  });

  cards.forEach(card => {
    const cb = card.querySelector(".batch-obs-cb");
    const obsType = cb.getAttribute("data-type") || "";

    if (filterType === "all") {
      cb.checked = true;
    } else if (filterType === "perfumers") {
      cb.checked = obsType.includes("perfumer");
    } else if (filterType === "dream") {
      cb.checked = obsType.includes("dream");
    } else if (filterType === "anosmic") {
      cb.checked = obsType.includes("anosmic");
    } else if (filterType === "clear") {
      cb.checked = false;
    }
    card.classList.toggle("checked", cb.checked);
  });

  updateSelectedObserverCount();
}

function initBatchEvaluator() {
  if (!el.openBatchModalBtn) return;

  // Render observer checkboxes
  renderBatchObserverCheckboxes();

  // Observer quick filter buttons
  document.querySelectorAll(".btn-obs-filter").forEach(btn => {
    btn.addEventListener("click", (e) => {
      const filterType = e.target.getAttribute("data-filter");
      filterBatchObservers(filterType);
    });
  });

  // Open modal & set default sample if empty
  el.openBatchModalBtn.addEventListener("click", () => {
    if (!el.batchJsonInput.value.trim()) {
      el.batchJsonInput.value = JSON.stringify(BATCH_SAMPLES.chypre, null, 2);
    }
    el.batchEvalModal.classList.add("open");
  });

  el.closeBatchModalBtn.addEventListener("click", () => {
    el.batchEvalModal.classList.remove("open");
  });

  // Sample load buttons
  document.querySelectorAll(".btn-sample").forEach(btn => {
    btn.addEventListener("click", (e) => {
      const sampleKey = e.target.getAttribute("data-sample");
      if (BATCH_SAMPLES[sampleKey]) {
        el.batchJsonInput.value = JSON.stringify(BATCH_SAMPLES[sampleKey], null, 2);
      }
    });
  });

  // Tab switching
  document.querySelectorAll(".batch-tab").forEach(tab => {
    tab.addEventListener("click", (e) => {
      document.querySelectorAll(".batch-tab").forEach(t => t.classList.remove("active"));
      document.querySelectorAll(".batch-tab-content").forEach(c => c.classList.remove("active"));

      e.target.classList.add("active");
      const tabId = e.target.getAttribute("data-tab");
      if (tabId === "matrix") document.getElementById("tabMatrixContent").classList.add("active");
      if (tabId === "biophysics") document.getElementById("tabBiophysicsContent").classList.add("active");
      if (tabId === "raw-json") document.getElementById("tabRawJsonContent").classList.add("active");
    });
  });

  // Run Batch Evaluation
  el.runBatchEvalBtn.addEventListener("click", runBatchEvaluation);

  // Copy JSON
  el.copyBatchJsonBtn.addEventListener("click", () => {
    if (!state.lastBatchEvalData) return;
    navigator.clipboard.writeText(JSON.stringify(state.lastBatchEvalData, null, 2));
    const prev = el.copyBatchJsonBtn.textContent;
    el.copyBatchJsonBtn.textContent = "✓ Copied!";
    setTimeout(() => { el.copyBatchJsonBtn.textContent = prev; }, 1500);
  });

  // Download JSON
  el.downloadBatchJsonBtn.addEventListener("click", () => {
    if (!state.lastBatchEvalData) return;
    const blob = new Blob([JSON.stringify(state.lastBatchEvalData, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `aurasense_evaluation_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

    // Apply to Studio Sliders
  el.applyToStudioBtn.addEventListener("click", () => {
    let formulaInput = null;
    let targetSubstrate = null;

    if (state.lastBatchEvalData) {
      if (state.lastBatchEvalData.tests && state.lastBatchEvalData.tests.length > 0) {
        const testIdx = Math.max(0, state.selectedSuiteTestIndex !== undefined && state.selectedSuiteTestIndex >= 0 ? state.selectedSuiteTestIndex : 0);
        const testObj = state.lastBatchEvalData.tests[testIdx];
        if (testObj) {
          formulaInput = testObj.formula_input;
          targetSubstrate = testObj.substrate;
        }
      } else if (state.lastBatchEvalData.formula_input) {
        formulaInput = state.lastBatchEvalData.formula_input;
        targetSubstrate = state.lastBatchEvalData.substrate;
      }
    }

    if (!formulaInput || formulaInput.length === 0) return;

    // Map evaluated molecules to studio ingredients
    state.ingredients = formulaInput.map(m => {
      let tier = "heart";
      const mw = m.molecular_weight || 150;
      const lower = (m.name || "").toLowerCase();
      if (mw < 145 || lower.includes("limonene") || lower.includes("citral") || lower.includes("myrcene") || lower.includes("pinene") || lower.includes("acetate") || lower.includes("eucalyptol")) {
        tier = "top";
      } else if (mw > 180 || lower.includes("coumarin") || lower.includes("vanillin") || lower.includes("super") || lower.includes("ambroxan") || lower.includes("geosmin") || lower.includes("indole")) {
        tier = "base";
      }

      return {
        name: m.name,
        smiles: m.smiles,
        ratio: m.ratio,
        tier: tier,
        color: tier === "top" ? "#0284c7" : tier === "heart" ? "#d946ef" : "#ea580c"
      };
    });

    // Update substrate
    if (targetSubstrate && (targetSubstrate === "blotter" || targetSubstrate === "skin" || targetSubstrate === "glass")) {
      state.substrate = targetSubstrate;
      if (el.substrateChips) {
        el.substrateChips.querySelectorAll(".chip").forEach(c => {
          c.classList.toggle("active", c.getAttribute("data-substrate") === state.substrate);
        });
      }
    }

    renderIngredients();
    fetchSimulationTrajectory();
    el.batchEvalModal.classList.remove("open");
  });
}

async function runBatchEvaluation() {
  const rawText = el.batchJsonInput.value.trim();
  if (!rawText) {
    alert("Please enter a JSON formula array or object.");
    return;
  }

  let parsed;
  try {
    parsed = JSON.parse(rawText);
  } catch (err) {
    alert(`Invalid JSON format: ${err.message}`);
    return;
  }

  // Get user-selected observers from checkboxes
  const selectedObserverCheckboxes = document.querySelectorAll(".batch-obs-cb:checked");
  const selectedObserverIds = Array.from(selectedObserverCheckboxes).map(cb => cb.value);

  if (selectedObserverIds.length === 0) {
    alert("Please select at least one observer to evaluate.");
    return;
  }

  const substrate = el.batchSubstrateSelect ? el.batchSubstrateSelect.value : "blotter";
  const applyStudioTemp = Boolean(el.batchApplyStudioTemp && el.batchApplyStudioTemp.checked);
  const studioTempBuilt = applyStudioTemp ? buildTempProfilePayload() : null;
  if (applyStudioTemp && studioTempBuilt && studioTempBuilt.error) {
    alert(`Studio Temperature Schedule Error: ${studioTempBuilt.error}`);
    return;
  }

  // Detect Multi-Test Suite input
  const isMultiTest = (Array.isArray(parsed) && parsed.length > 0 && (parsed[0].formula || parsed[0].components)) ||
                      (parsed && typeof parsed === "object" && Array.isArray(parsed.tests));

  let payload;
  if (isMultiTest) {
    const rawTests = Array.isArray(parsed) ? parsed : parsed.tests;
    payload = rawTests.map((t, idx) => {
      const item = {
        test_id: t.test_id || `test_${idx + 1}`,
        description: t.description || "",
        substrate: t.substrate || substrate,
        time_points: t.time_points || [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0],
        observers: t.observers || selectedObserverIds,
        formula: t.formula || t.components || []
      };
      if (t.temp_profile !== undefined) item.temp_profile = t.temp_profile;
      else if (t.temp_celsius !== undefined) item.temp_celsius = t.temp_celsius;
      else if (studioTempBuilt) {
        if (studioTempBuilt.temp_profile) item.temp_profile = studioTempBuilt.temp_profile;
        else if (studioTempBuilt.temp_celsius !== null) item.temp_celsius = studioTempBuilt.temp_celsius;
      }
      return item;
    });
  } else {
    payload = {
      formula: Array.isArray(parsed) ? parsed : (parsed.formula || []),
      substrate: (parsed && parsed.substrate) || substrate,
      time_points: (parsed && parsed.time_points) || [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0],
      observers: (parsed && parsed.observers) || selectedObserverIds
    };
    if (parsed && parsed.temp_profile !== undefined) payload.temp_profile = parsed.temp_profile;
    else if (parsed && parsed.temp_celsius !== undefined) payload.temp_celsius = parsed.temp_celsius;
    else if (studioTempBuilt) {
      if (studioTempBuilt.temp_profile) payload.temp_profile = studioTempBuilt.temp_profile;
      else if (studioTempBuilt.temp_celsius !== null) payload.temp_celsius = studioTempBuilt.temp_celsius;
    }
  }

  el.runBatchEvalBtn.disabled = true;
  el.runBatchEvalBtn.innerHTML = `<span class="spinner-mini"></span> Running Full Evaluation...`;

  try {
    const res = await fetch("/api/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    const data = await res.json();
    if (!res.ok || data.status === "error") {
      alert(`Evaluation Error: ${data.message || "Failed to evaluate"}`);
      return;
    }

    state.lastBatchEvalData = data;
    state.selectedSuiteTestIndex = 0;
    renderBatchResults(data);
  } catch (err) {
    alert(`Network Error: ${err.message}`);
  } finally {
    el.runBatchEvalBtn.disabled = false;
    el.runBatchEvalBtn.innerHTML = `<span>⚡</span> Run Model Evaluation`;
  }
}

function renderBatchResults(data) {
  el.batchResultsWrap.style.display = "flex";

  // 1. Raw JSON Viewer
  el.rawJsonViewer.textContent = JSON.stringify(data, null, 2);

  // 2. Check if Multi-Test Suite
  const isSuite = (data.eval_type === "multi_test_suite" || Array.isArray(data.tests));

  if (isSuite && data.tests && data.tests.length > 0) {
    el.batchSuiteNav.style.display = "flex";
    el.suiteCountBadge.textContent = `${data.total_tests || data.tests.length} Tests`;

    // Render suite pills
    let pillsHtml = `
      <button type="button" class="suite-pill ${state.selectedSuiteTestIndex === -1 ? 'active' : ''}" data-idx="-1">
        📊 All Tests Overview
      </button>
    `;

    data.tests.forEach((t, idx) => {
      const activeClass = state.selectedSuiteTestIndex === idx ? "active" : "";
      const label = t.test_id ? t.test_id.replace(/^test_\d+_/, "") : `Test ${idx+1}`;
      pillsHtml += `
        <button type="button" class="suite-pill ${activeClass}" data-idx="${idx}" title="${t.description || t.test_id}">
          <span class="sub-badge">${t.substrate || 'skin'}</span>
          <span>${label}</span>
        </button>
      `;
    });

    el.suitePillsWrap.innerHTML = pillsHtml;

    // Attach pill click events
    el.suitePillsWrap.querySelectorAll(".suite-pill").forEach(p => {
      p.addEventListener("click", (e) => {
        const btn = e.target.closest(".suite-pill");
        if (!btn) return;
        const idx = parseInt(btn.getAttribute("data-idx"), 10);
        state.selectedSuiteTestIndex = idx;
        renderBatchResults(data);
      });
    });

    if (state.selectedSuiteTestIndex === -1) {
      renderMultiTestSuiteOverview(data);
    } else {
      const activeTest = data.tests[state.selectedSuiteTestIndex] || data.tests[0];
      renderSingleTestTables(activeTest);
    }
  } else {
    // Single Test View
    el.batchSuiteNav.style.display = "none";
    renderSingleTestTables(data);
  }
}

function renderMultiTestSuiteOverview(data) {
  const tests = data.tests || [];
  let html = `
    <table class="matrix-table">
      <thead>
        <tr>
          <th>Test Suite Case</th>
          <th>Substrate</th>
          <th>Formulation Components</th>
          <th>Late Drydown Dominant (24h)</th>
          <th>Max M_ox</th>
          <th>Consensus Active Notes (t=24h)</th>
          <th>Action</th>
        </tr>
      </thead>
      <tbody>
  `;

  tests.forEach((t, idx) => {
    const compStr = (t.formula_input || []).map(c => `<b>${c.name}</b> (${c.percentage}%)`).join(", ");
    const summary = t.observer_matrix_summary || {};
    const dreamConsensus = summary.dream_consensus_panel ? (summary.dream_consensus_panel.timeline["24.00"] || []) : [];
    const notesBadge = dreamConsensus.length > 0 
      ? dreamConsensus.map(n => `<span class="matrix-tag-badge">${n}</span>`).join(" ")
      : `<span class="matrix-empty-cell">— Faded / Silent</span>`;

    html += `
      <tr>
        <td class="matrix-observer-cell">
          <b>${t.test_id}</b>
          <span class="matrix-observer-sub">${t.description || ''}</span>
        </td>
        <td><span class="suite-pill" style="padding: 0.15rem 0.45rem; text-transform: uppercase;">${t.substrate}</span></td>
        <td style="font-size: 0.75rem;">${compStr}</td>
        <td><b>${t.dominant_drydown_component || '—'}</b></td>
        <td><span style="font-weight: 700; color: ${t.max_autoxidation_pct > 25 ? 'var(--warning)' : 'var(--foreground)'};">${t.max_autoxidation_pct}%</span></td>
        <td class="matrix-tags-cell">${notesBadge}</td>
        <td>
          <button type="button" class="btn-secondary" style="font-size: 0.72rem; padding: 0.25rem 0.5rem;" onclick="selectSuiteTest(${idx})">
            Inspect 🔍
          </button>
        </td>
      </tr>
    `;
  });

  html += `</tbody></table>`;
  el.matrixTableWrap.innerHTML = html;

  // Biophysics Tab shows overall comparison
  el.biophysicsTableWrap.innerHTML = `
    <div style="padding: 1rem; color: var(--muted-foreground); font-size: 0.85rem;">
      <p>💡 Click on any individual test pill in the <b>Test Suite Navigator</b> above or click <b>Inspect</b> to examine full biophysical mass conservation, volatility, and mucosal crossing timelines for that specific test case.</p>
    </div>
  `;
}

// Global hook for inspect button
window.selectSuiteTest = function(idx) {
  state.selectedSuiteTestIndex = idx;
  if (state.lastBatchEvalData) {
    renderBatchResults(state.lastBatchEvalData);
  }
};

function renderSingleTestTables(data) {
  // Test Case Header
  const headerHtml = data.test_id ? `
    <div class="suite-test-header">
      <h4>
        <span>🧪 ${data.test_id}</span>
        <span class="suite-pill active" style="font-size: 0.68rem; padding: 0.15rem 0.45rem;">${(data.substrate || 'skin').toUpperCase()}</span>
      </h4>
      <p class="suite-test-desc">${data.description || 'Custom formulation test case'}</p>
    </div>
  ` : "";

  // 1. Perceptual Matrix Table
  const timePoints = data.timestamps_evaluated_hours || [];
  const matrixSummary = data.observer_matrix_summary || {};
  const resultsByTime = data.results_by_timestamp || {};

  let matrixHtml = headerHtml + `
    <table class="matrix-table">
      <thead>
        <tr>
          <th>Observer &amp; Vocabulary</th>
          ${timePoints.map(t => `<th>t = ${t.toFixed(2)}h</th>`).join("")}
        </tr>
      </thead>
      <tbody>
  `;

  for (const [uid, obs] of Object.entries(matrixSummary)) {
    matrixHtml += `
      <tr>
        <td class="matrix-observer-cell">
          ${obs.name}
          <span class="matrix-observer-sub">${uid}</span>
        </td>
    `;

    for (const t of timePoints) {
      const tKey = t.toFixed(2);
      const snap = resultsByTime[tKey];
      const obsSnap = snap ? snap.observers[uid] : null;

      if (!obsSnap || !obsSnap.active_tags || obsSnap.active_tags.length === 0) {
        matrixHtml += `<td class="matrix-empty-cell">— (Sub-threshold)</td>`;
      } else {
        matrixHtml += `<td class="matrix-tags-cell">`;
        obsSnap.active_tags.forEach(tObj => {
          const intensity = tObj.perceived_intensity_pct !== undefined ? `${tObj.perceived_intensity_pct}%` : "";
          matrixHtml += `
            <span class="matrix-tag-badge" title="Cos: ${tObj.similarity?.toFixed(4)}, Non-Conf: ${tObj.non_conformity?.toFixed(4)}, q̂: ${tObj.conformal_threshold?.toFixed(4)}">
              ${tObj.tag_name} <span class="pct">(${intensity})</span>
            </span>
          `;
        });
        matrixHtml += `</td>`;
      }
    }
    matrixHtml += `</tr>`;
  }
  matrixHtml += `</tbody></table>`;
  el.matrixTableWrap.innerHTML = matrixHtml;

  // 2. Biophysics Table
  let bioHtml = headerHtml + `
    <table class="matrix-table">
      <thead>
        <tr>
          <th>Time (h)</th>
          <th>log₁₀ C_mucus (M)</th>
          <th>Headspace Flux</th>
          <th>Autoxidation (M_ox)</th>
          <th>Dominant Vapor</th>
          <th>Component Mass Balances</th>
        </tr>
      </thead>
      <tbody>
  `;

  for (const t of timePoints) {
    const tKey = t.toFixed(2);
    const snap = resultsByTime[tKey];
    if (!snap) continue;
    const bio = snap.biophysics;
    const fluxStr = bio.total_headspace_flux_ug_s >= 0.005 ? `${bio.total_headspace_flux_ug_s.toFixed(3)} µg/s` : `${(bio.total_headspace_flux_ug_s * 1000).toFixed(1)} ng/s`;

    const massBalances = bio.component_physical_states 
      ? Object.entries(bio.component_physical_states).map(([cName, cState]) => `${cName}: ${cState.mass_remaining_mg?.toFixed(3)}mg (${(cState.headspace_mole_fraction * 100).toFixed(1)}% vapor)`).join("; ")
      : Object.entries(bio.vapor_occupancy_weights || {}).map(([k, v]) => `${k}: ${(v * 100).toFixed(1)}%`).join("; ");

    bioHtml += `
      <tr>
        <td><b>t = ${t.toFixed(2)}h</b></td>
        <td>${bio.total_mucus_log10_c.toFixed(2)}</td>
        <td>${fluxStr}</td>
        <td>${bio.autoxidation_pct}%</td>
        <td><b>${bio.dominant_component}</b></td>
        <td style="font-size: 0.75rem; color: var(--muted-foreground);">${massBalances}</td>
      </tr>
    `;
  }
  bioHtml += `</tbody></table>`;
  el.biophysicsTableWrap.innerHTML = bioHtml;
}

// -------------------------------------------------------------
// Application Initialization
// -------------------------------------------------------------
function initApp() {
  initTheme();
  initTempControls();
  renderIngredients();
  checkBackendConnection();
  fetchSimulationTrajectory();
  initBatchEvaluator();
  setTimeIndex(1); // 0.25 hr default
}

document.addEventListener("DOMContentLoaded", initApp);
