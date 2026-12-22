/**
 * AuraSense | Olfactory Formulation Studio Application
 */

const DEFAULT_TIME_STEPS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];
let TIME_STEPS = [...DEFAULT_TIME_STEPS];

const CALIBRATION_MODES = {
  multi_source: { observer_id: "western_perfumer", label: "Universal Multi-Source Ensemble" },
  tgsc_substantivity: { observer_id: "western_perfumer", label: "Perfumer Substantivity Pyramid" },
  dream_consensus: { observer_id: "dream_consensus_panel", label: "Human Consensus Panel" },
  attar_natural: { observer_id: "attar_connoisseur", label: "Traditional Natural Distillation" }
};

const APP_TYPE_LABELS = {
  fine_fragrance: "Fine Fragrance",
  personal_care: "Personal Care",
  home_care: "Home & Air Care",
  industrial_odorant: "Industrial / LPG",
  aroma_chemical: "Aroma Chemical",
  custom: "Custom"
};

const GENDER_LABELS = {
  unspecified: "Unspecified",
  unisex: "Unisex",
  feminine: "Feminine",
  masculine: "Masculine"
};

const AGE_LABELS = {
  unspecified: "Unspecified",
  youth: "Youth (13–24)",
  adult: "Adult (25–44)",
  mature: "Mature (45+)",
  all: "All Ages"
};

const PREDEFINED_OBSERVERS = [
  { id: "western_perfumer", name: "Master Perfumer", badge: "Pyramid", type: "perfumer" },
  { id: "attar_connoisseur", name: "Natural / Attar", badge: "Distillation", type: "perfumer" },
  { id: "user_c_anosmic", name: "Coumarin Anosmic Profile", badge: "Specific Anosmia", type: "anosmic" },
  { id: "dream_consensus_panel", name: "Human Consensus Panel", badge: "Cohort Mean", type: "dream" },
  { id: "dream_subject_01", name: "Panelist #01 (M, 45y)", badge: "Citronellol Anosmic", type: "dream anosmic" },
  { id: "dream_subject_12", name: "Panelist #12 (M, 19y)", badge: "Thiazole Anosmic", type: "dream anosmic" },
  { id: "dream_subject_29", name: "Panelist #29 (F, 24y)", badge: "Sweat Anosmic", type: "dream anosmic" },
  { id: "dream_subject_37", name: "Panelist #37 (F, 23y)", badge: "Lactone Sensitive", type: "dream anosmic" },
  { id: "dream_subject_42", name: "Panelist #42 (M, 35y)", badge: "Acid Anosmic", type: "dream anosmic" }
];

const BATCH_SAMPLES = {
  chypre: [
    { name: "Limonene", smiles: "CC1=CCC(CC1)C(=C)C", quantity_pct: 50 },
    { name: "Linalool", smiles: "CC(=CCCC(C)(C=C)O)C", quantity_pct: 35 },
    { name: "Coumarin", smiles: "O=C1OC2=CC=CC=C2C=C1", quantity_pct: 15 }
  ],
  suite5: [
    {
      test_id: "Jasmine_Floral_Accord",
      description: "Trace indole opening transitioning to phenylethanol-linalool floral heart",
      substrate: "skin",
      application_type: "fine_fragrance",
      gender: "feminine",
      age_group: "adult",
      formula: [
        { name: "Benzyl Acetate", smiles: "CC(=O)OCC1=CC=CC=C1", quantity_pct: 48 },
        { name: "2-Phenylethanol", smiles: "OCCc1ccccc1", quantity_pct: 30 },
        { name: "Linalool", smiles: "CC(=CCCC(C)(C=C)O)C", quantity_pct: 20 },
        { name: "Indole", smiles: "c1ccc2[nH]ccc2c1", quantity_pct: 2 }
      ]
    },
    {
      test_id: "Amber_Vanillin_Base",
      description: "Resinous woody pine opening with warm vanillin drydown",
      substrate: "skin",
      application_type: "fine_fragrance",
      gender: "unisex",
      age_group: "adult",
      formula: [
        { name: "Alpha-Pinene", smiles: "CC1=CCC2CC1C2(C)C", quantity_pct: 45 },
        { name: "Geraniol", smiles: "CC(=CCCC(=CCO)C)C", quantity_pct: 35 },
        { name: "Vanillin", smiles: "COC1=C(C=CC(=C1)C=O)O", quantity_pct: 20 }
      ]
    },
    {
      test_id: "LPG_Safety_Odorant",
      description: "Rapid-detection sulfurous warning odorant blend",
      substrate: "glass",
      application_type: "industrial_odorant",
      gender: "unspecified",
      age_group: "all",
      formula: [
        { name: "Ethanethiol", smiles: "CCS", quantity_pct: 70 },
        { name: "Tetrahydrothiophene", smiles: "C1CCSC1", quantity_pct: 30 }
      ]
    }
  ]
};

const STUDIO_TAB_STORAGE_KEY = "aurasense_studio_tab_layout_v3";
const STUDIO_TABS_META = [
  { id: "evolution", label: "Scent Evolution", color: "#6366f1" },
  { id: "occupancy", label: "Vapor Occupancy", color: "#14b8a6" },
  { id: "physics", label: "Vapor & Drydown", color: "#f59e0b" },
  { id: "semantics", label: "Semantic Descriptors", color: "#ec4899" }
];
const STUDIO_SPLIT_ICON_SVG = `<svg width="14" height="14" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="2.5" width="12" height="11" rx="1.6"/><line x1="8" y1="2.5" x2="8" y2="13.5"/></svg>`;
const STUDIO_MAXIMIZE_ICON_SVG = `<svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2.5" y="2.5" width="11" height="11" rx="1.6"/></svg>`;
const STUDIO_COLLAPSE_ICON_SVG = `<svg width="13" height="13" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" aria-hidden="true"><line x1="4" y1="4" x2="12" y2="12"/><line x1="12" y1="4" x2="4" y2="12"/></svg>`;
let _wbIdSeq = 1;
function _nextWbId(prefix = "wb") {
  _wbIdSeq += 1;
  return `${prefix}_${Date.now().toString(36)}_${_wbIdSeq}`;
}

const state = {
  activeView: "dashboard",
  activeCanvasPanel: "evolution",
  engineReady: false,
  engineProgress: 6,
  engineStage: "Launching local ML runtime...",
  pendingInferenceAfterBoot: false,
  _engineReadyToastTimer: null,
  tabLayout: null,

  // Active Scent in Studio
  currentScentId: null,
  scentName: "Classic Chypre Accord",
  scentDescription: "",
  applicationType: "fine_fragrance",
  gender: "unisex",
  ageGroup: "adult",
  substrate: "blotter",
  calibrationMode: "multi_source",
  currentObserver: "western_perfumer",
  ingredients: [
    { name: "Limonene", smiles: "CC1=CCC(CC1)C(=C)C", ratio: 0.50, tier: "top", locked: false, color: "#4f46e5" },
    { name: "Linalool", smiles: "CC(=CCCC(C)(C=C)O)C", ratio: 0.35, tier: "heart", locked: false, color: "#06b6d4" },
    { name: "Coumarin", smiles: "O=C1OC2=CC=CC=C2C=C1", ratio: 0.15, tier: "base", locked: false, color: "#10b981" }
  ],

  // Prediction state
  currentTimeIndex: 1,
  isPlaying: false,
  playTimer: null,
  cachedTrajectory: null,
  cachedPhaseSegments: null,
  lastPredictionPayload: null,
  lastComputedSummary: null,
  chartAxisMaxT: 24.0,
  zManifoldVector: new Float32Array(64),
  isComputing: false,
  activeAbortController: null,
  dimmedChartSeries: new Set(),
  highlightConformal: false,
  highlightExperienced: false,
  curveLensMode: "dominance",

  // Dashboard & Library data
  scentsList: [],
  selectedScentIds: new Set(),
  labMolecules: [],
  selectedLabIds: new Set(),
  editingLabId: null,
  libTierFilter: "all",
  pendingUseMaterial: null,

  // Batch data
  lastBatchResponse: null,
  activeBatchTestIdx: 0
};

// ---------------- Toast & Theme ----------------

let toastTimer = null;
function showToast(msg) {
  const el = document.getElementById("toastBanner");
  if (!el) return;
  el.textContent = msg;
  el.style.display = "block";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    el.style.display = "none";
  }, 3200);
}

function initTheme() {
  const saved = localStorage.getItem("aurasense_theme") || "light";
  setTheme(saved);
  document.getElementById("themeToggleBtn")?.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme") || "light";
    setTheme(cur === "dark" ? "light" : "dark");
  });
}

function setTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("aurasense_theme", theme);
  const lbl = document.getElementById("themeLabel");
  if (lbl) lbl.textContent = theme === "dark" ? "Light" : "Dark";
  drawManifoldCanvas();
}

// ---------------- Navigation & Canvas Panel Switching ----------------

function switchView(viewName, autoPredict = true) {
  state.activeView = viewName;
  document.querySelectorAll(".app-view").forEach(v => v.classList.remove("active"));
  const map = {
    dashboard: "viewDashboard",
    studio: "viewStudio",
    library: "viewLibrary",
    batch: "viewBatch"
  };
  document.getElementById(map[viewName])?.classList.add("active");
  if (viewName === "dashboard") loadScentsDashboard();
  if (viewName === "library") loadLabMolecules();
  if (viewName === "studio") {
    if (state.cachedTrajectory) {
      renderActiveCanvasPanelCharts();
    } else if (autoPredict) {
      fetchSimulationTrajectory();
    }
  }
}

function createGroupNode(tabs, activeTab = null, id = null) {
  const unique = Array.from(new Set((tabs || []).filter(Boolean)));
  const act = unique.includes(activeTab) ? activeTab : (unique[0] || "evolution");
  return {
    type: "group",
    id: id || _nextWbId("grp"),
    tabs: unique.length ? unique : [act],
    activeTab: act
  };
}

function createSplitNode(direction, children, sizes = null, id = null) {
  const dir = direction === "col" ? "col" : "row";
  const count = children.length;
  const normSizes = Array.isArray(sizes) && sizes.length === count
    ? normalizeSizeArray(sizes)
    : Array.from({ length: count }, () => 1 / count);
  return {
    type: "split",
    id: id || _nextWbId("spl"),
    direction: dir,
    sizes: normSizes,
    children
  };
}

function normalizeSizeArray(sizes) {
  const nums = sizes.map(s => Math.max(0.12, Number(s) || 0.5));
  const sum = nums.reduce((a, b) => a + b, 0) || 1;
  return nums.map(n => n / sum);
}

function sanitizeWorkbenchNode(node, validSet, seenTabs) {
  if (!node || typeof node !== "object") return null;
  if (node.type === "group") {
    const cleanTabs = Array.isArray(node.tabs)
      ? node.tabs.filter(id => validSet.has(id) && !seenTabs.has(id))
      : [];
    if (cleanTabs.length === 0) return null;
    cleanTabs.forEach(id => seenTabs.add(id));
    const act = cleanTabs.includes(node.activeTab) ? node.activeTab : cleanTabs[0];
    return {
      type: "group",
      id: typeof node.id === "string" && node.id ? node.id : _nextWbId("grp"),
      tabs: cleanTabs,
      activeTab: act
    };
  }
  if (node.type === "split" && Array.isArray(node.children)) {
    const dir = node.direction === "col" ? "col" : "row";
    const keptChildren = [];
    const keptSizes = [];
    node.children.forEach((child, i) => {
      const clean = sanitizeWorkbenchNode(child, validSet, seenTabs);
      if (clean) {
        keptChildren.push(clean);
        keptSizes.push(Array.isArray(node.sizes) ? (Number(node.sizes[i]) || 1) : 1);
      }
    });
    if (keptChildren.length === 0) return null;
    if (keptChildren.length === 1) return keptChildren[0];
    // Flatten nested splits that share the same direction
    const flatChildren = [];
    const flatSizes = [];
    const rawSum = keptSizes.reduce((a, b) => a + b, 0) || 1;
    keptChildren.forEach((child, i) => {
      const weight = keptSizes[i] / rawSum;
      if (child.type === "split" && child.direction === dir) {
        const subSum = child.sizes.reduce((a, b) => a + b, 0) || 1;
        child.children.forEach((gc, j) => {
          flatChildren.push(gc);
          flatSizes.push(weight * (child.sizes[j] / subSum));
        });
      } else {
        flatChildren.push(child);
        flatSizes.push(weight);
      }
    });
    return createSplitNode(dir, flatChildren, flatSizes, typeof node.id === "string" && node.id ? node.id : null);
  }
  return null;
}

function normalizeWorkbenchTree(tree, fallbackTab = "evolution") {
  const validSet = new Set(STUDIO_TABS_META.map(t => t.id).filter(id => !(state.tabLayout?.hidden || []).includes(id)));
  if (validSet.size === 0) validSet.add("evolution");
  const seen = new Set();
  const clean = sanitizeWorkbenchNode(tree, validSet, seen);
  if (clean) return clean;
  const fb = validSet.has(fallbackTab) ? fallbackTab : Array.from(validSet)[0];
  return createGroupNode([fb], fb);
}

function getAllWorkbenchGroups(node, out = []) {
  if (!node) return out;
  if (node.type === "group") {
    out.push(node);
  } else if (node.type === "split" && Array.isArray(node.children)) {
    node.children.forEach(c => getAllWorkbenchGroups(c, out));
  }
  return out;
}

function findWorkbenchGroup(node, groupId) {
  if (!node) return null;
  if (node.type === "group") return node.id === groupId ? node : null;
  for (const child of node.children || []) {
    const found = findWorkbenchGroup(child, groupId);
    if (found) return found;
  }
  return null;
}

function findWorkbenchGroupByTab(node, tabId) {
  if (!node) return null;
  if (node.type === "group") return node.tabs.includes(tabId) ? node : null;
  for (const child of node.children || []) {
    const found = findWorkbenchGroupByTab(child, tabId);
    if (found) return found;
  }
  return null;
}

function findParentOfGroup(node, groupId, parent = null, index = -1) {
  if (!node) return null;
  if (node.type === "group") {
    return node.id === groupId ? { parent, index, node } : null;
  }
  for (let i = 0; i < (node.children || []).length; i++) {
    const found = findParentOfGroup(node.children[i], groupId, node, i);
    if (found) return found;
  }
  return null;
}

function removeTabFromTree(tree, tabId) {
  if (!tree) return null;
  if (tree.type === "group") {
    const nextTabs = tree.tabs.filter(t => t !== tabId);
    if (nextTabs.length === 0) return null;
    const nextAct = tree.activeTab === tabId ? nextTabs[0] : tree.activeTab;
    return { ...tree, tabs: nextTabs, activeTab: nextAct };
  }
  const nextChildren = [];
  const nextSizes = [];
  tree.children.forEach((c, i) => {
    const updated = removeTabFromTree(c, tabId);
    if (updated) {
      nextChildren.push(updated);
      nextSizes.push(tree.sizes[i] ?? 1);
    }
  });
  if (nextChildren.length === 0) return null;
  if (nextChildren.length === 1) return nextChildren[0];
  return createSplitNode(tree.direction, nextChildren, nextSizes, tree.id);
}

function insertSplitAroundGroup(node, targetGroupId, newGroup, zone) {
  const dir = (zone === "left" || zone === "right") ? "row" : "col";
  const before = (zone === "left" || zone === "top");
  if (!node) return newGroup;
  if (node.type === "group") {
    if (node.id !== targetGroupId) return node;
    const pair = before ? [newGroup, node] : [node, newGroup];
    return createSplitNode(dir, pair, [0.5, 0.5]);
  }
  if (node.type === "split") {
    const idx = node.children.findIndex(c => c.type === "group" && c.id === targetGroupId);
    if (idx >= 0 && node.direction === dir) {
      const children = node.children.slice();
      const sizes = node.sizes.slice();
      const half = (sizes[idx] || (1 / children.length)) * 0.5;
      sizes[idx] = half;
      const insertAt = before ? idx : idx + 1;
      children.splice(insertAt, 0, newGroup);
      sizes.splice(insertAt, 0, half);
      return createSplitNode(dir, children, sizes, node.id);
    }
    return {
      ...node,
      children: node.children.map(c => insertSplitAroundGroup(c, targetGroupId, newGroup, zone))
    };
  }
  return node;
}

function dockTabIntoGroupTree(node, targetGroupId, tabId, insertIdx = null) {
  if (!node) return node;
  if (node.type === "group") {
    if (node.id !== targetGroupId) return node;
    const nextTabs = node.tabs.filter(t => t !== tabId);
    if (insertIdx === null || insertIdx === undefined || insertIdx < 0 || insertIdx > nextTabs.length) {
      nextTabs.push(tabId);
    } else {
      nextTabs.splice(insertIdx, 0, tabId);
    }
    return { ...node, tabs: nextTabs, activeTab: tabId };
  }
  return {
    ...node,
    children: node.children.map(c => dockTabIntoGroupTree(c, targetGroupId, tabId, insertIdx))
  };
}

function deriveSplitModeFromTree(tree) {
  if (!tree || tree.type === "group") return "single";
  if (tree.type === "split") {
    const allGroups = getAllWorkbenchGroups(tree);
    if (tree.direction === "row" && allGroups.length === 2 && tree.children.length === 2) return "cols2";
    if (tree.direction === "col" && allGroups.length === 2 && tree.children.length === 2) return "rows";
    if (allGroups.length === 4 && tree.direction === "row" && tree.children.length === 2 &&
        tree.children.every(c => c.type === "split" && c.direction === "col" && c.children.length === 2)) return "grid";
  }
  return "custom";
}

function buildPresetTree(mode, order, hidden, primaryTab) {
  const avail = order.filter(id => !hidden.includes(id));
  const first = avail.includes(primaryTab) ? primaryTab : (avail[0] || "evolution");
  const rest = avail.filter(id => id !== first);
  const pick = (n) => [first, ...rest].slice(0, n);
  if (mode === "single" || avail.length <= 1) {
    return createGroupNode([first], first);
  }
  if (mode === "cols2") {
    const p = pick(2);
    return createSplitNode("row", p.map(id => createGroupNode([id], id)), [0.5, 0.5]);
  }
  if (mode === "rows") {
    const p = pick(2);
    return createSplitNode("col", p.map(id => createGroupNode([id], id)), [0.5, 0.5]);
  }
  if (mode === "grid") {
    const p = pick(4);
    if (p.length >= 4) {
      return createSplitNode("row", [
        createSplitNode("col", [createGroupNode([p[0]], p[0]), createGroupNode([p[2]], p[2])], [0.5, 0.5]),
        createSplitNode("col", [createGroupNode([p[1]], p[1]), createGroupNode([p[3]], p[3])], [0.5, 0.5])
      ], [0.5, 0.5]);
    }
    if (p.length === 3) {
      return createSplitNode("row", [
        createGroupNode([p[0]], p[0]),
        createSplitNode("col", [createGroupNode([p[1]], p[1]), createGroupNode([p[2]], p[2])], [0.5, 0.5])
      ], [0.5, 0.5]);
    }
    return createSplitNode("row", p.map(id => createGroupNode([id], id)), [0.5, 0.5]);
  }
  return createGroupNode([first], first);
}

function defaultStudioTabLayout() {
  const allIds = STUDIO_TABS_META.map(t => t.id);
  const tree = createGroupNode(allIds, "evolution", "grp_main");
  return {
    order: allIds.slice(),
    hidden: [],
    defaultTab: "evolution",
    splitMode: "single",
    openPanels: allIds.slice(),
    splitRatio: 50,
    composerWidth: 340,
    activeGroupId: tree.id,
    tree
  };
}

function ensureAllTabsInTree(tree, order) {
  const allIds = STUDIO_TABS_META.map(t => t.id);
  const present = new Set(getAllWorkbenchGroups(tree).flatMap(g => g.tabs));
  const missing = allIds.filter(id => !present.has(id));
  if (missing.length === 0) return tree;
  const groups = getAllWorkbenchGroups(tree);
  if (groups.length === 0) {
    return createGroupNode(allIds, order[0] || "evolution", "grp_main");
  }
  const targetId = groups[0].id;
  let next = tree;
  missing.forEach(id => {
    next = dockTabIntoGroupTree(next, targetId, id, null);
  });
  return next;
}

function loadStudioTabLayout() {
  try {
    const raw = localStorage.getItem(STUDIO_TAB_STORAGE_KEY);
    if (!raw) return defaultStudioTabLayout();
    const parsed = JSON.parse(raw);
    const validIds = STUDIO_TABS_META.map(t => t.id);
    const order = Array.isArray(parsed.order)
      ? parsed.order.filter(id => validIds.includes(id))
      : [];
    validIds.forEach(id => { if (!order.includes(id)) order.push(id); });
    const composerWidth = Math.max(250, Math.min(640, Number(parsed.composerWidth || 340)));
    const validSet = new Set(validIds);
    const seen = new Set();
    let tree = sanitizeWorkbenchNode(parsed.tree, validSet, seen);
    if (!tree) tree = createGroupNode(order, "evolution", "grp_main");
    tree = ensureAllTabsInTree(tree, order);
    const groups = getAllWorkbenchGroups(tree);
    const activeGroupId = groups.some(g => g.id === parsed.activeGroupId) ? parsed.activeGroupId : groups[0].id;
    return {
      order,
      hidden: [],
      defaultTab: "evolution",
      splitMode: deriveSplitModeFromTree(tree),
      openPanels: validIds.slice(),
      splitRatio: 50,
      composerWidth,
      activeGroupId,
      tree
    };
  } catch {
    return defaultStudioTabLayout();
  }
}

function saveStudioTabLayout() {
  try {
    localStorage.setItem(STUDIO_TAB_STORAGE_KEY, JSON.stringify(state.tabLayout));
  } catch {}
}

function getDefaultVisibleTab() {
  if (!state.tabLayout) state.tabLayout = loadStudioTabLayout();
  return state.tabLayout.order[0] || "evolution";
}

function getVisibleCanvasPanels() {
  if (!state.tabLayout) state.tabLayout = loadStudioTabLayout();
  if (!state.tabLayout.tree) return [state.activeCanvasPanel];
  const groups = getAllWorkbenchGroups(state.tabLayout.tree);
  const activeTabs = Array.from(new Set(groups.map(g => g.activeTab).filter(Boolean)));
  return activeTabs.length ? activeTabs : [state.activeCanvasPanel];
}

function getTabLabel(id) {
  return STUDIO_TABS_META.find(t => t.id === id)?.label || id;
}

function getTabAccentColor(id) {
  return STUDIO_TABS_META.find(t => t.id === id)?.color || "#6366f1";
}

function syncLayoutDerivedFields() {
  const layout = state.tabLayout;
  if (!layout) return;
  layout.hidden = [];
  layout.tree = ensureAllTabsInTree(normalizeWorkbenchTree(layout.tree, layout.defaultTab), layout.order);
  const groups = getAllWorkbenchGroups(layout.tree);
  if (!groups.some(g => g.id === layout.activeGroupId)) {
    layout.activeGroupId = groups[0]?.id || "grp_main";
  }
  const activeGrp = groups.find(g => g.id === layout.activeGroupId) || groups[0];
  if (activeGrp) {
    state.activeCanvasPanel = activeGrp.activeTab;
  }
  layout.openPanels = STUDIO_TABS_META.map(t => t.id);
  layout.splitMode = deriveSplitModeFromTree(layout.tree);
}

function _mergeGroupIntoNeighbor(groupId) {
  const allGroups = getAllWorkbenchGroups(state.tabLayout.tree);
  if (allGroups.length <= 1) return;
  const target = allGroups.find(g => g.id === groupId);
  if (!target) return;
  const neighbor = allGroups.find(g => g.id !== groupId);
  if (!neighbor) return;
  let nextTree = state.tabLayout.tree;
  target.tabs.forEach(tabId => {
    nextTree = removeTabFromTree(nextTree, tabId) || nextTree;
  });
  // Dock all tabs from closed split into the neighbor group so nothing is ever lost
  target.tabs.forEach(tabId => {
    nextTree = dockTabIntoGroupTree(nextTree, neighbor.id, tabId, null);
  });
  state.tabLayout.tree = nextTree;
  state.tabLayout.activeGroupId = neighbor.id;
  saveStudioTabLayout();
  applyStudioTabLayout();
}

function _splitGroupRight(groupId) {
  const grp = findWorkbenchGroup(state.tabLayout.tree, groupId);
  if (!grp || grp.tabs.length <= 1) return;
  // Split the next non-active tab out into a new right column (or active tab if last)
  const tabToSplit = grp.tabs.find(t => t !== grp.activeTab) || grp.activeTab;
  const removed = removeTabFromTree(state.tabLayout.tree, tabToSplit);
  if (!removed) return;
  const newGrp = createGroupNode([tabToSplit], tabToSplit);
  state.tabLayout.tree = insertSplitAroundGroup(removed, groupId, newGrp, "right");
  state.tabLayout.activeGroupId = newGrp.id;
  saveStudioTabLayout();
  applyStudioTabLayout();
}

function _collapseAllIntoSingleGroup(activeTab) {
  const ordered = Array.from(new Set([
    ...getAllWorkbenchGroups(state.tabLayout.tree).flatMap(g => g.tabs),
    ...STUDIO_TABS_META.map(t => t.id)
  ]));
  const act = ordered.includes(activeTab) ? activeTab : ordered[0];
  state.tabLayout.tree = createGroupNode(ordered, act, "grp_main");
  state.tabLayout.activeGroupId = state.tabLayout.tree.id;
  state.activeCanvasPanel = act;
  saveStudioTabLayout();
  applyStudioTabLayout();
}

function renderWorkbenchNode(node, panelMap, totalGroups) {
  if (node.type === "group") {
    const isFocused = state.tabLayout.activeGroupId === node.id;
    const grpEl = document.createElement("div");
    grpEl.className = `wb-group${isFocused ? " is-focused" : ""}`;
    grpEl.dataset.groupId = node.id;
    grpEl.addEventListener("pointerdown", () => {
      if (state.tabLayout.activeGroupId !== node.id) {
        state.tabLayout.activeGroupId = node.id;
        state.activeCanvasPanel = node.activeTab;
        document.querySelectorAll(".wb-group").forEach(g => g.classList.toggle("is-focused", g.dataset.groupId === node.id));
        saveStudioTabLayout();
      }
    });

    const tabsBar = document.createElement("div");
    tabsBar.className = "wb-group-tabs";
    tabsBar.dataset.groupId = node.id;

    const tabsList = document.createElement("div");
    tabsList.className = "wb-group-tabs-list";
    tabsList.dataset.groupId = node.id;

    node.tabs.forEach(tabId => {
      const isAct = tabId === node.activeTab;
      const tabEl = document.createElement("div");
      tabEl.className = `wb-tab${isAct ? " active" : ""}`;
      tabEl.dataset.panel = tabId;
      tabEl.dataset.groupId = node.id;
      const dotColor = getTabAccentColor(tabId);
      tabEl.innerHTML = `<span class="wb-tab-dot" style="background:${dotColor};" aria-hidden="true"></span><span class="wb-tab-title">${getTabLabel(tabId)}</span>`;

      tabEl.addEventListener("pointerdown", (e) => {
        startTabPointerDrag(e, tabId, node.id, tabEl, () => {
          node.activeTab = tabId;
          state.tabLayout.activeGroupId = node.id;
          state.activeCanvasPanel = tabId;
          saveStudioTabLayout();
          applyStudioTabLayout();
        });
      });

      tabsList.appendChild(tabEl);
    });

    const actions = document.createElement("div");
    actions.className = "wb-group-actions";

    if (isFocused) {
      const timeMeta = document.createElement("span");
      timeMeta.className = "wb-time-meta";
      timeMeta.id = "canvasActiveTimeMeta";
      const tHr = (typeof TIME_STEPS !== "undefined" && TIME_STEPS[state.currentTimeIndex] !== undefined)
        ? Number(TIME_STEPS[state.currentTimeIndex]).toFixed(2)
        : "0.25";
      timeMeta.textContent = `t = ${tHr} h`;
      actions.appendChild(timeMeta);
    }

    if (node.tabs.length > 1) {
      const splitBtn = document.createElement("button");
      splitBtn.type = "button";
      splitBtn.className = "pane-act-btn";
      splitBtn.title = "Split right";
      splitBtn.innerHTML = STUDIO_SPLIT_ICON_SVG;
      splitBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        _splitGroupRight(node.id);
      });
      actions.appendChild(splitBtn);
    }

    if (totalGroups > 1) {
      const maxBtn = document.createElement("button");
      maxBtn.type = "button";
      maxBtn.className = "pane-act-btn";
      maxBtn.title = "Merge all tabs into single view";
      maxBtn.innerHTML = STUDIO_MAXIMIZE_ICON_SVG;
      maxBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        _collapseAllIntoSingleGroup(node.activeTab);
      });
      actions.appendChild(maxBtn);

      const closeSplitBtn = document.createElement("button");
      closeSplitBtn.type = "button";
      closeSplitBtn.className = "pane-act-btn";
      closeSplitBtn.title = "Un-split pane (keeps all tabs open)";
      closeSplitBtn.innerHTML = STUDIO_COLLAPSE_ICON_SVG;
      closeSplitBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        _mergeGroupIntoNeighbor(node.id);
      });
      actions.appendChild(closeSplitBtn);
    }

    tabsBar.appendChild(tabsList);
    tabsBar.appendChild(actions);

    const body = document.createElement("div");
    body.className = "wb-group-body";
    body.dataset.groupId = node.id;
    const activePanelEl = panelMap[node.activeTab];
    if (activePanelEl) {
      activePanelEl.classList.add("active");
      body.appendChild(activePanelEl);
    }

    grpEl.appendChild(tabsBar);
    grpEl.appendChild(body);
    return grpEl;
  }

  // Split node (row = side-by-side columns, col = stacked rows)
  const splitEl = document.createElement("div");
  splitEl.className = `wb-split wb-split-${node.direction}`;
  splitEl.dataset.splitId = node.id;

  const childEls = [];
  node.children.forEach((child, i) => {
    const cEl = renderWorkbenchNode(child, panelMap, totalGroups);
    const pct = (node.sizes[i] ?? (1 / node.children.length)) * 100;
    cEl.style.flex = `${pct.toFixed(4)} 1 0%`;
    childEls.push(cEl);
    splitEl.appendChild(cEl);

    if (i < node.children.length - 1) {
      const sash = document.createElement("div");
      const isRow = node.direction === "row";
      sash.className = `wb-sash ${isRow ? "wb-sash-vertical" : "wb-sash-horizontal"}`;
      sash.setAttribute("role", "separator");
      sash.setAttribute("aria-orientation", isRow ? "vertical" : "horizontal");
      sash.title = "Drag to resize (double-click to equalize)";
      sash.addEventListener("pointerdown", (e) => startSplitSashResize(e, node, i, splitEl, childEls, sash));
      sash.addEventListener("dblclick", (e) => {
        e.preventDefault();
        const eq = 1 / node.children.length;
        node.sizes = node.children.map(() => eq);
        childEls.forEach(el => { el.style.flex = `${(eq * 100).toFixed(4)} 1 0%`; });
        saveStudioTabLayout();
        scheduleAdaptiveChartsRedraw();
      });
      splitEl.appendChild(sash);
    }
  });

  return splitEl;
}

function startSplitSashResize(e, splitNode, sashIndex, splitEl, childEls, sashEl) {
  if (e.button !== 0) return;
  e.preventDefault();
  e.stopPropagation();

  const isRow = splitNode.direction === "row";
  const rect = splitEl.getBoundingClientRect();
  const totalSashSpace = Math.max(0, (splitNode.children.length - 1) * 8);
  const availPx = Math.max(100, (isRow ? rect.width : rect.height) - totalSashSpace);
  const startCoord = isRow ? e.clientX : e.clientY;
  const startSizes = normalizeSizeArray(splitNode.sizes);
  const pairTotal = startSizes[sashIndex] + startSizes[sashIndex + 1];
  const minFrac = Math.min(pairTotal * 0.4, Math.max(0.10, (isRow ? 180 : 140) / availPx));
  let rafId = 0;
  let lastCoord = startCoord;

  sashEl.classList.add("is-dragging");
  document.body.classList.add(isRow ? "is-resizing-col" : "is-resizing-row");
  window.getSelection?.()?.removeAllRanges();
  const preventSelect = (ev) => ev.preventDefault();
  window.addEventListener("selectstart", preventSelect);

  const applyResize = () => {
    rafId = 0;
    const deltaFrac = (lastCoord - startCoord) / availPx;
    let a = startSizes[sashIndex] + deltaFrac;
    a = Math.max(minFrac, Math.min(pairTotal - minFrac, a));
    const b = pairTotal - a;
    splitNode.sizes[sashIndex] = a;
    splitNode.sizes[sashIndex + 1] = b;
    childEls[sashIndex].style.flex = `${(a * 100).toFixed(3)} 1 0%`;
    childEls[sashIndex + 1].style.flex = `${(b * 100).toFixed(3)} 1 0%`;
  };

  const onMove = (ev) => {
    lastCoord = isRow ? ev.clientX : ev.clientY;
    if (!rafId) rafId = requestAnimationFrame(applyResize);
  };

  const onUp = () => {
    if (rafId) {
      cancelAnimationFrame(rafId);
      applyResize();
    }
    window.removeEventListener("selectstart", preventSelect);
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", onUp);
    window.removeEventListener("pointercancel", onUp);
    sashEl.classList.remove("is-dragging");
    document.body.classList.remove("is-resizing-col", "is-resizing-row");
    splitNode.sizes = normalizeSizeArray(splitNode.sizes);
    saveStudioTabLayout();
    scheduleAdaptiveChartsRedraw();
  };

  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", onUp);
  window.addEventListener("pointercancel", onUp);
}

function initSidebarSash() {
  const sash = document.getElementById("sidebarSash");
  const grid = document.getElementById("studioGrid");
  if (!sash || !grid || sash.dataset.boundSash) return;
  sash.dataset.boundSash = "1";

  const applyWidth = (px) => {
    const clamped = Math.max(250, Math.min(640, Math.round(px)));
    state.tabLayout.composerWidth = clamped;
    grid.style.setProperty("--sidebar-width", `${clamped}px`);
    return clamped;
  };

  applyWidth(state.tabLayout.composerWidth || 340);

  sash.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    const startX = e.clientX;
    const startW = state.tabLayout.composerWidth || 340;
    let rafId = 0;
    let lastX = startX;
    sash.classList.add("is-dragging");
    document.body.classList.add("is-resizing-col");
    window.getSelection?.()?.removeAllRanges();
    const preventSelect = (ev) => ev.preventDefault();
    window.addEventListener("selectstart", preventSelect);

    const flush = () => {
      rafId = 0;
      applyWidth(startW + (lastX - startX));
    };
    const onMove = (ev) => {
      lastX = ev.clientX;
      if (!rafId) rafId = requestAnimationFrame(flush);
    };
    const onUp = () => {
      if (rafId) {
        cancelAnimationFrame(rafId);
        flush();
      }
      window.removeEventListener("selectstart", preventSelect);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("pointercancel", onUp);
      sash.classList.remove("is-dragging");
      document.body.classList.remove("is-resizing-col");
      saveStudioTabLayout();
      scheduleAdaptiveChartsRedraw();
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    window.addEventListener("pointercancel", onUp);
  });

  sash.addEventListener("dblclick", () => {
    applyWidth(340);
    saveStudioTabLayout();
    scheduleAdaptiveChartsRedraw();
  });
}

let _chartResizeRaf = 0;
function scheduleAdaptiveChartsRedraw() {
  if (_chartResizeRaf) return;
  _chartResizeRaf = requestAnimationFrame(() => {
    _chartResizeRaf = 0;
    if (document.body.classList.contains("is-resizing-col") || document.body.classList.contains("is-resizing-row")) {
      return;
    }
    renderActiveCanvasPanelCharts();
  });
}

// VS Code–style floating ghost drag & drop-zone engine (Pointer Events)
let _wbDragState = null;

function _ensureDragOverlays() {
  let ghost = document.getElementById("wbDragGhost");
  if (!ghost) {
    ghost = document.createElement("div");
    ghost.id = "wbDragGhost";
    ghost.className = "wb-drag-ghost";
    ghost.style.display = "none";
    document.body.appendChild(ghost);
  }
  let overlay = document.getElementById("wbDropOverlay");
  if (!overlay) {
    overlay = document.createElement("div");
    overlay.id = "wbDropOverlay";
    overlay.className = "wb-drop-overlay";
    overlay.innerHTML = `<span class="wb-drop-overlay-badge"></span>`;
    document.body.appendChild(overlay);
  }
  let indicator = document.getElementById("wbTabDropIndicator");
  if (!indicator) {
    indicator = document.createElement("div");
    indicator.id = "wbTabDropIndicator";
    indicator.className = "wb-tab-drop-indicator";
    document.body.appendChild(indicator);
  }
  return { ghost, overlay, indicator };
}

function _hideDragOverlays() {
  const ghost = document.getElementById("wbDragGhost");
  const overlay = document.getElementById("wbDropOverlay");
  const indicator = document.getElementById("wbTabDropIndicator");
  if (ghost) ghost.style.display = "none";
  if (overlay) overlay.classList.remove("visible");
  if (indicator) indicator.classList.remove("visible");
}

function _computeDropTarget(clientX, clientY, draggedTabId, sourceGroupId) {
  // Check group tab bars first for docking/reordering inside a pane's tab bar
  const tabLists = Array.from(document.querySelectorAll(".wb-group-tabs-list"));
  for (const list of tabLists) {
    const lr = list.getBoundingClientRect();
    if (clientX >= lr.left && clientX <= lr.right + 48 && clientY >= lr.top - 4 && clientY <= lr.bottom + 4) {
      const groupId = list.dataset.groupId;
      const tabs = Array.from(list.querySelectorAll(".wb-tab"));
      let insertIdx = tabs.length;
      let barX = lr.left + 4;
      for (let i = 0; i < tabs.length; i++) {
        const tr = tabs[i].getBoundingClientRect();
        if (clientX < tr.left + tr.width / 2) {
          insertIdx = i;
          barX = tr.left - 1;
          break;
        }
        barX = tr.right + 1;
      }
      return { kind: "group-tab", groupId, insertIdx, barX, barY: lr.top + 4, barH: Math.max(22, lr.height - 8) };
    }
  }

  // Check pane bodies for directional VS Code split zones (left/right/top/bottom/center)
  const groups = Array.from(document.querySelectorAll(".wb-group"));
  for (const grp of groups) {
    const gr = grp.getBoundingClientRect();
    if (clientX >= gr.left && clientX <= gr.right && clientY >= gr.top && clientY <= gr.bottom) {
      const groupId = grp.dataset.groupId;
      const groupObj = findWorkbenchGroup(state.tabLayout.tree, groupId);
      const isOnlyTabOfSelf = sourceGroupId && groupId === sourceGroupId && groupObj && groupObj.tabs.length <= 1;
      if (isOnlyTabOfSelf) return null;

      const rx = (clientX - gr.left) / Math.max(1, gr.width);
      const ry = (clientY - gr.top) / Math.max(1, gr.height);
      const distL = rx;
      const distR = 1 - rx;
      const distT = ry;
      const distB = 1 - ry;

      let zone = "center";
      if (rx <= 0.28 || rx >= 0.72 || ry <= 0.24 || ry >= 0.76) {
        const minEdge = Math.min(distL, distR, distT, distB);
        if (minEdge === distL) zone = "left";
        else if (minEdge === distR) zone = "right";
        else if (minEdge === distT) zone = "top";
        else zone = "bottom";
      }

      if (zone === "center" && groupObj && groupObj.tabs.includes(draggedTabId)) {
        return null;
      }

      let rect = { left: gr.left, top: gr.top, width: gr.width, height: gr.height };
      let label = "Dock Here";
      if (zone === "left") {
        rect = { left: gr.left, top: gr.top, width: gr.width * 0.5, height: gr.height };
        label = "Split Left";
      } else if (zone === "right") {
        rect = { left: gr.left + gr.width * 0.5, top: gr.top, width: gr.width * 0.5, height: gr.height };
        label = "Split Right";
      } else if (zone === "top") {
        rect = { left: gr.left, top: gr.top, width: gr.width, height: gr.height * 0.5 };
        label = "Split Up";
      } else if (zone === "bottom") {
        rect = { left: gr.left, top: gr.top + gr.height * 0.5, width: gr.width, height: gr.height * 0.5 };
        label = "Split Down";
      }
      return { kind: "group-zone", groupId, zone, rect, label };
    }
  }
  return null;
}

function _executeWorkbenchDrop(target, tabId, sourceGroupId) {
  if (!target) return;
  if (target.kind === "top-strip") {
    if (target.insertBeforeId === tabId) return;
    const arr = state.tabLayout.order.filter(id => id !== tabId);
    const idx = target.insertBeforeId ? arr.indexOf(target.insertBeforeId) : arr.length;
    arr.splice(idx >= 0 ? idx : arr.length, 0, tabId);
    state.tabLayout.order = arr;
    saveStudioTabLayout();
    applyStudioTabLayout();
    return;
  }

  // Unhide if hidden
  state.tabLayout.hidden = state.tabLayout.hidden.filter(x => x !== tabId);

  if (target.kind === "group-tab") {
    let nextTree = state.tabLayout.tree;
    if (sourceGroupId === target.groupId) {
      const grp = findWorkbenchGroup(nextTree, target.groupId);
      const oldIdx = grp ? grp.tabs.indexOf(tabId) : -1;
      const adjIdx = (oldIdx >= 0 && oldIdx < target.insertIdx) ? target.insertIdx - 1 : target.insertIdx;
      nextTree = dockTabIntoGroupTree(nextTree, target.groupId, tabId, adjIdx);
    } else {
      nextTree = removeTabFromTree(nextTree, tabId) || createGroupNode([tabId], tabId);
      const stillExists = findWorkbenchGroup(nextTree, target.groupId);
      if (stillExists) {
        nextTree = dockTabIntoGroupTree(nextTree, target.groupId, tabId, target.insertIdx);
      }
    }
    state.tabLayout.tree = nextTree;
    state.tabLayout.activeGroupId = target.groupId;
    state.activeCanvasPanel = tabId;
    saveStudioTabLayout();
    applyStudioTabLayout();
    return;
  }

  if (target.kind === "group-zone") {
    let nextTree = state.tabLayout.tree;
    if (target.zone === "center") {
      nextTree = removeTabFromTree(nextTree, tabId) || createGroupNode([tabId], tabId);
      const targetExists = findWorkbenchGroup(nextTree, target.groupId);
      if (targetExists) {
        nextTree = dockTabIntoGroupTree(nextTree, target.groupId, tabId);
        state.tabLayout.activeGroupId = target.groupId;
      } else {
        const g = createGroupNode([tabId], tabId);
        nextTree = g;
        state.tabLayout.activeGroupId = g.id;
      }
    } else {
      const targetGrp = findWorkbenchGroup(nextTree, target.groupId);
      if (!targetGrp) return;
      // Remove tab from wherever it currently lives first
      const removed = removeTabFromTree(nextTree, tabId);
      const targetAfterRemove = removed ? findWorkbenchGroup(removed, target.groupId) : null;
      if (removed && targetAfterRemove) {
        const newGrp = createGroupNode([tabId], tabId);
        nextTree = insertSplitAroundGroup(removed, target.groupId, newGrp, target.zone);
        state.tabLayout.activeGroupId = newGrp.id;
      } else {
        const newGrp = createGroupNode([tabId], tabId);
        nextTree = removed ? createSplitNode((target.zone === "left" || target.zone === "right") ? "row" : "col",
          (target.zone === "left" || target.zone === "top") ? [newGrp, removed] : [removed, newGrp], [0.5, 0.5]) : newGrp;
        state.tabLayout.activeGroupId = newGrp.id;
      }
    }
    state.tabLayout.tree = nextTree;
    state.activeCanvasPanel = tabId;
    saveStudioTabLayout();
    applyStudioTabLayout();
  }
}

function startTabPointerDrag(e, tabId, sourceGroupId, sourceEl, onClick) {
  if (e.button !== 0) return;
  e.preventDefault();
  window.getSelection?.()?.removeAllRanges();
  const startX = e.clientX;
  const startY = e.clientY;
  let dragging = false;
  let lastTarget = null;
  let ghostW = 148;
  let ghostH = 30;
  let rafId = 0;
  let pendingX = startX;
  let pendingY = startY;
  let activeShiftGrp = null;
  let sourceGrpEl = null;
  const { ghost, overlay, indicator } = _ensureDragOverlays();

  const preventSelect = (ev) => ev.preventDefault();
  window.addEventListener("selectstart", preventSelect);

  const clearDropPreviewShift = () => {
    if (activeShiftGrp) {
      activeShiftGrp.removeAttribute("data-drop-shift");
      activeShiftGrp = null;
    }
  };

  const cleanup = () => {
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    window.removeEventListener("selectstart", preventSelect);
    window.removeEventListener("pointermove", onMove);
    window.removeEventListener("pointerup", onUp);
    window.removeEventListener("pointercancel", onCancel);
    window.removeEventListener("keydown", onKey);
    if (sourceEl) sourceEl.classList.remove("is-drag-source");
    if (sourceGrpEl) {
      sourceGrpEl.classList.remove("is-dragging-active-out");
      sourceGrpEl = null;
    }
    clearDropPreviewShift();
    document.body.classList.remove("is-dragging-tab");
    _hideDragOverlays();
    _wbDragState = null;
  };

  const flushFrame = () => {
    rafId = 0;
    const gx = Math.max(8, Math.min(window.innerWidth - ghostW - 8, pendingX + 12));
    const gy = Math.max(8, Math.min(window.innerHeight - ghostH - 8, pendingY + 10));
    ghost.style.transform = `translate3d(${Math.round(gx)}px, ${Math.round(gy)}px, 0)`;

    const target = _computeDropTarget(pendingX, pendingY, tabId, sourceGroupId);
    lastTarget = target;

    if (!target) {
      clearDropPreviewShift();
      overlay.classList.remove("visible");
      indicator.classList.remove("visible");
      return;
    }

    if (target.kind === "group-tab") {
      clearDropPreviewShift();
      overlay.classList.remove("visible");
      indicator.style.transform = `translate3d(${Math.round(target.barX)}px, ${Math.round(target.barY)}px, 0)`;
      indicator.style.height = `${Math.round(target.barH)}px`;
      indicator.classList.add("visible");
    } else {
      indicator.classList.remove("visible");
      const nextShiftGrp = document.querySelector(`.wb-group[data-group-id="${target.groupId}"]`);
      if (activeShiftGrp && activeShiftGrp !== nextShiftGrp) {
        activeShiftGrp.removeAttribute("data-drop-shift");
      }
      if (nextShiftGrp) {
        nextShiftGrp.setAttribute("data-drop-shift", target.zone);
        activeShiftGrp = nextShiftGrp;
      }
      overlay.style.width = `${Math.round(target.rect.width)}px`;
      overlay.style.height = `${Math.round(target.rect.height)}px`;
      overlay.style.transform = `translate3d(${Math.round(target.rect.left)}px, ${Math.round(target.rect.top)}px, 0)`;
      const badge = overlay.querySelector(".wb-drop-overlay-badge");
      if (badge) badge.textContent = target.label;
      overlay.classList.add("visible");
    }
  };

  const onKey = (ev) => {
    if (ev.key === "Escape") cleanup();
  };

  const onMove = (ev) => {
    pendingX = ev.clientX;
    pendingY = ev.clientY;
    if (!dragging) {
      if (Math.hypot(pendingX - startX, pendingY - startY) < 5) return;
      dragging = true;
      window.getSelection?.()?.removeAllRanges();
      _wbDragState = { tabId, sourceGroupId };
      if (sourceEl) sourceEl.classList.add("is-drag-source");
      const srcGrp = sourceGroupId ? findWorkbenchGroup(state.tabLayout.tree, sourceGroupId) : null;
      if (srcGrp && srcGrp.activeTab === tabId) {
        sourceGrpEl = document.querySelector(`.wb-group[data-group-id="${sourceGroupId}"]`);
        if (sourceGrpEl) sourceGrpEl.classList.add("is-dragging-active-out");
      }
      document.body.classList.add("is-dragging-tab");
      const dotColor = getTabAccentColor(tabId);
      ghost.innerHTML = `<span class="wb-tab-dot" style="background:${dotColor};"></span><span>${getTabLabel(tabId)}</span>`;
      ghost.style.display = "inline-flex";
      ghostW = ghost.offsetWidth || 148;
      ghostH = ghost.offsetHeight || 30;
    }
    if (!rafId) rafId = requestAnimationFrame(flushFrame);
  };

  const onUp = () => {
    const wasDragging = dragging;
    const dropTarget = lastTarget;
    cleanup();
    if (wasDragging) {
      _executeWorkbenchDrop(dropTarget, tabId, sourceGroupId);
    } else if (typeof onClick === "function") {
      onClick();
    }
  };

  const onCancel = () => cleanup();

  window.addEventListener("pointermove", onMove);
  window.addEventListener("pointerup", onUp);
  window.addEventListener("pointercancel", onCancel);
  window.addEventListener("keydown", onKey);
}

function applyStudioTabLayout() {
  if (!state.tabLayout) state.tabLayout = loadStudioTabLayout();
  const workspace = document.getElementById("studioCanvasWorkspace");
  const dock = document.getElementById("hiddenPanelsDock");
  if (!workspace) return;

  syncLayoutDerivedFields();

  // Park all 4 stateful panels safely in #hiddenPanelsDock before reparenting (zero cloning!)
  const panelMap = {
    evolution: document.getElementById("panelEvolution"),
    occupancy: document.getElementById("panelOccupancy"),
    physics: document.getElementById("panelPhysics"),
    semantics: document.getElementById("panelSemantics")
  };
  Object.values(panelMap).forEach(sec => {
    if (!sec) return;
    sec.classList.remove("active");
    if (dock) dock.appendChild(sec);
  });

  // Render recursive VS Code split-pane tree into workspace
  const allGroups = getAllWorkbenchGroups(state.tabLayout.tree);
  workspace.innerHTML = "";
  workspace.dataset.layout = state.tabLayout.splitMode;
  workspace.classList.toggle("is-multi-pane", allGroups.length > 1);
  workspace.appendChild(renderWorkbenchNode(state.tabLayout.tree, panelMap, allGroups.length));

  const grid = document.getElementById("studioGrid");
  if (grid) {
    grid.style.setProperty("--sidebar-width", `${state.tabLayout.composerWidth || 340}px`);
  }

  renderActiveCanvasPanelCharts();
}

function initStudioTabsCustomization() {
  state.tabLayout = loadStudioTabLayout();
  initSidebarSash();
  applyStudioTabLayout();

  if (!window._wbWindowResizeBound) {
    window._wbWindowResizeBound = true;
    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => scheduleAdaptiveChartsRedraw(), 90);
    });
  }
}

function renderActiveCanvasPanelCharts() {
  if (!state.cachedTrajectory) return;
  const visible = getVisibleCanvasPanels();
  if (visible.includes("evolution")) renderScentEvolutionGraph();
  if (visible.includes("occupancy")) renderVaporOccupancyGraph();
  if (visible.includes("physics")) {
    updateDisplayForCurrentTime();
    renderDrydownTimelineTable();
  }
  if (visible.includes("semantics")) {
    updateDisplayForCurrentTime();
    renderMultiDescriptorGraph();
  }
}

function switchCanvasPanel(panelName) {
  if (!state.tabLayout) state.tabLayout = loadStudioTabLayout();
  state.tabLayout.hidden = state.tabLayout.hidden.filter(x => x !== panelName);
  const existing = findWorkbenchGroupByTab(state.tabLayout.tree, panelName);
  if (existing) {
    existing.activeTab = panelName;
    state.tabLayout.activeGroupId = existing.id;
  } else {
    const activeGrp = findWorkbenchGroup(state.tabLayout.tree, state.tabLayout.activeGroupId) || getAllWorkbenchGroups(state.tabLayout.tree)[0];
    if (activeGrp) {
      if (getAllWorkbenchGroups(state.tabLayout.tree).length === 1 && activeGrp.tabs.length === 1) {
        // In focused 1×1 single mode, switch cleanly instead of accumulating hidden tabs
        activeGrp.tabs = [panelName];
        activeGrp.activeTab = panelName;
      } else {
        if (!activeGrp.tabs.includes(panelName)) activeGrp.tabs.push(panelName);
        activeGrp.activeTab = panelName;
      }
      state.tabLayout.activeGroupId = activeGrp.id;
    } else {
      state.tabLayout.tree = createGroupNode([panelName], panelName);
      state.tabLayout.activeGroupId = state.tabLayout.tree.id;
    }
  }
  state.activeCanvasPanel = panelName;
  saveStudioTabLayout();
  applyStudioTabLayout();
}

// ---------------- Engine Health & Non-Blocking Progress ----------------

function syncInferenceControlsLock() {
  const predictBtn = document.getElementById("predictNowBtn");
  if (predictBtn) {
    predictBtn.disabled = !state.engineReady;
    predictBtn.title = state.engineReady
      ? "Run Prediction"
      : `Engine loading (${state.engineProgress}%) — live inference unlocks at 100%`;
  }
  const batchBtn = document.getElementById("runBatchEvalBtn");
  if (batchBtn && batchBtn.textContent !== "Evaluating...") {
    batchBtn.disabled = !state.engineReady;
    batchBtn.title = state.engineReady
      ? "Run Batch Evaluation"
      : `Engine loading (${state.engineProgress}%) — batch inference unlocks at 100%`;
  }
}

function updateEngineProgressUI(wasReady) {
  const dot = document.getElementById("statusDot");
  const txt = document.getElementById("statusText");
  const topBar = document.getElementById("engineTopProgress");
  const topFill = document.getElementById("engineTopProgressFill");
  const toast = document.getElementById("engineLoaderToast");
  const pctEl = document.getElementById("engineLoaderPct");
  const fillEl = document.getElementById("engineLoaderFill");
  const stageEl = document.getElementById("engineLoaderStage");
  const titleEl = document.getElementById("engineLoaderTitle");
  const hintEl = document.getElementById("engineLoaderHint");
  const actionRow = document.getElementById("weightsActionRow");
  const dlBtn = document.getElementById("downloadWeightsBtn");

  const pct = Math.max(0, Math.min(100, Number(state.engineProgress || 0)));
  const weightsMissing = state.weightsReady === false;
  const weightsDownloading = Boolean(state.weightsDownloading);

  if (dot) dot.classList.toggle("online", state.engineReady);
  if (txt) {
    if (state.engineReady) {
      txt.textContent = "Engine Ready";
    } else if (weightsDownloading) {
      txt.textContent = `Downloading ${pct}%`;
    } else if (weightsMissing) {
      txt.textContent = "Weights Needed";
    } else {
      txt.textContent = `Loading ${pct}%`;
    }
  }

  if (topFill) topFill.style.width = `${pct}%`;
  if (fillEl) fillEl.style.width = `${pct}%`;
  if (pctEl) pctEl.textContent = `${pct}%`;
  if (stageEl) stageEl.textContent = state.engineStage;

  if (actionRow && dlBtn) {
    if (weightsMissing && !state.engineReady) {
      actionRow.style.display = "flex";
      dlBtn.disabled = weightsDownloading;
      dlBtn.textContent = weightsDownloading
        ? "Downloading from Hugging Face..."
        : state.weightsError
          ? "Retry Download (~737 MB)"
          : "Download Weights (~737 MB)";
      if (!dlBtn.dataset.bound) {
        dlBtn.dataset.bound = "1";
        dlBtn.addEventListener("click", triggerWeightsDownload);
      }
    } else {
      actionRow.style.display = "none";
    }
  }

  if (!state.engineReady) {
    if (state._engineReadyToastTimer) {
      clearTimeout(state._engineReadyToastTimer);
      state._engineReadyToastTimer = null;
    }
    if (topBar) topBar.classList.add("visible");
    if (toast) {
      toast.classList.add("visible");
      toast.classList.remove("ready");
    }
    if (weightsDownloading) {
      if (titleEl) titleEl.textContent = "Downloading Model Weights";
      if (hintEl) hintEl.textContent = "Explore the app while weights download from Hugging Face";
    } else if (weightsMissing) {
      if (titleEl) titleEl.textContent = "Explore Mode — Weights Optional";
      if (hintEl) hintEl.textContent = state.weightsError
        ? "Download failed • Check connection or HF access and retry"
        : "Browse the workspace now • Download weights to run live predictions";
    } else {
      if (titleEl) titleEl.textContent = "Initializing ML Engine";
      if (hintEl) hintEl.textContent = "Cached graphs ready • Live inference unlocks at 100%";
    }
  } else if (!wasReady && state.engineReady) {
    if (topFill) topFill.style.width = "100%";
    if (fillEl) fillEl.style.width = "100%";
    if (pctEl) pctEl.textContent = "100%";
    if (titleEl) titleEl.textContent = "Engine Ready";
    if (stageEl) stageEl.textContent = "All olfactory models loaded";
    if (hintEl) hintEl.textContent = "Live inference unlocked";
    if (toast) {
      toast.classList.add("visible", "ready");
    }
    if (topBar) topBar.classList.add("visible");
    state._engineReadyToastTimer = setTimeout(() => {
      toast?.classList.remove("visible");
      topBar?.classList.remove("visible");
      state._engineReadyToastTimer = null;
    }, 1800);
  } else {
    if (!state._engineReadyToastTimer) {
      toast?.classList.remove("visible");
      topBar?.classList.remove("visible");
    }
  }

  syncInferenceControlsLock();
}

async function triggerWeightsDownload() {
  const dlBtn = document.getElementById("downloadWeightsBtn");
  if (dlBtn) {
    dlBtn.disabled = true;
    dlBtn.textContent = "Starting download...";
  }
  state.weightsDownloading = true;
  state.weightsError = null;
  state.engineStage = "Connecting to Hugging Face...";
  updateEngineProgressUI(false);
  try {
    const resp = await fetch("/api/weights/download", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({}),
    });
    const data = await resp.json();
    state.weightsReady = data.weights_ready;
    state.weightsDownloading = Boolean(data.weights_downloading);
    state.weightsError = data.weights_error || null;
    if (data.weights_message) state.engineStage = data.weights_message;
  } catch (err) {
    state.weightsDownloading = false;
    state.weightsError = String(err || "Network error");
    state.engineStage = "Failed to start download";
  }
  updateEngineProgressUI(false);
}

async function pollEngineHealth() {
  const wasReady = state.engineReady;

  try {
    const resp = await fetch("/api/health");
    const data = await resp.json();
    state.engineReady = Boolean(data.engine_ready);
    if (typeof data.weights_ready === "boolean") {
      state.weightsReady = data.weights_ready;
    }
    state.weightsDownloading = Boolean(data.weights_downloading);
    state.weightsError = data.weights_error || null;
    if (typeof data.engine_progress === "number" && Number.isFinite(data.engine_progress)) {
      state.engineProgress = Math.max(0, Math.min(100, Math.round(data.engine_progress)));
    } else if (typeof data.weights_progress_pct === "number" && state.weightsReady === false) {
      state.engineProgress = Math.max(0, Math.min(100, Math.round(data.weights_progress_pct)));
    } else {
      state.engineProgress = state.engineReady ? 100 : state.engineProgress;
    }
    if (typeof data.engine_stage === "string" && data.engine_stage.trim()) {
      state.engineStage = data.engine_stage.trim();
    } else if (state.engineReady) {
      state.engineStage = "Engine Ready";
    }
  } catch {
    state.engineReady = false;
    state.engineStage = "Connecting to local runtime...";
  }

  updateEngineProgressUI(wasReady);

  if (!wasReady && state.engineReady && state.pendingInferenceAfterBoot) {
    state.pendingInferenceAfterBoot = false;
    const studioActive = document.getElementById("viewStudio")?.classList.contains("active");
    if (studioActive && state.ingredients.length > 0) {
      fetchSimulationTrajectory();
    }
  }

  const nextMs = state.engineReady ? 10000 : (state.weightsReady === false && !state.weightsDownloading ? 2000 : 350);
  setTimeout(pollEngineHealth, nextMs);
}

// ---------------- Lab Material Library ----------------

async function loadLabMolecules(search = "") {
  try {
    const url = search ? `/api/lab-molecules?q=${encodeURIComponent(search)}` : "/api/lab-molecules";
    const resp = await fetch(url);
    const data = await resp.json();
    state.labMolecules = data.molecules || [];
    renderLabLibraryTable();
    populateQuickLabSelect();
    updateDashboardKpis();
  } catch (e) {
    console.error("Failed to load lab molecules:", e);
  }
}

function populateQuickLabSelect() {
  const sel = document.getElementById("quickLibSelect");
  if (!sel) return;
  sel.innerHTML = `<option value="">Insert from Lab Library (${state.labMolecules.length})...</option>`;
  state.labMolecules.forEach(m => {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = `${m.name} (${m.tier.toUpperCase()} • ${m.category})`;
    sel.appendChild(opt);
  });
}

function getFilteredLabMolecules() {
  const tierFilter = (state.libTierFilter || "all").toLowerCase();
  if (tierFilter === "all") return state.labMolecules;
  return state.labMolecules.filter(m => (m.tier || "").toLowerCase() === tierFilter);
}

function renderLabLibraryTable() {
  const tbody = document.getElementById("libTableBody");
  const countMeta = document.getElementById("libCountMeta");
  if (!tbody) return;
  tbody.innerHTML = "";

  const filtered = getFilteredLabMolecules();
  if (countMeta) {
    countMeta.textContent = `${filtered.length} material${filtered.length === 1 ? "" : "s"}`;
  }

  if (!filtered.length) {
    const emptyTr = document.createElement("tr");
    emptyTr.className = "lib-empty-row";
    emptyTr.innerHTML = `<td colspan="7">No materials match the current filter.</td>`;
    tbody.appendChild(emptyTr);
    updateLabBulkBar();
    return;
  }

  filtered.forEach(m => {
    const tr = document.createElement("tr");
    tr.className = "lib-table-row";
    const checked = state.selectedLabIds.has(m.id);
    const tierKey = (m.tier || "heart").toLowerCase();
    const tierCls = (tierKey === "top" || tierKey === "heart" || tierKey === "base") ? `tier-${tierKey}` : "tier-heart";
    tr.innerHTML = `
      <td><input type="checkbox" class="lib-row-check" data-id="${m.id}" ${checked ? "checked" : ""}></td>
      <td>
        <div style="font-weight:650;">${escapeHtml(m.name)}</div>
        ${m.notes ? `<div class="row-subtext">${escapeHtml(m.notes)}</div>` : ""}
      </td>
      <td>
        <span class="tier-badge ${tierCls}">${escapeHtml(tierKey.toUpperCase())}</span>
        <span class="meta-pill">${escapeHtml(m.category)}</span>
      </td>
      <td><span class="smiles-code-pill mono" title="${escapeHtml(m.smiles)}">${escapeHtml(m.smiles)}</span></td>
      <td>${m.mw ? m.mw.toFixed(2) : "—"}</td>
      <td>
        <div>${escapeHtml(m.cas_number || "—")}</div>
        <div class="row-subtext">${escapeHtml(m.supplier || "")}</div>
      </td>
      <td class="table-actions">
        <button type="button" class="btn-secondary btn-sm lib-use-btn" data-id="${m.id}">
          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>
          <span>Use</span>
        </button>
        <button type="button" class="btn-secondary btn-sm lib-edit-btn" data-id="${m.id}">Edit</button>
        <button type="button" class="btn-secondary btn-sm lib-del-btn" data-id="${m.id}">Delete</button>
      </td>
    `;
    tbody.appendChild(tr);
  });

  tbody.querySelectorAll(".lib-row-check").forEach(cb => {
    cb.addEventListener("change", () => {
      if (cb.checked) state.selectedLabIds.add(cb.dataset.id);
      else state.selectedLabIds.delete(cb.dataset.id);
      updateLabBulkBar();
    });
  });

  tbody.querySelectorAll(".lib-use-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const m = state.labMolecules.find(x => x.id === btn.dataset.id);
      if (m) openUseMaterialModal(m);
    });
  });

  tbody.querySelectorAll(".lib-edit-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const m = state.labMolecules.find(x => x.id === btn.dataset.id);
      if (m) openLabMaterialModal(m);
    });
  });

  tbody.querySelectorAll(".lib-del-btn").forEach(btn => {
    btn.addEventListener("click", async () => {
      if (!confirm("Delete this material from the Lab Library?")) return;
      await fetch(`/api/lab-molecules/${btn.dataset.id}`, { method: "DELETE" });
      state.selectedLabIds.delete(btn.dataset.id);
      await loadLabMolecules(document.getElementById("libSearchInput")?.value || "");
      updateLabBulkBar();
      showToast("Material deleted");
    });
  });
  updateLabBulkBar();
}

function updateLabBulkBar() {
  const bar = document.getElementById("libBulkBar");
  const cnt = document.getElementById("libSelectedCount");
  const selectAll = document.getElementById("libSelectAll");
  if (selectAll) {
    const visible = getFilteredLabMolecules();
    const visibleSelected = visible.filter(m => state.selectedLabIds.has(m.id)).length;
    selectAll.checked = visible.length > 0 && visibleSelected === visible.length;
    selectAll.indeterminate = visibleSelected > 0 && visibleSelected < visible.length;
  }
  if (!bar) return;
  if (state.selectedLabIds.size > 0) {
    bar.style.display = "flex";
    cnt.textContent = `${state.selectedLabIds.size} materials selected`;
  } else {
    bar.style.display = "none";
  }
}

function closeUseMaterialModal() {
  state.pendingUseMaterial = null;
  document.getElementById("useMaterialModal")?.classList.remove("open");
}

async function openUseMaterialModal(material) {
  state.pendingUseMaterial = material;
  const modal = document.getElementById("useMaterialModal");
  const preview = document.getElementById("useMatPreview");
  const searchInput = document.getElementById("useMatScentSearch");
  if (!modal) return;

  if (preview) {
    const tierKey = (material.tier || "heart").toLowerCase();
    const tierCls = (tierKey === "top" || tierKey === "heart" || tierKey === "base") ? `tier-${tierKey}` : "tier-heart";
    preview.innerHTML = `
      <div class="use-mat-preview-top">
        <span class="use-mat-preview-name">${escapeHtml(material.name)}</span>
        <span class="tier-badge ${tierCls}">${escapeHtml(tierKey.toUpperCase())}</span>
      </div>
      <div class="use-mat-preview-meta">
        <span>${escapeHtml(material.category || "Material")}</span>
        <span class="smiles-code-pill mono" title="${escapeHtml(material.smiles)}">${escapeHtml(material.smiles)}</span>
      </div>
    `;
  }

  if (searchInput) searchInput.value = "";
  if (!state.scentsList.length) {
    await loadScentsDashboard();
  }
  renderUseMaterialScentList("");
  modal.classList.add("open");
  setTimeout(() => searchInput?.focus(), 40);
}

function renderUseMaterialScentList(query = "") {
  const listEl = document.getElementById("useMatScentList");
  const material = state.pendingUseMaterial;
  if (!listEl || !material) return;
  listEl.innerHTML = "";

  const newBtn = document.createElement("button");
  newBtn.type = "button";
  newBtn.className = "use-mat-scent-item create-new";
  newBtn.innerHTML = `
    <div>
      <div class="use-mat-scent-title">+ Create New Formulation</div>
      <div class="use-mat-scent-sub">Start a fresh formulation anchored with ${escapeHtml(material.name)}</div>
    </div>
    <span class="meta-pill app">New</span>
  `;
  newBtn.addEventListener("click", () => {
    const mat = material;
    closeUseMaterialModal();
    state.currentScentId = null;
    state.scentName = `${mat.name} Accord`;
    state.scentDescription = "";
    state.applicationType = "fine_fragrance";
    state.gender = "unspecified";
    state.ageGroup = "unspecified";
    state.substrate = "blotter";
    state.calibrationMode = "multi_source";
    state.currentObserver = CALIBRATION_MODES[state.calibrationMode]?.observer_id || "western_perfumer";
    state.ingredients = [{
      name: mat.name,
      smiles: mat.smiles,
      ratio: 1.0,
      tier: mat.tier || "heart",
      locked: false,
      lab_molecule_id: mat.id,
      color: CHART_PALETTE[0]
    }];
    state.cachedTrajectory = null;
    state.cachedPhaseSegments = null;
    state.lastPredictionPayload = null;
    syncStudioInputsFromState();
    switchView("studio", false);
    switchCanvasPanel(getDefaultVisibleTab());
    fetchSimulationTrajectory();
    showToast(`Created new formulation with "${mat.name}"`);
  });
  listEl.appendChild(newBtn);

  const q = query.trim().toLowerCase();
  const matches = state.scentsList.filter(s => {
    if (!q) return true;
    const hay = `${s.name} ${APP_TYPE_LABELS[s.application_type] || s.application_type} ${s.summary_text || ""} ${(s.ingredient_names || []).join(" ")}`.toLowerCase();
    return hay.includes(q);
  });

  if (!matches.length) {
    const emptyMsg = document.createElement("div");
    emptyMsg.className = "row-subtext";
    emptyMsg.style.padding = "0.75rem 0.5rem";
    emptyMsg.style.textAlign = "center";
    emptyMsg.textContent = q ? "No saved formulations match your search." : "No saved formulations yet — create one above.";
    listEl.appendChild(emptyMsg);
    return;
  }

  matches.forEach(s => {
    const appLabel = APP_TYPE_LABELS[s.application_type] || s.application_type;
    const longevityTxt = s.longevity_hours > 0 ? `${s.longevity_hours.toFixed(1)} h` : "—";
    const alreadyPresent = (s.ingredient_names || []).some(
      n => n.toLowerCase() === material.name.toLowerCase()
    );

    const item = document.createElement("button");
    item.type = "button";
    item.className = "use-mat-scent-item";
    item.innerHTML = `
      <div style="min-width: 0;">
        <div class="use-mat-scent-title">${escapeHtml(s.name)}</div>
        <div class="use-mat-scent-sub">${escapeHtml(appLabel)} • ${s.ingredients_count} material${s.ingredients_count === 1 ? "" : "s"} • ${longevityTxt}</div>
      </div>
      ${alreadyPresent ? '<span class="use-mat-already-badge">Already added</span>' : '<span class="meta-pill">Add</span>'}
    `;
    item.addEventListener("click", async () => {
      const mat = material;
      closeUseMaterialModal();
      await openScentInStudio(s.id);
      const existsInStudio = state.ingredients.some(
        i => i.name.toLowerCase() === mat.name.toLowerCase()
      );
      if (existsInStudio) {
        showToast(`"${mat.name}" is already in "${s.name}"`);
      } else {
        addIngredientToStudio({
          name: mat.name,
          smiles: mat.smiles,
          tier: mat.tier,
          lab_molecule_id: mat.id
        });
        showToast(`Added "${mat.name}" to "${s.name}"`);
      }
    });
    listEl.appendChild(item);
  });
}

function openLabMaterialModal(existing = null) {
  state.editingLabId = existing ? existing.id : null;
  document.getElementById("labModalTitle").textContent = existing ? "Edit Lab Material" : "Register Lab Material";
  document.getElementById("labMatName").value = existing ? existing.name : "";
  document.getElementById("labMatSmiles").value = existing ? existing.smiles : "";
  document.getElementById("labMatTier").value = existing ? existing.tier : "heart";
  document.getElementById("labMatCategory").value = existing ? existing.category : "Custom Lab Material";
  document.getElementById("labMatCas").value = existing ? existing.cas_number : "";
  document.getElementById("labMatSupplier").value = existing ? existing.supplier : "";
  document.getElementById("labMatCost").value = existing && existing.cost_per_kg !== null ? existing.cost_per_kg : "";
  document.getElementById("labMatNotes").value = existing ? existing.notes : "";
  document.getElementById("smilesValidationInfo").textContent = "";
  document.getElementById("labModalError").style.display = "none";
  document.getElementById("labMaterialModal").classList.add("open");
}

function closeLabMaterialModal() {
  document.getElementById("labMaterialModal").classList.remove("open");
}

async function validateLabSmiles() {
  const smiles = document.getElementById("labMatSmiles").value.trim();
  const hint = document.getElementById("smilesValidationInfo");
  if (!smiles) {
    hint.textContent = "Enter a SMILES string first.";
    return;
  }
  hint.textContent = "Validating structure...";
  try {
    const resp = await fetch("/api/validate-smiles", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ smiles })
    });
    const data = await resp.json();
    if (!resp.ok || !data.valid) {
      hint.textContent = data.message || "Invalid SMILES syntax.";
      return;
    }
    document.getElementById("labMatSmiles").value = data.canonical_smiles;
    document.getElementById("labMatTier").value = data.suggested_tier;
    hint.textContent = `Valid: ${data.molecular_formula} • MW ${data.mw} g/mol • Est. BP ${data.bp_celsius}°C (${data.suggested_tier.toUpperCase()})`;
  } catch {
    hint.textContent = "Engine is still warming up; you can still save directly.";
  }
}

async function saveLabMaterial() {
  const errEl = document.getElementById("labModalError");
  const costVal = document.getElementById("labMatCost").value.trim();
  const payload = {
    name: document.getElementById("labMatName").value.trim(),
    smiles: document.getElementById("labMatSmiles").value.trim(),
    tier: document.getElementById("labMatTier").value,
    category: document.getElementById("labMatCategory").value.trim() || "Custom Lab Material",
    cas_number: document.getElementById("labMatCas").value.trim(),
    supplier: document.getElementById("labMatSupplier").value.trim(),
    cost_per_kg: costVal ? parseFloat(costVal) : null,
    notes: document.getElementById("labMatNotes").value.trim()
  };

  if (!payload.name || !payload.smiles) {
    errEl.textContent = "Material name and SMILES are required.";
    errEl.style.display = "block";
    return;
  }

  const url = state.editingLabId ? `/api/lab-molecules/${state.editingLabId}` : "/api/lab-molecules";
  const method = state.editingLabId ? "PUT" : "POST";
  const resp = await fetch(url, {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  const data = await resp.json();
  if (!resp.ok) {
    errEl.textContent = data.message || "Failed to save material.";
    errEl.style.display = "block";
    return;
  }
  closeLabMaterialModal();
  await loadLabMolecules(document.getElementById("libSearchInput")?.value || "");
  showToast(`Saved "${payload.name}" to Lab Library`);
}

// ---------------- Scents Dashboard ----------------

function updateDashboardKpis() {
  const elScents = document.getElementById("kpiTotalScents");
  const elMats = document.getElementById("kpiTotalMaterials");
  const elAvg = document.getElementById("kpiAvgLongevity");
  const elCats = document.getElementById("kpiAppCategories");
  if (elScents) elScents.textContent = String(state.scentsList.length);
  if (elMats) elMats.textContent = String(state.labMolecules.length);
  if (elAvg) {
    const valid = state.scentsList.filter(s => s.longevity_hours > 0);
    if (valid.length) {
      const avg = valid.reduce((a, b) => a + b.longevity_hours, 0) / valid.length;
      elAvg.textContent = `${avg.toFixed(1)} h`;
    } else {
      elAvg.textContent = "—";
    }
  }
  if (elCats) {
    const cats = new Set(state.scentsList.map(s => s.application_type).filter(Boolean));
    elCats.textContent = String(cats.size);
  }
}

async function loadScentsDashboard() {
  const q = document.getElementById("dashSearchInput")?.value || "";
  const application_type = document.getElementById("dashAppFilter")?.value || "all";
  const gender = document.getElementById("dashGenderFilter")?.value || "all";
  const age_group = document.getElementById("dashAgeFilter")?.value || "all";
  const substrate = document.getElementById("dashSubstrateFilter")?.value || "all";

  const params = new URLSearchParams({ q, application_type, gender, age_group, substrate });
  try {
    const resp = await fetch(`/api/scents?${params.toString()}`);
    const data = await resp.json();
    state.scentsList = data.scents || [];
    renderScentsDashboardTable();
    updateDashboardKpis();
  } catch (e) {
    console.error("Failed to load scents:", e);
  }
}

function openScentDetailsModal(s) {
  const modal = document.getElementById("scentDetailsModal");
  const title = document.getElementById("scentDetailsTitle");
  const body = document.getElementById("scentDetailsBody");
  const openBtn = document.getElementById("detailsOpenStudioBtn");
  if (!modal || !body) return;

  if (title) title.textContent = s.name;
  const noteChain = [s.summary_top, s.summary_heart, s.summary_base].filter(x => x && x !== "—").join(" → ") || "Not simulated yet";
  const updatedShort = s.updated_at ? s.updated_at.slice(0, 10) : "—";
  body.innerHTML = `
    ${s.description ? `<p style="margin:0;color:var(--muted-foreground);">${escapeHtml(s.description)}</p>` : ""}
    <div class="details-kv-grid">
      <div class="details-kv-box"><div class="details-kv-lbl">Application</div><div class="details-kv-val">${escapeHtml(APP_TYPE_LABELS[s.application_type] || s.application_type)}</div></div>
      <div class="details-kv-box"><div class="details-kv-lbl">Profile</div><div class="details-kv-val">${escapeHtml(GENDER_LABELS[s.gender] || "Unspecified")} • ${escapeHtml(AGE_LABELS[s.age_group] || "Unspecified")}</div></div>
      <div class="details-kv-box"><div class="details-kv-lbl">Substrate &amp; Longevity</div><div class="details-kv-val">${escapeHtml(s.substrate)} • ${s.longevity_hours > 0 ? `${s.longevity_hours.toFixed(1)} h` : "—"}</div></div>
      <div class="details-kv-box"><div class="details-kv-lbl">Last Updated</div><div class="details-kv-val">${escapeHtml(updatedShort)}</div></div>
    </div>
    <div class="details-kv-box">
      <div class="details-kv-lbl">Composition (${s.ingredients_count} materials)</div>
      <div class="details-kv-val">${escapeHtml((s.ingredient_names || []).join(", ") || "—")}</div>
    </div>
    <div class="details-kv-box">
      <div class="details-kv-lbl">Note Architecture</div>
      <div class="details-kv-val">${escapeHtml(noteChain)}</div>
    </div>
  `;
  if (openBtn) {
    openBtn.onclick = () => {
      modal.classList.remove("open");
      openScentInStudio(s.id);
    };
  }
  modal.classList.add("open");
}

function renderScentsDashboardTable() {
  const grid = document.getElementById("scentsTilesGrid");
  const empty = document.getElementById("dashEmptyState");
  const countMeta = document.getElementById("dashTilesCountMeta");
  if (!grid) return;
  grid.innerHTML = "";
  if (countMeta) countMeta.textContent = `${state.scentsList.length} formulation${state.scentsList.length === 1 ? "" : "s"}`;

  if (!state.scentsList.length) {
    if (empty) empty.style.display = "block";
    updateDashBulkBar();
    return;
  }
  if (empty) empty.style.display = "none";

  state.scentsList.forEach(s => {
    const tile = document.createElement("div");
    const checked = state.selectedScentIds.has(s.id);
    tile.className = "scent-tile" + (checked ? " selected" : "");
    const appLabel = APP_TYPE_LABELS[s.application_type] || s.application_type;
    const longevityTxt = s.longevity_hours > 0 ? `${s.longevity_hours.toFixed(1)} h` : "—";
    const subline = s.summary_text || s.description || `${s.ingredients_count} material${s.ingredients_count === 1 ? "" : "s"}`;
    const bgGraphHtml = (typeof buildTileEvolutionBgSvg === "function" && s.evolution_preview)
      ? buildTileEvolutionBgSvg(s.evolution_preview, s.id)
      : "";

    tile.innerHTML = `
      ${bgGraphHtml}
      <div class="tile-top-row">
        <div class="tile-title-left">
          <input type="checkbox" class="tile-row-check" data-id="${s.id}" ${checked ? "checked" : ""} title="Select formulation">
          <div style="min-width:0;flex:1;">
            <div class="tile-name">${escapeHtml(s.name)}</div>
          </div>
        </div>
        <div class="tile-actions-wrap">
          <button type="button" class="tile-menu-btn" title="More actions" aria-label="More actions">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="currentColor">
              <circle cx="12" cy="5" r="2"/><circle cx="12" cy="12" r="2"/><circle cx="12" cy="19" r="2"/>
            </svg>
          </button>
          <div class="tile-dropdown-menu">
            <button type="button" class="tile-menu-item tile-act-open">Open in Studio</button>
            <button type="button" class="tile-menu-item tile-act-details">View Details</button>
            <div class="tile-menu-sep"></div>
            <button type="button" class="tile-menu-item tile-act-pdf">Export PDF</button>
            <button type="button" class="tile-menu-item tile-act-json">Export JSON</button>
            <div class="tile-menu-sep"></div>
            <button type="button" class="tile-menu-item danger tile-act-del">Delete</button>
          </div>
        </div>
      </div>
      <div class="tile-subline">${escapeHtml(subline)}</div>
      <div class="tile-footer-row">
        <span>${escapeHtml(appLabel)}</span>
        <span>${s.ingredients_count} materials • ${longevityTxt}</span>
      </div>
    `;

    tile.addEventListener("click", (e) => {
      if (e.target.closest(".tile-row-check") || e.target.closest(".tile-actions-wrap")) return;
      openScentInStudio(s.id);
    });

    const cb = tile.querySelector(".tile-row-check");
    cb?.addEventListener("change", () => {
      if (cb.checked) state.selectedScentIds.add(s.id);
      else state.selectedScentIds.delete(s.id);
      tile.classList.toggle("selected", cb.checked);
      updateDashBulkBar();
    });

    const wrap = tile.querySelector(".tile-actions-wrap");
    const menuBtn = tile.querySelector(".tile-menu-btn");
    menuBtn?.addEventListener("click", (e) => {
      e.stopPropagation();
      const wasOpen = wrap.classList.contains("open");
      document.querySelectorAll(".tile-actions-wrap.open").forEach(w => w.classList.remove("open"));
      if (!wasOpen) wrap.classList.add("open");
    });

    tile.querySelector(".tile-act-open")?.addEventListener("click", (e) => {
      e.stopPropagation();
      wrap.classList.remove("open");
      openScentInStudio(s.id);
    });
    tile.querySelector(".tile-act-details")?.addEventListener("click", (e) => {
      e.stopPropagation();
      wrap.classList.remove("open");
      openScentDetailsModal(s);
    });
    tile.querySelector(".tile-act-pdf")?.addEventListener("click", async (e) => {
      e.stopPropagation();
      wrap.classList.remove("open");
      try {
        const resp = await fetch(`/api/scents/${s.id}/native-save/pdf`);
        const res = await resp.json();
        if (res.status === "saved") showToast(`PDF saved to ${res.path}`);
        else if (res.status === "error") showToast(res.message || "PDF export failed");
      } catch {
        showToast("PDF export failed");
      }
    });
    tile.querySelector(".tile-act-json")?.addEventListener("click", async (e) => {
      e.stopPropagation();
      wrap.classList.remove("open");
      try {
        const resp = await fetch(`/api/scents/${s.id}/native-save/json`);
        const res = await resp.json();
        if (res.status === "saved") showToast(`JSON saved to ${res.path}`);
        else if (res.status === "error") showToast(res.message || "JSON export failed");
      } catch {
        showToast("JSON export failed");
      }
    });
    tile.querySelector(".tile-act-del")?.addEventListener("click", async (e) => {
      e.stopPropagation();
      wrap.classList.remove("open");
      if (!confirm("Delete this saved formulation?")) return;
      await fetch(`/api/scents/${s.id}`, { method: "DELETE" });
      state.selectedScentIds.delete(s.id);
      await loadScentsDashboard();
      showToast("Formulation deleted");
    });

    grid.appendChild(tile);
  });

  if (!window._tileMenuOutsideWired) {
    window._tileMenuOutsideWired = true;
    document.addEventListener("click", () => {
      document.querySelectorAll(".tile-actions-wrap.open").forEach(w => w.classList.remove("open"));
    });
  }

  updateDashBulkBar();
}

function updateDashBulkBar() {
  const bar = document.getElementById("dashBulkBar");
  const cnt = document.getElementById("dashSelectedCount");
  const selectAll = document.getElementById("dashSelectAll");
  if (selectAll) {
    const total = state.scentsList.length;
    const selected = state.selectedScentIds.size;
    selectAll.checked = total > 0 && selected === total;
    selectAll.indeterminate = selected > 0 && selected < total;
  }
  if (!bar) return;
  if (state.selectedScentIds.size > 0) {
    bar.style.display = "flex";
    cnt.textContent = `${state.selectedScentIds.size} formulation(s) selected`;
  } else {
    bar.style.display = "none";
  }
}

async function openScentInStudio(scentId) {
  const resp = await fetch(`/api/scents/${scentId}`);
  const data = await resp.json();
  if (!resp.ok || !data.scent) {
    showToast("Failed to load formulation");
    return;
  }
  const s = data.scent;
  state.currentScentId = s.id;
  state.scentName = s.name;
  state.scentDescription = s.description || "";
  state.applicationType = s.application_type || "fine_fragrance";
  state.gender = s.gender || "unspecified";
  state.ageGroup = s.age_group || "unspecified";
  state.substrate = s.substrate || "blotter";
  state.calibrationMode = s.observer_id || "multi_source";
  state.currentObserver = CALIBRATION_MODES[state.calibrationMode]?.observer_id || "western_perfumer";
  state.ingredients = (s.ingredients || []).map((ing, idx) => ({
    ...ing,
    locked: Boolean(ing.locked),
    color: CHART_PALETTE[idx % CHART_PALETTE.length]
  }));

  syncStudioInputsFromState();
  switchView("studio", false);
  switchCanvasPanel(getDefaultVisibleTab());

  if (s.last_prediction) {
    state.pendingInferenceAfterBoot = false;
    applyPredictionData(s.last_prediction);
  } else {
    fetchSimulationTrajectory();
  }
}

function createNewBlankScent() {
  state.currentScentId = null;
  state.scentName = "Untitled Formulation";
  state.scentDescription = "";
  state.applicationType = "fine_fragrance";
  state.gender = "unspecified";
  state.ageGroup = "unspecified";
  state.substrate = "blotter";
  state.calibrationMode = "multi_source";
  state.ingredients = [
    { name: "Limonene", smiles: "CC1=CCC(CC1)C(=C)C", ratio: 0.50, tier: "top", locked: false, color: CHART_PALETTE[0] },
    { name: "Linalool", smiles: "CC(=CCCC(C)(C=C)O)C", ratio: 0.35, tier: "heart", locked: false, color: CHART_PALETTE[1] },
    { name: "Coumarin", smiles: "O=C1OC2=CC=CC=C2C=C1", ratio: 0.15, tier: "base", locked: false, color: CHART_PALETTE[2] }
  ];
  state.cachedTrajectory = null;
  state.lastPredictionPayload = null;
  syncStudioInputsFromState();
  switchView("studio", false);
  switchCanvasPanel(getDefaultVisibleTab());
  fetchSimulationTrajectory();
}

function syncStudioInputsFromState() {
  document.getElementById("scentNameInput").value = state.scentName;
  document.getElementById("scentDescInput").value = state.scentDescription;
  document.getElementById("scentAppType").value = state.applicationType;
  document.getElementById("scentGender").value = state.gender;
  document.getElementById("scentAgeGroup").value = state.ageGroup;
  document.getElementById("observerSelect").value = state.calibrationMode;

  document.querySelectorAll("#substrateChips .seg-btn").forEach(btn => {
    btn.classList.toggle("active", btn.dataset.substrate === state.substrate);
  });
  updateConfigSummaryPill();
  renderIngredients();
}

function updateConfigSummaryPill() {
  const pill = document.getElementById("configPillSummary");
  if (!pill) return;
  const parts = [APP_TYPE_LABELS[state.applicationType] || state.applicationType];
  if (state.gender !== "unspecified") parts.push(GENDER_LABELS[state.gender] || state.gender);
  if (state.ageGroup !== "unspecified") parts.push(AGE_LABELS[state.ageGroup] || state.ageGroup);
  parts.push(state.substrate.charAt(0).toUpperCase() + state.substrate.slice(1));
  pill.textContent = parts.join(" • ");
}

// ---------------- Studio Composer ----------------

function renderIngredients() {
  const list = document.getElementById("ingredientsList");
  const badge = document.getElementById("ingCountBadge");
  if (!list) return;
  list.innerHTML = "";
  if (badge) badge.textContent = `${state.ingredients.length} Material${state.ingredients.length === 1 ? "" : "s"}`;

  state.ingredients.forEach((ing, idx) => {
    const pct = Math.round(ing.ratio * 1000) / 10;
    const card = document.createElement("div");
    card.className = "ingredient-card";
    card.innerHTML = `
      <div class="ing-top-row">
        <div class="ing-name-wrap">
          <span class="ing-color-dot" style="background:${ing.color || CHART_PALETTE[idx % CHART_PALETTE.length]};"></span>
          <span class="ing-name" title="${escapeHtml(ing.smiles)}">${escapeHtml(ing.name)}</span>
          <span class="ing-tier-tag">${escapeHtml(ing.tier || "heart")}</span>
        </div>
        <div class="ing-controls">
          <button type="button" class="ing-icon-btn ing-up" data-idx="${idx}" title="Move up">↑</button>
          <button type="button" class="ing-icon-btn ing-down" data-idx="${idx}" title="Move down">↓</button>
          <button type="button" class="ing-icon-btn ing-lock ${ing.locked ? "locked" : ""}" data-idx="${idx}" title="Lock ratio">${ing.locked ? "🔒" : "🔓"}</button>
          <button type="button" class="ing-icon-btn ing-del" data-idx="${idx}" title="Remove">✕</button>
        </div>
      </div>
      <div class="ing-slider-row">
        <input type="range" class="ing-slider" min="1" max="100" step="0.5" value="${pct}" data-idx="${idx}">
        <input type="number" class="ing-pct-input" min="0.5" max="100" step="0.5" value="${pct}" data-idx="${idx}">
      </div>
    `;
    list.appendChild(card);
  });

  list.querySelectorAll(".ing-slider, .ing-pct-input").forEach(inp => {
    inp.addEventListener("input", () => {
      const idx = parseInt(inp.dataset.idx, 10);
      const val = Math.max(0.5, Math.min(100, parseFloat(inp.value) || 0.5)) / 100.0;
      onIngredientRatioChange(idx, val, inp.classList.contains("ing-slider") ? "slider" : "number");
      scheduleSimulationTrajectory(280);
    });
    inp.addEventListener("change", () => {
      scheduleSimulationTrajectory(40);
    });
  });
  list.querySelectorAll(".ing-lock").forEach(btn => {
    btn.addEventListener("click", () => {
      const idx = parseInt(btn.dataset.idx, 10);
      state.ingredients[idx].locked = !state.ingredients[idx].locked;
      renderIngredients();
    });
  });
  list.querySelectorAll(".ing-up").forEach(btn => {
    btn.addEventListener("click", () => moveIngredient(parseInt(btn.dataset.idx, 10), -1));
  });
  list.querySelectorAll(".ing-down").forEach(btn => {
    btn.addEventListener("click", () => moveIngredient(parseInt(btn.dataset.idx, 10), 1));
  });
  list.querySelectorAll(".ing-del").forEach(btn => {
    btn.addEventListener("click", () => {
      if (state.ingredients.length <= 1) return;
      state.ingredients.splice(parseInt(btn.dataset.idx, 10), 1);
      normalizeRatios();
      renderIngredients();
      scheduleSimulationTrajectory(80);
    });
  });
}

function moveIngredient(idx, delta) {
  const target = idx + delta;
  if (target < 0 || target >= state.ingredients.length) return;
  const [item] = state.ingredients.splice(idx, 1);
  state.ingredients.splice(target, 0, item);
  renderIngredients();
}

function normalizeRatios() {
  const sum = state.ingredients.reduce((a, b) => a + b.ratio, 0) || 1;
  state.ingredients.forEach(i => { i.ratio = i.ratio / sum; });
}

function onIngredientRatioChange(changedIdx, newRatio, source = "slider") {
  const n = state.ingredients.length;
  if (n === 1) {
    state.ingredients[0].ratio = 1.0;
    renderIngredients();
    return;
  }
  const lockedSum = state.ingredients.reduce((acc, ing, idx) => (idx !== changedIdx && ing.locked) ? acc + ing.ratio : acc, 0);
  const maxAllowed = Math.max(0.01, 1.0 - lockedSum);
  state.ingredients[changedIdx].ratio = Math.min(newRatio, maxAllowed);

  const unlockedOthers = state.ingredients.filter((ing, idx) => idx !== changedIdx && !ing.locked);
  const remTarget = Math.max(0.0, 1.0 - state.ingredients[changedIdx].ratio - lockedSum);
  const prevOthersSum = unlockedOthers.reduce((a, b) => a + b.ratio, 0);
  if (unlockedOthers.length > 0) {
    unlockedOthers.forEach(ing => {
      ing.ratio = prevOthersSum > 0 ? (ing.ratio / prevOthersSum) * remTarget : (remTarget / unlockedOthers.length);
    });
  }
  const list = document.getElementById("ingredientsList");
  list?.querySelectorAll(".ing-slider").forEach((el, i) => {
    if (i !== changedIdx || source !== "slider") {
      el.value = Math.round(state.ingredients[i].ratio * 1000) / 10;
    }
  });
  list?.querySelectorAll(".ing-pct-input").forEach((el, i) => {
    if (i !== changedIdx || source !== "number") {
      el.value = Math.round(state.ingredients[i].ratio * 1000) / 10;
    }
  });
}

function addIngredientToStudio(mat) {
  const existing = state.ingredients.find(i => i.name.toLowerCase() === mat.name.toLowerCase());
  if (existing) {
    showToast(`"${mat.name}" is already in the formula`);
    return;
  }
  const share = 1.0 / (state.ingredients.length + 1);
  state.ingredients.forEach(i => { i.ratio *= (1.0 - share); });
  state.ingredients.push({
    name: mat.name,
    smiles: mat.smiles,
    ratio: share,
    tier: mat.tier || "heart",
    locked: false,
    lab_molecule_id: mat.lab_molecule_id || null,
    color: CHART_PALETTE[state.ingredients.length % CHART_PALETTE.length]
  });
  renderIngredients();
  scheduleSimulationTrajectory(80);
}

// ---------------- Prediction & Time Scrubber ----------------

let _simDebounceTimer = null;
function scheduleSimulationTrajectory(delayMs = 280) {
  if (!state.engineReady) {
    state.pendingInferenceAfterBoot = true;
    const statusPill = document.getElementById("predictStatusBadge");
    if (statusPill) {
      statusPill.textContent = `Engine loading (${state.engineProgress}%)`;
      statusPill.style.display = "inline-block";
    }
    return;
  }
  clearTimeout(_simDebounceTimer);
  _simDebounceTimer = setTimeout(() => {
    fetchSimulationTrajectory();
  }, delayMs);
}

async function fetchSimulationTrajectory(options = {}) {
  if (!state.ingredients.length) return;
  if (!state.engineReady) {
    state.pendingInferenceAfterBoot = true;
    const statusPill = document.getElementById("predictStatusBadge");
    if (statusPill) {
      statusPill.textContent = `Engine loading (${state.engineProgress}%)`;
      statusPill.style.display = "inline-block";
    }
    if (options && options.userInitiated) {
      showToast(`Model is still loading (${state.engineProgress}%) — live inference will run automatically at 100%.`);
    }
    return;
  }
  if (state.activeAbortController) state.activeAbortController.abort();
  state.activeAbortController = new AbortController();

  const overlay = document.getElementById("chartLoadingOverlay");
  const statusPill = document.getElementById("predictStatusBadge");
  if (overlay) overlay.classList.add("visible");
  if (statusPill) {
    statusPill.textContent = "Computing...";
    statusPill.style.display = "inline-block";
  }

  try {
    const resp = await fetch("/api/trajectory", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: state.activeAbortController.signal,
      body: JSON.stringify({
        formula: state.ingredients.map(i => ({ name: i.name, ratio: i.ratio, smiles: i.smiles })),
        dynamic_timeline: true,
        substrate: state.substrate,
        observer_id: state.calibrationMode,
        calibration_mode: state.calibrationMode
      })
    });
    const data = await resp.json();
    if (!resp.ok || data.status !== "success") {
      showToast(data.message || "Simulation failed — verify engine status");
      return;
    }
    applyPredictionData(data);
    if (statusPill) statusPill.textContent = "Updated";
    scheduleAutoSave(350);
  } catch (e) {
    if (e.name !== "AbortError") {
      showToast("Engine is warming up — please try again shortly.");
    }
  } finally {
    if (overlay) overlay.classList.remove("visible");
  }
}

function applyPredictionData(data) {
  state.lastPredictionPayload = data;
  state.cachedTrajectory = data.trajectory || null;
  state.cachedPhaseSegments = data.phase_segments || null;
  if (Array.isArray(data.time_points) && data.time_points.length > 0) {
    TIME_STEPS = data.time_points.map(Number);
  } else {
    TIME_STEPS = [...DEFAULT_TIME_STEPS];
  }
  const slider = document.getElementById("timeSlider");
  if (slider) {
    slider.max = Math.max(0, TIME_STEPS.length - 1);
    state.currentTimeIndex = Math.min(state.currentTimeIndex, TIME_STEPS.length - 1);
    slider.value = state.currentTimeIndex;
  }

  const obsLabel = CALIBRATION_MODES[state.calibrationMode]?.label || state.calibrationMode;
  const tlObs = document.getElementById("timelineObserverName");
  if (tlObs) tlObs.textContent = obsLabel;

  renderScentEvolutionGraph();
  renderVaporOccupancyGraph();
  renderMultiDescriptorGraph();
  renderDrydownTimelineTable();
  updateDisplayForCurrentTime();
}

let _autoSaveTimer = null;
function scheduleAutoSave(delayMs = 400) {
  if (!state.autoSave) return;
  clearTimeout(_autoSaveTimer);
  _autoSaveTimer = setTimeout(() => {
    saveCurrentScent(true);
  }, delayMs);
}

function setTimeIndex(idx) {
  if (idx < 0 || idx >= TIME_STEPS.length) return;
  state.currentTimeIndex = idx;
  const slider = document.getElementById("timeSlider");
  if (slider) slider.value = idx;
  updateDisplayForCurrentTime();
  renderActiveCanvasPanelCharts();
}

function updateDisplayForCurrentTime() {
  const tHr = TIME_STEPS[state.currentTimeIndex];
  const data = getTrajectorySnapshot(tHr);
  const meta = document.getElementById("canvasActiveTimeMeta");
  if (meta && tHr !== undefined) meta.textContent = `t = ${Number(tHr).toFixed(2)} h`;
  const td = document.getElementById("timeDisplay");
  if (td && tHr !== undefined) td.textContent = `t = ${Number(tHr).toFixed(2)} h`;
  if (!data) return;

  renderHeadspaceBars(data.occupancy_weights || {}, data.component_physical_states || {});
  document.getElementById("mucusConcVal").textContent = data.mucus_log10_c !== undefined ? data.mucus_log10_c.toFixed(2) : "—";
  const emiss = data.total_headspace_emission_ug_s || 0;
  document.getElementById("emissionVal").textContent = emiss >= 0.005 ? `${emiss.toFixed(3)} µg/s` : `${(emiss * 1000).toFixed(1)} ng/s`;
  document.getElementById("autoxVal").textContent = `${((data.autoxidation_level || 0) * 100).toFixed(1)}%`;
  document.getElementById("dominantVal").textContent = data.dominant_component || "—";

  if (Array.isArray(data.z_manifold)) {
    state.zManifoldVector = new Float32Array(data.z_manifold);
    drawManifoldCanvas();
  }
  renderConformalTags(tHr, data);
}

// ---------------- Save & Export (JSON + Native Rust PDF) ----------------

async function saveCurrentScent(quiet = false) {
  const name = document.getElementById("scentNameInput").value.trim() || "Untitled Formulation";
  const summary = state.lastComputedSummary || { top: "", heart: "", base: "", summaryText: "", longevity: 0 };
  const payload = {
    id: state.currentScentId,
    name,
    description: document.getElementById("scentDescInput").value.trim(),
    application_type: document.getElementById("scentAppType").value,
    gender: document.getElementById("scentGender").value,
    age_group: document.getElementById("scentAgeGroup").value,
    substrate: state.substrate,
    observer_id: state.calibrationMode,
    ingredients: state.ingredients.map(i => ({
      name: i.name,
      smiles: i.smiles,
      ratio: i.ratio,
      tier: i.tier || "heart",
      locked: Boolean(i.locked),
      lab_molecule_id: i.lab_molecule_id || null
    })),
    summary_top: summary.top || "",
    summary_heart: summary.heart || "",
    summary_base: summary.base || "",
    summary_text: summary.summaryText || "",
    longevity_hours: summary.longevity || 0,
    last_prediction: state.lastPredictionPayload
  };

  const resp = await fetch("/api/scents", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  const data = await resp.json();
  if (!resp.ok || !data.scent) {
    if (!quiet) showToast(data.message || "Failed to save formulation");
    return;
  }
  state.currentScentId = data.scent.id;
  state.scentName = data.scent.name;
  const statusPill = document.getElementById("predictStatusBadge");
  if (quiet) {
    if (statusPill) {
      statusPill.textContent = "Auto-saved";
      statusPill.style.display = "inline-block";
    }
  } else {
    showToast(`Saved "${data.scent.name}"`);
  }
}

async function exportCurrentJson() {
  const name = document.getElementById("scentNameInput").value.trim() || "aurasense_scent";
  const bundle = {
    name,
    description: document.getElementById("scentDescInput").value.trim(),
    application_type: document.getElementById("scentAppType").value,
    gender: document.getElementById("scentGender").value,
    age_group: document.getElementById("scentAgeGroup").value,
    substrate: state.substrate,
    calibration_mode: state.calibrationMode,
    ingredients: state.ingredients,
    note_summary: state.lastComputedSummary || null,
    prediction: state.lastPredictionPayload || null
  };
  await saveJsonWithPrompt(bundle, `${name.replace(/\W+/g, "_")}.json`);
}

async function exportCurrentPdf() {
  const name = document.getElementById("scentNameInput").value.trim() || "Formulation Dossier";
  const summary = state.lastComputedSummary || { top: "", heart: "", base: "", summaryText: "", longevity: 0 };
  const payload = {
    name,
    description: document.getElementById("scentDescInput").value.trim(),
    application_type: document.getElementById("scentAppType").value,
    gender: document.getElementById("scentGender").value,
    age_group: document.getElementById("scentAgeGroup").value,
    substrate: state.substrate,
    observer_id: state.calibrationMode,
    ingredients: state.ingredients.map(i => ({
      name: i.name,
      smiles: i.smiles,
      ratio: i.ratio,
      tier: i.tier || "heart",
      locked: Boolean(i.locked),
      lab_molecule_id: i.lab_molecule_id || null
    })),
    summary_top: summary.top || "",
    summary_heart: summary.heart || "",
    summary_base: summary.base || "",
    summary_text: summary.summaryText || "",
    longevity_hours: summary.longevity || 0,
    prediction: state.lastPredictionPayload
  };

  try {
    const resp = await fetch("/api/native/save-pdf", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const res = await resp.json();
    if (!resp.ok || res.status === "error") {
      showToast(res.message || "Failed to generate PDF report");
      return;
    }
    if (res.status === "saved") {
      showToast(`PDF saved to ${res.path}`);
    }
  } catch {
    showToast("Failed to export PDF report");
  }
}

async function saveJsonWithPrompt(objOrText, filename) {
  let dataObj = objOrText;
  if (typeof objOrText === "string") {
    try { dataObj = JSON.parse(objOrText); } catch { dataObj = { raw: objOrText }; }
  }
  try {
    const resp = await fetch("/api/native/save-json", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ filename, data: dataObj })
    });
    const res = await resp.json();
    if (!resp.ok || res.status === "error") {
      showToast(res.message || "Failed to export JSON");
      return;
    }
    if (res.status === "saved") {
      showToast(`Saved to ${res.path}`);
    }
  } catch {
    showToast("Failed to export JSON");
  }
}

function downloadBlob(content, filename) {
  saveJsonWithPrompt(content, filename);
}

// ---------------- Batch Multi-Scent Suite ----------------

function initBatchSuite() {
  const obsList = document.getElementById("batchObserverList");
  if (obsList) {
    obsList.innerHTML = "";
    PREDEFINED_OBSERVERS.forEach(obs => {
      const label = document.createElement("label");
      label.className = "batch-obs-card";
      label.innerHTML = `
        <input type="checkbox" class="batch-obs-cb" value="${obs.id}" data-type="${obs.type}" checked>
        <div><b>${obs.name}</b><div style="font-size:0.68rem;color:var(--muted-foreground);">${obs.badge}</div></div>
      `;
      obsList.appendChild(label);
    });
    obsList.querySelectorAll(".batch-obs-cb").forEach(cb => cb.addEventListener("change", updateBatchObsCount));
    updateBatchObsCount();
  }

  document.querySelectorAll(".btn-obs-filter").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".btn-obs-filter").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      const f = btn.dataset.filter;
      document.querySelectorAll(".batch-obs-cb").forEach(cb => {
        if (f === "all") cb.checked = true;
        else if (f === "clear") cb.checked = false;
        else if (f === "perfumers") cb.checked = cb.dataset.type.includes("perfumer");
        else if (f === "dream") cb.checked = cb.dataset.type.includes("dream");
        else if (f === "anosmic") cb.checked = cb.dataset.type.includes("anosmic");
      });
      updateBatchObsCount();
    });
  });

  document.querySelectorAll(".batch-sample-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const sample = BATCH_SAMPLES[btn.dataset.sample];
      if (sample) document.getElementById("batchJsonInput").value = JSON.stringify(sample, null, 2);
    });
  });

  document.getElementById("batchFileInput")?.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = ev => { document.getElementById("batchJsonInput").value = ev.target.result; };
    reader.readAsText(file);
  });

  document.querySelectorAll(".batch-tab").forEach(tab => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".batch-tab").forEach(t => t.classList.remove("active"));
      tab.classList.add("active");
      document.querySelectorAll(".batch-tab-content").forEach(c => c.classList.remove("active"));
      const map = { matrix: "tabMatrixContent", biophysics: "tabBiophysicsContent", "raw-json": "tabRawJsonContent" };
      document.getElementById(map[tab.dataset.tab])?.classList.add("active");
    });
  });

  document.getElementById("batchJsonInput").value = JSON.stringify(BATCH_SAMPLES.suite5, null, 2);
  document.getElementById("runBatchEvalBtn")?.addEventListener("click", runBatchEvaluation);
  document.getElementById("batchSaveAllBtn")?.addEventListener("click", saveAllBatchToDashboard);
  document.getElementById("applyToStudioBtn")?.addEventListener("click", applyActiveBatchTestToStudio);
  document.getElementById("downloadBatchJsonBtn")?.addEventListener("click", () => {
    if (state.lastBatchResponse) {
      downloadBlob(JSON.stringify(state.lastBatchResponse, null, 2), "aurasense_batch_results.json", "application/json");
    }
  });
}

function updateBatchObsCount() {
  const cbs = document.querySelectorAll(".batch-obs-cb:checked");
  const el = document.getElementById("selectedObsCount");
  if (el) el.textContent = cbs.length;
}

async function runBatchEvaluation() {
  if (!state.engineReady) {
    showToast(`Model is still loading (${state.engineProgress}%) — batch evaluation unlocks at 100%.`);
    return;
  }
  const raw = document.getElementById("batchJsonInput").value.trim();
  let parsed;
  try {
    parsed = JSON.parse(raw);
  } catch (e) {
    showToast(`Invalid JSON: ${e.message}`);
    return;
  }
  const observers = Array.from(document.querySelectorAll(".batch-obs-cb:checked")).map(cb => cb.value);
  if (!observers.length) {
    showToast("Select at least one observer");
    return;
  }

  const btn = document.getElementById("runBatchEvalBtn");
  btn.disabled = true;
  btn.textContent = "Evaluating...";

  try {
    const isSuiteArray = Array.isArray(parsed) && parsed.length > 0 && typeof parsed[0] === "object" && ("formula" in parsed[0] || "components" in parsed[0]);
    const evalBody = isSuiteArray
      ? { tests: parsed, substrate: document.getElementById("batchSubstrateSelect").value, observers }
      : (Array.isArray(parsed)
          ? { formula: parsed, substrate: document.getElementById("batchSubstrateSelect").value, observers }
          : { ...parsed, substrate: parsed.substrate || document.getElementById("batchSubstrateSelect").value, observers: parsed.observers || observers });

    const resp = await fetch("/api/evaluate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(evalBody)
    });
    const data = await resp.json();
    if (!resp.ok || data.status !== "success") {
      showToast(data.message || "Batch evaluation failed");
      return;
    }
    state.lastBatchResponse = data;
    state.lastBatchSourceInput = parsed;
    state.activeBatchTestIdx = 0;
    renderBatchResults(data);
    document.getElementById("batchSaveAllBtn").style.display = "inline-flex";
  } catch (e) {
    showToast(`Batch error: ${e.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run Batch Evaluation";
  }
}

function renderBatchResults(data) {
  document.getElementById("batchResultsWrap").style.display = "block";
  const suiteNav = document.getElementById("batchSuiteNav");
  const pillsWrap = document.getElementById("suitePillsWrap");
  const tests = data.eval_type === "multi_test_suite" ? (data.tests || []) : [data];

  if (tests.length > 1) {
    suiteNav.style.display = "flex";
    document.getElementById("suiteCountBadge").textContent = `${tests.length} Scents`;
    pillsWrap.innerHTML = "";
    tests.forEach((t, idx) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = `suite-pill-btn ${idx === state.activeBatchTestIdx ? "active" : ""}`;
      b.textContent = t.test_id || `Formulation ${idx + 1}`;
      b.addEventListener("click", () => {
        state.activeBatchTestIdx = idx;
        renderBatchResults(state.lastBatchResponse);
      });
      pillsWrap.appendChild(b);
    });
  } else {
    suiteNav.style.display = "none";
  }

  const activeTest = tests[state.activeBatchTestIdx] || tests[0];
  if (!activeTest) return;

  // Matrix table
  const times = (activeTest.time_points || []).map(t => Number(t).toFixed(2));
  const matrix = activeTest.perceptual_observer_matrix || {};
  let mHtml = `<table class="data-table"><thead><tr><th>Observer</th>${times.map(t => `<th>${t}h</th>`).join("")}</tr></thead><tbody>`;
  Object.entries(matrix).forEach(([obsId, info]) => {
    const tl = info.timeline || {};
    mHtml += `<tr><td><b>${escapeHtml(info.display_name || obsId)}</b></td>${times.map(t => {
      const tags = tl[t] || [];
      return `<td>${tags.length ? tags.slice(0, 3).map(x => `<span class="timeline-tag-chip">${escapeHtml(x)}</span>`).join(" ") : '<span class="no-tags-chip">—</span>'}</td>`;
    }).join("")}</tr>`;
  });
  mHtml += "</tbody></table>";
  document.getElementById("matrixTableWrap").innerHTML = mHtml;

  // Biophysics table
  const bio = activeTest.biophysics_telemetry || {};
  let bHtml = `<table class="data-table"><thead><tr><th>Time</th><th>Dominant Vapor</th><th>log₁₀ C_mucus</th><th>Flux (ug/s)</th><th>Autoxidation</th></tr></thead><tbody>`;
  Object.entries(bio).forEach(([tKey, row]) => {
    bHtml += `<tr><td><b>${tKey}h</b></td><td>${escapeHtml(row.dominant_component || "—")}</td><td>${row.mucus_log10_c ?? "—"}</td><td>${row.total_headspace_emission_ug_s ?? "—"}</td><td>${((row.autoxidation_level || 0) * 100).toFixed(1)}%</td></tr>`;
  });
  bHtml += "</tbody></table>";
  document.getElementById("biophysicsTableWrap").innerHTML = bHtml;
  document.getElementById("rawJsonViewer").textContent = JSON.stringify(activeTest, null, 2);
}

function applyActiveBatchTestToStudio() {
  if (!state.lastBatchResponse) return;
  const tests = state.lastBatchResponse.eval_type === "multi_test_suite"
    ? (state.lastBatchResponse.tests || [])
    : [state.lastBatchResponse];
  const t = tests[state.activeBatchTestIdx] || tests[0];
  if (!t || !t.formula_input) return;

  state.currentScentId = null;
  state.scentName = t.test_id || "Imported Batch Formulation";
  state.scentDescription = t.description || "";
  state.substrate = t.substrate || "blotter";
  state.ingredients = t.formula_input.map((ing, idx) => ({
    name: ing.name,
    smiles: ing.smiles,
    ratio: Number(ing.ratio || 0.25),
    tier: "heart",
    locked: false,
    color: CHART_PALETTE[idx % CHART_PALETTE.length]
  }));
  normalizeRatios();
  syncStudioInputsFromState();
  switchView("studio");
  switchCanvasPanel(getDefaultVisibleTab());
  fetchSimulationTrajectory();
}

async function saveAllBatchToDashboard() {
  if (!state.lastBatchResponse) return;
  const tests = state.lastBatchResponse.eval_type === "multi_test_suite"
    ? (state.lastBatchResponse.tests || [])
    : [state.lastBatchResponse];
  const srcArr = Array.isArray(state.lastBatchSourceInput) ? state.lastBatchSourceInput : [];

  let saved = 0;
  for (let i = 0; i < tests.length; i++) {
    const t = tests[i];
    const srcMeta = srcArr[i] && typeof srcArr[i] === "object" ? srcArr[i] : {};
    const ings = (t.formula_input || []).map(x => ({
      name: x.name,
      smiles: x.smiles,
      ratio: Number(x.ratio || 0.25),
      tier: "heart",
      locked: false
    }));
    if (!ings.length) continue;

    await fetch("/api/scents", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: t.test_id || `Batch Scent ${i + 1}`,
        description: t.description || "",
        application_type: srcMeta.application_type || "fine_fragrance",
        gender: srcMeta.gender || "unspecified",
        age_group: srcMeta.age_group || "unspecified",
        substrate: t.substrate || "blotter",
        observer_id: "multi_source",
        ingredients: ings,
        summary_top: "",
        summary_heart: "",
        summary_base: t.dominant_drydown_component || "",
        summary_text: `Batch evaluated (${ings.length} ingredients)`,
        longevity_hours: 24.0
      })
    });
    saved++;
  }
  showToast(`Saved ${saved} formulation(s) to Dashboard`);
}

function escapeHtml(str) {
  return String(str || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

// ---------------- App Bootstrap ----------------

function initApp() {
  initTheme();
  syncInferenceControlsLock();
  pollEngineHealth();
  loadLabMolecules();
  loadScentsDashboard();
  initBatchSuite();

  // VS Code-style Draggable & Customizable Canvas Tabs
  initStudioTabsCustomization();

  // Dashboard & Sub-view Navigation Events (No top nav bar)
  document.getElementById("dashNewScentBtn")?.addEventListener("click", createNewBlankScent);
  document.getElementById("dashEmptyNewBtn")?.addEventListener("click", createNewBlankScent);
  document.getElementById("dashOpenLibraryBtn")?.addEventListener("click", () => switchView("library"));
  document.getElementById("dashImportBatchBtn")?.addEventListener("click", () => switchView("batch"));
  document.getElementById("studioBackToDashBtn")?.addEventListener("click", () => switchView("dashboard"));
  document.getElementById("libBackToDashBtn")?.addEventListener("click", () => switchView("dashboard"));
  document.getElementById("batchBackToDashBtn")?.addEventListener("click", () => switchView("dashboard"));
  ["dashSearchInput", "dashAppFilter", "dashGenderFilter", "dashAgeFilter", "dashSubstrateFilter"].forEach(id => {
    document.getElementById(id)?.addEventListener("input", loadScentsDashboard);
    document.getElementById(id)?.addEventListener("change", loadScentsDashboard);
  });

  document.getElementById("dashSelectAll")?.addEventListener("change", (e) => {
    if (e.target.checked) state.scentsList.forEach(s => state.selectedScentIds.add(s.id));
    else state.selectedScentIds.clear();
    renderScentsDashboardTable();
  });

  document.getElementById("dashBulkDeleteBtn")?.addEventListener("click", async () => {
    const ids = Array.from(state.selectedScentIds);
    if (!ids.length || !confirm(`Delete ${ids.length} selected formulation(s)?`)) return;
    await fetch("/api/scents/bulk-delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids })
    });
    state.selectedScentIds.clear();
    document.getElementById("dashSelectAll").checked = false;
    await loadScentsDashboard();
    showToast(`Deleted ${ids.length} formulation(s)`);
  });

  document.getElementById("dashBulkExportBtn")?.addEventListener("click", async () => {
    const ids = Array.from(state.selectedScentIds);
    if (!ids.length) return;
    const resp = await fetch("/api/scents/bulk-export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids })
    });
    const text = await resp.text();
    downloadBlob(text, "aurasense_selected_scents.json", "application/json");
  });

  document.getElementById("dashBulkBatchBtn")?.addEventListener("click", async () => {
    const ids = Array.from(state.selectedScentIds);
    if (!ids.length) return;
    const resp = await fetch("/api/scents/bulk-export", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids })
    });
    const bundle = await resp.json();
    const formatted = (bundle.scents || []).map(s => ({
      test_id: s.name,
      description: s.description || "",
      substrate: s.substrate || "blotter",
      application_type: s.application_type,
      gender: s.gender,
      age_group: s.age_group,
      formula: (s.ingredients || []).map(i => ({ name: i.name, smiles: i.smiles, quantity_pct: Math.round(i.ratio * 1000) / 10 }))
    }));
    document.getElementById("batchJsonInput").value = JSON.stringify(formatted, null, 2);
    switchView("batch");
    showToast(`Loaded ${formatted.length} formulation(s) into Batch Suite`);
  });

  // Studio Top Bar, Auto-Save & Export Dropdown
  state.autoSave = localStorage.getItem("aurasense_autosave") === "1";
  const autoSaveCb = document.getElementById("autoSaveToggle");
  if (autoSaveCb) {
    autoSaveCb.checked = state.autoSave;
    autoSaveCb.addEventListener("change", () => {
      state.autoSave = autoSaveCb.checked;
      localStorage.setItem("aurasense_autosave", state.autoSave ? "1" : "0");
      if (state.autoSave) scheduleAutoSave(150);
    });
  }

  document.getElementById("scentNameInput")?.addEventListener("input", () => scheduleAutoSave(600));
  document.getElementById("scentDescInput")?.addEventListener("input", () => scheduleAutoSave(600));

  const cfgModal = document.getElementById("scentConfigModal");
  const closeCfgModal = () => cfgModal?.classList.remove("open");
  document.getElementById("toggleConfigDrawerBtn")?.addEventListener("click", () => {
    cfgModal?.classList.add("open");
  });
  document.getElementById("closeConfigModalBtn")?.addEventListener("click", closeCfgModal);
  document.getElementById("doneConfigModalBtn")?.addEventListener("click", closeCfgModal);
  cfgModal?.addEventListener("click", (e) => {
    if (e.target === cfgModal) closeCfgModal();
  });

  const detModal = document.getElementById("scentDetailsModal");
  const closeDetModal = () => detModal?.classList.remove("open");
  document.getElementById("closeDetailsModalBtn")?.addEventListener("click", closeDetModal);
  document.getElementById("detailsCloseBtn")?.addEventListener("click", closeDetModal);
  detModal?.addEventListener("click", (e) => {
    if (e.target === detModal) closeDetModal();
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeCfgModal();
      closeDetModal();
    }
  });
  ["scentAppType", "scentGender", "scentAgeGroup"].forEach(id => {
    document.getElementById(id)?.addEventListener("change", () => {
      state.applicationType = document.getElementById("scentAppType").value;
      state.gender = document.getElementById("scentGender").value;
      state.ageGroup = document.getElementById("scentAgeGroup").value;
      updateConfigSummaryPill();
      scheduleAutoSave(350);
    });
  });

  const exportMenuBtn = document.getElementById("exportMenuBtn");
  const exportMenuDropdown = document.getElementById("exportMenuDropdown");
  if (exportMenuBtn && exportMenuDropdown) {
    exportMenuBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const isOpen = exportMenuDropdown.classList.toggle("open");
      exportMenuBtn.setAttribute("aria-expanded", isOpen ? "true" : "false");
    });
    document.addEventListener("click", (e) => {
      if (!exportMenuDropdown.contains(e.target) && e.target !== exportMenuBtn) {
        exportMenuDropdown.classList.remove("open");
        exportMenuBtn.setAttribute("aria-expanded", "false");
      }
    });
  }

  document.getElementById("observerSelect")?.addEventListener("change", (e) => {
    state.calibrationMode = e.target.value;
    state.currentObserver = CALIBRATION_MODES[state.calibrationMode]?.observer_id || "western_perfumer";
    fetchSimulationTrajectory();
  });

  document.querySelectorAll("#substrateChips .seg-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      state.substrate = btn.dataset.substrate;
      document.querySelectorAll("#substrateChips .seg-btn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      updateConfigSummaryPill();
      fetchSimulationTrajectory();
    });
  });

  document.getElementById("quickLibAddBtn")?.addEventListener("click", () => {
    const id = document.getElementById("quickLibSelect").value;
    const m = state.labMolecules.find(x => x.id === id);
    if (m) addIngredientToStudio({ name: m.name, smiles: m.smiles, tier: m.tier, lab_molecule_id: m.id });
  });

  document.getElementById("predictNowBtn")?.addEventListener("click", () => fetchSimulationTrajectory({ userInitiated: true }));
  document.getElementById("saveScentBtn")?.addEventListener("click", () => saveCurrentScent(false));
  document.getElementById("exportJsonBtn")?.addEventListener("click", () => {
    document.getElementById("exportMenuDropdown")?.classList.remove("open");
    exportCurrentJson();
  });
  document.getElementById("exportPdfBtn")?.addEventListener("click", () => {
    document.getElementById("exportMenuDropdown")?.classList.remove("open");
    exportCurrentPdf();
  });

  // Multi-Descriptor Telemetry filter controls (Semantic Descriptors panel)
  document.getElementById("filterConformalBtn")?.addEventListener("click", () => {
    state.highlightConformal = !state.highlightConformal;
    document.getElementById("filterConformalBtn").classList.toggle("active", state.highlightConformal);
    renderMultiDescriptorGraph();
  });
  document.getElementById("filterExperiencedBtn")?.addEventListener("click", () => {
    state.highlightExperienced = !state.highlightExperienced;
    document.getElementById("filterExperiencedBtn").classList.toggle("active", state.highlightExperienced);
    renderMultiDescriptorGraph();
  });
  document.getElementById("curveLensBtn")?.addEventListener("click", () => {
    state.curveLensMode = state.curveLensMode === "dominance" ? "raw" : "dominance";
    document.getElementById("curveLensBtn").textContent = state.curveLensMode === "dominance" ? "Relative Dominance" : "Raw Intensity (%)";
    renderMultiDescriptorGraph();
  });
  document.getElementById("showAllTagsToggle")?.addEventListener("change", updateDisplayForCurrentTime);

  // Scrubber & Playback
  document.getElementById("timeSlider")?.addEventListener("input", (e) => setTimeIndex(parseInt(e.target.value, 10)));
  document.getElementById("playBtn")?.addEventListener("click", () => {
    if (state.isPlaying) {
      clearInterval(state.playTimer);
      state.isPlaying = false;
      document.getElementById("playIcon").textContent = "▶";
      document.getElementById("playLabel").textContent = "Play Drydown";
    } else {
      state.isPlaying = true;
      document.getElementById("playIcon").textContent = "❚❚";
      document.getElementById("playLabel").textContent = "Pause";
      state.playTimer = setInterval(() => {
        setTimeIndex((state.currentTimeIndex + 1) % TIME_STEPS.length);
      }, 900);
    }
  });

  // Lab Library Events
  document.getElementById("libSearchInput")?.addEventListener("input", (e) => loadLabMolecules(e.target.value));
  document.querySelectorAll("#libTierFilters .lib-tier-pill").forEach(btn => {
    btn.addEventListener("click", () => {
      state.libTierFilter = btn.dataset.tier || "all";
      document.querySelectorAll("#libTierFilters .lib-tier-pill").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      renderLabLibraryTable();
    });
  });
  document.getElementById("closeUseMatModalBtn")?.addEventListener("click", closeUseMaterialModal);
  document.getElementById("cancelUseMatModalBtn")?.addEventListener("click", closeUseMaterialModal);
  document.getElementById("useMatScentSearch")?.addEventListener("input", (e) => renderUseMaterialScentList(e.target.value));
  document.getElementById("useMaterialModal")?.addEventListener("click", (e) => {
    if (e.target.id === "useMaterialModal") closeUseMaterialModal();
  });
  document.getElementById("libNewMaterialBtn")?.addEventListener("click", () => openLabMaterialModal(null));
  document.getElementById("closeLabModalBtn")?.addEventListener("click", closeLabMaterialModal);
  document.getElementById("cancelLabModalBtn")?.addEventListener("click", closeLabMaterialModal);
  document.getElementById("validateSmilesBtn")?.addEventListener("click", validateLabSmiles);
  document.getElementById("saveLabModalBtn")?.addEventListener("click", saveLabMaterial);
  document.getElementById("libSelectAll")?.addEventListener("change", (e) => {
    const visible = getFilteredLabMolecules();
    if (e.target.checked) visible.forEach(m => state.selectedLabIds.add(m.id));
    else visible.forEach(m => state.selectedLabIds.delete(m.id));
    renderLabLibraryTable();
  });
  document.getElementById("libBulkDeleteBtn")?.addEventListener("click", async () => {
    const ids = Array.from(state.selectedLabIds);
    if (!ids.length || !confirm(`Delete ${ids.length} selected lab material(s)?`)) return;
    await fetch("/api/lab-molecules/bulk-delete", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids })
    });
    state.selectedLabIds.clear();
    document.getElementById("libSelectAll").checked = false;
    await loadLabMolecules(document.getElementById("libSearchInput")?.value || "");
    showToast(`Deleted ${ids.length} material(s)`);
  });

  // Add Custom Ingredient Modal (from Studio)
  document.getElementById("openAddModalBtn")?.addEventListener("click", () => {
    document.getElementById("customMolName").value = "";
    document.getElementById("customMolSmiles").value = "";
    document.getElementById("addModalError").style.display = "none";
    document.getElementById("addMoleculeModal").classList.add("open");
  });
  ["closeAddModalBtn", "cancelAddModalBtn"].forEach(id => {
    document.getElementById(id)?.addEventListener("click", () => document.getElementById("addMoleculeModal").classList.remove("open"));
  });
  document.getElementById("confirmAddMolBtn")?.addEventListener("click", async () => {
    const name = document.getElementById("customMolName").value.trim();
    const smiles = document.getElementById("customMolSmiles").value.trim();
    const tier = document.getElementById("customMolTier").value;
    const saveToLib = document.getElementById("saveToLabLibCheck").checked;
    const errEl = document.getElementById("addModalError");
    if (!name || !smiles) {
      errEl.textContent = "Name and SMILES are required.";
      errEl.style.display = "block";
      return;
    }
    let labId = null;
    if (saveToLib) {
      const resp = await fetch("/api/lab-molecules", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, smiles, tier, category: "Custom Lab Material" })
      });
      const data = await resp.json();
      if (!resp.ok) {
        errEl.textContent = data.message || "Validation failed.";
        errEl.style.display = "block";
        return;
      }
      labId = data.molecule?.id || null;
      await loadLabMolecules();
    }
    addIngredientToStudio({ name, smiles, tier, lab_molecule_id: labId });
    document.getElementById("addMoleculeModal").classList.remove("open");
  });

  // Import Formula JSON Modal (from Studio)
  document.getElementById("openLoadFormulaModalBtn")?.addEventListener("click", () => {
    document.getElementById("loadFormulaError").style.display = "none";
    document.getElementById("loadFormulaModal").classList.add("open");
  });
  ["closeLoadFormulaBtn", "cancelLoadFormulaBtn"].forEach(id => {
    document.getElementById(id)?.addEventListener("click", () => document.getElementById("loadFormulaModal").classList.remove("open"));
  });
  document.getElementById("loadFormulaFileInput")?.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const r = new FileReader();
    r.onload = ev => { document.getElementById("loadFormulaJsonInput").value = ev.target.result; };
    r.readAsText(file);
  });
  document.getElementById("confirmLoadFormulaBtn")?.addEventListener("click", () => {
    const errEl = document.getElementById("loadFormulaError");
    try {
      const parsed = JSON.parse(document.getElementById("loadFormulaJsonInput").value.trim());
      const arr = Array.isArray(parsed) ? parsed : (parsed.formula || parsed.ingredients || []);
      if (!Array.isArray(arr) || !arr.length) throw new Error("Expected a non-empty JSON array of ingredients.");
      state.ingredients = arr.map((x, idx) => ({
        name: x.name,
        smiles: x.smiles,
        ratio: Number(x.quantity_pct ?? x.ratio ?? 1),
        tier: x.tier || "heart",
        locked: false,
        color: CHART_PALETTE[idx % CHART_PALETTE.length]
      }));
      normalizeRatios();
      renderIngredients();
      document.getElementById("loadFormulaModal").classList.remove("open");
      fetchSimulationTrajectory();
    } catch (e) {
      errEl.textContent = e.message;
      errEl.style.display = "block";
    }
  });

  syncStudioInputsFromState();
}

document.addEventListener("DOMContentLoaded", initApp);
