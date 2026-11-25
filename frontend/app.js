/**
 * TNSPARK DataFlow - Core Application Logic
 */

// Widget Definitions & Catalog
const WIDGET_CATALOG = {
  // Data
  file: { name: "File", category: "data", icon: "📁", inputs: [], outputs: ["data"], defaultParams: { dataset: "iris" } },
  data_table: { name: "Data Table", category: "data", icon: "📋", inputs: ["data"], outputs: ["data"], defaultParams: {} },
  select_columns: { name: "Select Columns", category: "data", icon: "🎛️", inputs: ["data"], outputs: ["data"], defaultParams: { features: [], target: "" } },
  preprocess: { name: "Preprocess", category: "data", icon: "⚙️", inputs: ["data"], outputs: ["data"], defaultParams: { impute: "mean", scale: "standard" } },
  data_sampler: { name: "Data Sampler", category: "data", icon: "🎲", inputs: ["data"], outputs: ["data", "remaining_data"], defaultParams: { sample_size: 0.7 } },
  feature_statistics: { name: "Feature Stats", category: "data", icon: "📊", inputs: ["data"], outputs: ["data"], defaultParams: {} },
  
  // Visualize
  scatter_plot: { name: "Scatter Plot", category: "vis", icon: "📈", inputs: ["data"], outputs: ["data"], defaultParams: { x_col: "", y_col: "", color_col: "" } },
  distributions: { name: "Distributions", category: "vis", icon: "📶", inputs: ["data"], outputs: ["data"], defaultParams: { feature: "", split_by: "" } },
  correlation: { name: "Correlation", category: "vis", icon: "🧬", inputs: ["data"], outputs: ["data"], defaultParams: { method: "pearson" } },
  
  // Model
  tree: { name: "Decision Tree", category: "model", icon: "🌲", inputs: ["data"], outputs: ["learner", "model"], defaultParams: { max_depth: 3, criterion: "gini" } },
  logistic_regression: { name: "Logistic Regression", category: "model", icon: "⚡", inputs: ["data"], outputs: ["learner", "model"], defaultParams: { C: 1.0, penalty: "l2" } },
  random_forest: { name: "Random Forest", category: "model", icon: "🌳", inputs: ["data"], outputs: ["learner", "model"], defaultParams: { n_estimators: 20, max_depth: 4 } },
  knn: { name: "k-NN", category: "model", icon: "👥", inputs: ["data"], outputs: ["learner", "model"], defaultParams: { n_neighbors: 5, metric: "euclidean" } },
  svm: { name: "SVM", category: "model", icon: "🎯", inputs: ["data"], outputs: ["learner", "model"], defaultParams: { C: 1.0, kernel: "rbf" } },
  linear_regression: { name: "Linear Regression", category: "model", icon: "📐", inputs: ["data"], outputs: ["learner", "model"], defaultParams: { regularization: "none", alpha: 1.0 } },
  naive_bayes: { name: "Naive Bayes", category: "model", icon: "🔮", inputs: ["data"], outputs: ["learner", "model"], defaultParams: {} },
  
  // Unsupervised
  pca: { name: "PCA", category: "unsup", icon: "🌀", inputs: ["data"], outputs: ["data"], defaultParams: { n_components: 2 } },
  kmeans: { name: "k-Means", category: "unsup", icon: "Cluster", inputs: ["data"], outputs: ["data"], defaultParams: { k: 3 } },
  
  // Evaluate
  test_and_score: { name: "Test & Score", category: "eval", icon: "🏆", inputs: ["data", "learner"], outputs: ["evaluation"], defaultParams: { eval_method: "k_fold", k_folds: 5 } },
  confusion_matrix: { name: "Confusion Matrix", category: "eval", icon: "🔲", inputs: ["evaluation"], outputs: ["data"], defaultParams: { model: "" } },
  predictions: { name: "Predictions", category: "eval", icon: "🔮", inputs: ["model", "data"], outputs: ["data"], defaultParams: {} }
};

// Application State
const state = {
  nodes: [],
  edges: [],
  nodeResults: {},
  selectedNodeId: null,
  activeModalNodeId: null,
  scale: 1,
  panX: 0,
  panY: 0,
  isPanning: false,
  isDraggingNode: false,
  draggedNodeId: null,
  dragOffset: { x: 0, y: 0 },
  panStart: { x: 0, y: 0 },
  connecting: false,
  connectSource: null, // { nodeId, handle }
  availableDatasets: []
};

// DOM References
const canvasWrapper = document.getElementById("canvasWrapper");
const canvasViewport = document.getElementById("canvasViewport");
const canvasSvg = document.getElementById("canvasSvg");
const wiresGroup = document.getElementById("wiresGroup");
const tempWire = document.getElementById("tempWire");
const tempWireTip = document.getElementById("tempWireTip");
const nodesContainer = document.getElementById("nodesContainer");
const templateSelect = document.getElementById("templateSelect");
const btnRunPipeline = document.getElementById("btnRunPipeline");
const btnSaveWorkflow = document.getElementById("btnSaveWorkflow");
const btnLoadWorkflow = document.getElementById("btnLoadWorkflow");
const workflowFileInput = document.getElementById("workflowFileInput");
const btnClearCanvas = document.getElementById("btnClearCanvas");
const statusDot = document.getElementById("statusDot");
const statusText = document.getElementById("statusText");
const widgetModal = document.getElementById("widgetModal");
const modalCloseBtn = document.getElementById("modalCloseBtn");
const modalControlsPane = document.getElementById("modalControlsPane");
const modalContentPane = document.getElementById("modalContentPane");
const modalTitle = document.getElementById("modalTitle");
const modalIcon = document.getElementById("modalIcon");
const widgetSearch = document.getElementById("widgetSearch");

// Theme Management (Light Mode Default)
function initTheme() {
  const saved = localStorage.getItem("tnspark_theme") || "light";
  setTheme(saved);
}

function setTheme(theme) {
  const isDark = theme === "dark";
  if (isDark) {
    document.body.classList.add("dark-mode");
  } else {
    document.body.classList.remove("dark-mode");
  }
  localStorage.setItem("tnspark_theme", theme);

  const icon = document.getElementById("themeIcon");
  const label = document.getElementById("themeLabel");
  if (icon) icon.textContent = isDark ? "☀️" : "🌙";
  if (label) label.textContent = isDark ? "Light Mode" : "Dark Mode";

  // Re-render chart if modal is currently open
  if (state.activeModalNodeId) {
    const activeNode = state.nodes.find(n => n.id === state.activeModalNodeId);
    if (activeNode) renderModalContent(activeNode);
  }
}

// Initialize Application
async function initApp() {
  initTheme();
  setupCanvasEvents();
  setupPalette();
  setupToolbar();
  await fetchDatasets();
  
  // Load default template (Iris Classification)
  await loadTemplate("iris_classification");
}

// Fetch Available Datasets from API
async function fetchDatasets() {
  try {
    const res = await fetch("/api/datasets");
    const data = await res.json();
    state.availableDatasets = data.datasets || [];
  } catch (err) {
    console.error("Failed to fetch datasets", err);
  }
}

// Setup Left Palette Interactions
function setupPalette() {
  const items = document.querySelectorAll(".widget-item");
  items.forEach(item => {
    item.addEventListener("click", () => {
      const type = item.getAttribute("data-type");
      // Place node near center of canvas viewport
      const cx = (-state.panX + canvasWrapper.clientWidth / 2) / state.scale - 50;
      const cy = (-state.panY + canvasWrapper.clientHeight / 2) / state.scale - 40;
      createNode(type, cx + (Math.random() * 40 - 20), cy + (Math.random() * 40 - 20));
      runPipeline();
    });
  });

  // Palette Search Filter
  widgetSearch.addEventListener("input", (e) => {
    const q = e.target.value.toLowerCase().trim();
    items.forEach(item => {
      const name = item.querySelector(".widget-name").textContent.toLowerCase();
      const type = item.getAttribute("data-type").toLowerCase();
      if (name.includes(q) || type.includes(q)) {
        item.style.display = "flex";
      } else {
        item.style.display = "none";
      }
    });
  });
}

// Setup Canvas Zoom & Pan & Mouse Events
function setupCanvasEvents() {
  // Zoom on wheel
  canvasWrapper.addEventListener("wheel", (e) => {
    e.preventDefault();
    const zoomFactor = 1.1;
    const rect = canvasWrapper.getBoundingClientRect();
    const mouseX = e.clientX - rect.left;
    const mouseY = e.clientY - rect.top;

    let newScale = e.deltaY < 0 ? state.scale * zoomFactor : state.scale / zoomFactor;
    newScale = Math.min(Math.max(0.4, newScale), 2.5);

    // Zoom centered on mouse
    state.panX = mouseX - (mouseX - state.panX) * (newScale / state.scale);
    state.panY = mouseY - (mouseY - state.panY) * (newScale / state.scale);
    state.scale = newScale;

    updateTransform();
  }, { passive: false });

  // Pan Canvas
  canvasWrapper.addEventListener("mousedown", (e) => {
    if (e.target === canvasWrapper || e.target === canvasViewport || e.target === canvasSvg) {
      state.isPanning = true;
      state.panStart = { x: e.clientX - state.panX, y: e.clientY - state.panY };
      state.selectedNodeId = null;
      renderNodes();
    }
  });

  window.addEventListener("mousemove", (e) => {
    if (state.isPanning) {
      state.panX = e.clientX - state.panStart.x;
      state.panY = e.clientY - state.panStart.y;
      updateTransform();
    } else if (state.isDraggingNode && state.draggedNodeId) {
      const node = state.nodes.find(n => n.id === state.draggedNodeId);
      if (node) {
        node.x = (e.clientX - state.panX) / state.scale - state.dragOffset.x;
        node.y = (e.clientY - state.panY) / state.scale - state.dragOffset.y;
        renderNodes();
        renderWires();
      }
    } else if (state.connecting && state.connectSource) {
      // Draw live dragging connection wire precisely following mouse
      const rect = canvasWrapper.getBoundingClientRect();
      const currentX = (e.clientX - rect.left - state.panX) / state.scale;
      const currentY = (e.clientY - rect.top - state.panY) / state.scale;
      
      let startX = state.connectSource.startX;
      let startY = state.connectSource.startY;
      if (startX === undefined || startY === undefined) {
        const srcNode = state.nodes.find(n => n.id === state.connectSource.nodeId);
        if (srcNode) {
          startX = state.connectSource.isInput ? srcNode.x + 25.5 : srcNode.x + 89.5;
          startY = srcNode.y + 31;
        } else {
          startX = 0; startY = 0;
        }
      }
      
      const dx = Math.max(Math.abs(currentX - startX) * 0.5, 30);
      tempWire.setAttribute("d", `M ${startX} ${startY} C ${startX + dx} ${startY}, ${currentX - dx} ${currentY}, ${currentX} ${currentY}`);
      tempWire.style.display = "block";

      if (tempWireTip) {
        tempWireTip.setAttribute("cx", currentX);
        tempWireTip.setAttribute("cy", currentY);
        tempWireTip.style.display = "block";
      }
    }
  });

  window.addEventListener("mouseup", (e) => {
    if (state.isPanning) state.isPanning = false;
    if (state.isDraggingNode) state.isDraggingNode = false;
    if (state.connecting) {
      state.connecting = false;
      state.connectSource = null;
      tempWire.style.display = "none";
      if (tempWireTip) tempWireTip.style.display = "none";
    }
  });

  // Delete node on Delete / Backspace
  window.addEventListener("keydown", (e) => {
    if ((e.key === "Delete" || e.key === "Backspace") && state.selectedNodeId && !state.activeModalNodeId) {
      deleteNode(state.selectedNodeId);
    }
  });

  // Zoom buttons
  document.getElementById("btnZoomIn").addEventListener("click", () => {
    state.scale = Math.min(state.scale * 1.2, 2.5);
    updateTransform();
  });
  document.getElementById("btnZoomOut").addEventListener("click", () => {
    state.scale = Math.max(state.scale / 1.2, 0.4);
    updateTransform();
  });
  document.getElementById("btnResetView").addEventListener("click", () => {
    state.scale = 1;
    state.panX = 0;
    state.panY = 0;
    updateTransform();
  });

  // Modal Close
  modalCloseBtn.addEventListener("click", closeModal);
  widgetModal.addEventListener("click", (e) => {
    if (e.target === widgetModal) closeModal();
  });
}

function updateTransform() {
  canvasViewport.style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.scale})`;
}

// Setup Toolbar Buttons
function setupToolbar() {
  btnRunPipeline.addEventListener("click", () => runPipeline());
  btnClearCanvas.addEventListener("click", () => {
    if (confirm("Clear all nodes and wires from canvas?")) {
      state.nodes = [];
      state.edges = [];
      state.nodeResults = {};
      renderNodes();
      renderWires();
      showToast("Canvas cleared");
    }
  });

  templateSelect.addEventListener("change", (e) => {
    const val = e.target.value;
    if (val) loadTemplate(val);
  });

  btnSaveWorkflow.addEventListener("click", saveWorkflowToFile);
  btnLoadWorkflow.addEventListener("click", () => workflowFileInput.click());
  workflowFileInput.addEventListener("change", loadWorkflowFromFile);

  const btnToggleTheme = document.getElementById("btnToggleTheme");
  if (btnToggleTheme) {
    btnToggleTheme.addEventListener("click", () => {
      const isDark = document.body.classList.contains("dark-mode");
      setTheme(isDark ? "light" : "dark");
    });
  }
}

// Create New Node
function createNode(type, x = 100, y = 100, customTitle = null, customParams = null) {
  const def = WIDGET_CATALOG[type];
  if (!def) return null;

  const id = "node_" + Math.random().toString(36).substring(2, 9);
  const newNode = {
    id,
    type,
    title: customTitle || def.name,
    x: Math.round(x),
    y: Math.round(y),
    params: customParams ? { ...customParams } : { ...def.defaultParams }
  };

  state.nodes.push(newNode);
  renderNodes();
  return newNode;
}

// Delete Node & Associated Wires
function deleteNode(nodeId) {
  state.nodes = state.nodes.filter(n => n.id !== nodeId);
  state.edges = state.edges.filter(e => e.source !== nodeId && e.target !== nodeId);
  delete state.nodeResults[nodeId];
  if (state.selectedNodeId === nodeId) state.selectedNodeId = null;
  renderNodes();
  renderWires();
  runPipeline();
}

// Render Nodes onto Canvas
function renderNodes() {
  nodesContainer.innerHTML = "";
  
  state.nodes.forEach(node => {
    const def = WIDGET_CATALOG[node.type] || { name: node.type, category: "data", icon: "📦", inputs: ["data"], outputs: ["data"] };
    const res = state.nodeResults[node.id];
    
    const nodeEl = document.createElement("div");
    nodeEl.className = `orange-node ${state.selectedNodeId === node.id ? "selected" : ""}`;
    nodeEl.id = node.id;
    nodeEl.style.left = `${node.x}px`;
    nodeEl.style.top = `${node.y}px`;

    // Category border class
    const catClass = `cat-border-${def.category}`;

    // Status pin
    let statusPinClass = "";
    if (res) {
      if (res.status === "error") statusPinClass = "error";
      else if (res.status === "computing") statusPinClass = "computing";
    }

    // Subtitle badge
    let subtitle = "";
    if (res && res.ui_data) {
      if (res.ui_data.total_rows !== undefined) {
        subtitle = `${res.ui_data.total_rows} samples`;
      } else if (res.ui_data.results && res.ui_data.results.length > 0) {
        const topM = res.ui_data.results[0];
        subtitle = topM.Accuracy !== undefined ? `Acc: ${(topM.Accuracy * 100).toFixed(1)}%` : `R²: ${topM.R2}`;
      } else if (node.type === "pca") {
        subtitle = `${node.params.n_components || 2} PCs`;
      } else if (node.type === "kmeans") {
        subtitle = `k=${node.params.k || 3}`;
      }
    }

    nodeEl.innerHTML = `
      <div class="node-badge ${catClass}">
        ${def.inputs.length > 0 ? `<div class="node-port port-in" data-handle="${def.inputs[0]}" title="Input: ${def.inputs.join(', ')}"></div>` : ""}
        <span class="node-symbol">${def.icon}</span>
        ${def.outputs.length > 0 ? `<div class="node-port port-out" data-handle="${def.outputs[0]}" title="Output: ${def.outputs.join(', ')}"></div>` : ""}
        <div class="node-status-pin ${statusPinClass}"></div>
      </div>
      <div class="node-title">${node.title}</div>
      ${subtitle ? `<div class="node-subtitle">${subtitle}</div>` : ""}
    `;

    // Node Click & Drag
    nodeEl.addEventListener("mousedown", (e) => {
      if (e.target.classList.contains("node-port")) return;
      e.stopPropagation();
      state.selectedNodeId = node.id;
      state.isDraggingNode = true;
      state.draggedNodeId = node.id;
      state.dragOffset = {
        x: (e.clientX - state.panX) / state.scale - node.x,
        y: (e.clientY - state.panY) / state.scale - node.y
      };
      renderNodes();
    });

    // Double Click to open Widget Window
    nodeEl.addEventListener("dblclick", (e) => {
      e.stopPropagation();
      openModal(node);
    });

    // Socket Interactions
    const portOut = nodeEl.querySelector(".port-out");
    if (portOut) {
      portOut.addEventListener("mousedown", (e) => {
        e.stopPropagation();
        const rect = canvasWrapper.getBoundingClientRect();
        const portRect = portOut.getBoundingClientRect();
        state.connecting = true;
        state.connectSource = {
          nodeId: node.id,
          handle: portOut.getAttribute("data-handle"),
          isInput: false,
          startX: (portRect.left + portRect.width / 2 - rect.left - state.panX) / state.scale,
          startY: (portRect.top + portRect.height / 2 - rect.top - state.panY) / state.scale
        };
      });

      portOut.addEventListener("mouseup", (e) => {
        e.stopPropagation();
        if (state.connecting && state.connectSource && state.connectSource.nodeId !== node.id) {
          if (state.connectSource.isInput) {
            addEdge(node.id, state.connectSource.nodeId, portOut.getAttribute("data-handle"), state.connectSource.handle);
            runPipeline();
          }
          state.connecting = false;
          state.connectSource = null;
          tempWire.style.display = "none";
          if (tempWireTip) tempWireTip.style.display = "none";
        }
      });
    }

    const portIn = nodeEl.querySelector(".port-in");
    if (portIn) {
      portIn.addEventListener("mousedown", (e) => {
        e.stopPropagation();
        const rect = canvasWrapper.getBoundingClientRect();
        const portRect = portIn.getBoundingClientRect();
        state.connecting = true;
        state.connectSource = {
          nodeId: node.id,
          handle: portIn.getAttribute("data-handle"),
          isInput: true,
          startX: (portRect.left + portRect.width / 2 - rect.left - state.panX) / state.scale,
          startY: (portRect.top + portRect.height / 2 - rect.top - state.panY) / state.scale
        };
      });

      portIn.addEventListener("mouseup", (e) => {
        e.stopPropagation();
        if (state.connecting && state.connectSource && state.connectSource.nodeId !== node.id) {
          if (!state.connectSource.isInput) {
            addEdge(state.connectSource.nodeId, node.id, state.connectSource.handle, portIn.getAttribute("data-handle"));
            runPipeline();
          }
          state.connecting = false;
          state.connectSource = null;
          tempWire.style.display = "none";
          if (tempWireTip) tempWireTip.style.display = "none";
        }
      });
    }

    // Dropping wire onto node badge directly also connects
    nodeEl.addEventListener("mouseup", (e) => {
      if (state.connecting && state.connectSource && state.connectSource.nodeId !== node.id) {
        e.stopPropagation();
        const def = WIDGET_CATALOG[node.type] || {};
        if (!state.connectSource.isInput && def.inputs && def.inputs.length > 0) {
          addEdge(state.connectSource.nodeId, node.id, state.connectSource.handle, def.inputs[0]);
          runPipeline();
        } else if (state.connectSource.isInput && def.outputs && def.outputs.length > 0) {
          addEdge(node.id, state.connectSource.nodeId, def.outputs[0], state.connectSource.handle);
          runPipeline();
        }
        state.connecting = false;
        state.connectSource = null;
        tempWire.style.display = "none";
        if (tempWireTip) tempWireTip.style.display = "none";
      }
    });

    nodesContainer.appendChild(nodeEl);
  });
}

// Add Edge Connection
function addEdge(source, target, sourceHandle = "data", targetHandle = "data") {
  // Check if edge already exists
  const exists = state.edges.some(e => e.source === source && e.target === target && e.sourceHandle === sourceHandle);
  if (!exists) {
    const id = "edge_" + Math.random().toString(36).substring(2, 9);
    state.edges.push({ id, source, target, sourceHandle, targetHandle });
    renderWires();
  }
}

// Render SVG Bezier Connections
function renderWires() {
  wiresGroup.innerHTML = "";

  state.edges.forEach(edge => {
    const srcNode = state.nodes.find(n => n.id === edge.source);
    const tgtNode = state.nodes.find(n => n.id === edge.target);

    if (srcNode && tgtNode) {
      const x1 = srcNode.x + 89.5;
      const y1 = srcNode.y + 31;
      const x2 = tgtNode.x + 25.5;
      const y2 = tgtNode.y + 31;

      const dx = Math.abs(x2 - x1) * 0.55;
      const d = `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;

      let wireTypeClass = "data-wire";
      if (edge.sourceHandle === "learner") wireTypeClass = "learner-wire";
      if (edge.sourceHandle === "evaluation") wireTypeClass = "eval-wire";

      const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
      path.setAttribute("d", d);
      path.setAttribute("class", `wire-path ${wireTypeClass}`);
      path.setAttribute("data-id", edge.id);

      path.addEventListener("click", (e) => {
        e.stopPropagation();
        if (confirm("Disconnect this link?")) {
          state.edges = state.edges.filter(ed => ed.id !== edge.id);
          renderWires();
          runPipeline();
        }
      });

      wiresGroup.appendChild(path);
    }
  });
}

// Execute Workflow Engine via Backend API with Rich Visual Feedback
async function runPipeline() {
  const btn = document.getElementById("btnRunPipeline");
  const originalBtnHtml = btn.innerHTML;
  btn.innerHTML = `<span class="spinner"></span> Running...`;
  btn.disabled = true;

  setStatus(true, "Computing...");

  // Animate wires
  document.querySelectorAll(".wire-path").forEach(w => w.classList.add("running"));

  const startTime = performance.now();

  try {
    const payload = {
      nodes: state.nodes.map(n => ({
        id: n.id,
        type: n.type,
        params: n.params
      })),
      edges: state.edges
    };

    const res = await fetch("/api/execute", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });

    if (!res.ok) {
      throw new Error(`Server returned HTTP ${res.status}: ${res.statusText}`);
    }

    const result = await res.json();
    const duration = Math.round(performance.now() - startTime);

    if (result.success) {
      state.nodeResults = result.results || {};
      setStatus(false, "Ready");
      renderNodes();
      renderWires();

      // If modal is open, refresh its content
      if (state.activeModalNodeId) {
        const activeNode = state.nodes.find(n => n.id === state.activeModalNodeId);
        if (activeNode) renderModalContent(activeNode);
      }

      // Display Bottom Results Drawer with summary and action
      showResultsDrawer(result.results, duration);
      showToast(`Workflow executed in ${duration}ms!`);
    } else {
      setStatus(false, "Error in execution");
      showToast("Pipeline error: " + (result.error || "Unknown error"));
      alert("Pipeline Execution Error:\n" + (result.error || "Check console logs for details"));
    }
  } catch (err) {
    console.error("Execution failed", err);
    setStatus(false, "Backend Disconnected");
    
    // Show clear error modal / alert to the user
    showConnectionErrorModal(err);
  } finally {
    btn.innerHTML = originalBtnHtml;
    btn.disabled = false;
    document.querySelectorAll(".wire-path").forEach(w => w.classList.remove("running"));
  }
}

// Show Results Summary Drawer at Bottom of Canvas
function showResultsDrawer(results, durationMs) {
  let drawer = document.getElementById("resultsDrawer");
  if (!drawer) {
    drawer = document.createElement("div");
    drawer.id = "resultsDrawer";
    drawer.className = "results-drawer";
    canvasWrapper.appendChild(drawer);
  }

  // Find key results: Test & Score or Predictions or Scatter
  let evalNode = null;
  let summaryText = `All ${Object.keys(results || {}).length} nodes executed successfully (${durationMs}ms)`;
  let topMetricText = "";

  for (const nid in results) {
    const nr = results[nid];
    if (nr.type === "test_and_score" && nr.ui_data && nr.ui_data.results && nr.ui_data.results.length > 0) {
      evalNode = state.nodes.find(n => n.id === nid);
      const scores = nr.ui_data.results;
      const topModel = scores[0];
      if (topModel.Accuracy !== undefined) {
        topMetricText = `🏆 Best Model: ${topModel.model} (${(topModel.Accuracy * 100).toFixed(1)}% Accuracy)`;
      } else if (topModel.R2 !== undefined) {
        topMetricText = `🏆 Best Model: ${topModel.model} (R² = ${topModel.R2.toFixed(3)})`;
      }
      break;
    }
  }

  drawer.innerHTML = `
    <div class="results-summary-left">
      <div class="results-badge">✓ Execution Complete</div>
      <span class="results-text">${topMetricText || summaryText}</span>
    </div>
    <div class="results-actions">
      ${evalNode ? `<button class="results-open-btn" id="btnOpenEvalDrawer">📊 View Test & Score</button>` : ""}
      <button class="results-open-btn" id="btnCloseDrawer">&times; Close</button>
    </div>
  `;

  if (evalNode) {
    drawer.querySelector("#btnOpenEvalDrawer").onclick = () => openModal(evalNode);
  }
  drawer.querySelector("#btnCloseDrawer").onclick = () => drawer.remove();
}

// Show helpful connection error notice if Python server is not running
function showConnectionErrorModal(err) {
  let alertBox = document.getElementById("serverAlertBanner");
  if (!alertBox) {
    alertBox = document.createElement("div");
    alertBox.id = "serverAlertBanner";
    alertBox.className = "server-alert-banner";
    document.body.prepend(alertBox);
  }

  alertBox.innerHTML = `
    <span>⚠️ <strong>Python Backend Not Running:</strong> Cannot connect to <code>http://localhost:8000</code>. Please start the server by running <code>python run.py</code> in your project terminal.</span>
    <button onclick="this.parentElement.remove(); runPipeline();">Retry</button>
  `;
}

function setStatus(busy, text) {
  if (busy) {
    statusDot.className = "status-dot busy";
  } else {
    statusDot.className = "status-dot";
  }
  statusText.textContent = text;
}

// Open Dedicated Widget Window Dialog
function openModal(node) {
  state.activeModalNodeId = node.id;
  const def = WIDGET_CATALOG[node.type] || { name: node.title, icon: "⚙️" };
  modalIcon.textContent = def.icon;
  modalTitle.textContent = `${node.title} (${def.name})`;

  renderModalControls(node);
  renderModalContent(node);

  widgetModal.style.display = "flex";
}

function closeModal() {
  widgetModal.style.display = "none";
  state.activeModalNodeId = null;
}

// Render Left Pane Controls for Active Widget Window
function renderModalControls(node) {
  modalControlsPane.innerHTML = "";
  const params = node.params || {};

  // FILE WIDGET
  if (node.type === "file") {
    const grp = document.createElement("div");
    grp.className = "control-group";
    grp.innerHTML = `
      <label class="control-label">Dataset File</label>
      <select id="ctrl_dataset" class="control-select">
        ${state.availableDatasets.map(d => `<option value="${d.id}" ${params.dataset === d.id ? "selected" : ""}>${d.name} (${d.rows} rows, ${d.columns} cols)</option>`).join("")}
      </select>
    `;
    modalControlsPane.appendChild(grp);

    const btnUpload = document.createElement("button");
    btnUpload.className = "nav-btn primary";
    btnUpload.style.marginTop = "10px";
    btnUpload.innerHTML = "<span>📤</span> Upload Custom CSV";
    btnUpload.onclick = () => {
      document.getElementById("csvFileInput").click();
    };
    modalControlsPane.appendChild(btnUpload);

    // Setup file upload listener
    const csvInput = document.getElementById("csvFileInput");
    csvInput.onchange = async (e) => {
      const file = e.target.files[0];
      if (file) {
        const formData = new FormData();
        formData.append("file", file);
        try {
          const upRes = await fetch("/api/upload", { method: "POST", body: formData });
          const upData = await upRes.json();
          if (upData.success) {
            await fetchDatasets();
            node.params.dataset = upData.id;
            renderModalControls(node);
            runPipeline();
            showToast(`Uploaded ${upData.name} successfully!`);
          }
        } catch (err) {
          alert("Upload failed: " + err);
        }
      }
    };

    grp.querySelector("#ctrl_dataset").addEventListener("change", (e) => {
      node.params.dataset = e.target.value;
      runPipeline();
    });
  }

  // PREPROCESS WIDGET
  else if (node.type === "preprocess") {
    modalControlsPane.innerHTML = `
      <div class="control-group">
        <label class="control-label">Missing Values Imputation</label>
        <select id="ctrl_impute" class="control-select">
          <option value="none" ${params.impute === "none" ? "selected" : ""}>None (Don't Impute)</option>
          <option value="mean" ${params.impute === "mean" ? "selected" : ""}>Average (Mean)</option>
          <option value="median" ${params.impute === "median" ? "selected" : ""}>Median</option>
          <option value="most_frequent" ${params.impute === "most_frequent" ? "selected" : ""}>Most Frequent (Mode)</option>
          <option value="drop" ${params.impute === "drop" ? "selected" : ""}>Remove Rows with Missing</option>
        </select>
      </div>

      <div class="control-group">
        <label class="control-label">Feature Normalization</label>
        <select id="ctrl_scale" class="control-select">
          <option value="none" ${params.scale === "none" ? "selected" : ""}>No Normalization</option>
          <option value="standard" ${params.scale === "standard" ? "selected" : ""}>Standardize (Z-score mean=0, std=1)</option>
          <option value="minmax" ${params.scale === "minmax" ? "selected" : ""}>MinMax Scale (Range [0, 1])</option>
          <option value="robust" ${params.scale === "robust" ? "selected" : ""}>Robust Scale (Quantiles)</option>
        </select>
      </div>
    `;

    modalControlsPane.querySelector("#ctrl_impute").addEventListener("change", (e) => {
      node.params.impute = e.target.value;
      runPipeline();
    });
    modalControlsPane.querySelector("#ctrl_scale").addEventListener("change", (e) => {
      node.params.scale = e.target.value;
      runPipeline();
    });
  }

  // TREE WIDGET
  else if (node.type === "tree") {
    modalControlsPane.innerHTML = `
      <div class="control-group">
        <label class="control-label">Max Tree Depth</label>
        <div class="control-slider-group">
          <input type="range" id="ctrl_depth" min="1" max="15" value="${params.max_depth || 3}">
          <span id="depthVal" class="control-slider-value">${params.max_depth || 3}</span>
        </div>
      </div>

      <div class="control-group">
        <label class="control-label">Split Criterion</label>
        <select id="ctrl_criterion" class="control-select">
          <option value="gini" ${params.criterion === "gini" ? "selected" : ""}>Gini Impurity</option>
          <option value="entropy" ${params.criterion === "entropy" ? "selected" : ""}>Entropy / Info Gain</option>
        </select>
      </div>
    `;

    const depthSlider = modalControlsPane.querySelector("#ctrl_depth");
    depthSlider.addEventListener("input", (e) => {
      modalControlsPane.querySelector("#depthVal").textContent = e.target.value;
      node.params.max_depth = parseInt(e.target.value);
      runPipeline();
    });

    modalControlsPane.querySelector("#ctrl_criterion").addEventListener("change", (e) => {
      node.params.criterion = e.target.value;
      runPipeline();
    });
  }

  // RANDOM FOREST
  else if (node.type === "random_forest") {
    modalControlsPane.innerHTML = `
      <div class="control-group">
        <label class="control-label">Number of Trees</label>
        <div class="control-slider-group">
          <input type="range" id="ctrl_n_trees" min="10" max="200" step="10" value="${params.n_estimators || 50}">
          <span id="treesVal" class="control-slider-value">${params.n_estimators || 50}</span>
        </div>
      </div>
      <div class="control-group">
        <label class="control-label">Max Depth</label>
        <div class="control-slider-group">
          <input type="range" id="ctrl_rf_depth" min="2" max="12" value="${params.max_depth || 4}">
          <span id="rfDepthVal" class="control-slider-value">${params.max_depth || 4}</span>
        </div>
      </div>
    `;

    modalControlsPane.querySelector("#ctrl_n_trees").addEventListener("input", (e) => {
      modalControlsPane.querySelector("#treesVal").textContent = e.target.value;
      node.params.n_estimators = parseInt(e.target.value);
      runPipeline();
    });
    modalControlsPane.querySelector("#ctrl_rf_depth").addEventListener("input", (e) => {
      modalControlsPane.querySelector("#rfDepthVal").textContent = e.target.value;
      node.params.max_depth = parseInt(e.target.value);
      runPipeline();
    });
  }

  // LOGISTIC REGRESSION
  else if (node.type === "logistic_regression") {
    modalControlsPane.innerHTML = `
      <div class="control-group">
        <label class="control-label">Regularization Strength (C)</label>
        <select id="ctrl_c" class="control-select">
          <option value="0.01" ${params.C == 0.01 ? "selected" : ""}>0.01 (Strongest)</option>
          <option value="0.1" ${params.C == 0.1 ? "selected" : ""}>0.1</option>
          <option value="1.0" ${params.C == 1.0 ? "selected" : ""}>1.0 (Default)</option>
          <option value="10.0" ${params.C == 10.0 ? "selected" : ""}>10.0</option>
          <option value="100.0" ${params.C == 100.0 ? "selected" : ""}>100.0 (Weakest)</option>
        </select>
      </div>
      <div class="control-group">
        <label class="control-label">Penalty Type</label>
        <select id="ctrl_penalty" class="control-select">
          <option value="l2" ${params.penalty === "l2" ? "selected" : ""}>L2 (Ridge)</option>
          <option value="l1" ${params.penalty === "l1" ? "selected" : ""}>L1 (Lasso)</option>
        </select>
      </div>
    `;

    modalControlsPane.querySelector("#ctrl_c").addEventListener("change", (e) => {
      node.params.C = parseFloat(e.target.value);
      runPipeline();
    });
    modalControlsPane.querySelector("#ctrl_penalty").addEventListener("change", (e) => {
      node.params.penalty = e.target.value;
      runPipeline();
    });
  }

  // k-NN
  else if (node.type === "knn") {
    modalControlsPane.innerHTML = `
      <div class="control-group">
        <label class="control-label">Number of Neighbors (k)</label>
        <div class="control-slider-group">
          <input type="range" id="ctrl_k" min="1" max="25" value="${params.n_neighbors || 5}">
          <span id="kVal" class="control-slider-value">${params.n_neighbors || 5}</span>
        </div>
      </div>
      <div class="control-group">
        <label class="control-label">Distance Metric</label>
        <select id="ctrl_metric" class="control-select">
          <option value="euclidean" ${params.metric === "euclidean" ? "selected" : ""}>Euclidean</option>
          <option value="manhattan" ${params.metric === "manhattan" ? "selected" : ""}>Manhattan</option>
        </select>
      </div>
    `;

    modalControlsPane.querySelector("#ctrl_k").addEventListener("input", (e) => {
      modalControlsPane.querySelector("#kVal").textContent = e.target.value;
      node.params.n_neighbors = parseInt(e.target.value);
      runPipeline();
    });
    modalControlsPane.querySelector("#ctrl_metric").addEventListener("change", (e) => {
      node.params.metric = e.target.value;
      runPipeline();
    });
  }

  // TEST AND SCORE
  else if (node.type === "test_and_score") {
    modalControlsPane.innerHTML = `
      <div class="control-group">
        <label class="control-label">Validation Method</label>
        <select id="ctrl_eval_method" class="control-select">
          <option value="k_fold" ${params.eval_method === "k_fold" ? "selected" : ""}>Cross Validation (K-Fold)</option>
          <option value="train_test" ${params.eval_method === "train_test" ? "selected" : ""}>Random Train/Test Split</option>
        </select>
      </div>

      <div class="control-group">
        <label class="control-label">Number of Folds</label>
        <select id="ctrl_folds" class="control-select">
          <option value="3" ${params.k_folds == 3 ? "selected" : ""}>3 Folds</option>
          <option value="5" ${params.k_folds == 5 ? "selected" : ""}>5 Folds (Recommended)</option>
          <option value="10" ${params.k_folds == 10 ? "selected" : ""}>10 Folds</option>
        </select>
      </div>
    `;

    modalControlsPane.querySelector("#ctrl_eval_method").addEventListener("change", (e) => {
      node.params.eval_method = e.target.value;
      runPipeline();
    });
    modalControlsPane.querySelector("#ctrl_folds").addEventListener("change", (e) => {
      node.params.k_folds = parseInt(e.target.value);
      runPipeline();
    });
  }

  // PCA
  else if (node.type === "pca") {
    modalControlsPane.innerHTML = `
      <div class="control-group">
        <label class="control-label">Principal Components</label>
        <div class="control-slider-group">
          <input type="range" id="ctrl_pca_comp" min="1" max="5" value="${params.n_components || 2}">
          <span id="pcaVal" class="control-slider-value">${params.n_components || 2}</span>
        </div>
      </div>
    `;
    modalControlsPane.querySelector("#ctrl_pca_comp").addEventListener("input", (e) => {
      modalControlsPane.querySelector("#pcaVal").textContent = e.target.value;
      node.params.n_components = parseInt(e.target.value);
      runPipeline();
    });
  }

  // k-MEANS
  else if (node.type === "kmeans") {
    modalControlsPane.innerHTML = `
      <div class="control-group">
        <label class="control-label">Number of Clusters (k)</label>
        <div class="control-slider-group">
          <input type="range" id="ctrl_kmeans_k" min="2" max="10" value="${params.k || 3}">
          <span id="kmeansVal" class="control-slider-value">${params.k || 3}</span>
        </div>
      </div>
    `;
    modalControlsPane.querySelector("#ctrl_kmeans_k").addEventListener("input", (e) => {
      modalControlsPane.querySelector("#kmeansVal").textContent = e.target.value;
      node.params.k = parseInt(e.target.value);
      runPipeline();
    });
  }

  // SCATTER PLOT
  else if (node.type === "scatter_plot") {
    const res = state.nodeResults[node.id];
    const cols = res && res.ui_data ? res.ui_data.all_columns || [] : [];
    const numCols = res && res.ui_data ? res.ui_data.num_columns || cols : cols;

    modalControlsPane.innerHTML = `
      <div class="control-group">
        <label class="control-label">X-Axis Variable</label>
        <select id="ctrl_x" class="control-select">
          ${numCols.map(c => `<option value="${c}" ${params.x_col === c ? "selected" : ""}>${c}</option>`).join("")}
        </select>
      </div>

      <div class="control-group">
        <label class="control-label">Y-Axis Variable</label>
        <select id="ctrl_y" class="control-select">
          ${numCols.map(c => `<option value="${c}" ${params.y_col === c ? "selected" : ""}>${c}</option>`).join("")}
        </select>
      </div>

      <div class="control-group">
        <label class="control-label">Color (Category)</label>
        <select id="ctrl_color" class="control-select">
          <option value="">None</option>
          ${cols.map(c => `<option value="${c}" ${params.color_col === c ? "selected" : ""}>${c}</option>`).join("")}
        </select>
      </div>
    `;

    modalControlsPane.querySelector("#ctrl_x").addEventListener("change", (e) => {
      node.params.x_col = e.target.value;
      runPipeline();
    });
    modalControlsPane.querySelector("#ctrl_y").addEventListener("change", (e) => {
      node.params.y_col = e.target.value;
      runPipeline();
    });
    modalControlsPane.querySelector("#ctrl_color").addEventListener("change", (e) => {
      node.params.color_col = e.target.value;
      runPipeline();
    });
  }
}

// Render Right Pane Visuals/Tables for Active Widget Window
function renderModalContent(node) {
  modalContentPane.innerHTML = "";
  const res = state.nodeResults[node.id];

  if (!res) {
    modalContentPane.innerHTML = `<div style="color: var(--text-muted); text-align: center; margin-top: 100px;">Connect an input and run the pipeline to view data.</div>`;
    return;
  }

  if (res.status === "error") {
    modalContentPane.innerHTML = `
      <div style="background: rgba(244,67,54,0.15); border: 1px solid var(--danger); padding: 16px; border-radius: 8px; color: #ff8a80;">
        <h4 style="margin-bottom: 8px;">⚠️ Processing Warning / Error</h4>
        <p>${res.message}</p>
      </div>
    `;
    return;
  }

  const ui = res.ui_data || {};

  // TEST AND SCORE METRIC TABLE
  if (node.type === "test_and_score") {
    const scores = ui.results || [];
    modalContentPane.innerHTML = `
      <div style="display: flex; justify-content: space-between; align-items: center;">
        <h3 style="font-size: 15px; color: #fff;">Model Evaluation Results (${ui.eval_method || 'K-Fold'}, Target: ${ui.target || 'N/A'})</h3>
        <span style="font-size: 12px; color: var(--text-muted);">${ui.sample_count || 0} samples evaluated</span>
      </div>

      <div class="table-container" style="max-height: 480px;">
        <table class="orange-table">
          <thead>
            <tr>
              <th>Model</th>
              <th>Type</th>
              ${ui.task_type === "Classification" ? `
                <th>Accuracy</th>
                <th>F1 Score</th>
                <th>Precision</th>
                <th>Recall</th>
              ` : `
                <th>MSE</th>
                <th>RMSE</th>
                <th>R² Score</th>
              `}
            </tr>
          </thead>
          <tbody>
            ${scores.map(s => `
              <tr>
                <td style="font-weight: 700; color: var(--orange-primary);">${s.model}</td>
                <td>${s.type}</td>
                ${ui.task_type === "Classification" ? `
                  <td style="font-weight: 600;">${(s.Accuracy * 100).toFixed(2)}%</td>
                  <td>${s.F1.toFixed(4)}</td>
                  <td>${s.Precision.toFixed(4)}</td>
                  <td>${s.Recall.toFixed(4)}</td>
                ` : `
                  <td>${s.MSE.toFixed(4)}</td>
                  <td>${s.RMSE.toFixed(4)}</td>
                  <td style="font-weight: 600; color: #81c784;">${s.R2.toFixed(4)}</td>
                `}
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    `;
  }

  // CONFUSION MATRIX
  else if (node.type === "confusion_matrix") {
    const matrix = ui.matrix || [];
    const labels = ui.labels || [];
    const models = ui.models || [];

    modalContentPane.innerHTML = `
      <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px;">
        <h3 style="font-size: 15px; color: #fff;">Confusion Matrix Breakdown</h3>
        <select id="cmModelSelect" class="nav-select">
          ${models.map(m => `<option value="${m}" ${ui.selected_model === m ? "selected" : ""}>${m}</option>`).join("")}
        </select>
      </div>

      <div class="cm-container">
        <table class="cm-table">
          <thead>
            <tr>
              <th style="background: transparent; border: none;"></th>
              <th colspan="${labels.length}" style="background: var(--bg-secondary); color: var(--text-muted); font-size: 11px;">PREDICTED CLASS</th>
            </tr>
            <tr>
              <th style="background: var(--bg-secondary); color: var(--text-muted); font-size: 11px;">ACTUAL CLASS</th>
              ${labels.map(l => `<th style="background: var(--bg-tertiary);">${l}</th>`).join("")}
            </tr>
          </thead>
          <tbody>
            ${matrix.map((row, rIdx) => `
              <tr>
                <th style="background: var(--bg-tertiary);">${labels[rIdx]}</th>
                ${row.map((val, cIdx) => `
                  <td class="${rIdx === cIdx ? 'cm-cell-diag' : (val > 0 ? 'cm-cell-error' : '')}">
                    ${val}
                  </td>
                `).join("")}
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    `;

    const cmSelect = modalContentPane.querySelector("#cmModelSelect");
    if (cmSelect) {
      cmSelect.addEventListener("change", (e) => {
        node.params.model = e.target.value;
        runPipeline();
      });
    }
  }

  // SCATTER PLOT (PLOTLY)
  else if (node.type === "scatter_plot") {
    modalContentPane.innerHTML = `<div id="plotlyChart" style="width: 100%; height: 500px;"></div>`;
    const points = ui.points || [];

    if (points.length === 0) {
      modalContentPane.innerHTML = `<div style="color: var(--text-muted); text-align: center; margin-top: 100px;">No plot points available for selected variables.</div>`;
      return;
    }

    // Group points by color class
    const tracesMap = {};
    points.forEach(p => {
      const cat = p.color || "Data";
      if (!tracesMap[cat]) {
        tracesMap[cat] = { x: [], y: [], text: [], mode: "markers", name: cat, type: "scatter", marker: { size: 9, opacity: 0.85 } };
      }
      tracesMap[cat].x.push(p.x);
      tracesMap[cat].y.push(p.y);
      tracesMap[cat].text.push(`Sample #${p.id}`);
    });

    const traces = Object.values(tracesMap);
    const isDark = document.body.classList.contains("dark-mode");
    const layout = {
      title: `${ui.x_col} vs ${ui.y_col}`,
      paper_bgcolor: isDark ? "#1c1c24" : "#ffffff",
      plot_bgcolor: isDark ? "#242430" : "#f8fafc",
      font: { color: isDark ? "#f1f5f9" : "#0f172a" },
      xaxis: { title: ui.x_col, gridcolor: isDark ? "#3b3b4d" : "#e2e8f0" },
      yaxis: { title: ui.y_col, gridcolor: isDark ? "#3b3b4d" : "#e2e8f0" },
      margin: { t: 40, r: 20, l: 50, b: 50 },
      legend: { font: { color: isDark ? "#f1f5f9" : "#0f172a" } }
    };

    Plotly.newPlot("plotlyChart", traces, layout, { responsive: true, displayModeBar: false });
  }

  // FEATURE STATISTICS
  else if (node.type === "feature_statistics") {
    const stats = ui.stats || [];
    modalContentPane.innerHTML = `
      <h3 style="font-size: 15px; color: #fff;">Feature Summary Statistics</h3>
      <div class="table-container">
        <table class="orange-table">
          <thead>
            <tr>
              <th>Feature</th>
              <th>Type</th>
              <th>Mean</th>
              <th>Std Dev</th>
              <th>Min</th>
              <th>Median</th>
              <th>Max</th>
              <th>Missing</th>
            </tr>
          </thead>
          <tbody>
            ${stats.map(s => `
              <tr>
                <td style="font-weight: 600; color: var(--orange-primary);">${s.name}</td>
                <td><span style="font-size: 10px; background: #3e3e50; padding: 2px 6px; border-radius: 4px;">${s.type}</span></td>
                <td>${s.mean !== undefined ? s.mean : '-'}</td>
                <td>${s.std !== undefined ? s.std : '-'}</td>
                <td>${s.min !== undefined ? s.min : '-'}</td>
                <td>${s.median !== undefined ? s.median : '-'}</td>
                <td>${s.max !== undefined ? s.max : '-'}</td>
                <td>${s.missing} (${s.missing_pct}%)</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    `;
  }

  // FEATURE IMPORTANCES FOR TREE / RF
  else if ((node.type === "tree" || node.type === "random_forest") && ui.feature_importances && ui.feature_importances.length > 0) {
    modalContentPane.innerHTML = `
      <h3 style="font-size: 15px; color: #fff; margin-bottom: 12px;">Feature Importances</h3>
      <div style="display: flex; flex-direction: column; gap: 8px;">
        ${ui.feature_importances.map(f => `
          <div class="bar-row">
            <span class="bar-label">${f.feature}</span>
            <div class="bar-track">
              <div class="bar-fill" style="width: ${(f.importance * 100)}%;"></div>
            </div>
            <span class="bar-val">${(f.importance * 100).toFixed(1)}%</span>
          </div>
        `).join("")}
      </div>
    `;
  }

  // DEFAULT / TABULAR VIEW (File, Data Table, Predictions, Preprocess, PCA, KMeans)
  else if (ui.rows && ui.columns) {
    const rows = ui.rows || [];
    const cols = ui.columns || [];

    modalContentPane.innerHTML = `
      <div style="display: flex; justify-content: space-between; align-items: center;">
        <span style="font-size: 13px; color: var(--text-muted); font-weight: 500;">
          Showing ${rows.length} of ${ui.total_rows || rows.length} rows (${cols.length} columns)
        </span>
      </div>

      <div class="table-container">
        <table class="orange-table">
          <thead>
            <tr>
              <th style="width: 40px;">#</th>
              ${cols.map(c => `<th>${c}</th>`).join("")}
            </tr>
          </thead>
          <tbody>
            ${rows.slice(0, 100).map((r, i) => `
              <tr>
                <td style="color: var(--text-muted);">${i + 1}</td>
                ${cols.map(c => `<td>${r[c] !== null && r[c] !== undefined ? r[c] : '<span style="color:#666;">NaN</span>'}</td>`).join("")}
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>
    `;
  } else {
    modalContentPane.innerHTML = `<div style="color: var(--text-muted); text-align: center; margin-top: 100px;">${res.message || "Ready"}</div>`;
  }
}

// Load Workflow Template Presets
async function loadTemplate(templateId) {
  try {
    const res = await fetch(`/api/template/${templateId}`);
    if (!res.ok) return;
    const tpl = await res.json();
    
    state.nodes = tpl.nodes || [];
    state.edges = tpl.edges || [];
    state.nodeResults = {};
    state.selectedNodeId = null;

    renderNodes();
    renderWires();
    await runPipeline();
    showToast(`Loaded template: ${tpl.name}`);
  } catch (err) {
    console.error("Failed to load template", err);
  }
}

// Save Workflow to JSON File
function saveWorkflowToFile() {
  const data = {
    tnspark_dataflow_version: "1.0",
    name: "workflow.tnspark",
    nodes: state.nodes,
    edges: state.edges
  };
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "tnspark_workflow.json";
  a.click();
  URL.revokeObjectURL(url);
  showToast("Workflow saved to file");
}

// Load Workflow from JSON File
function loadWorkflowFromFile(e) {
  const file = e.target.files[0];
  if (!file) return;

  const reader = new FileReader();
  reader.onload = async (event) => {
    try {
      const data = JSON.parse(event.target.result);
      if (data.nodes && data.edges) {
        state.nodes = data.nodes;
        state.edges = data.edges;
        state.nodeResults = {};
        renderNodes();
        renderWires();
        await runPipeline();
        showToast("Workflow loaded successfully!");
      } else {
        alert("Invalid workflow format.");
      }
    } catch (err) {
      alert("Failed to read workflow file: " + err);
    }
  };
  reader.readAsText(file);
}

// Simple Toast Notification
function showToast(message) {
  const existing = document.querySelector(".toast-msg");
  if (existing) existing.remove();

  const toast = document.createElement("div");
  toast.className = "toast-msg";
  toast.textContent = message;
  document.body.appendChild(toast);
  setTimeout(() => toast.remove(), 2600);
}

// Start application on page load
window.addEventListener("DOMContentLoaded", initApp);
