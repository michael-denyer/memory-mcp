(async function() {
    const SVG_NS = 'http://www.w3.org/2000/svg';
    const NODE_COLORS = {project: '#3b82f6', pattern: '#a855f7', reference: '#22c55e', conversation: '#eab308', episodic: '#6b7280'};
    const EDGE_COLORS = {relates_to: '#9ca3af', depends_on: '#3b82f6', contradicts: '#ef4444', supersedes: '#f97316', refines: '#a855f7', elaborates: '#22c55e'};
    const EDGE_FALLBACK = '#9ca3af';
    const CORE_R = 6.5;
    const CORE_R_HOVER = 8;
    const HALO_R = 13;
    const LABEL_DY = -16;

    const resp = await fetch('/api/graph');
    const data = await resp.json();
    const loading = document.getElementById('graph-loading');
    const svg = document.getElementById('graph-svg');
    const controls = document.getElementById('graph-controls');
    const list = document.getElementById('relationship-list');
    const edgeLegend = document.getElementById('edge-legend');

    if (!data.nodes || data.nodes.length === 0) {
        loading.textContent = 'No relationships yet';
        return;
    }

    loading.classList.add('hidden');
    svg.classList.remove('hidden');
    controls.classList.remove('hidden');

    // clientWidth is 0 for SVG elements, and width can stay 0 until first
    // paint (background/lazy-rendered tabs) - wait briefly for real layout.
    const containerEl = document.getElementById('graph-container');
    let containerRect = containerEl.getBoundingClientRect();
    for (let tries = 0; tries < 20 && containerRect.width === 0; tries++) {
        await new Promise((r) => setTimeout(r, 50));
        containerRect = containerEl.getBoundingClientRect();
    }
    const width = containerRect.width || 800;
    const height = containerRect.height || 400;
    const nodeMap = new Map();
    data.nodes.forEach((node) => nodeMap.set(node.id, node));

    const links = data.edges
        .filter((e) => nodeMap.has(e.from) && nodeMap.has(e.to))
        .map((e) => ({source: e.from, target: e.to}));

    // Connected components (union-find) drive cluster separation: each
    // component is pulled toward its own focus so clusters read apart.
    const parent = new Map();
    data.nodes.forEach((node) => parent.set(node.id, node.id));
    function find(x) {
        while (parent.get(x) !== x) {
            parent.set(x, parent.get(parent.get(x)));
            x = parent.get(x);
        }
        return x;
    }
    links.forEach((l) => {
        const ra = find(l.source);
        const rb = find(l.target);
        if (ra !== rb) parent.set(ra, rb);
    });
    const components = new Map();
    data.nodes.forEach((node) => {
        const root = find(node.id);
        if (!components.has(root)) components.set(root, []);
        components.get(root).push(node);
    });
    // Largest component sits at the center; the rest ring around it.
    const ordered = [...components.values()].sort((a, b) => b.length - a.length);
    const cx = width / 2;
    const cy = height / 2;
    const ringRadius = Math.min(width, height) * 0.28;
    const ringSlots = Math.max(1, ordered.length - 1);
    ordered.forEach((members, i) => {
        let fx = cx;
        let fy = cy;
        if (i > 0) {
            const angle = (2 * Math.PI * (i - 1)) / ringSlots;
            fx = cx + ringRadius * Math.cos(angle);
            fy = cy + ringRadius * Math.sin(angle);
        }
        members.forEach((node) => { node.focusX = fx; node.focusY = fy; });
    });

    // d3-force computes coordinates; rendering below stays hand-rolled.
    // Per-node foci replace the single center pull; collide is fixed since
    // labels are no longer always-on.
    d3.forceSimulation(data.nodes)
        .force('link', d3.forceLink(links).id((n) => n.id).distance(90).strength(0.6))
        .force('charge', d3.forceManyBody().strength(-220))
        .force('x', d3.forceX((n) => n.focusX).strength(0.09))
        .force('y', d3.forceY((n) => n.focusY).strength(0.14))
        .force('collide', d3.forceCollide().radius(16).strength(0.9))
        .stop()
        .tick(300);

    data.nodes.forEach((node) => {
        node.x = Math.max(24, Math.min(width - 24, node.x));
        node.y = Math.max(24, Math.min(height - 24, node.y));
    });

    // ---- viewBox (pan/zoom) ----
    const baseW = width;
    const initialViewBox = [0, 0, width, height];
    const viewBox = initialViewBox.slice();
    function applyViewBox() { svg.setAttribute('viewBox', viewBox.join(' ')); }
    applyViewBox();

    function clientToSvg(evt) {
        const rect = svg.getBoundingClientRect();
        return {
            x: viewBox[0] + (evt.clientX - rect.left) / rect.width * viewBox[2],
            y: viewBox[1] + (evt.clientY - rect.top) / rect.height * viewBox[3],
        };
    }

    // ---- layers (deterministic z-order: edges < halos < cores < labels) ----
    const edgeGroup = document.createElementNS(SVG_NS, 'g');
    const haloGroup = document.createElementNS(SVG_NS, 'g');
    const coreGroup = document.createElementNS(SVG_NS, 'g');
    const labelGroup = document.createElementNS(SVG_NS, 'g');
    [edgeGroup, haloGroup, coreGroup, labelGroup].forEach((g) => svg.appendChild(g));

    // ---- edges ----
    const edgeRefs = [];
    data.edges.forEach((edge) => {
        const a = nodeMap.get(edge.from);
        const b = nodeMap.get(edge.to);
        if (a && b) {
            const line = document.createElementNS(SVG_NS, 'line');
            line.setAttribute('x1', a.x);
            line.setAttribute('y1', a.y);
            line.setAttribute('x2', b.x);
            line.setAttribute('y2', b.y);
            line.setAttribute('stroke', EDGE_COLORS[edge.type] || EDGE_FALLBACK);
            line.setAttribute('stroke-width', '1');
            line.setAttribute('stroke-opacity', '0.35');
            edgeGroup.appendChild(line);
            edgeRefs.push({line, a, b});
        }
    });

    // ---- nodes: glow halo under a solid core, plus a hover-only label ----
    let labelsOn = false;
    data.nodes.forEach((node) => {
        const color = NODE_COLORS[node.type] || EDGE_FALLBACK;

        const halo = document.createElementNS(SVG_NS, 'circle');
        halo.setAttribute('cx', node.x);
        halo.setAttribute('cy', node.y);
        halo.setAttribute('r', HALO_R);
        halo.setAttribute('fill', color);
        halo.setAttribute('opacity', '0.25');
        halo.setAttribute('filter', 'url(#node-glow)');
        halo.setAttribute('pointer-events', 'none');
        haloGroup.appendChild(halo);

        const core = document.createElementNS(SVG_NS, 'circle');
        core.setAttribute('cx', node.x);
        core.setAttribute('cy', node.y);
        core.setAttribute('r', CORE_R);
        core.setAttribute('fill', color);
        core.style.cursor = 'pointer';
        core.__node = node;
        const title = document.createElementNS(SVG_NS, 'title');
        title.textContent = node.label;
        core.appendChild(title);
        coreGroup.appendChild(core);

        const text = document.createElementNS(SVG_NS, 'text');
        text.setAttribute('x', node.x);
        text.setAttribute('y', node.y + LABEL_DY);
        text.setAttribute('text-anchor', 'middle');
        text.setAttribute('font-size', '10');
        text.setAttribute('fill', '#e5e7eb');
        text.setAttribute('pointer-events', 'none');
        text.style.visibility = 'hidden';
        text.textContent = node.label.length > 28 ? node.label.slice(0, 28) + '…' : node.label;
        labelGroup.appendChild(text);

        node.halo = halo;
        node.core = core;
        node.text = text;

        core.addEventListener('pointerenter', () => {
            core.setAttribute('r', CORE_R_HOVER);
            text.style.visibility = 'visible';
        });
        core.addEventListener('pointerleave', () => {
            core.setAttribute('r', CORE_R);
            if (!labelsOn) text.style.visibility = 'hidden';
        });
    });

    function moveNode(node, x, y) {
        node.x = x;
        node.y = y;
        node.halo.setAttribute('cx', x);
        node.halo.setAttribute('cy', y);
        node.core.setAttribute('cx', x);
        node.core.setAttribute('cy', y);
        node.text.setAttribute('x', x);
        node.text.setAttribute('y', y + LABEL_DY);
        edgeRefs.forEach((er) => {
            if (er.a === node) { er.line.setAttribute('x1', x); er.line.setAttribute('y1', y); }
            if (er.b === node) { er.line.setAttribute('x2', x); er.line.setAttribute('y2', y); }
        });
    }

    // ---- interaction ----
    let dragNode = null;
    let panning = false;
    let panStart = null;
    let viewStart = null;

    svg.addEventListener('wheel', (e) => {
        e.preventDefault();
        const p = clientToSvg(e);
        let factor = e.deltaY < 0 ? 0.9 : 1.1;
        let newW = viewBox[2] * factor;
        newW = Math.max(baseW / 4, Math.min(baseW * 4, newW));
        factor = newW / viewBox[2];
        viewBox[0] = p.x - (p.x - viewBox[0]) * factor;
        viewBox[1] = p.y - (p.y - viewBox[1]) * factor;
        viewBox[2] *= factor;
        viewBox[3] *= factor;
        applyViewBox();
    }, {passive: false});

    svg.addEventListener('pointerdown', (e) => {
        const node = e.target.__node;
        if (node) {
            dragNode = node;
            svg.setPointerCapture(e.pointerId);
            e.preventDefault();
        } else if (e.target === svg) {
            panning = true;
            panStart = {x: e.clientX, y: e.clientY};
            viewStart = viewBox.slice();
            svg.setPointerCapture(e.pointerId);
            svg.style.cursor = 'grabbing';
        }
    });

    svg.addEventListener('pointermove', (e) => {
        if (dragNode) {
            const p = clientToSvg(e);
            moveNode(dragNode, p.x, p.y);
        } else if (panning) {
            const rect = svg.getBoundingClientRect();
            viewBox[0] = viewStart[0] - (e.clientX - panStart.x) / rect.width * viewBox[2];
            viewBox[1] = viewStart[1] - (e.clientY - panStart.y) / rect.height * viewBox[3];
            applyViewBox();
        }
    });

    function endInteraction(e) {
        dragNode = null;
        panning = false;
        svg.style.cursor = 'grab';
        try { svg.releasePointerCapture(e.pointerId); } catch (_) {}
    }
    svg.addEventListener('pointerup', endInteraction);
    svg.addEventListener('pointercancel', endInteraction);

    // ---- view controls ----
    const labelsToggle = document.getElementById('toggle-labels');
    const linksToggle = document.getElementById('toggle-links');
    const resetBtn = document.getElementById('reset-view');
    labelsOn = labelsToggle.checked;
    edgeGroup.style.display = linksToggle.checked ? '' : 'none';

    labelsToggle.addEventListener('change', () => {
        labelsOn = labelsToggle.checked;
        data.nodes.forEach((node) => {
            node.text.style.visibility = labelsOn ? 'visible' : 'hidden';
        });
    });
    linksToggle.addEventListener('change', () => {
        edgeGroup.style.display = linksToggle.checked ? '' : 'none';
    });
    resetBtn.addEventListener('click', () => {
        initialViewBox.forEach((v, i) => { viewBox[i] = v; });
        applyViewBox();
    });

    // ---- edge-type legend (built from the types actually present) ----
    const presentTypes = [...new Set(data.edges.map((e) => e.type))];
    if (presentTypes.length > 0) {
        const label = document.createElement('span');
        label.className = 'text-gray-500 text-xs uppercase tracking-wider';
        label.textContent = 'Edges';
        edgeLegend.appendChild(label);
        presentTypes.forEach((type) => {
            const item = document.createElement('div');
            item.className = 'flex items-center gap-2';
            const swatch = document.createElement('span');
            swatch.className = 'inline-block w-4 h-0.5';
            swatch.style.backgroundColor = EDGE_COLORS[type] || EDGE_FALLBACK;
            const name = document.createElement('span');
            name.className = 'text-gray-400';
            name.textContent = type;
            item.appendChild(swatch);
            item.appendChild(name);
            edgeLegend.appendChild(item);
        });
    }

    // ---- relationship list ----
    data.edges.slice(0, 20).forEach((edge) => {
        const from = nodeMap.get(edge.from);
        const to = nodeMap.get(edge.to);
        if (from && to) {
            const row = document.createElement('div');
            row.className = 'p-4 flex items-center gap-4 text-sm';
            const fromSpan = document.createElement('span');
            fromSpan.className = 'text-gray-200 truncate flex-1';
            fromSpan.textContent = from.label;
            const typeSpan = document.createElement('span');
            typeSpan.className = 'px-2 py-0.5 text-xs rounded bg-purple-500/20 text-purple-400 border border-purple-500/30';
            typeSpan.textContent = edge.type;
            const toSpan = document.createElement('span');
            toSpan.className = 'text-gray-200 truncate flex-1';
            toSpan.textContent = to.label;
            row.appendChild(fromSpan);
            row.appendChild(typeSpan);
            row.appendChild(toSpan);
            list.appendChild(row);
        }
    });

    if (data.edges.length === 0) {
        const empty = document.createElement('div');
        empty.className = 'p-8 text-center text-gray-500';
        empty.textContent = 'No relationships found';
        list.appendChild(empty);
    }
})();
