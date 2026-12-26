(() => {
  const data = window.SCORE;
  const { moves, questions, fixed, families } = data;
  const SVG = "http://www.w3.org/2000/svg";
  const SETUPS = { solo: "one agent", tries: "one agent, several tries", team: "planner and workers", critic: "worker and critic" };
  const small = data.models[0];
  const $ = (id) => document.getElementById(id);
  const percent = (v) => `${Math.round(v * 100)}%`;

  const describe = (move) => {
    if (move === "stay") return { model: small, setup: "solo" };
    const cut = move.lastIndexOf("/");
    return { model: move.slice(0, cut), setup: move.slice(cut + 1) };
  };
  const label = (move) => {
    const { model, setup } = describe(move);
    return `${SETUPS[setup]} on ${model}`;
  };

  /* the same rule the Python gate uses: best chance minus price times cost, ties stay solo */
  const choose = (price) => questions.map((q) => {
    let best = 0;
    let value = q.chance[0];
    for (let j = 1; j < moves.length; j++) {
      const v = q.chance[j] - price * q.extra[j];
      if (v > value) { value = v; best = j; }
    }
    return best;
  });
  const mean = (list) => list.reduce((a, b) => a + b, 0) / list.length;
  const startCost = mean(questions.map((q) => q.cost[0]));
  const topCost = Math.max(...Object.values(fixed).map((f) => f.cost));

  const picksFor = (budget) => {
    for (let i = -1; i <= 160; i++) {
      const price = i < 0 ? 0 : 1e-4 * Math.pow(1e7, i / 160);
      const picks = choose(price);
      const spend = startCost + mean(questions.map((q, k) => q.extra[picks[k]]));
      if (spend <= budget) return picks;
    }
    return questions.map(() => 0);
  };

  /* best accuracy from flipping a weighted coin between two fixed setups */
  const mixing = (cost) => {
    const points = Object.values(fixed);
    let best = 0;
    for (const a of points) {
      if (a.cost <= cost) best = Math.max(best, a.accuracy);
      for (const b of points) {
        if (a.cost <= cost && cost <= b.cost && b.cost > a.cost) {
          best = Math.max(best, a.accuracy + (b.accuracy - a.accuracy) * (cost - a.cost) / (b.cost - a.cost));
        }
      }
    }
    return best;
  };

  const make = (name, attrs, parent) => {
    const node = document.createElementNS(SVG, name);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    if (parent) parent.append(node);
    return node;
  };

  const GAP = 9;          // distance between stave lines
  const TOP = 48;         // space above the top line for stems
  const HEIGHT = TOP + GAP * 4 + 26;
  const STEP = 27;
  const costs = questions.flatMap((q) => q.cost).filter((c) => c > 0);
  const lowest = Math.log(Math.min(...costs));
  const highest = Math.log(Math.max(...costs));
  /* pitch is compute: the bottom line is the cheapest run in the benchmark, the top line the dearest */
  const pitch = (cost) => TOP + GAP * 4 - Math.round(((Math.log(cost) - lowest) / (highest - lowest)) * 8) * (GAP / 2);

  const drawNote = (parent, x, y, move, right) => {
    const { model, setup } = describe(move);
    const g = make("g", { class: `note${model === small ? "" : " big"}${right ? "" : " wrong"}` }, parent);
    make("rect", { class: "hit", x: x - STEP / 2, y: 4, width: STEP, height: HEIGHT - 8, rx: 3 }, g);
    const heads = { solo: 1, tries: 1, critic: 2, team: 3 }[setup];
    const top = y - (heads - 1) * GAP;
    make("line", { class: "stem", x1: x + 5.2, x2: x + 5.2, y1: y - 1, y2: top - 27 }, g);
    if (setup === "tries") {
      for (const d of [0, 6]) make("line", { class: "roll", x1: x + .6, x2: x + 9.8, y1: top - 13 - d, y2: top - 17 - d }, g);
    }
    for (let h = 0; h < heads; h++) {
      const cy = y - h * GAP;
      make("ellipse", { class: "head", cx: x, cy, rx: 5.4, ry: 3.9, transform: `rotate(-20 ${x} ${cy})` }, g);
    }
    return g;
  };

  let picks = [];
  let chosen = null;

  const drawScore = () => {
    const root = $("score");
    const width = root.clientWidth;
    const perLine = Math.max(8, Math.floor((width - 12) / STEP));
    root.replaceChildren();
    for (const [family, name] of Object.entries(families)) {
      const rows = questions.map((q, i) => i).filter((i) => questions[i].family === family);
      const right = mean(rows.map((i) => questions[i].correct[picks[i]]));
      const box = document.createElement("div");
      box.className = "stave";
      const title = document.createElement("h3");
      title.textContent = name;
      const note = document.createElement("span");
      note.textContent = `${percent(right)} correct`;
      title.append(note);
      box.append(title);
      for (let start = 0; start < rows.length; start += perLine) {
        const part = rows.slice(start, start + perLine);
        const svg = make("svg", { viewBox: `0 0 ${width} ${HEIGHT}`, role: "group", "aria-label": name });
        const lines = make("g", { class: "lines" }, svg);
        for (let l = 0; l < 5; l++) make("path", { d: `M0 ${TOP + l * GAP + .5}H${width}` }, lines);
        part.forEach((i, k) => {
          const q = questions[i];
          const j = picks[i];
          const g = drawNote(svg, 18 + k * STEP, pitch(q.cost[j]), moves[j], q.correct[j]);
          g.setAttribute("tabindex", "0");
          g.setAttribute("role", "button");
          g.setAttribute("aria-label", `${q.id}, ${label(moves[j])}, ${q.correct[j] ? "correct" : "wrong"}`);
          g.classList.toggle("chosen", i === chosen);
          g.addEventListener("click", () => open(i));
          g.addEventListener("keydown", (e) => {
            if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(i); }
          });
        });
        box.append(svg);
      }
      root.append(box);
    }
  };

  const update = () => {
    const t = Number($("budget").value) / 100;
    const budget = startCost * Math.pow(topCost / startCost, t) * (t === 0 ? 1 : 1.0001);
    picks = t === 0 ? questions.map(() => 0) : picksFor(budget);
    const accuracy = mean(questions.map((q, i) => q.correct[picks[i]]));
    const cost = mean(questions.map((q, i) => q.cost[picks[i]]));
    const solo = mean(picks.map((p) => (p === 0 ? 1 : 0)));
    $("accuracy").textContent = percent(accuracy);
    $("cost").textContent = cost.toFixed(2);
    $("solo").textContent = percent(solo);
    const other = mixing(cost);
    const gap = Math.round(accuracy * 100) - Math.round(other * 100);
    const verdict = gap > 0 ? `${gap} points more than` : gap < 0 ? `${-gap} points less than` : "the same as";
    $("versus").textContent = `That is ${verdict} the ${percent(other)} you would get at the same compute by picking between fixed setups at random.`;
    drawScore();
  };

  const loadTraces = () => new Promise((resolve, reject) => {
    if (window.TRACES) return resolve(window.TRACES);
    const tag = document.createElement("script");
    tag.src = "data/traces.js";
    tag.onload = () => resolve(window.TRACES);
    tag.onerror = () => reject(new Error("missing traces"));
    document.head.append(tag);
  });

  const text = (tag, content, className) => {
    const node = document.createElement(tag);
    node.textContent = content;
    if (className) node.className = className;
    return node;
  };

  const open = async (i) => {
    chosen = i;
    document.querySelectorAll(".note.chosen").forEach((n) => n.classList.remove("chosen"));
    drawScore();
    const q = questions[i];
    const box = $("reader");
    box.hidden = false;
    box.replaceChildren(text("h2", `${families[q.family]}, question ${q.id.split("-").slice(1).join("-")}`), text("p", q.prompt, "prompt"));
    if (q.gold !== null) box.append(text("p", `Correct answer: ${Array.isArray(q.gold) ? q.gold.join(", ") : q.gold}`));
    const gain = Math.round(q.chance[0] * 100);
    box.append(text("p", `After the first attempt, the gate gave it a ${gain}% chance of being right. At this budget it chose ${label(moves[picks[i]])}.`));
    const tabs = document.createElement("div");
    tabs.className = "tabs";
    const steps = document.createElement("div");
    box.append(tabs, steps);
    box.focus({ preventScroll: true });
    box.scrollIntoView({ block: "start", behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });

    let traces;
    try {
      traces = (await loadTraces())[q.id];
    } catch {
      steps.append(text("p", "The transcripts did not load. Refresh the page to try again."));
      return;
    }
    const show = (name) => {
      for (const b of tabs.children) b.setAttribute("aria-pressed", String(b.dataset.name === name));
      steps.replaceChildren(...traces[name].steps.map(([role, read, wrote, body]) => {
        const row = document.createElement("div");
        row.className = "step";
        const who = document.createElement("div");
        who.append(text("b", role), text("small", `read ${read}, wrote ${wrote} tokens`));
        row.append(who, text("pre", body));
        return row;
      }));
    };
    const { model, setup } = describe(moves[picks[i]]);
    for (const [name, run] of Object.entries(traces)) {
      const b = text("button", `${label(name)}: ${run.correct ? "correct" : "wrong"}`);
      b.type = "button";
      b.dataset.name = name;
      b.addEventListener("click", () => show(name));
      tabs.append(b);
    }
    show(`${model}/${setup}`);
  };

  const drawKey = () => {
    const big = data.models[data.models.length - 1];
    const items = [
      [`${small}/solo`, 1, "one agent, correct"],
      [`${small}/solo`, 0, "one agent, wrong"],
      [`${small}/tries`, 1, "one agent, several tries"],
      [`${small}/critic`, 1, "worker and critic"],
      [`${small}/team`, 1, "planner and workers"],
    ];
    if (big !== small) {
      const larger = data.models.slice(1).join(", ");
      items.push([`${big}/solo`, 1, `blue: a larger model (${larger})`]);
    }
    for (const [move, right, words] of items) {
      const li = document.createElement("li");
      const svg = make("svg", { viewBox: `0 30 ${STEP + 4} 62`, "aria-hidden": "true" });
      drawNote(svg, STEP / 2, TOP + GAP * 4 - 8, move, right);
      li.append(svg, text("span", words));
      $("key").append(li);
    }
    const li = document.createElement("li");
    li.append(text("span", "Higher on the stave means more compute."));
    $("key").append(li);
  };

  const drawFixed = () => {
    const head = "<thead><tr><th>Setup</th><th>Correct</th><th>Compute units per question</th></tr></thead>";
    const rows = Object.entries(fixed).sort((a, b) => a[1].cost - b[1].cost).map(([name, f]) =>
      `<tr><td>${label(name)}</td><td>${percent(f.accuracy)}</td><td>${f.cost.toFixed(2)}</td></tr>`);
    $("fixed").innerHTML = `${head}<tbody>${rows.join("")}</tbody>`;
  };

  $("foot").textContent = `${questions.length} questions that ran on every model. The full set has ${data.runs.toLocaleString("en")} runs and ${data.tokens.toLocaleString("en")} tokens. One compute unit is 1,000 tokens written by a one-billion-parameter model; tokens read count for a quarter.`;
  drawKey();
  drawFixed();
  update();
  $("budget").addEventListener("input", update);
  let last = $("score").clientWidth;
  addEventListener("resize", () => {
    if ($("score").clientWidth !== last) { last = $("score").clientWidth; drawScore(); }
  });
})();
