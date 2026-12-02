const assets = "assets/";
const head = "Head camera";
const wrist = "Left wrist camera";

const toast = {
  start: "t05-000001_cam_head",
  approach: "t05-000042_cam_head",
  lift: "t05-000065_cam_head",
  plan: "t05-000042_cam_head",
  clamp: "t05-clamp",
  approachWrist: "t05-000042_cam_left_wrist",
  liftWrist: "t05-000065_cam_left_wrist"
};

const approachPoint = [236.916, 190.887, "e000160"];

const observe = {
  label: "Observe", kind: "RGB-D + state", tag: "Current observation",
  title: "Locate the slice",
  text: "The execution VLM receives calibrated RGB-D views, the measured robot state, and the task instruction.",
  camera: head
};

const execution = {
  single: [
    {...observe, image: toast.start, alt: "Head-camera observation of the bread and toaster before the approach"},
    {
      label: "Send one move", kind: "move_eef", tone: "clay", image: toast.start, camera: head,
      request: true, tag: "Direct command", title: "Move above the slice",
      text: "The VLM sends one bounded end-effector move. The host checks and executes the command before returning a new observation.",
      alt: "Left arm at the start of the direct approach"
    },
    {
      label: "Read feedback", kind: "40 / 40 steps", image: toast.approach, camera: head,
      alternate: toast.approachWrist, point: approachPoint, tag: "Measured outcome", title: "The gripper is above the slice",
      text: "The gripper is now above the bread. This measured pose becomes the starting point for the staged plan.",
      alt: "Left arm poised above a slice at the endpoint of the direct move"
    }
  ],
  plan: [
    {...observe, image: toast.approach, alternate: toast.approachWrist, point: approachPoint, alt: "The gripper is positioned over the first slice after the preceding bounded move"},
    {
      label: "Propose waypoints", kind: "plan_motion", tone: "blue", image: toast.approach, camera: head,
      point: approachPoint, tag: "Staged action", title: "Plan a grasp, then a lift",
      text: "The VLM specifies a sequence of poses and gripper events. The host prepares the motion and caches the stages for approval.",
      alt: "Current gripper pose before the staged grasp and lift"
    },
    {
      label: "Review preview", kind: "0 executed steps", tone: "blue", path: true, point: approachPoint, image: toast.plan, camera: "Head camera · plan preview",
      tag: "Planned geometry", title: "Preview before moving",
      text: "From the measured pose, the plan descends to grasp the slice and then lifts it. The VLM reviews the projected path before moving.",
      alt: "Head-camera image before the planned grasp and lift"
    },
    {
      label: "Approve and execute", kind: "execute_plan", image: toast.clamp, camera: head,
      point: [244.380, 210.714, "e000203"], tag: "Executed motion", title: "Close the gripper on the slice",
      text: "The VLM approves execution to the next observation boundary. The host checks and runs the cached motion. This frame shows the grasp stage.",
      alt: "Recorded head-camera observation at the closed-gripper stage of the plan"
    },
    {
      label: "Read feedback", kind: "Slice lifted", image: toast.lift, camera: head, alternate: toast.liftWrist,
      point: [227.917, 166.829, "e000250"], tag: "Measured outcome", title: "The slice has lifted",
      text: "The updated images, measured state, and execution receipt return to the VLM, which can continue or adjust the plan.",
      alt: "Observed result with the lifted bread slice clear of its holder"
    }
  ]
};

const memory = [
  {
    label: "Prepare the context", kind: "Memory agent", tone: "green", image: "press-scene", camera: head,
    tag: "Task preparation", title: "Select relevant experience",
    text: "Before Press by Number begins, the memory agent selects experience about how to verify a spring-loaded button press.",
    alt: "Scene with the two arms and the button panel used in Press by Number"
  },
  {
    label: "Load the earlier procedure", kind: "Reusable knowledge", tone: "green", image: "orange-contact",
    camera: "Wrist camera · source task", tag: "Retrieved entry · r35", title: "Press, hold, then check recovery",
    text: "The host puts the knowledge entry in the execution VLM’s initial context. The entry draws on an orange-button press from Swap Blocks.",
    alt: "Source evidence of the gripper pressing an orange button in Swap Blocks"
  },
  {
    label: "Apply and observe", kind: "Execution VLM", image: "red-contact", camera: "Wrist camera · target task",
    tag: "Executed action", title: "Apply the check to a red button",
    text: "The VLM cites the retrieved entry, holds the red button long enough to observe contact, then retreats to check recovery.",
    alt: "Target wrist-camera observation of the gripper in contact with the red button"
  },
  {
    label: "Keep the evidence", kind: "Raw evidence", image: "red-after", camera: "Wrist camera · after retreat",
    tag: "Raw evidence", title: "Store the interaction record",
    text: "The host retains camera frames, action arguments and motion receipts. The memory agent can trace its interpretation back to those records.",
    alt: "Red button seen from the wrist camera after the gripper retreats",
    strip: [["orange-contact", "Orange · earlier"], ["red-contact", "Red · in contact"], ["red-after", "Red · after retreat"]]
  },
  {
    label: "Form a case", kind: "Conditional case", tone: "green", image: "red-after", camera: "Wrist camera · after retreat",
    tag: "Conditional cases", title: "Record when the check worked",
    text: "Under spring-loaded contact, the case links a held press and controlled retreat to the observed button recovery in this setup.",
    alt: "After-retreat image underlying the observed button recovery",
    strip: [["red-contact", "Red · press"], ["blue-contact", "Blue · press"], ["blue-after", "Blue · recovery"]]
  },
  {
    label: "Revise the entry", kind: "Reusable knowledge", tone: "green", image: "blue-after", camera: "Wrist camera · supporting evidence",
    diff: true, tag: "Reusable knowledge · r38", title: "Extend the entry with new support",
    text: "The memory agent proposes a revision. After validation, the same entry links the earlier orange case to new red and blue cases and records the conditions supported by each.",
    alt: "Blue button after retreat, one of the observations linked to the revised entry",
    strip: [["orange-contact", "Orange · existing"], ["red-after", "Red · new"], ["blue-after", "Blue · new"]]
  }
];

const examples = [
  {
    title: "Use the table to switch arms", source: 6, scope: "Cross-task reuse",
    frames: [["stack-source", "Stack Blocks"], ["stack-finish", "Stack Blocks by Language"]],
    when: "The arm holding a block cannot reach the stack along a feasible path.",
    action: "Set the block on the table where the other arm can reach it.",
    check: "Regrasp with the other arm and check the new approach.",
    evidence: "After two rejected paths in Stack Blocks by Language, the VLM draws on an earlier recovery in Stack Blocks and completes the stack.",
    trace: [["stack-staged", "Block on table"], ["stack-regrasp", "Other arm regrips"], ["stack-finish", "Stack completed"]]
  },
  {
    title: "Check that the button returns", source: 17, scope: "Cross-task reuse",
    frames: [["orange-contact", "Swap Blocks"], ["red-contact", "Press by Number"]],
    when: "A spring-loaded button has to register a press and recover.",
    action: "Hold contact briefly so the wrist view can capture the depressed state.",
    check: "Retreat and observe whether the button returns.",
    evidence: "An orange-button case guides the red-button press. The agent later revises the same knowledge entry with evidence from the red and blue buttons.",
    trace: [["orange-after", "Earlier recovery"], ["red-after", "Red after retreat"], ["blue-after", "Blue after retreat"]]
  },
  {
    title: "Remeasure the tool after a turn", source: 6, scope: "Cross-task reuse",
    frames: [["hammer-source-wrist", "Store Tools"], ["hammer-target-wrist", "Pack Objects"]],
    when: "An elongated tool can shift in the jaws as the wrist rotates.",
    action: "Take a fresh wrist view after turning the tool.",
    check: "Estimate its pose in the gripper again before choosing a placement.",
    evidence: "In Pack Objects, the executed measurement cites knowledge from Store Tools. The frames show local pose checks in both tasks.",
    trace: [["hammer-source-head", "Source context"], ["hammer-target-head", "Target context"], ["hammer-target-wrist", "Wrist recheck"]]
  },
  {
    title: "Confirm slot entry before release", source: 4, scope: "Same-task evidence",
    frames: [["toast-release", "Before release"], ["toast-outside", "After the failed release"]],
    when: "The slice is aligned above a slot but its lower edge is hard to see.",
    action: "Use a view that confirms the lower edge is inside the slot.",
    check: "Observe whether the slice stays in the slot after release.",
    evidence: "In a Make Toast rollout, the slice tilted out after an unconfirmed release. Its conditional case added support for the lower-edge check.",
    trace: [["toast-release", "Entry unconfirmed"], ["toast-tilt", "Slice tilts outward"], ["toast-outside", "Slice outside"]]
  }
];

const $ = (selector) => document.querySelector(selector);
const root = $("#loop-panel");
const tabs = [...document.querySelectorAll("#loop-tabs [role=tab]")];
const modes = [...document.querySelectorAll("[data-mode]")];
const steps = $("#steps");
const scrub = $("#scrub");
const play = $("#play-loop");
const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");
let loop = "execution";
let mode = "plan";
let current = 2;
let timer = 0;
let playing = false;
let camera = "head";
let imageGeneration = 0;

function currentSteps() {
  return loop === "execution" ? execution[mode] : memory;
}

function fillImageStrip(container, pictures) {
  container.replaceChildren();
  for (const [name, caption] of pictures) {
    const figure = document.createElement("figure");
    const img = document.createElement("img");
    const label = document.createElement("figcaption");
    img.src = assets + name + ".webp";
    img.alt = caption;
    img.loading = "lazy";
    label.textContent = caption;
    figure.append(img, label);
    container.append(figure);
  }
}

function showImage(state, onReady) {
  const image = $("#scene-image");
  const incoming = $("#scene-incoming");
  const useWrist = camera === "wrist" && state.alternate;
  const next = assets + (useWrist ? state.alternate : state.image) + ".webp";
  const generation = ++imageGeneration;
  incoming.classList.remove("show");
  incoming.hidden = true;
  image.alt = useWrist ? "Wrist-camera view of " + state.title.toLowerCase() : state.alt;
  if (image.getAttribute("src") === next) {
    onReady();
    return;
  }
  if (reduced.matches || !image.complete) {
    image.src = next;
    onReady();
    return;
  }
  const preloaded = new Image();
  preloaded.onload = () => {
    if (generation !== imageGeneration) return;
    incoming.src = next;
    incoming.hidden = false;
    requestAnimationFrame(() => {
      if (generation === imageGeneration) incoming.classList.add("show");
    });
    setTimeout(() => {
      if (generation !== imageGeneration) return;
      image.src = next;
      incoming.hidden = true;
      onReady();
    }, 365);
  };
  preloaded.onerror = () => { if (generation === imageGeneration) image.src = next; };
  preloaded.src = next;
}

function drawStep() {
  const items = currentSteps();
  const state = items[current];
  const overlays = ["#planned-path", "#plan-legend", "#plan-detail", "#request-path", "#measured-point", "#action-legend"];
  for (const selector of overlays) $(selector).setAttribute("hidden", "");
  showImage(state, () => {
    $("#planned-path").toggleAttribute("hidden", !state.path);
    $("#plan-legend").hidden = !state.path;
    $("#plan-detail").hidden = !state.path;
    $("#request-path").toggleAttribute("hidden", !state.request);
    const showPoint = state.point && camera !== "wrist";
    const point = $("#measured-point");
    point.toggleAttribute("hidden", !showPoint);
    if (showPoint) {
      const [x, y, event] = state.point;
      point.dataset.event = event;
      for (const circle of point.querySelectorAll("circle")) {
        circle.setAttribute("cx", String(x));
        circle.setAttribute("cy", String(y));
      }
    }
    const legend = $("#action-legend");
    legend.hidden = !(state.request || (showPoint && !state.path));
    legend.classList.toggle("target", Boolean(state.request));
    legend.textContent = state.request ? "Requested target" : "Measured gripper center";
  });
  $("#scene-label").textContent = camera === "wrist" && state.alternate ? wrist : state.camera;
  const tag = $("#scene-tag");
  tag.className = "mono tag " + (state.tone || "");
  tag.textContent = state.tag;
  $("#scene-title").textContent = state.title;
  $("#scene-description").textContent = state.text;
  const evidence = $("#evidence-strip");
  evidence.hidden = !state.strip;
  if (state.strip) fillImageStrip(evidence, state.strip);
  const cameras = $("#camera-controls");
  cameras.hidden = !state.alternate;
  for (const button of cameras.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.camera === camera));
  }
  for (const [index, listItem] of Array.from(steps.children).entries()) {
    const button = listItem.querySelector("button");
    button.classList.toggle("is-past", index < current);
    button.toggleAttribute("data-active", index === current);
    if (index === current) button.setAttribute("aria-current", "step");
    else button.removeAttribute("aria-current");
  }
  $("#entry-diff").hidden = !state.diff;
  const layers = $("#memory-layers");
  layers.hidden = loop !== "memory";
  for (const button of layers.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.layer) === current));
  }
  scrub.max = String(items.length - 1);
  scrub.value = String(current);
  scrub.setAttribute("aria-valuetext", state.label);
  $("#step-count").textContent = (current + 1) + " / " + items.length;
  $("#previous-step").disabled = current === 0;
  $("#next-step").disabled = current === items.length - 1;
  $("#step-announcement").textContent = state.label + ". " + state.title;
}

function renderTimeline() {
  steps.replaceChildren();
  currentSteps().forEach((item, index) => {
    const li = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "step-button " + (item.tone || "");
    const dot = document.createElement("span");
    dot.className = "dot";
    dot.setAttribute("aria-hidden", "true");
    const label = document.createElement("strong");
    label.textContent = item.label;
    const kind = document.createElement("small");
    kind.textContent = item.kind;
    button.append(dot, label, kind);
    button.addEventListener("click", () => selectStep(index));
    li.append(button);
    steps.append(li);
  });
  drawStep();
}

function updatePlaybackLabel() {
  play.textContent = playing ? "❚❚ Pause" : current === currentSteps().length - 1 ? "↻ Replay sequence" : "▶ Play sequence";
}

function stopPlayback() {
  clearTimeout(timer);
  playing = false;
  updatePlaybackLabel();
}

function selectStep(index) {
  stopPlayback();
  current = Math.max(0, Math.min(currentSteps().length - 1, index));
  camera = "head";
  drawStep();
  updatePlaybackLabel();
}

function playNext() {
  drawStep();
  updatePlaybackLabel();
  if (current === currentSteps().length - 1) {
    stopPlayback();
    return;
  }
  timer = setTimeout(() => {
    current += 1;
    playNext();
  }, 2600);
}

play.addEventListener("click", () => {
  if (playing) {
    stopPlayback();
    return;
  }
  playing = true;
  camera = "head";
  current = 0;
  playNext();
});

function selectLoop(next) {
  if (next === loop) return;
  stopPlayback();
  loop = next;
  current = loop === "execution" && mode === "plan" ? 2 : 0;
  camera = "head";
  const active = loop === "memory" ? "memory-tab" : "execution-tab";
  root.setAttribute("aria-labelledby", active);
  $("#mode-heading").hidden = loop === "memory";
  $("#method-source").textContent = loop === "memory" ? "Figure E1 in the paper" : "Figure 2 in the paper";
  $("#method-source").href = assets + (loop === "memory" ? "snowball-paper.pdf#page=17" : "snowball-paper.pdf#page=4");
  for (const tab of tabs) {
    const selected = tab.id === active;
    tab.setAttribute("aria-selected", String(selected));
    tab.tabIndex = selected ? 0 : -1;
  }
  $("#signal-kind").textContent = loop === "memory" ? "Swap Blocks → Press by Number" : "RoboDojo · Make Toast";
  $("#signal-instruction").textContent = loop === "memory" ? "Verify a button press and its recovery." : "Lift a slice of bread.";
  $("#method-note").textContent = loop === "memory"
    ? "The three library layers stay connected. Reusable knowledge retains its applicability conditions and points back to cases and evidence."
    : "Both modes appear in sequence in the same rollout. The bounded move approaches the bread. The staged plan grasps and lifts it.";
  renderTimeline();
  updatePlaybackLabel();
}

tabs.forEach((tab, index) => {
  tab.addEventListener("click", () => selectLoop(index === 0 ? "execution" : "memory"));
  tab.addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const selected = event.key === "Home" ? 0 : event.key === "End" ? 1 : 1 - index;
    selectLoop(selected === 0 ? "execution" : "memory");
    tabs[selected].focus();
  });
});

for (const button of modes) {
  button.addEventListener("click", () => {
    if (mode === button.dataset.mode) return;
    stopPlayback();
    const label = currentSteps()[current].label;
    mode = button.dataset.mode;
    const equivalent = currentSteps().findIndex((item) => item.label === label);
    current = equivalent < 0 ? 1 : equivalent;
    camera = "head";
    for (const sibling of modes) sibling.setAttribute("aria-pressed", String(sibling === button));
    renderTimeline();
    updatePlaybackLabel();
  });
}

scrub.addEventListener("input", () => selectStep(Number(scrub.value)));
$("#previous-step").addEventListener("click", () => selectStep(current - 1));
$("#next-step").addEventListener("click", () => selectStep(current + 1));

for (const button of document.querySelectorAll("[data-layer]")) {
  button.addEventListener("click", () => selectStep(Number(button.dataset.layer)));
}
for (const button of document.querySelectorAll("[data-camera]")) {
  button.addEventListener("click", () => {
    stopPlayback();
    camera = button.dataset.camera;
    drawStep();
  });
}

const demo = $("#demo-video");
const film = demo.parentElement;
const demoPlay = $(".film-play");
demoPlay.hidden = false;
film.classList.add("has-overlay");
demo.controls = false;
$("#watch-demo").addEventListener("click", () => {
  if (!demoPlay.hidden) demoPlay.click();
});
demoPlay.addEventListener("click", async () => {
  try {
    await demo.play();
    film.classList.remove("has-overlay");
    demo.controls = true;
    demoPlay.hidden = true;
    demo.focus({preventScroll: true});
  } catch {
    film.classList.remove("has-overlay");
    demo.controls = true;
    demoPlay.hidden = true;
  }
});

const carousel = $("#carousel");
const cards = [];
const previousCase = $("#previous-case");
const nextCase = $("#next-case");
for (const entry of examples) {
  const article = document.createElement("article");
  article.className = "case-card";
  article.innerHTML = '<div class="case-frames"></div><div class="case-content"><span class="case-scope mono"></span><h3></h3><dl></dl><details><summary>See supporting observations</summary><p></p><div class="case-trace"></div><a class="case-source">Read the case in the paper</a></details></div>';
  article.querySelector(".case-scope").textContent = entry.scope;
  article.querySelector("h3").textContent = entry.title;
  article.querySelector(".case-source").href = assets + "snowball-paper.pdf#page=" + entry.source;
  fillImageStrip(article.querySelector(".case-frames"), entry.frames);
  article.querySelector("details p").textContent = entry.evidence;
  fillImageStrip(article.querySelector(".case-trace"), entry.trace);
  const definition = article.querySelector("dl");
  for (const [label, text] of [["When", entry.when], ["Do", entry.action], ["Check", entry.check]]) {
    const term = document.createElement("dt");
    const description = document.createElement("dd");
    term.textContent = label;
    description.textContent = text;
    definition.append(term, description);
  }
  cards.push(article);
  carousel.append(article);
}

let caseIndex = 0;
let scrollFrame = 0;

function cardOffset(card) {
  return card.getBoundingClientRect().left - cards[0].getBoundingClientRect().left;
}

function updateCarousel() {
  const max = carousel.scrollWidth - carousel.clientWidth;
  const scroll = carousel.scrollLeft;
  let nearest = 0;
  let distance = Infinity;
  cards.forEach((card, index) => {
    const target = Math.min(max, cardOffset(card));
    const delta = Math.abs(target - scroll);
    if (delta < distance) {
      nearest = index;
      distance = delta;
    }
  });
  caseIndex = nearest;
  previousCase.disabled = scroll < 2;
  nextCase.disabled = scroll >= max - 2;
  $("#case-count").textContent = (caseIndex + 1) + " / " + cards.length;
}

function moveCarousel(direction) {
  const target = Math.max(0, Math.min(cards.length - 1, caseIndex + direction));
  carousel.scrollTo({left: cardOffset(cards[target]), behavior: reduced.matches ? "instant" : "smooth"});
}

previousCase.addEventListener("click", () => moveCarousel(-1));
nextCase.addEventListener("click", () => moveCarousel(1));
carousel.addEventListener("scroll", () => {
  cancelAnimationFrame(scrollFrame);
  scrollFrame = requestAnimationFrame(updateCarousel);
}, {passive: true});
carousel.addEventListener("keydown", (event) => {
  if (event.target !== carousel || !["ArrowLeft", "ArrowRight"].includes(event.key)) return;
  event.preventDefault();
  moveCarousel(event.key === "ArrowLeft" ? -1 : 1);
});
window.addEventListener("resize", updateCarousel);

renderTimeline();
updatePlaybackLabel();
updateCarousel();

