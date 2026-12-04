// Authored video times. The source simulation advances at 25 Hz in the two motion segments.
const beats = {
  direct: .8, preview: 2.4, approve: 6.56, execute: 7.4, lift: 8.2,
  tilt: 10.4, retrieve: 12.8, clear: 15.4, cases: 17.6, revise: 20.6, end: 28
};

const byId = (id) => document.getElementById(id);
const plate = byId("system-figure");
const video = byId("toast-replay");
const heldView = byId("toast-held-view");
const playButton = byId("play-figure");
const viewKind = byId("toast-view-kind");
const viewNote = byId("toast-view-note");
const stepReadout = byId("toast-step");
const controlCaption = byId("method-control-caption");
const contextText = byId("method-context-text");
const libraryPhase = byId("library-phase");
const entryType = byId("library-entry-type");
const cases = byId("library-cases");
const finding = byId("library-finding");
const clockPhase = byId("clock-phase");
const packet = byId("library-packet");
const ascent = plate.querySelector(".pyramid-ascent");
const ascentLength = ascent.getTotalLength();
const witnesses = [...plate.querySelectorAll("[data-witness]")];
const revision = byId("library-revision");
const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

const board = plate.querySelector(".method-board");
const retrievalPath = byId("method-retrieval-path");
const memoryPyramid = plate.querySelector(".method-pyramid");
const controller = plate.querySelector(".method-controller");
const context = plate.querySelector(".method-context");

function positionRetrievalPath() {
  const frame = board.getBoundingClientRect();
  const pyramid = memoryPyramid.getBoundingClientRect();
  const dock = context.getBoundingClientRect();
  const wall = controller.getBoundingClientRect().right - frame.left;
  const left = plate.querySelector(".method-library").getBoundingClientRect().left - frame.left;
  const startX = pyramid.left - frame.left + pyramid.width * (80 / 360);
  const startY = pyramid.top - frame.top + pyramid.height * (103 / 200);
  const elbow = (wall + left) / 2;
  const endX = wall - 9;
  const endY = dock.top - frame.top + 15;
  retrievalPath.setAttribute("viewBox", "0 0 " + frame.width + " " + frame.height);
  retrievalPath.firstElementChild.setAttribute("d",
    "M" + startX + " " + startY + "H" + (elbow + 6) +
    "Q" + elbow + " " + startY + " " + elbow + " " + (startY + 6) +
    "V" + (endY - 6) + "Q" + elbow + " " + endY + " " + (elbow - 6) + " " + endY + "H" + endX);
  retrievalPath.lastElementChild.setAttribute("d",
    "M" + endX + " " + endY + "l6 -4v8z");
}
new ResizeObserver(positionRetrievalPath).observe(board);


const executionText = {
  observe: "RGB-D and robot state inform the target.",
  direct: "The controller follows a single target pose.",
  preview: "The VLM reviews the projected grasp and lift.",
  approved: "The VLM approves the plan.",
  execute: "The controller runs the approved commands.",
  lift: "A new observation confirms the lift.",
  later: "At the lever, a tilted press stopped high."
};

const memoryText = {
  prior: "Check the lever against its track after the hand clears.",
  tilt: "The end effector descended 34 mm of the 75 mm requested.",
  clear: "Near-horizontal closed tips. Persistence verified after hand withdrawal.",
  cases: "The memory agent records the contact conditions and the outcome for each press."
};

function setText(node, text) {
  if (node.textContent !== text) node.textContent = text;
}

function ramp(time, from, to) {
  return Math.min(1, Math.max(0, (time - from) / (to - from)));
}

function reveal(time, from, to) {
  const value = ramp(time, from, to);
  return value * value * (3 - 2 * value);
}

function property(name, value) {
  plate.style.setProperty(name, value.toFixed(4));
}

const waypoints = [
  { from: 2.66, to: 4.02, name: "grasp" },
  { from: 4.12, to: 5.80, name: "lift" }
].map(({name, from, to}) => ({
  from, to,
  path: byId("method-" + name + "-path"),
  label: byId("method-" + name + "-label"),
  point: byId("method-" + name + "-point")
}));

function drawPreview(time) {
  for (const waypoint of waypoints) {
    const amount = reveal(time, waypoint.from, waypoint.to);
    waypoint.path.style.strokeDasharray = amount === 1 ? ".10 .05" : "1";
    waypoint.path.style.strokeDashoffset = String(1 - amount);
    const opacity = String(ramp(amount, .65, 1));
    waypoint.label.style.opacity = opacity;
    waypoint.point.style.opacity = opacity;
  }
}

function drawMemory(time) {
  const stage = time < beats.tilt ? "prior" :
    time < beats.retrieve ? "tilt" :
    time < beats.clear ? "retrieve" :
    time < beats.cases ? "clear" :
    time < beats.revise ? "cases" : "revise";
  const tier = stage === "prior" || stage === "revise" ? "knowledge" :
    ["retrieve", "cases"].includes(stage) ? "cases" : "evidence";
  const phase = {
    prior: "Before the update", tilt: "Record evidence", retrieve: "Read an earlier case",
    clear: "After withdrawal", cases: "Form cases", revise: "Rollout close"
  }[stage];
  plate.dataset.tier = tier;
  plate.dataset.focus = stage === "retrieve" ? "prior" : ["tilt", "clear"].includes(stage) ? stage : "";
  plate.dataset.memory = stage;
  const source = stage === "retrieve" ? "prior" : stage === "tilt" ? "tilt" : "clear";
  const inspecting = time >= beats.tilt && time < beats.cases;
  plate.dataset.inspection = inspecting ? source : "none";
  plate.dataset.sheet = time >= beats.cases ? "true" : "false";
  const markStart = stage === "tilt" ? beats.tilt + .32 : beats.clear + .06;
  property("--bracket", reveal(time, markStart, markStart + .34));
  property("--handoff-edge", inspecting && time < beats.tilt + .32 ? 1 : 0);
  property("--inspection", inspecting ? reveal(time, beats.tilt, beats.tilt + .32) : 0);
  const infoTitle = {
    prior: "Existing knowledge", tilt: "Motion receipt", retrieve: "Earlier case",
    clear: "Original observation", cases: "New conditional cases", revise: "Revised knowledge"
  };
  setText(entryType, infoTitle[stage]);
  setText(libraryPhase, phase);
  setText(finding, stage === "cases" ? memoryText.cases :
    stage === "clear" ? memoryText.clear : stage === "tilt" ? memoryText.tilt :
    stage === "retrieve" ? "An earlier tilted press lowered the lever." : memoryText.prior);
  cases.hidden = stage !== "cases";
  revision.hidden = stage === "cases";
  property("--case-in", reveal(time, beats.cases + .6, beats.cases + 1.55));
  const read = reveal(time, beats.retrieve, beats.retrieve + 1.25);
  const scope = reveal(time, beats.revise + .3, beats.revise + 1.15);
  const added = reveal(time, beats.revise + 1.10, beats.revise + 2.12);
  property("--read-in", read);
  property("--source-tilt", reveal(time, beats.tilt, beats.tilt + .54));
  property("--source-clear", reveal(time, beats.clear, beats.clear + .54));
  property("--scope", scope);
  property("--witness", added);
  property("--learning", ramp(time, beats.tilt, beats.revise + 2.35));
  revision.inert = added < .8;
  for (const figure of witnesses) {
    const kind = figure.dataset.witness;
    figure.inert = (kind === "tilt" && time < beats.tilt) || (kind === "clear" && time < beats.clear);
  }

  const rising = time >= beats.cases && time < beats.revise + 2.12;
  packet.style.opacity = rising ? "1" : "0";
  if (rising) {
    const part = time < beats.revise ? .5 * reveal(time, beats.cases, beats.cases + 1.5) :
      .5 + .5 * reveal(time, beats.revise, beats.revise + 1.65);
    const point = ascent.getPointAtLength(ascentLength * part);
    packet.setAttribute("cx", point.x.toFixed(1));
    packet.setAttribute("cy", point.y.toFixed(1));
  }
  const contextLine = time >= beats.retrieve ? "Earlier tilted press lowered the lever." : " ";
  setText(contextText, contextLine);
}

function render(time, still = false) {
  const { direct, preview, approve, execute, lift, tilt } = beats;
  const beat = time < direct ? "observe" : time < preview ? "direct" :
    time < approve ? "preview" : time < execute ? "approved" :
    time < lift ? "execute" : time < tilt ? "lift" : "later";
  const step = Math.min(60, Math.floor((40 * ramp(time, direct, preview) +
    20 * ramp(time, execute, lift)) + .0001));
  const hold = beat === "preview" || beat === "approved";
  if (still) {
    plate.dataset.beat = "still";
    plate.dataset.mode = "both";
  } else {
    plate.dataset.beat = beat;
    plate.dataset.mode = beat === "direct" || beat === "observe" ? "single" :
      hold || beat === "execute" ? "planned" : "none";
  }
  heldView.hidden = !hold;
  drawMemory(time);
  const inspection = plate.dataset.inspection;
  const sheet = plate.dataset.sheet === "true";
  const readout = hold ? "Held at step 40" : step === 60 ? "Replay ended at step 60" : "Step " + step;
  const sourceLabel = inspection === "prior" ? "B · Earlier rollout, original wrist image" :
    inspection === "tilt" ? "A · Press endpoint, original wrist image" :
    inspection === "clear" ? "C · After withdrawal, original wrist image" :
    sheet ? "Original wrist observations" : "";
  const observed = {
    tilt: "Press endpoint. The lever stayed high.",
    prior: "An earlier tilted press lowered the lever.",
    clear: "After withdrawal. The lever stayed low."
  };
  setText(stepReadout, readout);
  setText(viewKind, sourceLabel || (hold ? "Original observation · planned motion" : "Simulation replay · logged commands"));
  const caption = sheet ? "Both observations inform the library update." :
    observed[inspection] || (hold ? "The arm holds its position." :
    time >= lift ? "The slice clears the rack." : beat === "execute" ?
    "The arm follows the approved grasp-and-lift plan." : beat === "direct" ?
    "The arm moves to one target." : "The robot observes the scene.");
  setText(viewNote, caption);
  setText(clockPhase, hold ? (beat === "approved" ? "Approved · still at step 40" : "Preview · zero new steps") :
    time >= lift ? "Lift confirmed" : beat === "execute" ? "Executing the plan" : "One target pose");
  const control = still ? "The VLM approves the plan before the controller moves." :
    plate.dataset.memory === "retrieve" ? "The VLM requests an earlier case." :
    beat === "later" && time >= beats.clear ? "Execution excerpt complete." : executionText[beat];
  setText(controlCaption, control);
  property("--move", step / 60);
  property("--direct-progress", ramp(time, direct, preview));
  property("--execute-progress", ramp(time, execute, lift));
  if (hold) drawPreview(time);
}

let visible = false;
let userPaused = false;
let playPending = false;
let animation = 0;

function advance() {
  animation = 0;
  if (video.paused || video.ended) return;
  render(video.currentTime);
  animation = requestAnimationFrame(advance);
}

function updateButton() {
  const active = !video.paused;
  playButton.hidden = reducedMotion.matches || video.error !== null;
  playButton.dataset.playing = String(active);
  setText(playButton.lastElementChild, active ? "Pause" : "Play");
  playButton.setAttribute("aria-label", active ? "Pause the method animation" : "Play the method animation");
}

function reconcile() {
  if (!visible || document.hidden || userPaused || reducedMotion.matches) {
    video.pause();
  } else if (video.paused && !playPending) {
    playPending = true;
    video.play().catch(() => updateButton()).finally(() => { playPending = false; });
  }
  updateButton();
}

playButton.addEventListener("click", () => {
  userPaused = !video.paused;
  reconcile();
});

video.addEventListener("play", () => {
  if (!animation) animation = requestAnimationFrame(advance);
  updateButton();
});
video.addEventListener("pause", () => {
  cancelAnimationFrame(animation);
  animation = 0;
  updateButton();
});
video.addEventListener("seeked", () => {
  if (!reducedMotion.matches) render(video.currentTime);
});
video.addEventListener("error", () => {
  render(beats.end, true);
  updateButton();
});

document.addEventListener("visibilitychange", reconcile);
reducedMotion.addEventListener("change", () => {
  if (reducedMotion.matches) {
    video.pause();
    video.currentTime = beats.end;
    render(beats.end, true);
  }
  reconcile();
});
new IntersectionObserver(([entry]) => {
  visible = entry.isIntersecting && entry.intersectionRatio >= .30;
  reconcile();
}, {threshold: [.30]}).observe(plate);

render(beats.end, true);
updateButton();

