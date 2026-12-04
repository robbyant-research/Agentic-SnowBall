const assets = "assets/";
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
    title: "Fold the sleeves before lifting the hem", scope: "Cross-layout reuse · Fold Clothes",
    frames: [["fold-cuff", "Earlier layout · Grasp the cuffs"], ["fold-hem", "Later layout · Lift the hem"]],
    when: "A shirt lies flat with both cuffs within reach.",
    action: "Fold each sleeve inward by its cuff. Then lift the bottom corners and bring the hem toward the shoulders.",
    check: "Look for the sleeves inside the fold and check that the shirt stays folded after release.",
    evidence: "In Round 2, the actions that grasped the cuffs and the hem cited two separate knowledge entries from Round 1.",
    trace: [["fold-sleeves", "Sleeves folded inward"], ["fold-hem", "Hem lifted"], ["fold-final", "Fold holds after release"]]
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
    title: "Line up blocks with a straight edge", scope: "Cross-layout reuse · Align Blocks",
    frames: [["align-earlier", "Earlier layout · Hold both ends"], ["align-sweep", "Later layout · Push the blocks into line"]],
    when: "Several blocks need to line up, and both arms can reach the straightedge.",
    action: "Grip near each end and slide the straightedge along the table until the blocks meet it.",
    check: "Check the row again after opening the grippers.",
    evidence: "The Round 2 approach and push both cite the two-handed technique recorded in Round 1.",
    trace: [["align-before", "Blocks start out of line"], ["align-sweep", "Blocks meet the edge"], ["align-clear", "Row after release"]]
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
    title: "Tip one tile without disturbing its neighbors", scope: "Cross-layout reuse · Make Kong",
    frames: [["mahjong-selective", "Earlier layout · Five-dot tiles face-up"], ["mahjong-later", "Later layout · Red-flower tiles face-up"]],
    when: "One tile in a tight row of upright Mahjong tiles needs to turn face-up.",
    action: "Use the closed gripper tip to give the selected tile a short push.",
    check: "Read the exposed face and check that adjacent tiles are still standing.",
    evidence: "The first flip in Round 2 cites knowledge from Round 1. The final wrist view shows three red-flower tiles face-up beside upright neighbors.",
    trace: [["mahjong-setup", "Upright tiles sit close together"], ["mahjong-first", "First red-flower tile exposed"], ["mahjong-later", "Neighboring tiles still stand"]]
  },
  {
    title: "Support both ends before letting go", scope: "Cross-layout reuse · Build Tower",
    frames: [["bridge-earlier", "Earlier layout · Board seated"], ["bridge-clear", "Later layout · Board holds after release"]],
    when: "A board is long enough to span two supports.",
    action: "Grip the board away from the ends and lower it across both supports.",
    check: "Pull the gripper back and check that both ends stay seated.",
    evidence: "The Round 2 approach and carry cite the board-handling knowledge from Round 1. The board stays on its supports after the gripper withdraws.",
    trace: [["bridge-grasp", "Grip the board"], ["bridge-seated", "Rest it across two supports"], ["bridge-clear", "Board stays in place"]]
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
const reduced = window.matchMedia("(prefers-reduced-motion: reduce)");

function fillImageStrip(container, pictures) {
  container.replaceChildren();
  for (const [name, caption] of pictures) {
    const figure = document.createElement("figure");
    const img = document.createElement("img");
    const label = document.createElement("figcaption");
    img.src = assets + name + ".webp";
    img.alt = caption;
    img.width = 640;
    img.height = 480;
    img.loading = "lazy";
    label.textContent = caption;
    figure.append(img, label);
    container.append(figure);
  }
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
  const paperLink = article.querySelector(".case-source");
  if (entry.source) paperLink.href = assets + "snowball-paper.pdf#page=" + entry.source;
  else paperLink.remove();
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

updateCarousel();

const copyBibtex = $("#copy-bibtex");
copyBibtex.hidden = !navigator.clipboard;
copyBibtex.addEventListener("click", async () => {
  const status = $("#copy-status");
  try {
    await navigator.clipboard.writeText($("#bibtex").textContent);
    status.textContent = "BibTeX copied.";
  } catch {
    status.textContent = "Select the BibTeX text to copy it.";
  }
});
