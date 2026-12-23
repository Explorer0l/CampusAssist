// Sends questions to the server and shows the replies. The parts of a conversation are the <template>
// elements in index.html: we copy one and fill in the words. Words are always added as text, never as
// HTML, so nothing a student types can run in the page.

const find = (selector, parent = document) => parent.querySelector(selector);

const start = find(".start");
const chat = find(".chat");
const dock = find(".dock");
const overlay = find("#topics");
const toggle = find(".toggle");
const nextQuestion = find("#next-question");
const onComputer = matchMedia("(hover: hover)").matches; // has a mouse, so it has a keyboard too

// The elements of a template, as a new copy
function copy(id) {
  return [...document.getElementById(id).content.cloneNode(true).children];
}

// Every icon is a part of icons.svg. The word after # says which one.
function setIcon(parent, name) {
  const use = find("use", parent);
  use.setAttribute("href", use.getAttribute("href").replace(/#.*/, "#" + name));
}

// --- The list of topics ---

// The list stands on the start page. The header opens a copy of it.
const list = [...start.querySelectorAll(".skyline, .directory")].map((part) => part.cloneNode(true));
find(".panel-foot").before(...list);

function showTopics(open) {
  overlay.hidden = !open;
  toggle.setAttribute("aria-expanded", open);
  find("main").inert = dock.inert = open;
}

// Mark the topic of the newest reply in the open list.
function markTopic(topic) {
  for (const button of overlay.querySelectorAll("[data-topic]")) {
    button.removeAttribute("aria-current");
    if (button.dataset.topic === topic?.id) button.setAttribute("aria-current", "true");
  }
}

// --- The parts of a reply ---

// A fact begins with its label in bold, so the list is quick to scan.
function factItem({ label, text }) {
  const item = document.createElement("li");
  const bold = document.createElement("strong");
  bold.textContent = label + ":";
  item.append(bold, " " + text);
  return item;
}

// "Office A1, 03-1234 5678, office@example.edu" becomes a place, a number to call and an email link.
function contactItems(contact) {
  const parts = contact.split(/[,;]\s*/);
  const phones = parts.filter((part) => /^\+?[\d\s()-]{3,}$/.test(part));
  const emails = parts.filter((part) => /^\S+@\S+$/.test(part));
  const place = parts.filter((part) => !phones.includes(part) && !emails.includes(part)).join(", ");
  return [
    ...(place ? [contactItem("place", place)] : []),
    ...phones.map((phone) => contactItem("phone", phone, "tel:" + phone.replace(/[^\d+]/g, ""))),
    ...emails.map((email) => contactItem("mail", email, "mailto:" + email)),
  ];
}

function contactItem(icon, text, link) {
  const [item] = copy("contact");
  setIcon(item, icon);
  find("span", item).textContent = text;
  if (link) find("a", item).href = link;
  return item;
}

// Keep "9 am", "03-8800 6800" and "I never" on one line.
function keepTogether(element) {
  const texts = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
  while (texts.nextNode()) {
    texts.currentNode.data = texts.currentNode.data.replace(/(\d|\bI) (?=\w)/g, "$1\u00a0");
  }
}

function topicCard(reply) {
  const [card] = copy("topic-card");
  card.dataset.group = reply.topic.group;
  setIcon(card, reply.topic.id);
  find(".banner span", card).textContent = reply.topic.group;
  find("h2", card).textContent = reply.topic.name;
  if (reply.kind !== "answer") find(".text", card).textContent = reply.text;
  find(".facts", card).append(...reply.facts.map(factItem));
  find(".contacts", card).append(...contactItems(reply.contact));
  if (reply.link) {
    find(".official a", card).href = reply.link;
    find(".checked span", card).textContent = "Checked against " + new URL(reply.link).hostname.replace(/^www\./, "");
  } else {
    find(".official", card).remove();
  }
  if (!reply.checked) find(".checked", card)?.remove();
  return card;
}

function messageCard(reply) {
  const [card] = copy("message-card");
  find("h2", card).textContent = reply.title;
  find("p", card).textContent = reply.text;
  if (!["greeting", "thanks", "about", "outside"].includes(reply.kind)) find("button", card).remove();
  return card;
}

// The likely topics as the arms of a signpost
function signs(topics) {
  const post = document.createElement("ul");
  post.className = "signs";
  for (const topic of topics) {
    const [item] = copy("sign");
    const arm = find("button", item);
    arm.dataset.topic = topic.id;
    arm.dataset.group = topic.group;
    setIcon(arm, topic.id);
    find("strong", arm).textContent = topic.name;
    find("small", arm).textContent = topic.group;
    post.append(item);
  }
  return post;
}

// The way on when we chose the wrong topic: the other topics of its group
function otherTopics(reply) {
  const [card] = copy("other-topics");
  const { id, group } = reply.topic;
  const items = [...start.querySelectorAll(`.directory [data-group="${group}"] li`)];
  card.dataset.group = group;
  find("h3", card).textContent = reply.confidence === null ? `Also in ${group}` : "Not what you meant?";
  find("ul", card).append(...items.filter((item) => !find(`[data-topic="${id}"]`, item)).map((item) => item.cloneNode(true)));
  return card;
}

// --- The conversation ---

// What the newest reply was about. With it, the chatbot understands "And how much is it?"
let lastTopic = null;

function showView(view) {
  document.body.dataset.view = view;
}

// The Back button of the browser closes the open topic list, or leads from the conversation to the
// start page. Forward leads to the conversation again.
history.replaceState("start", "");
window.addEventListener("popstate", () => {
  if (overlay.hidden) return showView(history.state ?? "start");
  showTopics(false);
  if (document.body.dataset.view === "chat") history.forward();
});

function addExchange(said) {
  const [exchange] = copy("exchange");
  find(".said", exchange).textContent = said;
  chat.append(exchange);
  showTopics(false);
  if (document.body.dataset.view === "start") {
    history.pushState("chat", "");
    showView("chat");
    exchange.scrollIntoView({ behavior: "instant" });
  } else {
    exchange.scrollIntoView();
  }
  // Ready for the next question. On a phone the keyboard has to make room for the answer instead.
  if (onComputer) nextQuestion.focus({ preventScroll: true });
  else nextQuestion.blur();
  return exchange;
}

// The answer comes first, like in a chat. Each kind of reply has one card, and most have another one
// beside it with the next step.
function showReply(exchange, reply) {
  let card, side = [];
  if (["crisis", "emergency"].includes(reply.kind)) [card, ...side] = copy(reply.kind);
  else card = reply.topic ? topicCard(reply) : messageCard(reply);
  if (reply.kind === "answer") side = [otherTopics(reply)];
  if (["unwritten", "fallback", "outside", "person", "problem"].includes(reply.kind)) side = copy("staff");
  if (reply.kind === "answer" && reply.text) {
    const [answer] = copy("answer");
    answer.textContent = reply.text;
    find(".talk", exchange).append(answer);
  }

  [find(".talk", exchange), card, ...side].forEach(keepTogether);
  find(".waiting", exchange).replaceWith(card);
  if (reply.suggestions?.length) card.after(signs(reply.suggestions));
  find(".side", exchange).append(...side);
  exchange.dataset.kind = reply.kind;
  markTopic(reply.topic);
  lastTopic = reply.topic?.id ?? lastTopic;
}

async function send(message, said) {
  const exchange = addExchange(said);
  let reply;
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...message, last_topic: lastTopic }),
      signal: AbortSignal.timeout(10000),
    });
    reply = await response.json();
    if (!response.ok) reply = problem("That didn't work", reply.error);
  } catch {
    reply = problem("CampusAssist isn't responding", "Ask again in a moment, or ask a member of staff.");
    nextQuestion.value ||= message.question ?? "";
  }
  showReply(exchange, reply);
}

function problem(title, text) {
  return { kind: "problem", title, text };
}

// The numbers are already in the page. This works even without the server, and nothing is logged.
function showUrgentHelp() {
  showReply(addExchange("Urgent help"), { kind: "crisis" });
}

// --- What a student does ---

if (onComputer) find("#question").focus();

for (const form of document.querySelectorAll("form")) {
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const field = find("input", form);
    const question = field.value.trim();
    if (!question) return field.focus();
    field.value = "";
    send({ question }, question);
  });
}

document.addEventListener("click", (event) => {
  if (event.target === overlay) return showTopics(false);
  const { topic, action } = event.target.closest("[data-topic], [data-action]")?.dataset ?? {};
  if (topic) send({ topic }, find(`[data-topic="${topic}"]`, start).textContent.trim());
  if (action === "urgent") showUrgentHelp();
  if (action === "topics") showTopics(overlay.hidden);
});

document.addEventListener("keydown", (event) => {
  if (event.key !== "Escape" || overlay.hidden) return;
  showTopics(false);
  toggle.focus();
});
