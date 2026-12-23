const find = (selector, parent = document) => parent.querySelector(selector);

const start = find(".start");
const chat = find(".chat");
const dock = find(".dock");
const overlay = find("#topics");
const toggle = find(".toggle");
const nextQuestion = find("#next-question");
const onComputer = matchMedia("(hover: hover)").matches;

function copy(id) {
  return [...document.getElementById(id).content.cloneNode(true).children];
}

function setIcon(parent, name) {
  const use = find("use", parent);
  use.setAttribute("href", use.getAttribute("href").replace(/#.*/, "#" + name));
}

const list = [...start.querySelectorAll(".skyline, .directory")].map((part) => part.cloneNode(true));
find(".panel-foot").before(...list);

function showTopics(open) {
  overlay.hidden = !open;
  toggle.setAttribute("aria-expanded", open);
  find("main").inert = dock.inert = open;
}

function markTopic(topic) {
  for (const button of overlay.querySelectorAll("[data-topic]")) {
    button.removeAttribute("aria-current");
    if (button.dataset.topic === topic?.id) button.setAttribute("aria-current", "true");
  }
}

function factItem({ label, text }) {
  const item = document.createElement("li");
  const bold = document.createElement("strong");
  bold.textContent = label + ":";
  item.append(bold, " " + text);
  return item;
}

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

function otherTopics(reply) {
  const [card] = copy("other-topics");
  const { id, group } = reply.topic;
  const items = [...start.querySelectorAll(`.directory [data-group="${group}"] li`)];
  card.dataset.group = group;
  find("h3", card).textContent = reply.confidence === null ? `Also in ${group}` : "Not what you meant?";
  find("ul", card).append(...items.filter((item) => !find(`[data-topic="${id}"]`, item)).map((item) => item.cloneNode(true)));
  return card;
}

let lastTopic = null;

function showView(view) {
  document.body.dataset.view = view;
}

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
  if (onComputer) nextQuestion.focus({ preventScroll: true });
  else nextQuestion.blur();
  return exchange;
}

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

function showUrgentHelp() {
  showReply(addExchange("Urgent help"), { kind: "crisis" });
}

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
