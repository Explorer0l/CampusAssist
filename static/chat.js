// Sends questions to the server and shows the replies.
// Everything is added as text, never as HTML, so nothing a student types can run in the page.

const form = document.querySelector("#ask");
const input = document.querySelector("#question");
const messages = document.querySelector("#messages");
const topics = document.querySelector("#topics");
const toggle = document.querySelector(".board-toggle");

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function link(address, text) {
  const node = element("a", "", text);
  node.href = address;
  node.target = "_blank";
  node.rel = "noopener";
  return node;
}

// "https://www.xmu.edu.my/contact-us" is easier to read as "xmu.edu.my/contact-us"
function shortAddress(address) {
  return address.replace(/^https:\/\/(www\.)?/, "").replace(/\/$/, "");
}

function contactList(contacts) {
  const list = element("ul", "contacts");
  for (const contact of contacts) {
    const item = element("li");
    item.append(element("strong", "", contact.name));
    if (contact.phone) {
      const phone = element("a", "phone", contact.phone);
      phone.href = "tel:" + contact.phone.replace(/[^\d+]/g, "");
      item.append(phone);
    }
    if (contact.details) item.append(element("span", "", contact.details));
    if (contact.link) item.append(link(contact.link, shortAddress(contact.link)));
    list.append(item);
  }
  return list;
}

function suggestionButtons(suggestions) {
  const buttons = element("div", "suggestions");
  for (const topic of suggestions) {
    const button = element("button", "", topic.name);
    button.type = "button";
    button.dataset.topic = topic.id;
    buttons.append(button);
  }
  return buttons;
}

function answerDetails(reply) {
  const details = element("dl");
  if (reply.contact) {
    details.append(element("dt", "", "Contact"), element("dd", "", reply.contact));
  }
  if (reply.link) {
    const page = element("dd");
    page.append(link(reply.link, shortAddress(reply.link)));
    details.append(element("dt", "", "Official page"), page);
  }
  return details;
}

function replyCard(reply) {
  const card = element("article", `reply reply-${reply.kind}`);
  if (reply.topic) card.append(element("h3", "", reply.topic.name));
  if (reply.text) card.append(element("p", "", reply.text));
  if (reply.facts.length) {
    const facts = element("ul", "facts");
    facts.append(...reply.facts.map((fact) => element("li", "", fact)));
    card.append(facts);
  }
  if (reply.contact || reply.link) card.append(answerDetails(reply));
  if (reply.suggestions.length) card.append(suggestionButtons(reply.suggestions));
  if (reply.contacts.length) card.append(contactList(reply.contacts));
  if (reply.kind === "answer" && !reply.checked) {
    card.append(element("p", "draft", "Draft: nobody has checked this answer against the official page yet."));
  }
  return card;
}

// Light up the topic we chose on the board, or outline the likely ones when we are not sure.
function markTopics(reply) {
  const likely = reply.kind === "fallback" ? reply.suggestions.map((topic) => topic.id) : [];
  for (const button of topics.querySelectorAll("button")) {
    button.classList.toggle("chosen", button.dataset.topic === reply.topic?.id);
    button.classList.toggle("likely", likely.includes(button.dataset.topic));
  }
}

async function send(message, shownAs) {
  const question = element("p", "question", shownAs);
  const waiting = element("p", "waiting", "Finding the answer");
  messages.append(question, waiting);
  question.scrollIntoView({ block: "start" });

  let card;
  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(message),
      signal: AbortSignal.timeout(10000),
    });
    const reply = await response.json();
    if (response.ok) {
      card = replyCard(reply);
      markTopics(reply);
    } else {
      card = element("p", "error", reply.error);
    }
  } catch {
    card = element("p", "error", "CampusAssist isn't responding. Check that app.py is running, then ask again.");
  }
  waiting.replaceWith(card);
  question.scrollIntoView({ block: "start" });
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question) return;
  input.value = "";
  send({ question }, question);
});

// Enter sends and Shift+Enter starts a new line. While someone is choosing Chinese
// characters, Enter only confirms the character.
input.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  form.requestSubmit();
});

document.addEventListener("click", (event) => {
  const button = event.target.closest("[data-topic]");
  if (!button) return;
  showTopics(false);
  send({ topic: button.dataset.topic }, button.textContent);
});

// On a phone the topics are hidden behind a button.
function showTopics(open) {
  toggle.setAttribute("aria-expanded", open);
  topics.classList.toggle("open", open);
}

toggle.addEventListener("click", () => showTopics(toggle.getAttribute("aria-expanded") === "false"));
