const maxCharacters = 100_000;
const form = document.querySelector("#translate-form");
const romanInput = document.querySelector("#roman-input");
const devanagariOutput = document.querySelector("#devanagari-output");
const characterCount = document.querySelector("#character-count");
const statusMessage = document.querySelector("#status");
const convertButton = document.querySelector("#convert-button");
const clearButton = document.querySelector("#clear-button");
const copyButton = document.querySelector("#copy-button");

function setStatus(message, state = "ready") {
  statusMessage.textContent = message;
  statusMessage.dataset.state = state;
}

function updateInputState() {
  const length = Array.from(romanInput.value).length;
  characterCount.textContent = `${length.toLocaleString()} / ${maxCharacters.toLocaleString()}`;
  convertButton.disabled = length === 0 || length > maxCharacters;

  if (length > maxCharacters) {
    setStatus(`Text must be at most ${maxCharacters.toLocaleString()} characters.`, "error");
  } else {
    setStatus("Your translation will appear below.");
  }
}

romanInput.addEventListener("input", updateInputState);

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = romanInput.value;
  const length = Array.from(text).length;

  if (length === 0 || length > maxCharacters) {
    updateInputState();
    return;
  }

  convertButton.disabled = true;
  convertButton.textContent = "Converting…";
  setStatus("Converting your text…");

  try {
    const response = await fetch("/api/translate/", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const payload = await response.json();

    if (!response.ok) {
      throw new Error(payload.error || `Request failed (${response.status}).`);
    }
    if (typeof payload.translation !== "string") {
      throw new Error("The API returned an invalid translation response.");
    }

    devanagariOutput.value = payload.translation;
    copyButton.disabled = payload.translation.length === 0;
    setStatus("Translation complete.");
  } catch (error) {
    const message = error instanceof Error ? error.message : "Unable to convert text.";
    setStatus(message, "error");
  } finally {
    convertButton.innerHTML = 'Convert <span aria-hidden="true">→</span>';
    convertButton.disabled = Array.from(romanInput.value).length === 0
      || Array.from(romanInput.value).length > maxCharacters;
  }
});

clearButton.addEventListener("click", () => {
  romanInput.value = "";
  devanagariOutput.value = "";
  copyButton.disabled = true;
  updateInputState();
  romanInput.focus();
});

copyButton.addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(devanagariOutput.value);
    setStatus("Translation copied to clipboard.");
  } catch {
    setStatus("Could not access the clipboard. Select and copy the result manually.", "error");
  }
});
