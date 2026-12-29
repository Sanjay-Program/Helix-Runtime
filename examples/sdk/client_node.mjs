// Helix Runtime OpenAI-compatible Node.js (fetch) example
const baseUrl = process.env.HELIX_BASE_URL || "http://127.0.0.1:11434";
const model = process.env.HELIX_MODEL || "qwen3:0.6b";

const res = await fetch(`${baseUrl}/v1/chat/completions`, {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    ...(process.env.HELIX_API_KEY
      ? { Authorization: `Bearer ${process.env.HELIX_API_KEY}` }
      : {}),
  },
  body: JSON.stringify({
    model,
    messages: [{ role: "user", content: "Say hello in one short sentence." }],
    max_tokens: 32,
    temperature: 0.0,
    stream: false,
  }),
});

if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
const data = await res.json();
console.log(data.choices[0].message.content);
