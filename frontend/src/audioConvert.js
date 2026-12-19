// Converts audio the server cannot decode (M4A/AAC) into WAV inside the
// browser, which already ships an AAC decoder. Decoding AAC on the server
// would need ~100 MB of extra libraries, more than Vercel's size budget.
//
// The original file is hashed (SHA-256) before conversion, so the report
// still identifies the exact file the user chose.

const CONVERT_EXT = /\.(m4a|aac|m4b|mp4a|3gp|caf)$/i;
const CONVERT_TYPES = ["audio/mp4", "audio/x-m4a", "audio/m4a", "audio/aac", "audio/x-aac", "audio/3gpp"];

export const MAX_SECONDS = 90; // 90 s of 22.05 kHz mono WAV is just under 4 MB
export const SAMPLE_RATE = 22050;

export function needsBrowserConversion(file) {
  return CONVERT_EXT.test(file?.name || "") || CONVERT_TYPES.includes((file?.type || "").toLowerCase());
}

export async function sha256Hex(buffer) {
  const digest = await crypto.subtle.digest("SHA-256", buffer);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
}

// 16-bit PCM mono WAV
export function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const text = (offset, s) => [...s].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)));
  text(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  text(8, "WAVE");
  text(12, "fmt ");
  view.setUint32(16, 16, true); // fmt chunk size
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  text(36, "data");
  view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return buffer;
}

export async function convertToWav(file, { maxSeconds = MAX_SECONDS, sampleRate = SAMPLE_RATE } = {}) {
  const original = await file.arrayBuffer();
  const sha256 = await sha256Hex(original);

  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx || !window.OfflineAudioContext) throw new Error("This browser cannot convert audio.");
  const ctx = new Ctx();
  let decoded;
  try {
    decoded = await ctx.decodeAudioData(original.slice(0));
  } catch {
    throw new Error("Your browser could not decode this audio file. Try converting it to WAV or MP3 first.");
  } finally {
    ctx.close?.();
  }

  const seconds = Math.min(decoded.duration, maxSeconds);
  const offline = new OfflineAudioContext(1, Math.max(1, Math.ceil(seconds * sampleRate)), sampleRate);
  const source = offline.createBufferSource();
  source.buffer = decoded; // multi-channel audio is mixed down to mono
  source.connect(offline.destination);
  source.start(0);
  const rendered = await offline.startRendering();

  const trimmed = decoded.duration > maxSeconds + 0.05;
  const ext = (file.name.match(/\.([^.]+)$/)?.[1] || "audio").toUpperCase();
  const wav = encodeWav(rendered.getChannelData(0), sampleRate);
  return {
    file: new File([wav], file.name.replace(/\.[^.]+$/, "") + ".wav", { type: "audio/wav" }),
    original: { name: file.name, size: file.size, sha256 },
    conversion:
      `${ext} converted to WAV in the browser (mono, ${sampleRate / 1000} kHz` +
      (trimmed ? `, first ${maxSeconds} s of ${Math.round(decoded.duration)} s` : "") +
      ")",
  };
}
