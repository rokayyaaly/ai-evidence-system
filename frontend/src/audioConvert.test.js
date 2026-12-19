import { encodeWav, needsBrowserConversion } from "./audioConvert";

test("recognises files the browser must convert", () => {
  expect(needsBrowserConversion({ name: "AUDIO-2026-11-23.m4a", type: "" })).toBe(true);
  expect(needsBrowserConversion({ name: "voice", type: "audio/x-m4a" })).toBe(true);
  expect(needsBrowserConversion({ name: "song.mp3", type: "audio/mpeg" })).toBe(false);
  expect(needsBrowserConversion({ name: "clip.mp4", type: "video/mp4" })).toBe(false);
});

test("writes a valid 16-bit mono WAV header", () => {
  const buf = encodeWav(new Float32Array([0, 0.5, -1, 1]), 22050);
  const v = new DataView(buf);
  const str = (o, n) => String.fromCharCode(...new Uint8Array(buf, o, n));
  expect(str(0, 4)).toBe("RIFF");
  expect(str(8, 4)).toBe("WAVE");
  expect(v.getUint16(22, true)).toBe(1); // mono
  expect(v.getUint32(24, true)).toBe(22050);
  expect(v.getUint32(40, true)).toBe(8); // 4 samples * 2 bytes
  expect(v.getInt16(46, true)).toBe(16383); // 0.5
  expect(v.getInt16(48, true)).toBe(-32768); // -1
});
